"""Fit a compact draft vocabulary from direct target continuations on the training split."""

import argparse
import json
import random
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import digest
from prepare_tendem import token_ids

VOCAB_SIZE = 248077
TRAIN_PLAN = "f01743fc9092f7ce5eda086d8d134b71eca83aad7cb8ba5f70d0822bd4aedeb4"


def fit_rows(recipe, requests, answers, budget):
    if not requests or len(requests) != len(answers) or budget <= 0:
        raise ValueError(
            "expected complete training continuations and a positive budget"
        )
    base = set(token_ids(recipe))
    counts = Counter()
    for request, answer in zip(requests, answers, strict=True):
        ids = answer["token_ids"]
        if len(ids) > request["max_new_tokens"] or any(
            type(t) is not int or not 0 <= t < VOCAB_SIZE for t in ids
        ):
            raise ValueError("unexpected target continuation")
        counts.update(t for t in ids if t not in base)
    learned = sorted(counts, key=lambda t: (-counts[t], t))[:budget]
    if not learned:
        raise ValueError("training produced no additional vocabulary rows")
    pool = sorted(set(range(recipe["prefix_size"], VOCAB_SIZE)) - base)
    random_rows = random.Random(721053).sample(pool, len(learned))
    extras = set(recipe["additional_token_ids"])
    return {
        name: dict(recipe, additional_token_ids=sorted(extras.union(rows)))
        for name, rows in (("learned", learned), ("control", random_rows))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "engine", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    here = Path(__file__).parent
    parser.add_argument("--train", type=Path, default=here / "multilingual-train.json")
    parser.add_argument("--recipe", type=Path, default=here / "tendem-shortlist.json")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if digest(args.train) != TRAIN_PLAN:
        raise ValueError("expected the frozen training split")
    plan = json.loads(args.train.read_text())
    recipe = json.loads(args.recipe.read_text())
    for filename, key in (
        ("tokenizer.json", "tokenizer_sha256"),
        ("model.safetensors.index.json", "target_index_sha256"),
    ):
        if digest(args.target / filename) != plan[key] or recipe[key] != plan[key]:
            raise ValueError(f"unexpected target identity for {filename}")
    requests = [case["request"] for case in plan["cases"]]
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "fit"
        out.mkdir()
        raw = out / "training.jsonl"
        with raw.open("w") as file:
            subprocess.run(
                [args.engine, args.target],
                input=json.dumps(requests),
                stdout=file,
                text=True,
                check=True,
            )
        answers = [json.loads(line) for line in raw.read_text().splitlines()]
        for name, fitted in fit_rows(recipe, requests, answers, 1024).items():
            (out / f"{name}.json").write_text(json.dumps(fitted, indent=2) + "\n")
        receipt = {
            "training_plan_sha256": TRAIN_PLAN,
            "engine_sha256": digest(args.engine),
            "base_recipe_sha256": digest(args.recipe),
            "target_answers_sha256": digest(raw),
            "outputs": {n: digest(out / f"{n}.json") for n in ("learned", "control")},
        }
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        out.rename(args.out)


if __name__ == "__main__":
    main()
