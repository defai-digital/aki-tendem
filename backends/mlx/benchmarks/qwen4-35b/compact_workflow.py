"""Evaluate the published native verifier on fresh, exactly graded workflow tasks."""

import argparse
import json
import random
from pathlib import Path

from calibrate import CONFIG
from calibrate import PARENT as PUBLIC
from compact_mtp import HERE, digest, requests, validate_target
from compact_pair import aggregate, plan, validate
from compact_prepacked_study import DISK, DISK_WEIGHT
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from native_pair import invoke, write

ARMS = ("direct", "public", "control", "tendem", "candidate")
PANEL = HERE / "compact-workflow-panel.json"


def grade(text, expected):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        parsed = json.loads(text, object_pairs_hook=unique)
        return json.dumps(parsed, sort_keys=True, allow_nan=False) == json.dumps(
            expected, sort_keys=True
        )
    except (ValueError, RecursionError):
        return False


def prepare(tokenizer):
    specs = json.loads(PANEL.read_bytes())
    old = {tuple(c["request"]["token_ids"]) for c in plan()}
    old.update(
        tuple(r["token_ids"])
        for split in ("train", "validation")
        for r in requests(split)
    )
    old.update(
        tuple(c["request"]["token_ids"])
        for c in json.loads((HERE / "multilingual-holdout.json").read_bytes())["cases"]
    )
    cases = []
    for spec in specs:
        ids = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": spec["prompt"]
                    + "\nReturn only valid JSON without Markdown or explanations.",
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if not ids or tuple(ids) in old or len(ids) + 96 > 512:
            raise ValueError(f"invalid or overlapping workflow prompt: {spec['id']}")
        old.add(tuple(ids))
        cases.append(
            {
                **spec,
                "panel": "workflow",
                "request": {"token_ids": list(ids), "max_new_tokens": 96},
            }
        )
    return cases


def run(engine, compatible_engine, target, bundle, public, tendem, output):
    from transformers import AutoTokenizer

    validate_target(target)
    if digest(bundle / "mtp.safetensors") != DISK_WEIGHT:
        raise ValueError("unexpected native weights")
    for root, cfg, weight in (
        (public, CONFIG, PUBLIC),
        (tendem, AFFINE_CONFIG, RELEASE_ARTIFACT["weights"]),
    ):
        if (
            digest(root / "config.json") != cfg
            or digest(root / "model.safetensors") != weight
        ):
            raise ValueError("unexpected DFlash2 comparator")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = prepare(tokenizer)
    output.mkdir(parents=True, exist_ok=False)
    cmds = {
        "direct": ["direct"],
        "public": ["public", public],
        "tendem": ["tendem", tendem],
        "control": [DISK, bundle],
        "candidate": ["margin-verify", bundle, "0.5"],
    }
    arms = {a: [] for a in ARMS}
    order = []
    for rep in range(len(ARMS)):
        indices = list(range(len(cases)))
        random.Random(741 + rep).shuffle(indices)
        for arm in ARMS[rep:] + ARMS[:rep]:
            native = arm in ("control", "candidate")
            binary = engine if native or arm == "direct" else compatible_engine
            panel = [cases[i]["request"] for i in indices]
            rows = invoke(
                binary,
                target,
                cmds[arm],
                [dict(cases[0]["request"], max_new_tokens=4), *panel],
                native,
            )[1:]
            batch = [row for _, row in sorted(zip(indices, rows, strict=True))]
            for i, row in enumerate(batch):
                validate(
                    row, DISK if native else arm, cases[i]["request"]["max_new_tokens"]
                )
                if (
                    arm in ("direct", "control", "candidate")
                    and arms["direct"]
                    and row["token_ids"] != arms["direct"][0][i]["token_ids"]
                ):
                    raise ValueError(f"token mismatch in {arm} on {cases[i]['id']}")
                if (
                    native
                    and arms["control"]
                    and any(
                        row["stats"][k] != arms["control"][0][i]["stats"][k]
                        for k in ("proposed", "accepted", "rounds")
                    )
                ):
                    raise ValueError(f"native schedule mismatch on {cases[i]['id']}")
            write(output / f"{len(order):02d}-{arm}.json", batch)
            order.append(arm)
            arms[arm].append(batch)
            print(rep + 1, arm, flush=True)
    comparisons = [("candidate", arm) for arm in ARMS if arm != "candidate"]
    report = {
        "overall": aggregate(cases, arms, comparisons),
        "domains": {},
        "order": order,
        "hashes": {
            "panel": digest(PANEL),
            "engine": digest(engine),
            "compatible_engine": digest(compatible_engine),
            "tokenizer": digest(target / "tokenizer.json"),
            "weights": DISK_WEIGHT,
        },
        "quality": {},
    }
    for arm, passes in arms.items():
        report["quality"][arm] = [
            [
                c["id"]
                for c, r in zip(cases, batch, strict=True)
                if grade(
                    tokenizer.decode(r["token_ids"], skip_special_tokens=False),
                    c["expected"],
                )
            ]
            for batch in passes
        ]
    for domain in sorted({c["domain"] for c in cases}):
        inds = [i for i, c in enumerate(cases) if c["domain"] == domain]
        report["domains"][domain] = aggregate(
            [cases[i] for i in inds],
            {
                a: [[batch[i] for i in inds] for batch in passes]
                for a, passes in arms.items()
            },
            comparisons,
        )
    write(output / "plan.json", cases)
    write(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "compatible_engine",
        "target",
        "bundle",
        "public",
        "tendem",
        "output",
    ):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    run(**vars(parser.parse_args()))
