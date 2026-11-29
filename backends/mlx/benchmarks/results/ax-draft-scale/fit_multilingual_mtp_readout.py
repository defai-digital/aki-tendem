"""Fit a multilingual MTP shortlist from disjoint training prompts and continuations."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import chain, zip_longest
from pathlib import Path

from fit_mtp_vocabulary import continuation
from tokenizers import Tokenizer


def has_han(text):
    return any(
        "\u3400" <= c <= "\u4dbf" or "\u4e00" <= c <= "\u9fff" or "\U00020000" <= c <= "\U000323af"
        for c in text
    )


def training_outputs(path, names):
    counts = Counter()
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        name = row["id"]
        if name not in names:
            continue
        if name in seen:
            raise ValueError(f"Duplicate training output {name}")
        seen.add(name)
        counts.update(continuation(row["tokens"]))
    if seen != names or not counts:
        raise ValueError(f"Missing training continuations in {path}")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "tokenizer", "training", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rows", type=int, default=49152)
    p.add_argument("--order", choices=("mixed", "rank"), default="mixed")
    p.add_argument("--replace-rows", type=int, default=0, help="replace this many parent rows")
    p.add_argument(
        "--chat-teacher", type=Path, help="target continuations for the training prompts"
    )
    p.add_argument("--code-rollouts", type=Path)
    p.add_argument("--code-split", type=Path, help="original fit, selection and held task IDs")
    args = p.parse_args()
    parent = json.loads(args.parent.read_text())
    tok = Tokenizer.from_file(str(args.tokenizer))
    bias = dict(zip(parent["tokens"], parent["bias"], strict=True))
    if len(bias) != len(parent["tokens"]) or not len(bias) <= args.rows <= tok.get_vocab_size():
        p.error("expected a unique parent vocabulary and a size within the tokenizer")
    if args.replace_rows < 0 or (not args.replace_rows and args.rows == len(bias)):
        p.error("a same-size head requires a positive replacement count")
    if bool(args.code_rollouts) != bool(args.code_split) or bool(args.replace_rows) != bool(
        args.code_split
    ):
        p.error("replacing parent rows requires --code-rollouts and --code-split together")
    counts = Counter()
    examples = []
    for line in args.training.read_text().splitlines():
        row = json.loads(line)
        counts.update(row["input_ids"])
        examples.append(row["id"])
    if not examples or len(set(examples)) != len(examples):
        p.error("expected unique training examples")
    special = tok.get_added_tokens_decoder().keys()
    target_counts = (
        training_outputs(args.chat_teacher, set(examples)) if args.chat_teacher else Counter()
    )
    retained = set(bias)
    if args.replace_rows:
        split = json.loads(args.code_split.read_text())
        fit = set(split["fit"])
        if (
            not fit
            or fit.intersection(split["selection"])
            or fit.intersection(split["held"])
            or fit.intersection(examples)
        ):
            p.error("coding fit IDs must be disjoint from evaluation and chat training IDs")
        code = training_outputs(args.code_rollouts, fit)
        protected = {
            k for k, prior in bias.items() if prior or k < 512 or k in special or k in code
        }
        capacity = len(bias) - args.replace_rows
        if len(protected) > capacity:
            p.error("replacement would remove protected coding or tokenizer rows")
        # Keep parent-supported teacher predictions first, then preserve BPE rank.
        spare = sorted(retained - protected, key=lambda k: (-target_counts[k], k))
        retained = protected.union(spare[: capacity - len(protected)])
    available = sorted(set(tok.get_vocab().values()) - bias.keys() - special)
    # Token IDs follow merge rank for this Qwen BPE tokenizer. Interleave Han and
    # remaining ranks after the observed training tokens, keeping the parent head.
    if args.order == "mixed":
        han, other = [], []
        for token in available:
            (han if has_han(tok.decode([token])) else other).append(token)
        by_rank = (x for pair in zip_longest(han, other) for x in pair if x is not None)
    else:
        by_rank = iter(available)
    seen = retained.copy()
    eligible = set(available)
    training = sorted(counts.keys() & eligible, key=lambda k: (-counts[k], k))
    predicted = sorted(target_counts.keys() & eligible, key=lambda k: (-target_counts[k], k))
    for k in chain(predicted, training, by_rank):
        seen.add(k)
        if len(seen) == args.rows:
            break
    if len(seen) != args.rows:
        p.error("requested size exceeds the number of eligible vocabulary rows")
    tokens = sorted(seen)
    result = dict(schema=parent["schema"], tokens=tokens, bias=[bias.get(k, 0.0) for k in tokens])
    with args.output.open("x") as f:
        f.write(json.dumps(result, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                "rows": len(tokens),
                "training_examples": len(examples),
                "training_sha256": hashlib.sha256(args.training.read_bytes()).hexdigest(),
                "retained_parent_rows": len(retained),
                "teacher_positions": target_counts.total(),
                "order": args.order,
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
