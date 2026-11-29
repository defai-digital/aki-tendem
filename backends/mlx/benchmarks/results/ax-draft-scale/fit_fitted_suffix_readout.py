"""Build a fixed later-position draft vocabulary from disjoint development trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_fitted_draft_margins import analyze


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fit(parent, profile, control, teacher, size):
    if size < 2 or size > len(parent["tokens"]):
        raise ValueError("requested vocabulary size is outside parent bounds")
    analyze(profile, control)
    hits = Counter()
    target = Counter()
    for row in teacher:
        target.update(row["tokens"])
    for sample in profile:
        for window in sample["draft_position_trace"]:
            for token in window["learned"][1:window["accepted"]]:
                hits[token] += 1
    stops = {248044, 248046}
    if not stops.issubset(parent["tokens"]):
        raise ValueError("parent is missing required stops")
    bias = dict(zip(parent["tokens"], parent["bias"], strict=True))
    # A witnessed suffix hit outranks an unverified target occurrence. Stable
    # tokenizer ranks fill unused capacity without observing validation prompts.
    ranked = sorted(bias, key=lambda token: (token not in stops, -hits[token], -target[token], token))
    chosen = sorted(ranked[:size])
    return {**parent, "tokens": chosen, "bias": [bias[token] for token in chosen]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "profile", "control", "teacher", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--size", type=int, required=True)
    args = parser.parse_args()
    head = fit(json.loads(args.parent.read_text()), rows(args.profile), rows(args.control),
               rows(args.teacher), args.size)
    args.output.write_text(json.dumps(head, separators=(",", ":")) + "\n")
