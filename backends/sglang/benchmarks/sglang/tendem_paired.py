#!/usr/bin/env python3
"""Paired speed of serving lanes on one prompt set: the ratio of tokens per second with an interval.

The lane drivers save, per request, the wall time and the output ids (`passes.json`, one pass per
family and repeat). Every lane serves the same prompts, so a prompt's time under one drafter pairs
with its time under another. A lane's rate is its output tokens over its request time, summed over
prompts and averaged over repeats; lanes given together as one side are pooled the same way (the
baseline measured before and after). The interval resamples prompts within each family, which keeps
the mix of the prompt set; it covers the choice of prompts, not the host, the day or the seed.

    python benchmarks/sglang/tendem_paired.py --base lane-public-a-16x32 lane-public-b-16x32 \\
        --lanes lane-B16P42-16x32 lane-B16P43-16x32 --scope "..." --out paired.json

Request time excludes the gaps between requests, so a rate here is slightly above the lane's
`tok/s` line, which divides by the wall time of the pass.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

FAMILIES = ("code", "math", "chat")


def load(lanes):
    """Per family, per prompt: mean request seconds, mean output tokens and mean verify rounds over passes."""
    cells = {}
    reference_shape = None
    for lane in lanes:
        repeats = {}
        launch_path = lane / "launch.json"
        launch = json.loads(launch_path.read_text()) if launch_path.is_file() else {}
        if launch.get("mode", "speed") != "speed":
            raise ValueError(f"{lane}: expected a speed measurement")
        for part in json.loads((lane / "passes.json").read_text()):
            family, repeat = part["family"], part.get("repeat", 0)
            if part.get("concurrency", 1) != 1 or family not in FAMILIES:
                raise ValueError(f"{lane}: expected one-request passes per family")
            sizes = repeats.setdefault(repeat, {})
            rows = part["rows"]
            if not rows or family in sizes:
                raise ValueError(f"{lane}: empty or duplicate pass for {family}, repeat {repeat}")
            sizes[family] = len(rows)
            for index, row in enumerate(rows):
                seconds, ids = row["wall_s"], row["output_ids"]
                if not math.isfinite(seconds) or seconds <= 0 or not isinstance(ids, list) or not ids:
                    raise ValueError(f"{lane}: invalid request metrics for {family}, row {index}")
                if "output_tokens" in launch and len(ids) != launch["output_tokens"]:
                    raise ValueError(f"{lane}: incomplete generated output for {family}, row {index}")
                cells.setdefault((family, index), []).append(
                    (seconds, len(ids), row.get("spec_verify_ct") or 0))
        if not repeats or set(repeats) != set(range(launch.get("passes", len(repeats)))):
            raise ValueError(f"{lane}: incomplete repeat sequence")
        shape = repeats[0]
        if any(counts != shape for counts in repeats.values()) or launch.get("family_counts", shape) != shape:
            raise ValueError(f"{lane}: inconsistent family counts across passes")
        if reference_shape is not None and repeats != reference_shape:
            raise ValueError(f"{lane}: pooled baselines have different coverage")
        reference_shape = repeats
    table = {}
    for (family, index), values in cells.items():
        table.setdefault(family, {})[index] = tuple(sum(v[i] for v in values) / len(values) for i in range(3))
    return {family: [rows[i] for i in sorted(rows)] for family, rows in table.items()}


def rate(rows):
    return sum(r[1] for r in rows) / sum(r[0] for r in rows)


def ratio(base, lane, picks):
    """Rate of `lane` over `base` on the picked prompts of every family."""
    b = [base[f][i] for f in picks for i in picks[f]]
    c = [lane[f][i] for f in picks for i in picks[f]]
    return rate(c) / rate(b)


def interval(base, lane, families, draws, seed):
    generator = random.Random(seed)
    sizes = {f: len(base[f]) for f in families}
    values = sorted(ratio(base, lane, {f: [generator.randrange(n) for _ in range(n)] for f, n in sizes.items()})
                    for _ in range(draws))
    return values[int(0.025 * draws)], values[int(0.975 * draws) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, nargs="+", required=True, help="lane directories pooled as the baseline")
    parser.add_argument("--lanes", type=Path, nargs="+", required=True, help="lane directories compared with it")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scope", required=True, help="device, target, and what the measurement does not show")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.draws < 1:
        parser.error("--draws must be positive")
    paths = args.base + args.lanes
    if len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("each lane must be a distinct directory")
    if len({p.name for p in paths}) != len(paths):
        parser.error("lane directories must have distinct names: the report keys lanes by name")
    fingerprints = []
    for path in paths:
        record = path / "launch.json"
        launch = json.loads(record.read_text()) if record.is_file() else {}
        fingerprints.append(launch.get("prompt_sha256"))
    if len(set(fingerprints)) != 1:
        parser.error("lanes use different or missing prompt fingerprints")
    base = load(args.base)
    families = [f for f in FAMILIES if f in base]
    report = {"scope": args.scope, "base": [lane.name for lane in args.base], "draws": args.draws, "seed": args.seed,
              "prompts": {f: len(base[f]) for f in families},
              "base_tok_s": {"all": round(rate([r for f in families for r in base[f]]), 2),
                             **{f: round(rate(base[f]), 2) for f in families}},
              "base_tokens_per_verify": {f: round(sum(r[1] for r in base[f]) / max(1.0, sum(r[2] for r in base[f])), 3)
                                         for f in families},
              "lanes": {}}
    for path in args.lanes:
        lane = load([path])
        if {f: len(rows) for f, rows in lane.items()} != report["prompts"]:
            raise SystemExit(f"{path}: prompts differ from the baseline's")
        everything = {f: range(len(base[f])) for f in families}
        low, high = interval(base, lane, families, args.draws, args.seed)
        entry = {"tok_s": round(rate([r for f in families for r in lane[f]]), 2),
                 "ratio": round(ratio(base, lane, everything), 4), "ratio_95": [round(low, 4), round(high, 4)],
                 "families": {}}
        for family in families:
            low, high = interval(base, lane, [family], args.draws, args.seed)
            entry["families"][family] = {
                "tok_s": round(rate(lane[family]), 2), "ratio": round(ratio(base, lane, {family: everything[family]}), 4),
                "ratio_95": [round(low, 4), round(high, 4)],
                "tokens_per_verify": round(sum(r[1] for r in lane[family]) / max(1.0, sum(r[2] for r in lane[family])), 3)}
        report["lanes"][path.name] = entry
        print(f"{path.name}: {entry['tok_s']} tok/s, x{entry['ratio']} [{entry['ratio_95'][0]}, {entry['ratio_95'][1]}]  "
              + "  ".join(f"{f} x{entry['families'][f]['ratio']}" for f in families), flush=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
