#!/usr/bin/env python3
"""Paired speed of serving lanes on one prompt set: the ratio of tokens per second with an interval.

The lane drivers save, per request, the wall time and the output ids (`passes.json`, one pass per
family and repeat). New recordings pair measurements by the SHA-256 of the request's input tokens.
Older recordings use their recorded family order and report that assumption. A lane's rate is its output tokens over its request time, summed over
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
import re
from pathlib import Path

from tendem_prompts import digest

FAMILIES = ("code", "math", "chat")


def launch_record(lane):
    path = lane / "launch.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def prompt_manifest(launch):
    if "family_prompt_ids" not in launch:
        return None
    families = launch["family_prompt_ids"]
    if not isinstance(families, dict) or not families or families.keys() - set(FAMILIES):
        raise ValueError("invalid prompt manifest families")
    seen = set()
    for ids in families.values():
        if not isinstance(ids, list) or not ids:
            raise ValueError("empty or invalid family prompt manifest")
        for key in ids:
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key) or key in seen:
                raise ValueError("invalid or duplicate request prompt ID in manifest")
            seen.add(key)
    return {family: sorted(ids) for family, ids in families.items()}


def pairing_for(lanes, expected_ids=None):
    """Check membership, including family assignment, across every lane being compared."""
    manifests = [prompt_manifest(launch_record(path)) for path in lanes]
    first = manifests[0]
    if any(m != first for m in manifests[1:]):
        raise ValueError("incompatible request prompt manifests across lanes")
    if first is None:
        return "legacy-family-index"
    if expected_ids is not None and {key for ids in first.values() for key in ids} != expected_ids:
        raise ValueError("request prompt IDs do not match the frozen panel")
    return "request-prompt-sha256"


def load(lanes):
    """Per family, per prompt: mean request seconds, mean output tokens and mean verify rounds over passes."""
    cells = {}
    reference_shape = None
    reference_manifest = None
    for lane_index, lane in enumerate(lanes):
        repeats = {}
        launch = launch_record(lane)
        manifest = prompt_manifest(launch)
        if lane_index and manifest != reference_manifest:
            raise ValueError("incompatible request prompt manifests across pooled lanes")
        reference_manifest = manifest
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
            if manifest is not None:
                ids = [row.get("prompt_id") for row in rows]
                if (not all(isinstance(key, str) for key in ids) or
                        sorted(ids) != manifest.get(family)):
                    raise ValueError(f"{lane}: request prompt IDs differ from the {family} manifest")
            elif any("prompt_id" in row for row in rows):
                raise ValueError(f"{lane}: request prompt IDs without a launch manifest")
            for index, row in enumerate(rows):
                seconds, ids = row["wall_s"], row["output_ids"]
                if not math.isfinite(seconds) or seconds <= 0 or not isinstance(ids, list) or not ids:
                    raise ValueError(f"{lane}: invalid request metrics for {family}, row {index}")
                if "output_tokens" in launch and len(ids) != launch["output_tokens"]:
                    raise ValueError(f"{lane}: incomplete generated output for {family}, row {index}")
                cells.setdefault((family, row.get("prompt_id", index)), []).append(
                    (seconds, len(ids), row.get("spec_verify_ct") or 0))
        if not repeats or set(repeats) != set(range(launch.get("passes", len(repeats)))):
            raise ValueError(f"{lane}: incomplete repeat sequence")
        shape = repeats[0]
        if any(counts != shape for counts in repeats.values()) or launch.get("family_counts", shape) != shape:
            raise ValueError(f"{lane}: inconsistent family counts across passes")
        if manifest is not None and set(shape) != set(manifest):
            raise ValueError(f"{lane}: incomplete prompt manifest coverage")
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
    parser.add_argument("--ids", type=Path, help="require request-level IDs covering exactly this frozen panel")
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
    panel = json.loads(args.ids.read_text()) if args.ids else None
    if panel is not None and (digest(panel) != fingerprints[0] or len(set(map(tuple, panel))) != len(panel)):
        parser.error("incorrect or duplicate frozen prompts")
    pairing = pairing_for(paths, {digest(ids) for ids in panel} if panel is not None else None)
    if panel is not None and pairing == "legacy-family-index":
        parser.error("--ids requires request-level prompt IDs on every lane")
    base = load(args.base)
    families = [f for f in FAMILIES if f in base]
    report = {"scope": args.scope, "pairing": pairing, "base": [lane.name for lane in args.base], "draws": args.draws, "seed": args.seed,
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
