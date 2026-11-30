#!/usr/bin/env python3
"""Compact receipt for Tendem serving lanes: rates per family and exact output against direct decoding.

The lane drivers (`tree_width_study.py`, `tendem_block_study.py`) save every request's output ids in
`passes.json`. This script reads those directories, assigns each prompt its family the way
`tree_width_study.families` does, and compares every request's ids with the direct-decoding lane.

    python benchmarks/sglang/tendem_summary.py --target M/27b-nvfp4 --ids ids200.json \\
        --reference results/cost/lane-ar --lanes results/block/lane-* results/cost/lane-* \\
        --scope "..." --out summary.json

A pass without a `family` key covers all prompts, code then math then chat, as
`tree_width_study.lanes` sends them; a pass with one covers that family's prompts in order.
`exact_vs_direct` counts requests whose ids equal the reference lane's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def family_of(text):
    if "Complete the following Python function" in text:
        return "code"
    return "math" if "Solve the problem step by step" in text else "chat"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=Path, required=True, help="target directory, for its tokenizer")
    parser.add_argument("--ids", type=Path, required=True, help="token-id prompts the lanes served")
    parser.add_argument("--reference", type=Path, required=True, help="direct-decoding lane directory")
    parser.add_argument("--lanes", type=Path, nargs="+", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    prompts = json.loads(args.ids.read_text())
    families = [family_of(tokenizer.decode(ids)) for ids in prompts]
    order = {name: [i for i, f in enumerate(families) if f == name] for name in ("code", "math", "chat")}

    every = [i for name in ("code", "math", "chat") for i in order[name]]  # tree_width_study.lanes order

    def by_prompt(entry):
        indices = order[entry["family"]] if "family" in entry else every
        return dict(zip(indices, entry["rows"]))

    reference = {}
    for entry in json.loads((args.reference / "passes.json").read_text()):
        reference.update({i: row["output_ids"] for i, row in by_prompt(entry).items()})

    lanes = {}
    for lane in args.lanes:
        passes = []
        for entry in json.loads((lane / "passes.json").read_text()):
            rows = by_prompt(entry)
            exact = {}
            for i, row in rows.items():
                hit = exact.setdefault(families[i], [0, 0])
                hit[0] += row["output_ids"] == reference.get(i)
                hit[1] += 1
            digest = hashlib.sha256(json.dumps([rows[i]["output_ids"] for i in sorted(rows)]).encode()).hexdigest()
            passes.append({
                **{k: entry[k] for k in ("family", "concurrency", "repeat") if k in entry},
                "output_tokens": entry["output_tokens"], "wall_s": round(entry["wall_s"], 4),
                "tok_s": round(entry["output_tokens"] / entry["wall_s"], 2),
                "tokens_per_verify": entry.get("tokens_per_verify"),
                "exact_vs_direct": {f: f"{a}/{n}" for f, (a, n) in exact.items()},
                "output_ids_sha256": digest})
        launch = lane / "launch.json"
        meta = json.loads(launch.read_text()) if launch.exists() else {}
        lanes[lane.name] = {**{k: meta[k] for k in ("block", "nodes", "draft") if k in meta}, "passes": passes}

    args.out.write_text(json.dumps({
        "scope": args.scope,
        "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "family_counts": {f: len(v) for f, v in order.items()},
        "reference": args.reference.name, "lanes": lanes}, indent=1) + "\n")
    print(f"wrote {args.out}: {len(lanes)} lanes")


if __name__ == "__main__":
    main()
