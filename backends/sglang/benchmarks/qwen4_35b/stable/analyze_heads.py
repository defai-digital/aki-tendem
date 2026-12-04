"""Summarize two independent four-head and direct launches on the same target."""

import argparse
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired.analyze import estimate
from repeat_heads import HEADS


def rate(rows):
    return 1e9 * sum(len(r["token_ids"]) for r in rows) / sum(r["ns"] for r in rows)


def summarize(directory, plans):
    keys = {
        (p.stem, c["domain"], c["id"])
        for p in plans
        for c in json.loads(p.read_text())["cases"]
    }
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for lane, rep in product(("ranked", "direct"), range(2)):
        path = directory / f"{lane}-{rep}-stable.json"
        expected = {
            (*key, arm, mode)
            for key in keys
            for arm in (HEADS if lane == "ranked" else ("direct",))
            for mode in ("fixed64", "natural")
        }
        for row in json.loads(path.read_text()):
            expected.remove(
                tuple(row[k] for k in ("panel", "domain", "id", "arm", "mode"))
            )
            n = len(row["token_ids"])
            if (
                row["rep"] != rep
                or n < 1
                or row["ns"] <= 0
                or n != row["meta"]["completion_tokens"]
                or (row["mode"] == "fixed64" and n != 64)
                or (lane == "ranked" and row["meta"]["spec_verify_ct"] <= 0)
            ):
                raise ValueError(f"invalid timing record in {path}")
            groups[row["panel"], row["mode"]][row["domain"], row["id"]][
                row["arm"]
            ].append(row)
        if expected:
            raise ValueError(f"missing {len(expected)} requests from {path}")
    result = {}
    for (plan, mode), cases in groups.items():
        for heads in cases.values():
            heads["public_pooled"] = heads["stock"] + heads["stock_repeat"]
        summary = {}
        for arm in (*HEADS, "direct", "public_pooled"):
            rows = [r for g in cases.values() for r in g[arm]]
            n = sum(len(r["token_ids"]) for r in rows)
            rounds = sum(r["meta"].get("spec_verify_ct", 0) for r in rows)
            metrics = {
                "tokens": n,
                "requests": len(rows),
                "tps": rate(rows),
                "rounds": rounds,
                "tokens_per_verify": n / rounds if rounds else None,
                "matches_to_paired_direct": sum(
                    r["token_ids"]
                    == cases[r["domain"], r["id"]]["direct"][r["rep"]]["token_ids"]
                    for r in rows
                ),
                "matches_across_launches": sum(
                    g[arm][0]["token_ids"] == g[arm][1]["token_ids"]
                    for g in cases.values()
                )
                if arm != "public_pooled"
                else None,
            }
            if arm in HEADS:
                metrics.update(estimate(cases, arm, "public_pooled", 42))
                public = [r for g in cases.values() for r in g["public_pooled"]]
                metrics["gain_by_launch_percent"] = [
                    100
                    * (
                        rate([r for r in rows if r["rep"] == i])
                        / rate([r for r in public if r["rep"] == i])
                        - 1
                    )
                    for i in range(2)
                ]
            summary[arm] = metrics
        fp8_vs_bf16 = estimate(cases, "fp8_r512", "ranked", 42)
        fp8_vs_bf16["exact_output_matches"] = sum(
            a["token_ids"] == b["token_ids"]
            for g in cases.values()
            for a, b in zip(g["fp8_r512"], g["ranked"], strict=True)
        )
        fp8_vs_bf16["requests"] = 2 * len(cases)
        summary["fp8_over_same_basis_bf16"] = fp8_vs_bf16
        result.setdefault(plan, {})[mode] = summary
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("plans", type=Path, nargs=2)
    args = p.parse_args()
    print(json.dumps(summarize(args.directory, args.plans), indent=2))
