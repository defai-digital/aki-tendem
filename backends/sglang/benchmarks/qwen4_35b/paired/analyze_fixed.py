"""Analyze the fixed-length, four-arm Williams crossover."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from analyze import estimate, totals
from measure import ARMS, WILLIAMS


def summarize(rows, plan):
    cases = [(c["domain"], c["id"]) for c in plan["cases"]]
    if len(cases) != len(set(cases)) or not cases:
        raise ValueError("empty or duplicate frozen cases")
    groups = {key: defaultdict(list) for key in cases}
    measured = {}
    for row in rows:
        key = (row["domain"], row["id"])
        slot = (*key, row["rep"], row["slot"])
        if slot in measured or key not in groups:
            raise ValueError("duplicate slot or unexpected case")
        if (
            len(row["token_ids"]) != 64
            or row["meta"]["completion_tokens"] != 64
            or row["ns"] <= 0
            or row["meta"]["spec_verify_ct"] <= 0
        ):
            raise ValueError("invalid fixed-length response")
        measured[slot] = row["arm"]
        groups[key][row["arm"]].append(row)
    expected = {
        (*key, rep, slot): ARMS[lane]
        for i, key in enumerate(cases)
        for rep in range(4)
        for slot, lane in enumerate(WILLIAMS[(i + rep) % 4])
    }
    if measured != expected:
        raise ValueError("fixed-length panel differs from the registered schedule")
    for group in groups.values():
        group["pooled_stock"] = group["stock"] + group["stock_repeat"]
    report = {}
    for arm in ARMS:
        n, ns, rounds = totals([r for r in rows if r["arm"] == arm])
        report[arm] = {
            "tokens": n,
            "rounds": rounds,
            "tokens_per_second": 1e9 * n / ns,
            "output_tokens_per_verification": n / rounds,
            "http_ms_per_verification": ns / 1e6 / rounds,
        }
    for arm, controls in (
        ("stock_repeat", ("stock",)),
        ("ranked", ("stock", "stock_repeat", "pooled_stock")),
        ("compact", ("pooled_stock",)),
    ):
        for control in controls:
            report[arm]["versus_" + control] = estimate(groups, arm, control, 42)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("plan", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            summarize(
                json.loads(args.panel.read_text()), json.loads(args.plan.read_text())
            ),
            indent=2,
        )
    )
