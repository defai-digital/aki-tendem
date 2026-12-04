"""Compare interleaved CUDA requests, resampling whole prompts within domains."""

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

ARMS = ("stock", "ranked", "compact")


def totals(rows):
    return (
        sum(len(row["token_ids"]) for row in rows),
        sum(row["ns"] for row in rows),
        sum(row["meta"]["spec_verify_ct"] for row in rows),
    )


def estimate(groups, numerator, denominator, seed):
    prompts = list(groups)
    domains = defaultdict(list)
    for idx, (domain, _) in enumerate(prompts):
        domains[domain].append(idx)
    data = [
        [totals(groups[key][arm]) for key in prompts]
        for arm in (numerator, denominator)
    ]

    def gain(indices):
        rates = []
        for arm in data:
            tokens, ns, _ = zip(*(arm[i] for i in indices))
            rates.append(sum(tokens) / sum(ns))
        return 100 * (rates[0] / rates[1] - 1)

    rng = random.Random(seed)
    samples = sorted(
        gain(
            [i for group in domains.values() for i in rng.choices(group, k=len(group))]
        )
        for _ in range(20000)
    )
    return {
        "gain_percent": gain(range(len(prompts))),
        "prompt_bootstrap_95_percent": [samples[499], samples[19499]],
    }


def summarize(rows, null, plan):
    cases = [(c["domain"], c["id"]) for c in plan["cases"]]
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate case in plan")
    groups = {case: defaultdict(list) for case in cases}
    null_groups = {case: defaultdict(list) for case in cases}
    for collection, target in ((rows, groups), (null, null_groups)):
        for row in collection:
            if (
                len(row["token_ids"]) != row["meta"]["completion_tokens"]
                or row["ns"] <= 0
                or row["meta"]["spec_verify_ct"] <= 0
            ):
                raise ValueError("invalid measured request")
            target[row["domain"], row["id"]][row["arm"]].append(row)

    for key, g in groups.items():
        if set(g) != set(ARMS) or any(
            sorted(r["rep"] for r in g[a]) != list(range(6)) for a in ARMS
        ):
            raise ValueError(f"unpaired or repeated samples for {key}")
        orders = [
            tuple(
                r["arm"]
                for r in sorted(
                    (next(r for r in g[a] if r["rep"] == p) for a in ARMS),
                    key=lambda r: r["slot"],
                )
            )
            for p in range(6)
        ]
        if set(orders) != set(itertools.permutations(ARMS)):
            raise ValueError(f"unbalanced order for {key}")
        if {a: len(v) for a, v in null_groups[key].items()} != {
            "stock": 1,
            "stock_repeat": 1,
        }:
            raise ValueError(f"missing stock control for {key}")
    report = {}
    for arm in ARMS:
        select = [r for r in rows if r["arm"] == arm]
        n, ns, rounds = totals(select)
        report[arm] = {
            "tokens_per_second": n * 1e9 / ns,
            "output_tokens_per_verification": n / rounds,
            "tokens": n,
            "rounds": rounds,
            "tokens_per_second_by_pass": [],
            "unique_outputs_per_prompt": [
                len({tuple(r["token_ids"]) for r in group[arm]})
                for group in groups.values()
            ],
        }
        for p in range(6):
            pn, pt, _ = totals([r for r in select if r["rep"] == p])
            report[arm]["tokens_per_second_by_pass"].append(1e9 * pn / pt)
        if arm != "stock":
            report[arm].update(estimate(groups, arm, "stock", 42))
    report["independent_stock_graph"] = estimate(
        null_groups, "stock_repeat", "stock", 42
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "null", "plan"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            summarize(*(json.loads(f.read_text()) for f in (a.panel, a.null, a.plan))),
            indent=2,
        )
    )
