"""Validate the complete crossover and compare ratios of total tokens to total time."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired.analyze import estimate


def analyze(directory, plans):
    all_cases = {
        (p.stem, c["domain"], c["id"])
        for p in plans
        for c in json.loads(p.read_text())["cases"]
    }
    cells = defaultdict(list)
    for launch, target in enumerate(
        ("plain", "bounded", "bounded", "plain", "plain", "bounded")
    ):
        lane = "ranked" if launch < 4 else "direct"
        heads = ("stock", "ranked") if launch < 4 else ("direct",)
        expected = {
            (*key, head, mode)
            for key in all_cases
            for head in heads
            for mode in ("natural", "fixed64")
        }
        path = directory / f"{lane}-{launch}-{target}.json"
        for row in json.loads(path.read_text()):
            expected.remove(
                tuple(row[k] for k in ("panel", "domain", "id", "arm", "mode"))
            )
            count = len(row["token_ids"])
            if (
                count < 1
                or count != row["meta"]["completion_tokens"]
                or row["ns"] <= 0
                or (row["mode"] == "fixed64" and count != 64)
            ):
                raise ValueError(f"invalid measurement in {path}")
            if lane == "direct":
                row["meta"]["spec_verify_ct"] = 0
            elif row["meta"]["spec_verify_ct"] <= 0:
                raise ValueError("missing speculative verification")
            cells[row["panel"], row["mode"]].append(
                dict(row, launch=launch, target=target)
            )
        if expected:
            raise ValueError(f"missing measurements in {path}")

    results = {}
    for (plan, mode), rows in cells.items():
        groups = defaultdict(lambda: defaultdict(list))
        by_arm = defaultdict(list)
        for row in rows:
            arm = f"{row['target']}_{row['arm']}"
            groups[row["domain"], row["id"]][arm].append(row)
            by_arm[arm].append(row)
        metrics = {}
        for arm, selected in by_arm.items():
            count = sum(len(r["token_ids"]) for r in selected)
            ns = sum(r["ns"] for r in selected)
            rounds = sum(r["meta"]["spec_verify_ct"] for r in selected)
            direct = arm.split("_")[0] + "_direct"
            matches = sum(
                r["token_ids"] == groups[r["domain"], r["id"]][direct][0]["token_ids"]
                for r in selected
            )
            metrics[arm] = {
                "requests": len(selected),
                "tokens": count,
                "rounds": rounds,
                "tokens_per_second": 1e9 * count / ns,
                "tokens_per_verification": count / rounds if rounds else None,
                "matches_to_direct": matches,
            }
        comparisons = [
            ("bounded_ranked", "plain_stock"),
            ("bounded_ranked", "bounded_stock"),
            ("plain_ranked", "plain_stock"),
            ("bounded_stock", "plain_stock"),
            ("bounded_ranked", "plain_ranked"),
            ("bounded_direct", "plain_direct"),
        ]
        effects = {f"{a}_over_{b}": estimate(groups, a, b, 42) for a, b in comparisons}
        for a, b in comparisons[:-1]:
            per_launch = []
            for rep in range(2):

                def rate(arm, repeat=rep, prompt_groups=groups):
                    chosen = [values[arm][repeat] for values in prompt_groups.values()]
                    return sum(len(r["token_ids"]) for r in chosen) / sum(
                        r["ns"] for r in chosen
                    )

                per_launch.append(100 * (rate(a) / rate(b) - 1))
            effects[f"{a}_over_{b}"]["gain_by_launch_pair_percent"] = per_launch
        results.setdefault(plan, {})[mode] = {"metrics": metrics, "effects": effects}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("plans", type=Path, nargs=2)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.plans), indent=2))
