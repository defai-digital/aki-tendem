"""Compare the independent Tendem and public draft launches with the same target."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired.analyze import estimate, totals


def analyze(directory, plans, direct_dir=None, variant="weightonly"):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    expected_cases = {
        (p.stem, c["domain"], c["id"])
        for p in plans
        for c in json.loads(p.read_text())["cases"]
    }
    candidate, reference = (
        ("512", "1024") if variant == "nominees" else ("ranked", "stock")
    )
    lanes = (candidate, reference)
    for index, lane in enumerate((candidate, reference, reference, candidate)):
        label = (
            f"ranked-{index}-{lane}"
            if variant == "nominees"
            else f"{lane}-{index}-{variant}"
        )
        expected = {
            (*case, mode) for case in expected_cases for mode in ("natural", "fixed64")
        }
        for r in json.loads((directory / f"{label}.json").read_text()):
            expected.remove((r["panel"], r["domain"], r["id"], r["mode"]))
            if (
                r["arm"] != lane
                or r["ns"] <= 0
                or r["meta"]["spec_verify_ct"] <= 0
                or not r["token_ids"]
                or len(r["token_ids"]) != r["meta"]["completion_tokens"]
                or (r["mode"] == "fixed64" and len(r["token_ids"]) != 64)
            ):
                raise ValueError("invalid measured request")
            groups[r["panel"], r["mode"]][r["domain"], r["id"]][lane].append(r)
        if expected:
            raise ValueError("incomplete draft launch")
    direct = {}
    if direct_dir:
        for rep in range(2):
            expected = {
                (*case, mode)
                for case in expected_cases
                for mode in ("natural", "fixed64")
            }
            for r in json.loads((direct_dir / f"direct-{rep}-stable.json").read_text()):
                key = (r["panel"], r["domain"], r["id"], r["mode"])
                if (
                    key not in expected
                    or r["rep"] != rep
                    or r["arm"] != "direct"
                    or r["ns"] <= 0
                    or not r["token_ids"]
                    or len(r["token_ids"]) != r["meta"]["completion_tokens"]
                    or (r["mode"] == "fixed64" and len(r["token_ids"]) != 64)
                ):
                    raise ValueError("invalid direct control")
                expected.remove(key)
                direct[(rep, *key)] = r["token_ids"]
            if expected:
                raise ValueError("incomplete direct control")
    report = {}
    for (p, m), cases in groups.items():
        summary = estimate(cases, candidate, reference, 42)
        metrics = {}
        for lane in lanes:
            rows = [c for v in cases.values() for c in v[lane]]
            n, ns, rounds = totals(rows)
            metrics[lane] = {
                "tokens": n,
                "tps": n * 1e9 / ns,
                "rounds": rounds,
                "tokens_per_round": n / rounds,
                "equal_streams_across_launches": sum(
                    g[lane][0]["token_ids"] == g[lane][1]["token_ids"]
                    for g in cases.values()
                ),
            }
            if direct:
                metrics[lane]["exact_direct_matches"] = sum(
                    c["token_ids"] == direct[rep, p, domain, idx, m]
                    for (domain, idx), val in cases.items()
                    for rep, c in enumerate(val[lane])
                )
                metrics[lane]["requests"] = len(rows)
        if variant == "nominees":
            pairs = [
                pair
                for group in cases.values()
                for pair in zip(group[candidate], group[reference], strict=True)
            ]
            summary["paired_requests"] = len(pairs)
            summary["same_output"] = sum(
                a["token_ids"] == b["token_ids"] for a, b in pairs
            )
            summary["same_verify_count"] = sum(
                a["meta"]["spec_verify_ct"] == b["meta"]["spec_verify_ct"]
                for a, b in pairs
            )
        summary["metrics"] = metrics
        per_launch = []
        for rep in range(2):
            rates = []
            for lane in lanes:
                count, ns, _ = totals([g[lane][rep] for g in cases.values()])
                rates.append(count / ns)
            per_launch.append(100 * (rates[0] / rates[1] - 1))
        summary["gain_by_launch_pair_percent"] = per_launch
        report.setdefault(p, {})[m] = summary
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("plans", type=Path, nargs=2)
    cli.add_argument("--stable-direct", type=Path)
    cli.add_argument(
        "--variant",
        choices=("weightonly", "fp8", "combined", "nominees"),
        default="weightonly",
    )
    args = cli.parse_args()
    print(
        json.dumps(
            analyze(args.directory, args.plans, args.stable_direct, args.variant),
            indent=2,
        )
    )
