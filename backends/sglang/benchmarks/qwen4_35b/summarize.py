"""Summarize paired CUDA panel runs, keeping both observations of a prompt together."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

LABELS = ("direct-1", "stock-1", "ranked-1", "ranked-2", "stock-2")


def summarize(directory, plan_path, quality_path=None, pilot_path=None):
    cases = json.loads(plan_path.read_text())["cases"]
    identities = [(r["domain"], r["id"]) for r in cases]
    groups = defaultdict(list)
    for i, (domain, _) in enumerate(identities):
        groups[domain].append(i)
    rows = {}
    for label in LABELS:
        lane = json.loads((directory / f"{label}.json").read_text())
        if [(r["domain"], r["id"]) for r in lane] != identities:
            raise ValueError(f"{label} does not match the frozen requests")
        if any(
            r["ns"] <= 0 or len(r["token_ids"]) != r["meta"]["completion_tokens"]
            for r in lane
        ):
            raise ValueError(f"{label} has invalid timing or token counts")
        rows[label] = lane

    indices = list(range(len(cases)))

    # Store token and duration sums across the two launches for each request.
    def counts(labels, index):
        selected = [rows[label][index] for label in labels]
        return (
            sum(len(r["token_ids"]) for r in selected),
            sum(r["ns"] for r in selected),
        )

    lanes = {
        name: [counts(labels, i) for i in indices]
        for name, labels in (
            ("direct", ("direct-1",)),
            ("stock", ("stock-1", "stock-2")),
            ("ranked", ("ranked-1", "ranked-2")),
        )
    }

    def rate(lane, sample):
        tokens, ns = zip(*(lanes[lane][i] for i in sample))
        return sum(tokens) * 1e9 / sum(ns)

    def gain(sample):
        return 100 * (rate("ranked", sample) / rate("stock", sample) - 1)

    rng = random.Random(42)
    boot = sorted(
        gain([i for group in groups.values() for i in rng.choices(group, k=len(group))])
        for _ in range(20000)
    )
    details = []
    for i, (domain, task_id) in enumerate(identities):
        entry = {"domain": domain, "id": task_id, "lanes": {}}
        for label in LABELS:
            r = rows[label][i]
            entry["lanes"][label] = {
                "ns": r["ns"],
                "tokens": len(r["token_ids"]),
                "output_sha256": hashlib.sha256(
                    json.dumps(r["token_ids"], separators=(",", ":")).encode()
                ).hexdigest(),
                **{
                    k: v
                    for k, v in r["meta"].items()
                    if k in ("spec_verify_ct", "finish_reason")
                },
            }
        details.append(entry)
    verification = {}
    for label, lane in rows.items():
        if label.startswith("direct"):
            continue
        rounds = sum(r["meta"]["spec_verify_ct"] for r in lane)
        tokens = sum(len(r["token_ids"]) for r in lane)
        verification[label] = {
            "rounds": rounds,
            "output_tokens_per_verification": tokens / rounds,
            "accepted_fraction": sum(r["meta"]["spec_num_correct_drafts"] for r in lane)
            / sum(r["meta"]["spec_num_proposed_drafts"] for r in lane),
        }
    runtime_path = directory / "runtime.json"
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else None
    gpu = (runtime or {}).get("gpu") or "one CUDA GPU (not recorded)"
    extra = {}
    if runtime:
        extra["runtime"] = runtime
    if quality_path:
        extra["quality"] = json.loads(quality_path.read_text())
    if pilot_path:
        pilot = json.loads(pilot_path.read_text())
        if [(r["domain"], r["id"]) for r in pilot] != identities:
            raise ValueError("direct pilot does not match the frozen requests")
        extra["direct_pilot_matches_measured"] = sum(
            a["token_ids"] == b["token_ids"] for a, b in zip(pilot, rows["direct-1"])
        )
    return {
        "scope": f"{gpu}, one greedy request at a time, {len(cases)} frozen requests. "
        "Direct ran once; stock DFlash2 and the ranked readout ran twice each in "
        "A-B-B-A order. Throughput divides generated tokens by localhost HTTP time "
        "including prefill. Token streams differ between launches of the same route, "
        "so the comparison includes different output trajectories. Does not test "
        "batching, sampling, other GPUs or other target kernels, and does not isolate "
        "the effect of training the readout.",
        "verification_by_launch": verification,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "tokens_per_second": {lane: rate(lane, indices) for lane in lanes},
        "tokens_per_second_by_launch": {
            label: sum(len(r["token_ids"]) for r in lane)
            * 1e9
            / sum(r["ns"] for r in lane)
            for label, lane in rows.items()
        },
        "ranked_gain_percent": gain(indices),
        "paired_stratified_95_percent_interval": [boot[499], boot[19499]],
        "tokens_per_second_by_domain": {
            domain: {lane: rate(lane, group) for lane in lanes}
            for domain, group in groups.items()
        },
        "matches_direct": {
            label: sum(
                a["token_ids"] == b["token_ids"] for a, b in zip(lane, rows["direct-1"])
            )
            for label, lane in rows.items()
        },
        "matches_same_lane_repeat": {
            lane: sum(
                a["token_ids"] == b["token_ids"]
                for a, b in zip(rows[lane + "-1"], rows[lane + "-2"])
            )
            for lane in ("stock", "ranked")
        },
        "matches_stock_by_pass": {
            p: sum(
                a["token_ids"] == b["token_ids"]
                for a, b in zip(rows["stock-" + p], rows["ranked-" + p])
            )
            for p in ("1", "2")
        },
        "cases": details,
        **extra,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--quality", type=Path, help="score.py output")
    parser.add_argument(
        "--pilot", type=Path, help="a separate direct launch to compare with direct-1"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.directory, args.plan, args.quality, args.pilot), indent=2
        )
    )
