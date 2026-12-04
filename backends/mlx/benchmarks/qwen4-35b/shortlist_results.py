"""Summarize crossed Qwen4 timing logs against a fixed direct greedy reference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(cases, direct, measurements):
    n = len(cases)
    if not n or len(direct) != n or len(measurements) != 4 * n:
        raise ValueError("incomplete panel")
    ns = np.zeros((2, n, 2), dtype=np.int64)
    rounds = np.full((n, 2), -1, dtype=int)
    tokens = np.zeros((n, 2), dtype=int)
    matches = np.zeros((n, 2), dtype=int)
    for row in measurements:
        p, i, lane, order = (row[k] for k in ("pass", "index", "lane", "order"))
        if (
            p not in (0, 1)
            or not 0 <= i < n
            or order not in (0, 1)
            or lane != (p + i + order) % 2
            or ns[p, i, lane] != 0
            or row["elapsed_ns"] <= 0
        ):
            raise ValueError("invalid or duplicate crossed observation")
        ids = row["token_ids"]
        if not 0 <= len(ids) <= cases[i]["request"]["max_new_tokens"]:
            raise ValueError("invalid generated length")
        if rounds[i, lane] >= 0 and (
            rounds[i, lane] != row["rounds"] or tokens[i, lane] != len(ids)
        ):
            raise ValueError("round or token count changed between passes")
        if row["rounds"] < 0:
            raise ValueError("invalid rounds")
        ns[p, i, lane] = row["elapsed_ns"]
        rounds[i, lane] = row["rounds"]
        tokens[i, lane] = len(ids)
        matches[i, lane] += ids == direct[i]["token_ids"]
    groups = {}
    for i, case in enumerate(cases):
        groups.setdefault(case["domain"], []).append(i)
    elapsed = ns.mean(axis=0) * 1e-9

    def effect(indices):
        rates = tokens[indices].sum(axis=-2) / elapsed[indices].sum(axis=-2)
        return 100 * (rates[..., 1] / rates[..., 0] - 1)

    rng = np.random.default_rng(20261204)
    samples = np.concatenate(
        [rng.choice(v, size=(20000, len(v))) for v in groups.values()], axis=1
    )
    speed = tokens.sum(axis=0) / elapsed.sum(axis=0)
    passes = tokens.sum(axis=0) / (ns.sum(axis=1) * 1e-9)
    return {
        "tokens": tokens.sum(axis=0).tolist(),
        "tps": speed.tolist(),
        "change_pct": float(effect(np.arange(n))),
        "ci95_pct": np.percentile(effect(samples), [2.5, 97.5]).tolist(),
        "passes_pct": (100 * (passes[:, 1] / passes[:, 0] - 1)).tolist(),
        "rounds": rounds.sum(axis=0).tolist(),
        "both_passes_match_direct": (matches == 2).sum(axis=0).tolist(),
        "domains": {
            k: {
                "change_pct": float(effect(v)),
                "rounds": rounds[v].sum(axis=0).tolist(),
                "match_direct": (matches[v] == 2).sum(axis=0).tolist(),
            }
            for k, v in groups.items()
        },
        "observations": [
            {
                "domain": case["domain"],
                "id": case["id"],
                "tokens": tokens[i].tolist(),
                "rounds": rounds[i].tolist(),
                "passes_matching_direct": matches[i].tolist(),
                "ns_by_pass_then_lane": ns[:, i, :].tolist(),
            }
            for i, case in enumerate(cases)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "direct", "stock", "matched"):
        parser.add_argument("--" + key, type=Path, required=True)
    for name in ("direct-engine", "paired-engine"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.plan.read_text())["cases"]
    records = jsonl(args.direct)
    if len(records) != len(cases) + 1:
        raise ValueError("direct panel must start with one warmup")
    direct = records[1:]
    print(
        json.dumps(
            {
                "lanes": {
                    "stock": ["public_bf16", "tendem_compact_mxfp4"],
                    "matched": ["public_compact_mxfp4", "tendem_compact_mxfp4"],
                },
                "engine_sha256": {
                    "direct": digest(args.direct_engine),
                    "paired": digest(args.paired_engine),
                },
                "plan_sha256": digest(args.plan),
                "prompts": len(cases),
                "direct_tps": sum(len(r["token_ids"]) for r in direct)
                / (sum(r["elapsed_ns"] for r in direct) * 1e-9),
                "raw_sha256": {
                    k: digest(getattr(args, k)) for k in ("direct", "stock", "matched")
                },
                "stock": summarize(cases, direct, jsonl(args.stock)),
                "matched": summarize(cases, direct, jsonl(args.matched)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
