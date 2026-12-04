"""Verify the four-route Williams-square timing panel and summarize paired throughput."""

import argparse
import json
from pathlib import Path

import numpy as np
from shortlist_results import digest, jsonl


def compare(cases, reference, paths):
    if len(cases) != 4 * len(paths) or len(reference) != len(cases):
        raise ValueError("expected one block for every four cases")
    times = np.zeros((len(cases), 4, 4), dtype=np.int64)
    rounds = np.full((len(cases), 4), -1, dtype=int)
    orders = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
    for block, path in enumerate(paths):
        for r in jsonl(path):
            pos, p, lane, order = (r[k] for k in ("index", "pass", "lane", "order"))
            if any(x not in range(4) for x in (pos, p, lane, order)):
                raise ValueError("invalid measurement coordinate")
            i = block * 4 + pos
            if (
                lane != orders[(pos + p) % 4][order]
                or times[i, p, lane]
                or r["elapsed_ns"] <= 0
            ):
                raise ValueError("out-of-order or duplicate timing")
            if r["token_ids"] != reference[i]["token_ids"]:
                raise ValueError(f"output differs on case {i} pass {p} lane {lane}")
            if (r["rounds"] is None) != (lane == 0):
                raise ValueError("unexpected verification counters")
            count = r["rounds"] or 0
            if count < 0 or rounds[i, lane] not in (-1, count):
                raise ValueError("non-repeatable verification rounds")
            times[i, p, lane] = r["elapsed_ns"]
            rounds[i, lane] = count
    if not times.all():
        raise ValueError("missing observations")
    groups = {}
    for i, item in enumerate(cases):
        groups.setdefault(item["domain"], []).append(i)
    rng = np.random.default_rng(8271)
    res = np.concatenate(
        [rng.choice(g, (20000, len(g))) for g in groups.values()], axis=1
    )
    elapsed = times.mean(1) * 1e-9
    tokens = sum(len(x["token_ids"]) for x in reference)
    speed = tokens / elapsed.sum(0)

    def effect(a, b):
        ratio = elapsed[res, a].sum(1) / elapsed[res, b].sum(1)
        return {
            "change_pct": 100 * (speed[b] / speed[a] - 1),
            "ci95_pct": np.percentile(100 * (ratio - 1), [2.5, 97.5]).tolist(),
        }

    return {
        "lanes": ["direct", "public_bf16", "public_compact", "tendem_compact"],
        "prompts": len(cases),
        "tokens_per_pass": tokens,
        "tps": speed.tolist(),
        "rounds": rounds.sum(0).tolist(),
        "stock_to_tendem": effect(1, 3),
        "matched_to_tendem": effect(2, 3),
        "direct_to_tendem": effect(0, 3),
        "observations": [
            {
                "domain": c["domain"],
                "id": c["id"],
                "tokens": len(reference[i]["token_ids"]),
                "rounds": rounds[i].tolist(),
                "elapsed_ns_by_pass_and_lane": times[i].tolist(),
            }
            for i, c in enumerate(cases)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "direct", "engine"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("blocks", type=Path, nargs="+")
    a = parser.parse_args()
    plan = json.loads(a.plan.read_text())
    direct = json.loads(a.direct.read_text())
    if direct["plan_sha256"] != digest(a.plan):
        raise ValueError("reference does not belong to this plan")
    n = len(a.blocks) * 4
    cases, ref = plan["cases"][:n], direct["cases"][:n]
    if [(c["domain"], c["id"]) for c in cases] != [(r["domain"], r["id"]) for r in ref]:
        raise ValueError("unpaired cases")
    result = compare(cases, ref, a.blocks)
    result.update(
        engine_sha256=digest(a.engine),
        plan_sha256=digest(a.plan),
        raw_sha256=[digest(path) for path in a.blocks],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
