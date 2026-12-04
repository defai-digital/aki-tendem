"""Compare bracketed public and candidate timings on paired, domain-stratified prompts."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate import PARENT, digest


def compare(plan, before, candidate, after, direct, receipt, plan_hash):
    panels = (before, candidate, after, direct)
    if any(
        p["plan_sha256"] != plan_hash
        or p["target_index_sha256"] != plan["target_index_sha256"]
        for p in panels
    ):
        raise ValueError("timings do not use the frozen plan and target")
    if len({p["engine_sha256"] for p in panels}) != 1 or [
        p["draft_sha256"] for p in panels
    ] != [PARENT, receipt["candidate_sha256"], PARENT, None]:
        raise ValueError("wrong engine or drafter")
    if (
        receipt["parent_sha256"] != PARENT
        or receipt["target_index_sha256"] != plan["target_index_sha256"]
    ):
        raise ValueError("wrong fit receipt")
    rows = []
    for ref, a, b, c, d in zip(
        plan["cases"], *(p["cases"] for p in panels), strict=True
    ):
        if any(
            (p["domain"], p["id"]) != (ref["domain"], ref["id"]) for p in (a, b, c, d)
        ):
            raise ValueError("prompt mismatch")
        if a["token_ids"] != c["token_ids"] or a["dflash2"] != c["dflash2"]:
            raise ValueError("public control was not reproducible")
        rows.append(
            {
                "domain": ref["domain"],
                "id": ref["id"],
                "public_matches_direct": a["token_ids"] == d["token_ids"],
                "candidate_matches_direct": b["token_ids"] == d["token_ids"],
                "public_rounds": a["dflash2"]["rounds"],
                "candidate_rounds": b["dflash2"]["rounds"],
                "output_tokens": [len(x["token_ids"]) for x in (a, b, c, d)],
                "elapsed_ns": [x["elapsed_ns"] for x in (a, b, c, d)],
            }
        )
    elapsed = np.array([r["elapsed_ns"] for r in rows], dtype=np.float64) / 1e9
    counts = np.array([r["output_tokens"] for r in rows])
    public_time = (elapsed[:, 0] + elapsed[:, 2]) / 2

    def gain(indices):
        public = counts[indices, 0].sum(axis=-1) / public_time[indices].sum(axis=-1)
        fitted = counts[indices, 1].sum(axis=-1) / elapsed[indices, 1].sum(axis=-1)
        return (fitted / public - 1) * 100

    domains = [r["domain"] for r in rows]
    strata = {
        d: np.flatnonzero(np.array(domains) == d) for d in ("coding", "math", "chat")
    }
    if any(len(s) != 12 for s in strata.values()) or len(rows) != 36:
        raise ValueError("expected 12 prompts per domain")
    rng = np.random.default_rng(754)
    samples = np.concatenate(
        [rng.choice(s, (10000, len(s))) for s in strata.values()], axis=1
    )
    speeds = counts.sum(0) / elapsed.sum(0)
    return {
        "tokens_per_second": dict(
            zip(
                ("public_before", "candidate", "public_after", "direct"),
                speeds.tolist(),
                strict=True,
            )
        ),
        "paired_throughput_change_pct": float(gain(np.arange(len(rows)))),
        "paired_throughput_change_ci95": np.percentile(
            gain(samples), [2.5, 97.5]
        ).tolist(),
        "throughput_change_by_domain_pct": {
            k: float(gain(s)) for k, s in strata.items()
        },
        "public_after_vs_before_pct": float(100 * (speeds[2] / speeds[0] - 1)),
        "rounds": {
            k: sum(r[k + "_rounds"] for r in rows) for k in ("public", "candidate")
        },
        "match_direct": {
            k: sum(r[k + "_matches_direct"] for r in rows)
            for k in ("public", "candidate")
        },
        "cases": rows,
    }


def counterbalanced(records, public, candidate):
    lanes = [public["cases"], candidate["cases"]]
    count = len(lanes[0])
    times = np.zeros((2, count, 2))
    for row in records:
        p, i, lane, order = (row[k] for k in ("pass", "index", "lane", "order"))
        if (
            p not in (0, 1)
            or not 0 <= i < count
            or order not in (0, 1)
            or lane != (p + i + order) % 2
            or times[p, i, lane]
            or row["elapsed_ns"] <= 0
        ):
            raise ValueError("invalid crossed observation")
        ref = lanes[lane][i]
        if (
            row["token_ids"] != ref["token_ids"]
            or row["rounds"] != ref["dflash2"]["rounds"]
        ):
            raise ValueError("crossed run changed tokens or rounds")
        times[p, i, lane] = row["elapsed_ns"] / 1e9
    if not np.all(times):
        raise ValueError("missing crossed observation")
    counts = np.array([[len(r["token_ids"]) for r in lane] for lane in lanes]).T
    rng = np.random.default_rng(754)
    strata = [
        np.array([i for i, r in enumerate(lanes[0]) if r["domain"] == d])
        for d in ("coding", "math", "chat")
    ]
    samples = np.concatenate([rng.choice(s, (10000, len(s))) for s in strata], axis=1)
    elapsed = times.mean(0)
    speeds = counts.sum(0) / elapsed.sum(0)
    resampled = counts[samples].sum(1) / elapsed[samples].sum(1)
    by_pass = counts.sum(0) / times.sum(1)
    return {
        "per_pass_change_pct": (100 * (by_pass[:, 1] / by_pass[:, 0] - 1)).tolist(),
        "tokens_per_second": {
            "public": float(speeds[0]),
            "candidate": float(speeds[1]),
        },
        "paired_change_pct": float(100 * (speeds[1] / speeds[0] - 1)),
        "paired_change_ci95": np.percentile(
            100 * (resampled[:, 1] / resampled[:, 0] - 1), [2.5, 97.5]
        ).tolist(),
        "elapsed_ns_by_pass_prompt_lane": np.rint(times * 1e9)
        .astype(np.int64)
        .tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "before", "candidate", "after", "direct", "receipt"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--crossed", type=Path)
    parser.add_argument("--crossed-engine", type=Path)
    paths = vars(parser.parse_args())
    crossed_engine = paths.pop("crossed_engine")
    crossed = paths.pop("crossed")
    hashes = {k: digest(path) for k, path in paths.items()}
    report = compare(
        **{k: json.loads(path.read_text()) for k, path in paths.items()},
        plan_hash=hashes["plan"],
    )
    if bool(crossed) != bool(crossed_engine):
        parser.error("supply both --crossed and --crossed-engine")
    if crossed:
        hashes["crossed_engine"] = digest(crossed_engine)
        records = [json.loads(line) for line in crossed.read_text().splitlines()]
        report["counterbalanced"] = counterbalanced(
            records,
            json.loads(paths["before"].read_text()),
            json.loads(paths["candidate"].read_text()),
        )
        hashes["crossed"] = digest(crossed)
    print(json.dumps({"inputs": hashes, **report}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
