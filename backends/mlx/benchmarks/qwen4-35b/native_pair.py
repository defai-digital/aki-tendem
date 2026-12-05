"""Compare two-row MTP target execution with canonical singleton decoding on M2."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from compact_mtp import INDEX, PARENT, digest, requests, serving_env, validate_target
from compact_mtp_bench import cases, validate_row
from direct_features import EOS

MODES = ("mixed", "eager-exact", "exact", "eager-mixed")
TILE_MODES = ("tiles3", "tiles12")
ORDER = ("direct", "native", "pair", "pair", "native", "direct")


def invoke(binary, target, args, plan, batched):
    env = serving_env()
    if batched:
        env["AX_FLASH_NEXT_MTP_VERIFIER"] = "batched"
    proc = subprocess.run(
        [binary, target, *args],
        input=json.dumps(plan),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1800:])
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    if len(rows) != len(plan):
        raise ValueError("incomplete launch")
    return rows


def validate_reference(probes, direct, caps):
    for rows, response, cap in zip(probes, direct, caps, strict=True):
        ids = response["token_ids"]
        if (
            response["mtp"] is not None
            or len(ids) > cap
            or any(i in EOS or not 0 <= i <= 248076 for i in ids)
        ):
            raise ValueError("invalid canonical reference")
        offsets = list(range(0, min(len(ids) - 1, cap - 2, 8), 2))
        if [r["offset"] for r in rows] != offsets:
            raise ValueError("missing or extra probe on the canonical trajectory")
        for r, i in zip(rows, offsets, strict=True):
            if r["inputs"] != ids[i : i + 2] or r["row0"]["target"] != ids[i + 1]:
                raise ValueError("probe starts from a different canonical prefix")
            for label, j in (("row1", i + 2), ("resumed", i + 3)):
                row = r[label]
                if j < len(ids):
                    if row is None or row["target"] != ids[j]:
                        raise ValueError(
                            "reference differs after advancing a checkpoint"
                        )
                elif j == len(ids) and (row is None or row["target"] not in EOS):
                    raise ValueError("reference lost terminal token")
                elif j > len(ids) and row is not None:
                    raise ValueError("probe continued past terminal token")


def summarize_probes(rows, *, tiles=False):
    flat = [x for r in rows for x in r]
    if not flat:
        raise ValueError("empty matched probe")
    outcome = {}
    labels = (
        ("row0", "row1", "resumed", "rejected_resume")
        if tiles
        else ("row0", "row1", "resumed")
    )
    for label in labels:
        vals = [x[label] for x in flat if x[label] is not None]
        if label == "rejected_resume" and len(vals) != len(flat):
            raise ValueError("missing rollback probe")
        if not vals or any(not np.isfinite(v["max_abs_logits"]) for v in vals):
            raise ValueError("invalid matched logits")
        outcome[label] = {
            "rows": len(vals),
            "matching_ids": sum(v["target"] == v["observed"] for v in vals),
            "identical_logit_rows": sum(v["max_abs_logits"] == 0 for v in vals),
            "max_abs_logits": max(v["max_abs_logits"] for v in vals),
        }
    serial = sum(x["serial_ns"] for x in flat)
    pair = sum(x["pair_ns"] for x in flat)
    if any(min(x["serial_ns"], x["pair_ns"]) <= 0 for x in flat):
        raise ValueError("invalid pair timing")
    return {
        **outcome,
        "probes": len(flat),
        "two_singleton_ms": serial / 2e6 / len(flat),
        "two_row_ms": pair / 2e6 / len(flat),
        "pair_over_serial": pair / serial,
    }


def select_mode(metrics):
    # Full streams and performance are tested separately even if every tested ID agrees.
    if set(metrics) == set(TILE_MODES):
        modes, labels = TILE_MODES, ("row0", "row1", "resumed", "rejected_resume")
    elif set(metrics) == set(MODES):
        modes, labels = MODES, ("row0", "row1", "resumed")
    else:
        raise ValueError("incomplete verification mode comparison")
    eligible = [
        m
        for m in modes
        if all(metrics[m][k]["matching_ids"] == metrics[m][k]["rows"] for k in labels)
    ]
    if eligible:
        return min(eligible, key=lambda m: metrics[m]["pair_over_serial"]), True
    return ("tiles3" if modes == TILE_MODES else "eager-exact"), False


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_trunk(target):
    if digest(target / "model.safetensors.index.json") != INDEX:
        raise ValueError("unexpected Qwen4 target index")


def matched(args):
    validate_trunk(args.target)
    args.output.mkdir()
    plan = [dict(r, max_new_tokens=10) for r in requests("validation")]
    direct_binary = args.native or args.pair.with_name("qwen4_native_panel")
    direct = invoke(direct_binary, args.target, ["direct"], plan, False)
    metrics = {}
    reference = None
    modes = TILE_MODES if args.tiles else MODES
    for mode in modes:
        rows = invoke(args.pair, args.target, ["matched", mode], plan, True)
        validate_reference(rows, direct, [r["max_new_tokens"] for r in plan])
        identity = [
            [
                (
                    p["offset"],
                    p["inputs"],
                    *[
                        p[k]["target"] if p[k] is not None else None
                        for k in ("row0", "row1", "resumed")
                    ],
                )
                for p in r
            ]
            for r in rows
        ]
        if reference is not None and reference != identity:
            raise ValueError("paired inputs or singleton labels changed across modes")
        reference = identity
        metrics[mode] = summarize_probes(rows, tiles=args.tiles)
        write(args.output / (mode + ".json"), rows)
        print(mode, metrics[mode]["pair_over_serial"], flush=True)
    mode, passed = select_mode(metrics)
    write(
        args.output / "matched.json",
        {
            "metrics": metrics,
            "selected": mode,
            "matched_ids_passed": passed,
            "pair_engine": digest(args.pair),
            "target_index": INDEX,
            "parent": PARENT,
            "validation_prompts": len(plan),
            "canonical_binary": digest(direct_binary),
            "raw_sha256": {m: digest(args.output / (m + ".json")) for m in modes},
        },
    )


def validate_selection(rec, pair_digest):
    expected, passed = select_mode(rec["metrics"])
    if (
        rec["pair_engine"] != pair_digest
        or rec["target_index"] != INDEX
        or rec["parent"] != PARENT
        or (rec["selected"], rec["matched_ids_passed"]) != (expected, passed)
    ):
        raise ValueError("unexpected pair selection or binary")
    if not passed:
        raise ValueError("no verifier matched all canonical greedy tokens")


def serving(args):
    rec = json.loads((args.matched / "matched.json").read_bytes())
    validate_selection(rec, digest(args.pair))
    if args.feature_student is None:
        validate_target(args.target)
    else:
        validate_trunk(args.target)
    args.output.mkdir()
    plan = cases()
    student = getattr(args, "feature_student", None)
    checkpoint = None
    if student is not None:
        meta = json.loads((student / "student.json").read_bytes())
        checkpoint = digest(student / "token_fit.safetensors")
        if checkpoint != meta["weights"]["token_fit"] or meta["target_index"] != INDEX:
            raise ValueError("unexpected feature student bundle")
    for i, arm in enumerate(ORDER):
        chosen = plan if i < 3 else plan[::-1]
        params = (
            ["serve", rec["selected"]]
            if arm == "pair"
            else ["mtp" if arm == "native" else "direct"]
        )
        if student is not None and arm != "direct":
            params = (
                ["serve-feature", rec["selected"], student]
                if arm == "pair"
                else ["feature-token", student]
            )
        engine = args.pair if arm == "pair" else args.native
        warm = dict(plan[0]["request"], max_new_tokens=4)
        rows = invoke(
            engine,
            args.target,
            params,
            [warm, *[c["request"] for c in chosen]],
            arm == "pair",
        )[1:]
        for r in rows:
            validate_row(r, arm)
        write(
            args.output / f"{i}-{arm}.json",
            [
                {**r, **{k: c[k] for k in ("id", "domain", "panel")}}
                for r, c in zip(rows, chosen, strict=True)
            ],
        )
        print(i, arm, flush=True)
    write(
        args.output / "run.json",
        {
            "order": ORDER,
            "selected": rec["selected"],
            "drafter": "feature-token" if student is not None else "native-mtp",
            "feature_checkpoint": checkpoint,
            "native_binary": digest(args.native),
            "pair_binary": digest(args.pair),
            "matched_sha256": digest(args.matched / "matched.json"),
        },
    )


def summarize_serving(directory):
    run = json.loads((directory / "run.json").read_bytes())
    if tuple(run["order"]) != ORDER or run["selected"] not in (*MODES, *TILE_MODES):
        raise ValueError("unexpected serving order or verifier")
    plan = cases()
    panels = sorted({r["panel"] for r in plan})
    lanes = {arm: [] for arm in ORDER}
    hashes = {}
    for i, arm in enumerate(ORDER):
        path = directory / f"{i}-{arm}.json"
        rows = json.loads(path.read_bytes())
        if i >= len(ORDER) // 2:
            rows.reverse()
        if [(r["panel"], r["domain"], r["id"]) for r in rows] != [
            (c["panel"], c["domain"], c["id"]) for c in plan
        ]:
            raise ValueError("benchmark identities differ")
        for r in rows:
            validate_row(r, arm)
        lanes[arm].append(rows)
        hashes[path.name] = digest(path)
    results = {}
    for name in panels:
        indices = [i for i, c in enumerate(plan) if c["panel"] == name]
        domains = sorted({plan[i]["domain"] for i in indices})
        rng = np.random.default_rng(1701)
        samples = np.column_stack(
            [
                rng.choice(g, (10000, len(g)))
                for d in domains
                if (g := [j for j, i in enumerate(indices) if plan[i]["domain"] == d])
            ]
        )
        metrics = {}
        resampled = {}
        for arm, reps in lanes.items():
            rows = [[rep[i] for i in indices] for rep in reps]
            ns = np.array([[r["elapsed_ns"] for r in rep] for rep in rows])
            tokens = np.array([[len(r["token_ids"]) for r in rep] for rep in rows])
            tps = 1e9 * tokens.sum() / ns.sum()
            ref = lanes["direct"]
            exact = [
                sum(
                    r["token_ids"] == ref[j][i]["token_ids"]
                    for r, i in zip(rep, indices, strict=True)
                )
                for j, rep in enumerate(rows)
            ]
            metrics[arm] = {
                "request_count": len(indices),
                "exact_direct": exact,
                "repeat_matches": sum(
                    a["token_ids"] == b["token_ids"] for a, b in zip(*rows, strict=True)
                ),
                "elapsed_ns": ns.sum(1).tolist(),
                "tps": tps,
                "tps_by_pass": (1e9 * tokens.sum(1) / ns.sum(1)).tolist(),
                "total_output_tokens": tokens.sum(1).tolist(),
            }
            if arm != "direct":
                for k in (
                    "rounds",
                    "accepted",
                    "proposed",
                    "rejection_us",
                    "verify_us",
                ):
                    metrics[arm][k] = [sum(r["mtp"][k] for r in rep) for rep in rows]
                replay_ns = 1000 * sum(metrics[arm]["rejection_us"])
                if replay_ns < 0 or replay_ns >= ns.sum():
                    raise ValueError("replay time exceeds measured request time")
                metrics[arm]["tps_if_replay_free"] = (
                    1e9 * tokens.sum() / (ns.sum() - replay_ns)
                )
            resampled[arm] = tokens.sum(0)[samples].sum(1) / ns.sum(0)[samples].sum(1)
        for ref in ("native", "direct"):
            metrics["pair"]["vs_" + ref] = {
                "pct": 100 * (metrics["pair"]["tps"] / metrics[ref]["tps"] - 1),
                "paired_95_pct": np.percentile(
                    100 * (resampled["pair"] / resampled[ref] - 1), [2.5, 97.5]
                ).tolist(),
            }
        results[name] = metrics
    return {
        "panels": results,
        "raw_sha256": hashes,
        "run": run,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, extra in (("matched", ()), ("serving", ("native", "matched"))):
        p = sub.add_parser(name)
        if name == "serving":
            p.add_argument(
                "--feature-student",
                type=Path,
                help="use the independently trained token-fit student in both speculative arms",
            )
        if name == "matched":
            p.add_argument(
                "--native",
                type=Path,
                help="canonical direct panel binary; defaults to sibling qwen4_native_panel",
            )
            p.add_argument(
                "--tiles",
                action="store_true",
                help="compare layer tiles with a recoverable midpoint",
            )
        for key in ("target", "output", "pair", *extra):
            p.add_argument("--" + key, type=Path, required=True)
    sub.add_parser("summarize").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "summarize":
        print(json.dumps(summarize_serving(args.directory), indent=2, allow_nan=False))
        raise SystemExit(0)
    (matched if args.action == "matched" else serving)(args)
