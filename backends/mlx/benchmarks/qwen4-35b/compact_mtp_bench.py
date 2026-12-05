"""Run a balanced native drafter comparison with canonical singleton verification."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from compact_mtp import HERE, PARENT, digest, requests, serving_env, validate_target

ORDER = ("direct", "native", "pruned", "fitted", "fitted", "pruned", "native", "direct")
FEATURE_ORDER = (
    "direct",
    "native",
    "fitted",
    "feature",
    "feature",
    "fitted",
    "native",
    "direct",
)
PANELS = {
    "evolution-panel": "48bab85e2faae3a8b8358b2acd5aa34f51d1fc20dbc4cc803daa6040bb560e61",
    "ranked-head-holdout": "acf9e788230755b2f9461269918b5f589bf18ae556955bf363bc82fd4efdf062",
}


def cases():
    prior = {
        tuple(r["token_ids"])
        for split in ("train", "validation")
        for r in requests(split)
    }
    all_cases = []
    for name, expected in PANELS.items():
        path = HERE / (name + ".json")
        if digest(path) != expected:
            raise ValueError("unexpected serving panel")
        for case in json.loads(path.read_bytes())["cases"]:
            ids = tuple(case["request"]["token_ids"])
            if ids in prior or len(ids) + 32 > 512:
                raise ValueError("duplicate or overlength serving request")
            prior.add(ids)
            all_cases.append(
                dict(case, panel=name, request=dict(case["request"], max_new_tokens=32))
            )
    return all_cases


def validate_row(row, arm):
    ids = row["token_ids"]
    stats = row["mtp"]
    if (stats is None) != (arm == "direct") or row["elapsed_ns"] <= 0 or len(ids) > 32:
        raise ValueError("wrong arm or invalid request timing or length")
    if any(type(i) is not int or not 0 <= i <= 248076 for i in ids):
        raise ValueError("invalid emitted token")
    if (
        stats is not None
        and not 0 <= stats["accepted"] <= stats["proposed"] <= stats["rounds"] <= 32
    ):
        raise ValueError("invalid singleton MTP counters")


def run(args):
    order = cases()
    validate_target(args.target)
    lanes = FEATURE_ORDER if args.feature_student else ORDER
    checkpoints = {}
    for arm in ("pruned", "fitted"):
        if arm not in lanes:
            continue
        root = args.students / arm
        meta = json.loads((root / "compact-mtp.json").read_bytes())
        if (
            meta["fit"] != arm
            or meta["parent_sha256"] != PARENT
            or meta["sha256"] != digest(root / "mtp.safetensors")
        ):
            raise ValueError(f"wrong {arm} checkpoint")
        checkpoints[arm] = meta["sha256"]
    if args.feature_student:
        meta = json.loads((args.feature_student / "student.json").read_bytes())
        actual = digest(args.feature_student / "joint.safetensors")
        if meta["weights"]["joint"] != actual:
            raise ValueError("wrong feature student checkpoint")
        checkpoints["feature"] = actual
    if len(set(checkpoints.values())) != 2:
        raise ValueError("expected two distinct student checkpoints")
    args.output.mkdir()
    (args.output / "provenance.json").write_text(
        json.dumps(
            {"engine": digest(args.engine), "checkpoints": checkpoints, "order": lanes},
            indent=2,
        )
        + "\n"
    )
    for i, arm in enumerate(lanes):
        route = [arm]
        if arm == "native":
            route = ["mtp"]
        if arm in ("pruned", "fitted"):
            route = ["compact", args.students / arm]
        if arm == "feature":
            route = ["feature", args.feature_student]
        selected = order if i < len(lanes) // 2 else list(reversed(order))
        warm = dict(order[0]["request"], max_new_tokens=4)
        proc = subprocess.run(
            [args.engine, args.target, *route],
            env=serving_env(),
            check=False,
            input=json.dumps([warm, *[x["request"] for x in selected]]),
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1600:])
        rows = [json.loads(line) for line in proc.stdout.splitlines()]
        if len(rows) != 1 + len(order):
            raise ValueError("incomplete serving launch")
        output = []
        for case, row in zip(selected, rows[1:], strict=True):
            validate_row(row, arm)
            output.append({k: case[k] for k in ("panel", "domain", "id")} | row)
        (args.output / f"{i}-{arm}.json").write_text(json.dumps(output) + "\n")
        print(i, arm, flush=True)


def summarize(directory):
    expected = cases()
    keys = [(r["panel"], r["domain"], r["id"]) for r in expected]
    manifest = directory / "provenance.json"
    lanes = (
        tuple(json.loads(manifest.read_bytes()).get("order", ORDER))
        if manifest.exists()
        else ORDER
    )
    if lanes not in (ORDER, FEATURE_ORDER):
        raise ValueError("unknown launch order")
    by_arm = {arm: [] for arm in lanes}
    hashes = {}
    for i, arm in enumerate(lanes):
        path = directory / f"{i}-{arm}.json"
        hashes[path.name] = digest(path)
        rows = json.loads(path.read_text())
        if [(r["panel"], r["domain"], r["id"]) for r in rows] != (
            keys if i < len(lanes) // 2 else keys[::-1]
        ):
            raise ValueError("serving identities do not match the launch order")
        for row in rows:
            validate_row(row, arm)
        by_arm[arm].append(rows if i < len(lanes) // 2 else rows[::-1])
    result = {}
    for name in PANELS:
        indices = [i for i, k in enumerate(keys) if k[0] == name]
        domains = sorted({keys[i][1] for i in indices})
        rng = np.random.default_rng(7391)
        boot = np.column_stack(
            [
                rng.choice(ix, (10000, len(ix)))
                for domain in domains
                if (ix := [j for j, i in enumerate(indices) if keys[i][1] == domain])
            ]
        )
        metrics = {}
        boot_rates = {}
        for arm, repeats in by_arm.items():
            rows = [[rep[i] for i in indices] for rep in repeats]
            time = np.array([[r["elapsed_ns"] for r in rep] for rep in rows])
            tokens = np.array([[len(r["token_ids"]) for r in rep] for rep in rows])
            boot_rates[arm] = tokens.sum(0)[boot].sum(1) / time.sum(0)[boot].sum(1)
            exact = [
                sum(
                    r["token_ids"] == by_arm["direct"][n][i]["token_ids"]
                    for r, i in zip(rep, indices, strict=True)
                )
                for n, rep in enumerate(rows)
            ]
            metrics[arm] = {
                "aggregate_tps": 1e9 * tokens.sum().item() / time.sum().item(),
                "exact_direct": exact,
                "tps_by_launch": (1e9 * tokens.sum(1) / time.sum(1)).tolist(),
                "prompts_each": len(indices),
                "total_tokens": int(tokens.sum()),
            }
            metrics[arm]["repeat_output_matches"] = sum(
                a["token_ids"] == b["token_ids"] for a, b in zip(*rows, strict=True)
            )
            if arm != "direct":
                metrics[arm].update(
                    {
                        k: [sum(r["mtp"][k] for r in rep) for rep in rows]
                        for k in ("rounds", "proposed", "accepted")
                    }
                )
            # verify_one runs the target on the verified primary every round,
            # then on the accepted draft when there is one. Excludes prompt prefill.
            metrics[arm]["target_decode_forwards"] = [
                sum(
                    min(len(r["token_ids"]), 31)
                    if arm == "direct"
                    else r["mtp"]["rounds"] + r["mtp"]["accepted"]
                    for r in rep
                )
                for rep in rows
            ]
        for arm, refs in (
            ("pruned", ("native", "direct")),
            ("fitted", ("native", "direct", "pruned")),
            ("feature", ("native", "direct", "fitted")),
        ):
            if arm not in metrics:
                continue
            for reference in refs:
                if reference not in metrics:
                    continue
                diff = 100 * (boot_rates[arm] / boot_rates[reference] - 1)
                metrics[arm]["vs_" + reference] = {
                    "gain_pct": 100
                    * (
                        metrics[arm]["aggregate_tps"]
                        / metrics[reference]["aggregate_tps"]
                        - 1
                    ),
                    "paired_prompt_95_pct": np.percentile(diff, [2.5, 97.5]).tolist(),
                }
        result[name] = metrics
    return {"plan_sha256": PANELS, "panels": result, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("run")
    for name in ("engine", "target", "students", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--feature-student",
        type=Path,
        help="replace the pruning control with a separately trained feature student",
    )
    subs.add_parser("summarize").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        print(json.dumps(summarize(args.directory), indent=2, sort_keys=True))
