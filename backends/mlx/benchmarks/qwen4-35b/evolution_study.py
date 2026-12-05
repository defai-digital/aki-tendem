"""Reproduce the four-lane MLX candidate-width screen and score it alongside CUDA."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from calibrate import PARENT, digest
from panel import decisions
from shortlist_results import jsonl

HERE = Path(__file__).resolve().parent
PLAN = HERE / "evolution-panel.json"
PLAN_SHA = "48bab85e2faae3a8b8358b2acd5aa34f51d1fc20dbc4cc803daa6040bb560e61"
MLX_LANES = ("direct", "public", "affine16", "affine32")
CUDA_LANES = ("direct", "public", "fp8")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def read_plan():
    if digest(PLAN) != PLAN_SHA:
        raise ValueError("unexpected evaluation panel")
    return json.loads(PLAN.read_text())


def run_mlx(args):
    from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT, WIDE_CONFIG

    plan = read_plan()
    for path, expected in (
        (args.target / "tokenizer.json", plan["tokenizer_sha256"]),
        (
            args.target / "model.safetensors.index.json",
            "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d",
        ),
        (args.public / "model.safetensors", PARENT),
        (args.base / "config.json", AFFINE_CONFIG),
        (args.wide / "config.json", WIDE_CONFIG),
        (args.base / "model.safetensors", RELEASE_ARTIFACT["weights"]),
        (args.wide / "model.safetensors", RELEASE_ARTIFACT["weights"]),
    ):
        if digest(path) != expected:
            raise ValueError(f"unexpected artifact {path}")
    args.output.mkdir()
    requests = [c["request"] for c in plan["cases"]]
    env = os.environ.copy()
    for key in (
        "AX_TENDEM_SELECTOR_TRACE",
        "AX_TENDEM_PROJECTION_TRACE",
        "AX_TENDEM_HEAD_CAPTURE",
        "AX_TENDEM_FEATURE_TRACE",
    ):
        env.pop(key, None)
    with (args.output / "four.jsonl").open("x") as f:
        subprocess.run(
            [args.four, "--ranked", args.target, args.public, args.base, args.wide],
            input=json.dumps([dict(requests[0], max_new_tokens=24), *requests]),
            text=True,
            stdout=f,
            env=env,
            check=True,
        )
    for width, draft in [(16, args.base), (32, args.wide)]:
        with (
            (args.output / f"{width}.trace").open("x") as log,
            (args.output / f"{width}.jsonl").open("x") as out,
        ):
            subprocess.run(
                [args.selector, args.target, "--dflash2", draft],
                input=json.dumps(requests),
                text=True,
                stdout=out,
                stderr=log,
                env=dict(env, AX_TENDEM_SELECTOR_TRACE="1"),
                check=True,
            )


def correct(text, expected):
    if isinstance(expected, dict):

        def unique(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("duplicate JSON key")
            return result

        try:
            parsed = json.loads(text, object_pairs_hook=unique)
        except ValueError:
            return False
        return json.dumps(parsed, sort_keys=True) == json.dumps(
            expected, sort_keys=True
        )
    # Require a terminal integer, not a matching suffix of a negative, decimal or larger value.
    match = re.search(r"(?<![\d.,/+\-−eE])([0-9]+)[*\s。.!！]*\Z", text)
    return bool(match and match[1] == str(expected))


def mlx_rows(directory, cases, lanes=MLX_LANES):
    rows = {}
    for r in jsonl(directory / "four.jsonl"):
        i, p, lane, order = (r[k] for k in ("index", "pass", "lane", "order"))
        if not (
            0 <= i < len(cases)
            and p in range(4)
            and order in range(4)
            and lane == ORDERS[(p + i) % 4][order]
        ):
            raise ValueError("invalid Williams order")
        key = (i, p, lanes[lane])
        if key in rows:
            raise ValueError("duplicate MLX timing")
        rows[key] = (r["token_ids"], r["elapsed_ns"], r["rounds"])
    return rows


def cuda_rows(directory, cases):
    rows = {}
    for i, (file, lane) in enumerate(
        zip(
            ("direct", "stock", "ranked", "ranked", "stock", "direct"),
            (*CUDA_LANES, *reversed(CUDA_LANES)),
            strict=True,
        )
    ):
        data = json.loads((directory / f"{file}-{i}.json").read_text())
        order = list(range(len(cases)))
        if i >= 3:
            order.reverse()
        for idx, r in zip(order, data, strict=True):
            if (r["domain"], r["id"]) != (cases[idx]["domain"], cases[idx]["id"]) or r[
                "meta"
            ]["completion_tokens"] != len(r["token_ids"]):
                raise ValueError("incorrect CUDA case or length")
            rows[idx, int(i >= 3), lane] = (
                r["token_ids"],
                r["ns"],
                r["meta"].get("spec_verify_ct"),
            )
    return rows


def summarize(rows, cases, lanes, passes, decode):
    expected = {
        (i, p, lane) for i in range(len(cases)) for p in range(passes) for lane in lanes
    }
    if set(rows) != expected:
        raise ValueError("missing or extra observations")
    groups = {
        d: [i for i, c in enumerate(cases) if c["domain"] == d]
        for d in sorted({c["domain"] for c in cases})
    }
    rng = np.random.default_rng(8271)
    sample = np.concatenate(
        [rng.choice(g, (20000, len(g))) for g in groups.values()], axis=1
    )
    metrics = {}
    rates = {}
    scores = {}
    for lane in lanes:
        sums = []
        matches = 0
        passed = {d: [0] * passes for d in groups}
        rounds = 0
        per_pass = np.zeros((passes, 2), dtype=np.int64)
        for i, c in enumerate(cases):
            n_total = ns_total = 0
            for p in range(passes):
                ids, ns, ct = rows[i, p, lane]
                if (
                    not 0 < len(ids) <= c["request"]["max_new_tokens"]
                    or type(ns) is not int
                    or ns <= 0
                    or any(
                        type(token) is not int or not 0 <= token < 248320
                        for token in ids
                    )
                    or (
                        ct is not None
                        if lane == "direct"
                        else type(ct) is not int or ct <= 0
                    )
                ):
                    raise ValueError("invalid output, timing or verification count")
                n_total += len(ids)
                ns_total += ns
                per_pass[p] += (len(ids), ns)
                rounds += ct or 0
                matches += ids == rows[i, p, "direct"][0]
                passed[c["domain"]][p] += correct(decode(ids), c["expected"])
            sums.append((n_total, ns_total))
        n, ns = np.array(sums, dtype=float).T
        rate = float(n.sum() * 1e9 / ns.sum())
        rates[lane] = (rate, n[sample].sum(1) / ns[sample].sum(1))
        scores[lane] = passed
        metrics[lane] = {
            "tps": rate,
            "tps_by_pass": (1e9 * per_pass[:, 0] / per_pass[:, 1]).tolist(),
            "rounds": rounds,
            "tokens": int(n.sum()),
            "matches_to_direct": matches,
            "requests": passes * len(cases),
            "task_passes": passed,
        }
    comparisons = {}
    for lane in lanes[2:]:
        comparisons[lane] = {}
        for base in lanes[: lanes.index(lane)]:
            estimate = 100 * (rates[lane][0] / rates[base][0] - 1)
            bounds = np.percentile(
                100 * (rates[lane][1] / rates[base][1] - 1), [2.5, 97.5]
            ).tolist()
            comparisons[lane][base] = {"gain_pct": estimate, "ci95_pct": bounds}
    screen = {}
    for lane, effects in comparisons.items():
        quality = all(
            a >= b
            for d in groups
            for a, b in zip(scores[lane][d], scores["direct"][d], strict=True)
        )
        speed = effects["public"]["gain_pct"] >= 5 and all(
            v["ci95_pct"][0] > 0 for v in effects.values()
        )
        parity = (
            lanes == CUDA_LANES
            or metrics[lane]["matches_to_direct"] == metrics[lane]["requests"]
        )
        screen[lane] = {
            "speed_pass": speed,
            "scored_quality_pass": quality,
            "screen_pass": quality and speed and parity,
        }
    return {
        "metrics": metrics,
        "comparisons": comparisons,
        "development_screen": screen,
    }


def recall(directory, cases, rows, width):
    groups = {}
    traces = (directory / f"{width}.trace").read_text().split("TENDEM_CASE ")[1:]
    for i, (trace, gen, c) in enumerate(
        zip(traces, jsonl(directory / f"{width}.jsonl"), cases, strict=True)
    ):
        index, details = trace.split("\n", 1)
        stats = gen["dflash2"]
        lane = f"affine{width}"
        parsed = decisions(details, candidate_width=width)
        if (
            int(index) != i
            or len(parsed) != stats["compared"]
            or details.count("TENDEM_SLOT ") != 7 * stats["rounds"]
            or any(
                (gen["token_ids"], stats["rounds"])
                != (rows[i, p, lane][0], rows[i, p, lane][2])
                for p in range(4)
            )
        ):
            raise ValueError("trace does not reproduce the measured request")
        group = groups.setdefault(
            c["domain"],
            {
                "compared": 0,
                "accepted": 0,
                "proposals_from_17_32": 0,
                "accepted_from_17_32": 0,
                "first_miss_top16": 0,
                "first_miss_17_32": 0,
                "first_miss_outside32": 0,
            },
        )
        accepted = 0
        for item in parsed:
            top = item["top32"]
            if len(set(top)) != 32 or len(top) != 32 or top[:width] != item["ids"]:
                raise ValueError("invalid shadow rank list")
            tail_proposal = item["proposal"] in top[16:]
            group["proposals_from_17_32"] += tail_proposal
            group["compared"] += 1
            if item["proposal"] == item["gold"]:
                group["accepted"] += 1
                group["accepted_from_17_32"] += tail_proposal
                accepted += 1
            else:
                key = (
                    "first_miss_top16"
                    if item["gold"] in top[:16]
                    else "first_miss_17_32"
                    if item["gold"] in top
                    else "first_miss_outside32"
                )
                group[key] += 1
        if accepted != stats["accepted"]:
            raise ValueError("trace acceptance counter mismatch")
    return groups


def quality_followup(directory, cases, decode):
    result = {}
    for filename, lane in zip(
        ("direct-0", "stock-1", "ranked-2"), CUDA_LANES, strict=True
    ):
        observations = json.loads((directory / (filename + ".json")).read_text())
        scores = {}
        capped = {}
        for c, r in zip(cases, observations, strict=True):
            ids = r["token_ids"]
            if (
                (r["id"], r["domain"]) != (c["id"], c["domain"])
                or not 0 < len(ids) <= 384
                or len(ids) != r["meta"]["completion_tokens"]
            ):
                raise ValueError("incorrect quality-only observation")
            domain = c["domain"]
            scores[domain] = scores.get(domain, 0) + correct(decode(ids), c["expected"])
            capped[domain] = capped.get(domain, 0) + int(len(ids) == 384)
        result[lane] = {"task_passes": scores, "at_token_cap": capped}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="cmd", required=True)
    run = cmds.add_parser("run-mlx")
    for n in ("four", "selector", "target", "public", "base", "wide", "output"):
        run.add_argument("--" + n, type=Path, required=True)
    score = cmds.add_parser("score")
    score.add_argument("backend", choices=("mlx", "cuda"))
    score.add_argument("directory", type=Path)
    score.add_argument("tokenizer", type=Path)
    score.add_argument(
        "--quality-directory", type=Path, help="separate 384-token CUDA quality pass"
    )
    args = p.parse_args()
    if args.cmd == "run-mlx":
        run_mlx(args)
        return
    from transformers import AutoTokenizer

    plan = read_plan()
    if digest(args.tokenizer / "tokenizer.json") != plan["tokenizer_sha256"]:
        raise ValueError("unexpected evaluation tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cases = plan["cases"]
    mlx = args.backend == "mlx"
    rows = (mlx_rows if mlx else cuda_rows)(args.directory, cases)
    report = summarize(
        rows,
        cases,
        MLX_LANES if mlx else CUDA_LANES,
        4 if mlx else 2,
        lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
    )
    if mlx:
        report["trace_by_width"] = {
            w: recall(args.directory, cases, rows, w) for w in (16, 32)
        }
    if args.quality_directory:
        if mlx:
            raise ValueError("the extended quality follow-up is CUDA only")
        report["quality_at_384_tokens"] = quality_followup(
            args.quality_directory,
            cases,
            lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
        )
        counts = report["quality_at_384_tokens"]
        report["followup_quality_matches_or_exceeds_direct"] = {
            lane: all(
                n >= counts["direct"]["task_passes"][domain]
                for domain, n in counts[lane]["task_passes"].items()
            )
            for lane in CUDA_LANES[1:]
        }
    # Bind the reported numbers to the timed runs and the separate quality/trace files.
    if mlx:
        raw = ["four.jsonl", "16.jsonl", "32.jsonl", "16.trace", "32.trace"]
    else:
        raw = [
            f"{lane}-{i}.json"
            for i, lane in enumerate(
                ("direct", "stock", "ranked", "ranked", "stock", "direct")
            )
        ]
    report["input_sha256"] = {name: digest(args.directory / name) for name in raw}
    if args.quality_directory:
        report["quality_input_sha256"] = {
            p: digest(args.quality_directory / p) for p in raw[:3]
        }
    # Keep the paired timings available for independent resampling without model weights.
    lanes = MLX_LANES if mlx else CUDA_LANES
    report["prompt_observations"] = []
    for i, case in enumerate(cases):
        timing = {}
        for lane in lanes:
            runs = [rows[i, p, lane] for p in range(4 if mlx else 2)]
            timing[lane] = {
                "elapsed_ns": [ns for _, ns, _ in runs],
                "tokens": [len(ids) for ids, _, _ in runs],
                "rounds": [n for _, _, n in runs],
            }
        report["prompt_observations"].append(
            {"id": case["id"], "domain": case["domain"], "lanes": timing}
        )
    report["plan_sha256"] = PLAN_SHA
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
