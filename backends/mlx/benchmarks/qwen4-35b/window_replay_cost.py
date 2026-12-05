"""Measure width-four row-exact replay on the six Qwen4 verifier diagnostic prompts."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from calibrate import CONFIG, PARENT, digest
from fit_evolution_selector import HERE, check, environment


def replay_rounds(lines):
    """Return singleton replay time per round, excluding prefill and the staged window."""
    cases = []
    expected = "target"
    target_width = 0
    prefilled = False
    for line in lines:
        if line.startswith("TENDEM_CASE "):
            if expected != "target" or int(line.split()[1]) != len(cases):
                raise ValueError("nonsequential cases in phase trace")
            if cases and not prefilled:
                raise ValueError("missing target prefill")
            cases.append([])
            prefilled = False
            continue
        if not line.startswith("TENDEM_PHASE "):
            continue
        _, phase, width, ns = line.split()
        width, ns = int(width), int(ns)
        if not cases or width <= 0 or ns < 0:
            raise ValueError("invalid phase data")
        if phase == "draft":
            if expected != "target":
                raise ValueError("incomplete target phase")
            if not prefilled:
                raise ValueError("draft before target prefill")
            cases[-1].append(
                {
                    "staged": 0,
                    "staged_phase_ns": {},
                    "draft_ns": ns,
                    "replay_rows": 0,
                    "replay_ns": 0,
                }
            )
        else:
            if phase != expected:
                raise ValueError("incomplete or reordered target phases")
            expected = {"target": "greedy", "greedy": "context", "context": "target"}[
                phase
            ]
            if phase == "target":
                target_width = width
            elif width != (1 if phase == "greedy" and not cases[-1] else target_width):
                raise ValueError("inconsistent target phase width")
            if not cases[-1]:
                if phase == "context":
                    if prefilled:
                        raise ValueError("duplicate target prefill")
                    prefilled = True
                continue
            r = cases[-1][-1]
            if phase == "target":
                if r["staged"] == 0:
                    r["staged"] = width
                elif width == 1:
                    r["replay_rows"] += 1
                else:
                    raise ValueError("non-singleton rejection replay")
            if r["replay_rows"]:
                r["replay_ns"] += ns
            else:
                r["staged_phase_ns"][phase] = ns
    if expected != "target":
        raise ValueError("incomplete final target phase")
    if any(not group["staged"] for case in cases for group in case):
        raise ValueError("draft round missing its staged target window")
    if not prefilled:
        raise ValueError("missing target prefill")
    return cases


def run(args):
    reference = json.loads((HERE / "projection-results.json").read_text())
    check(args.plan, reference["inputs"]["plan"])
    plan = json.loads(args.plan.read_text())
    check(args.target / "tokenizer.json", plan["tokenizer_sha256"])
    check(args.target / "model.safetensors.index.json", plan["target_index_sha256"])
    check(args.draft / "model.safetensors", PARENT)
    check(args.draft / "config.json", CONFIG)
    cases = [dict(c["request"], max_new_tokens=64) for c in plan["cases"][:6]]
    requests = [dict(cases[0], max_new_tokens=16), *cases]
    arms = {}
    outputs = {}
    for arm in ("direct_before", "public_singleton", "public_window4", "direct_after"):
        command = [args.engine, args.target]
        env = {**environment(), "AX_TENDEM_TIMED": "1"}
        if arm.startswith("public"):
            command += ["--dflash2", args.draft]
        if arm == "public_window4":
            env.update(
                AX_TENDEM_VERIFY_WIDTH="4",
                AX_TENDEM_VERIFY_ARITHMETIC="all",
                AX_TENDEM_PHASE_TIME="1",
            )
        proc = subprocess.run(
            command,
            env=env,
            text=True,
            capture_output=True,
            input=json.dumps(requests),
            check=True,
        )
        rows = [json.loads(line) for line in proc.stdout.splitlines()]
        if len(rows) != len(requests) or any(
            not r["token_ids"] or r["elapsed_ns"] <= 0 for r in rows
        ):
            raise ValueError("incomplete or untimed panel")
        ns = sum(row["elapsed_ns"] for row in rows[1:])
        n = sum(len(row["token_ids"]) for row in rows[1:])
        outputs[arm] = [row["token_ids"] for row in rows[1:]]
        arms[arm] = {
            "tokens": n,
            "elapsed_ns": ns,
            "tokens_s": n * 1e9 / ns,
            "output_ids_sha256": hashlib.sha256(
                json.dumps(outputs[arm]).encode()
            ).hexdigest(),
            "per_request_ns": [row["elapsed_ns"] for row in rows[1:]],
            "equal_direct": sum(
                a == b
                for a, b in zip(outputs[arm], outputs["direct_before"], strict=True)
            ),
        }
        if arm == "public_window4":
            rounds = replay_rounds(proc.stderr.splitlines())
            per_case = []
            for groups, row in zip(rounds, rows, strict=True):
                if (
                    len(groups) != row["dflash2"]["rounds"]
                    or not groups
                    or any(
                        not 1 <= r["staged"] <= 4 or r["replay_rows"] >= r["staged"]
                        for r in groups
                    )
                ):
                    raise ValueError(
                        "phase groups differ from completed verification rounds"
                    )
                removed = sum(r["replay_ns"] for r in groups)
                if not 0 <= removed < row["elapsed_ns"]:
                    raise ValueError("incorrect replay duration")
                per_case.append(
                    {
                        "rounds": len(groups),
                        "staged_rows": sum(r["staged"] for r in groups),
                        "staged_phase_ns": {
                            phase: sum(r["staged_phase_ns"][phase] for r in groups)
                            for phase in ("target", "greedy", "context")
                        },
                        "draft_ns": sum(r["draft_ns"] for r in groups),
                        "tokens": len(row["token_ids"]),
                        "elapsed_ns": row["elapsed_ns"],
                        "replay_ns": removed,
                        "replayed_rounds": sum(r["replay_rows"] > 0 for r in groups),
                        "replayed_rows": sum(r["replay_rows"] for r in groups),
                    }
                )
            replay = sum(r["replay_ns"] for r in per_case[1:])
            arms[arm].update(
                per_case=per_case[1:],
                replay_ns=replay,
                zero_replay_cost_tokens_s=n * 1e9 / (ns - replay),
            )
    result = {
        "scope": "Six prior M2 Ultra development prompts, public drafter, one resident traversal per lane. Zero-replay rate removes recorded target, greedy and context replay phases from the same elapsed time; state capture and restore are not implemented or timed.",
        "plan_sha256": digest(args.plan),
        "engine_sha256": digest(args.engine),
        "arms": arms,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "draft", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
