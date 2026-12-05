"""Benchmark the target's native MTP at three chain lengths on the pinned Qwen4 panel."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from bounded.crossover import measure
from stable.compare_drafters import check_draft_load, check_quantized_artifacts
from stable.evolution_panel import PLAN

NATIVE_MODEL = "Qwen4ExpForCausalLMMTP"
TARGET_MODEL = "Qwen4ExpForConditionalGeneration"


def check_models(log, route):
    lines = [
        line.split("type=", 1)[1].split(",", 1)[0]
        for line in log.splitlines()
        if "Load weight end." in line and "type=" in line
    ]
    expected = [TARGET_MODEL]
    if route == "mtp":
        expected.append(NATIVE_MODEL)
    if route in ("stock", "ranked"):
        expected.append("DFlash2DraftModel")
    if sorted(lines) != sorted(expected):
        raise ValueError(f"unexpected loaded models for {route}: {lines}")


def measure_route(base, cases, control, log, *, rep, route):
    check_models(log.read_text(), route)
    if route in ("stock", "ranked"):
        check_draft_load(log, lane=route, quantized=route == "ranked")
    rows = measure(base, cases, control, log, rep)
    for row in rows:
        if (row["meta"].get("spec_verify_ct", 0) > 0) != (route != "direct"):
            raise ValueError("verification counter disagrees with the selected route")
        row["arm"] = route
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("parent", "quantized", "basis"):
        parser.add_argument(
            "--" + key, type=Path, help="include the DFlash2 comparison arms"
        )
    parser.add_argument("--port", type=int, default=31465)
    args = parser.parse_args()
    controls = (args.parent, args.quantized, args.basis)
    if any(controls) and not all(controls):
        parser.error("the comparison arms require parent, quantized and basis together")
    if all(controls):
        panel.validate_artifacts(args)
        check_quantized_artifacts(args.quantized)
    else:
        panel.validate_target(args.target)
    plan = json.loads(args.plan.read_bytes())
    if (
        panel.digest(args.plan) != PLAN
        or panel.digest(args.target / "tokenizer-compat/tokenizer.json")
        != plan["tokenizer_sha256"]
    ):
        raise ValueError("unexpected plan or tokenizer")
    args.output.mkdir()
    args.paired_shortlist = None
    cases = [dict(case, panel=args.plan.stem) for case in plan["cases"]]
    parent = args.parent
    order = ["direct", "mtp1", "mtp2", "mtp4"]
    if all(controls):
        order = ["direct", "stock", "mtp1", "mtp2", "mtp4", "ranked"]
    for key in (
        "TENDEM_DRAFT_CALIB",
        "AX_TENDEM_BOUNDED_QSA",
        "TENDEM_DRAFT_QUANT",
        "TENDEM_DRAFT_CHECK_QWEN35",
        "AX_TENDEM_GRAPH_THIRD_HEAD",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    for rep in range(2):
        for name in reversed(order) if rep else order:
            route = "mtp" if name.startswith("mtp") else name
            if route == "mtp":
                args.mtp_steps = int(name[3:])
            args.parent = args.quantized if route == "ranked" else parent
            for flag in ("TENDEM_DRAFT_QUANT", "TENDEM_DRAFT_CHECK_QWEN35"):
                if route == "ranked":
                    os.environ[flag] = "1"
                else:
                    os.environ.pop(flag, None)
            panel.run(
                args,
                f"{route}-{rep}-{name}",
                cases,
                measurement=partial(measure_route, rep=rep, route=route),
                fp8_nomination=route == "ranked",
            )


if __name__ == "__main__":
    main()
