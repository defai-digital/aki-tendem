"""Compare one standalone Tendem variant with public DFlash2 on four fresh servers."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from bounded.crossover import measure


def check_draft_load(log, *, lane, quantized):
    header = log.read_text()
    expected = quantized and lane == "ranked"
    loads = [
        line.split("type=DFlash2DraftModel,", 1)[1]
        for line in header.splitlines()
        if "Load weight end." in line and "type=DFlash2DraftModel," in line
    ]
    load_prefix = (
        "quant=modelopt_fp4, quant_algo=W4A16_NVFP4, avail mem="
        if expected
        else "avail mem="
    )
    if not loads or any(not load.lstrip().startswith(load_prefix) for load in loads):
        raise RuntimeError(f"missing or unexpected drafter weight load in {lane}")
    for marker in (
        "TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True",
        "TENDEM_QUANT_MLP 5 ModelOptNvFp4A16LinearMethod",
    ):
        if (marker in header) != expected:
            raise RuntimeError(f"unexpected drafter quantization in {lane}: {marker}")
    if "TENDEM_DRAFT_CALIB live:" in header:
        raise RuntimeError("draft calibration was active during timing")


def check_quantized_artifacts(path):
    if (
        panel.digest(path / "model.safetensors")
        != "9fdd116be15fa7caf7e6d0aa813147a770ad3f437ff642e27b5de42a8fe5bd49"
        or panel.digest(path / "config.json") != QUANT_CONFIG
    ):
        raise ValueError("unexpected weight-only drafter")


def measure_draft(base, cases, control, log, *, rep, lane, quantized):
    check_draft_load(log, lane=lane, quantized=quantized)
    rows = measure(base, cases, control, log, rep)
    for row in rows:
        row["arm"] = lane
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--quantized", type=Path, help="W4A16 draft in the Tendem lane")
    p.add_argument(
        "--fp8-head", action="store_true", help="FP8 nomination in the Tendem lane"
    )
    p.add_argument("--fp8-rank", type=int, choices=(256, 512), default=512)
    p.add_argument("--fp8-nominees", type=int, choices=(512, 1024), default=1024)
    p.add_argument("--plans", type=Path, nargs=2, required=True)
    p.add_argument("--port", type=int, default=31465)
    p.add_argument("--stable-target", action="store_true")
    args = p.parse_args()
    if not (args.quantized or args.fp8_head):
        p.error("select --quantized, --fp8-head, or both")
    if not args.fp8_head and (args.fp8_rank, args.fp8_nominees) != (512, 1024):
        p.error("custom FP8 rank and nomination width require --fp8-head")
    panel.validate_artifacts(args)
    if args.quantized:
        check_quantized_artifacts(args.quantized)
    args.paired_shortlist = None
    args.output.mkdir()
    os.environ.pop("AX_TENDEM_BOUNDED_QSA", None)
    os.environ.pop("TENDEM_DRAFT_CALIB", None)
    for key in (
        "AX_TENDEM_STABLE_HC",
        "AX_TENDEM_STABLE_NVFP4_ROUTES",
        "AX_TENDEM_ORDERED_NVFP4_REDUCE",
    ):
        os.environ.pop(key, None)
        if args.stable_target:
            os.environ[key] = "1"
    cases = []
    for path in args.plans:
        plan = json.loads(path.read_text())
        if (
            panel.digest(args.target / "tokenizer-compat/tokenizer.json")
            != plan["tokenizer_sha256"]
        ):
            raise ValueError("tokenizer differs from frozen requests")
        cases.extend(dict(r, panel=path.stem) for r in plan["cases"])
    identities = {(c["panel"], c["domain"], c["id"]) for c in cases}
    if len(identities) != len(cases) or any(
        len(c["request"]["token_ids"]) + max(64, c["request"]["max_new_tokens"]) > 1024
        for c in cases
    ):
        raise ValueError("duplicate request or request exceeds the tested context")
    suffix = "fp8" if args.fp8_head else "weightonly"
    if args.quantized and args.fp8_head:
        suffix = "combined"
    for rep, lane in enumerate(("ranked", "stock", "stock", "ranked")):
        os.environ.pop("TENDEM_DRAFT_QUANT", None)
        os.environ.pop("TENDEM_DRAFT_CHECK_QWEN35", None)
        if args.quantized and lane == "ranked":
            os.environ["TENDEM_DRAFT_QUANT"] = "1"
            os.environ["TENDEM_DRAFT_CHECK_QWEN35"] = "1"
        label = f"{lane}-{rep}-{suffix}"
        launch_args = argparse.Namespace(**vars(args))
        if args.quantized and lane == "ranked":
            launch_args.parent = args.quantized
        panel.run(
            launch_args,
            label,
            cases,
            measurement=partial(
                measure_draft, rep=rep, lane=lane, quantized=bool(args.quantized)
            ),
            fp8_nomination=args.fp8_head and lane == "ranked",
        )
        print(label, flush=True)


QUANT_CONFIG = "3c8d1fb1c758a3322b076adf281419649e0ea88683e5e6c965f5707ade162e39"
if __name__ == "__main__":
    main()
