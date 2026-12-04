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


def measure_draft(base, cases, control, log, *, rep, lane, quantized):
    if (
        quantized
        and lane == "ranked"
        and "TENDEM_QUANT_MLP 5 ModelOptNvFp4A16LinearMethod" not in log.read_text()
    ):
        raise RuntimeError("the drafter did not load five NVFP4A16 MLPs")
    rows = measure(base, cases, control, log, rep)
    for row in rows:
        row["arm"] = lane
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    variant = p.add_mutually_exclusive_group(required=True)
    variant.add_argument(
        "--quantized", type=Path, help="W4A16 draft with BF16 nomination"
    )
    variant.add_argument(
        "--fp8-head", action="store_true", help="public draft with FP8 nomination"
    )
    p.add_argument("--plans", type=Path, nargs=2, required=True)
    p.add_argument("--port", type=int, default=31465)
    p.add_argument("--stable-target", action="store_true")
    args = p.parse_args()
    panel.validate_artifacts(args)
    if args.quantized and (
        panel.digest(args.quantized / "model.safetensors")
        != "9fdd116be15fa7caf7e6d0aa813147a770ad3f437ff642e27b5de42a8fe5bd49"
        or panel.digest(args.quantized / "config.json") != QUANT_CONFIG
    ):
        raise ValueError("unexpected weight-only drafter")
    stock = args.parent
    args.paired_shortlist = None
    args.output.mkdir()
    os.environ.pop("AX_TENDEM_BOUNDED_QSA", None)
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
    for rep, lane in enumerate(("ranked", "stock", "stock", "ranked")):
        os.environ.pop("TENDEM_DRAFT_QUANT", None)
        os.environ.pop("TENDEM_DRAFT_CHECK_QWEN35", None)
        if args.quantized and lane == "ranked":
            os.environ["TENDEM_DRAFT_QUANT"] = "1"
            os.environ["TENDEM_DRAFT_CHECK_QWEN35"] = "1"
        args.parent = args.quantized if args.quantized and lane == "ranked" else stock
        suffix = "fp8" if args.fp8_head else "weightonly"
        label = f"{lane}-{rep}-{suffix}"
        panel.run(
            args,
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
