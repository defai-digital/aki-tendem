"""Cross 512 and 1024 nominees on the same W4A16 drafter, FP8 readout and stable target."""

import argparse
import json
import os
import re
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable.compare_drafters import (
    check_draft_load,
    check_quantized_artifacts,
    measure,
    panel,
)

ORDER = (512, 1024, 1024, 512)


def measure_width(base, cases, control, log, *, rep, width):
    check_draft_load(log, lane="ranked", quantized=True)
    recorded = re.findall(
        r"TENDEM_FP8_RANKED_HEAD_ACTIVE rank=512 nominees=(\d+)\b", log.read_text()
    )
    if set(recorded) != {str(width)}:
        raise ValueError("nomination width was not confirmed by the captured graph")
    return [
        dict(row, arm=str(width)) for row in measure(base, cases, control, log, rep)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "parent", "basis", "quantized", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--plans", type=Path, nargs=2, required=True)
    parser.add_argument("--port", type=int, default=31465)
    args = parser.parse_args()
    panel.validate_artifacts(args)
    check_quantized_artifacts(args.quantized)
    evidence = json.loads(
        Path(__file__).with_name("combined-host-results.json").read_text()
    )
    cases = []
    for path in args.plans:
        plan = json.loads(path.read_text())
        if (
            panel.digest(path) != evidence["plans"][path.stem]
            or panel.digest(args.target / "tokenizer-compat/tokenizer.json")
            != plan["tokenizer_sha256"]
        ):
            raise ValueError("unexpected plan or tokenizer")
        cases.extend(dict(c, panel=path.stem) for c in plan["cases"])
    if (
        len(cases) != 60
        or len({(c["panel"], c["domain"], c["id"]) for c in cases}) != 60
    ):
        raise ValueError("expected both frozen panels")
    args.output.mkdir()
    args.paired_shortlist = None
    os.environ.pop("TENDEM_DRAFT_CALIB", None)
    os.environ.pop("AX_TENDEM_BOUNDED_QSA", None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
        TENDEM_DRAFT_QUANT="1",
        TENDEM_DRAFT_CHECK_QWEN35="1",
    )
    for rep, width in enumerate(ORDER):
        launch = argparse.Namespace(**vars(args))
        launch.parent = args.quantized
        launch.fp8_nominees = width
        panel.run(
            launch,
            f"ranked-{rep}-{width}",
            cases,
            measurement=partial(measure_width, rep=rep, width=width),
            fp8_nomination=True,
        )


if __name__ == "__main__":
    main()
