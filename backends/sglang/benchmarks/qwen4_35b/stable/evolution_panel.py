"""Measure FP8, public and direct on the frozen Native Evolution panel."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel

PLAN = "48bab85e2faae3a8b8358b2acd5aa34f51d1fc20dbc4cc803daa6040bb560e61"
ORDER = ("direct", "stock", "ranked", "ranked", "stock", "direct")


def measure(base, cases, control, log, *, reverse):
    for case in cases:
        panel.generate(base, case, 8)
    return [
        panel.generate(base, case) for case in (reversed(cases) if reverse else cases)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "target", "basis", "parent", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--port", type=int, default=31465)
    parser.add_argument(
        "--quality-only",
        action="store_true",
        help="run one separate 384-token quality pass per route",
    )
    args = parser.parse_args()
    panel.validate_artifacts(args)
    plan = json.loads(args.plan.read_text())
    if (
        panel.digest(args.plan) != PLAN
        or panel.digest(args.target / "tokenizer-compat/tokenizer.json")
        != plan["tokenizer_sha256"]
    ):
        raise ValueError("unexpected frozen panel or tokenizer")
    args.output.mkdir()
    args.paired_shortlist = None
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    for opt in ("AX_TENDEM_BOUNDED_QSA", "TENDEM_DRAFT_QUANT", "TENDEM_DRAFT_CALIB"):
        os.environ.pop(opt, None)
    cases = plan["cases"]
    if args.quality_only:
        cases = [dict(c, request=dict(c["request"], max_new_tokens=384)) for c in cases]
    for i, lane in enumerate(ORDER[:3] if args.quality_only else ORDER):
        panel.run(
            args,
            f"{lane}-{i}",
            cases,
            measurement=partial(measure, reverse=i >= 3),
            fp8_nomination=lane == "ranked",
        )


if __name__ == "__main__":
    main()
