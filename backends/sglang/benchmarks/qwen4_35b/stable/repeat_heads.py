"""Cross two fresh speculative graph captures and two fresh direct servers on the stable target."""

import argparse
import json
import os
import random
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel

HEADS = ("stock", "ranked", "fp8_r512", "stock_repeat")


def measure(base, cases, control, log, *, rep):
    rows = []
    selector = control.open("r+b", buffering=0) if control else None

    def get(case, head, mode):
        if selector:
            selector.seek(0)
            selector.write(bytes([head, 255]))
        fixed = mode == "fixed64"
        row = panel.generate(base, case, 64 if fixed else None, ignore_eos=fixed)
        if fixed and len(row["token_ids"]) != 64:
            raise ValueError("fixed request stopped early")
        if selector:
            selector.seek(1)
            if selector.read(1) != bytes([head]):
                raise ValueError("missing draft graph replay")
        return dict(
            row,
            arm=HEADS[head] if selector else "direct",
            mode=mode,
            panel=case["panel"],
            rep=rep,
        )

    try:
        for index, case in enumerate(cases):
            get(case, index % 4 if selector else 0, "fixed64")
        if selector and any(
            f"TENDEM_CAPTURED {h} " not in log.read_text() for h in HEADS
        ):
            raise ValueError("missing draft head capture")
        order = list(range(len(cases)))
        random.Random(42 + rep).shuffle(order)
        for idx in order:
            for mode in (
                ("fixed64", "natural") if (idx + rep) % 2 else ("natural", "fixed64")
            ):
                heads = (
                    [(idx + j + int(mode == "natural")) % 4 for j in range(4)]
                    if selector
                    else [0]
                )
                if rep:
                    heads.reverse()
                for head in heads:
                    rows.append(get(cases[idx], head, mode))
    finally:
        if selector:
            selector.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    layout = parser.add_mutually_exclusive_group(required=True)
    layout.add_argument("--paired-shortlist", type=Path)
    layout.add_argument(
        "--direct-only", action="store_true", help="repeat only the direct control"
    )
    parser.add_argument("--plans", type=Path, nargs=2, required=True)
    parser.add_argument("--port", type=int, default=31465)
    args = parser.parse_args()
    panel.validate_artifacts(args)
    cases = []
    for p in args.plans:
        plan = json.loads(p.read_text())
        if plan["tokenizer_sha256"] != panel.digest(
            args.target / "tokenizer-compat/tokenizer.json"
        ):
            raise ValueError("tokenizer mismatch")
        cases.extend(dict(c, panel=p.stem) for c in plan["cases"])
    if len({(c["panel"], c["domain"], c["id"]) for c in cases}) != len(cases) or any(
        len(c["request"]["token_ids"]) + max(64, c["request"]["max_new_tokens"]) > 1024
        for c in cases
    ):
        raise ValueError("duplicate or overlength frozen request")
    args.output.mkdir()
    os.environ.update(
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_GRAPH_THIRD_HEAD="fp8_r512",
    )
    os.environ.pop("AX_TENDEM_BOUNDED_QSA", None)
    for lane in ("direct",) if args.direct_only else ("ranked", "direct"):
        for rep in (0, 1):
            panel.run(
                args,
                f"{lane}-{rep}-stable",
                cases,
                measurement=partial(measure, rep=rep),
            )


if __name__ == "__main__":
    main()
