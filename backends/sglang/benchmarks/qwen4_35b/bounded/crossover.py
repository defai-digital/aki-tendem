"""Run the same two draft heads on four independently launched targets in ABBA order."""

import argparse
import json
import os
import random
import sys
from collections import Counter
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel


def measure(base, cases, control, log, launch):
    header = log.read_text()
    bounded = os.environ.get("AX_TENDEM_BOUNDED_QSA") == "1"
    if bounded != ("TENDEM_BOUNDED_QSA 1" in header):
        raise ValueError("unexpected bounded QSA startup marker")
    rows = []
    selector = control.open("r+b", buffering=0) if control else None

    def request(case, lane, mode):
        if selector:
            selector.seek(0)
            selector.write(bytes([lane, 255]))
        fixed = mode == "fixed64"
        row = panel.generate(base, case, 64 if fixed else None, ignore_eos=fixed)
        if fixed and len(row["token_ids"]) != 64:
            raise ValueError("fixed length mismatch")
        if selector:
            selector.seek(1)
            if selector.read(1) != bytes([lane]):
                raise ValueError("draft graph replay mismatch")
        return dict(
            row,
            panel=case["panel"],
            arm=("stock", "ranked")[lane] if selector else "direct",
            mode=mode,
        )

    try:
        seen = set()
        for case in cases:
            shape = len(case["request"]["token_ids"])
            if shape not in seen:
                for lane in (0, 1) if selector else (0,):
                    request(case, lane, "fixed64")
                seen.add(shape)
        order = list(range(len(cases)))
        random.Random(1053 + launch).shuffle(order)
        for i in order:
            modes = ["natural", "fixed64"]
            if (i + launch) % 2:
                modes.reverse()
            for mode in modes:
                lanes = [0, 1] if selector else [0]
                if (i + launch + (mode == "natural")) % 2:
                    lanes.reverse()
                for lane in lanes:
                    rows.append(request(cases[i], lane, mode))
    finally:
        if selector:
            selector.close()
    if control and any(f"TENDEM_REPLAY {i}" not in log.read_text() for i in (0, 1)):
        raise ValueError("missing serving readout marker")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "paired-shortlist", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plans", type=Path, nargs=2, required=True)
    parser.add_argument("--port", type=int, default=31465)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    panel.validate_artifacts(args)
    cases = []
    for path in args.plans:
        plan = json.loads(path.read_text())
        if plan["tokenizer_sha256"] != panel.digest(
            args.target / "tokenizer-compat/tokenizer.json"
        ):
            raise ValueError("tokenizer differs from frozen request IDs")
        cases.extend(dict(c, panel=path.stem) for c in plan["cases"])
    keys = Counter((c["panel"], c["domain"], c["id"]) for c in cases)
    if set(keys.values()) != {1} or any(
        len(c["request"]["token_ids"]) + max(64, c["request"]["max_new_tokens"]) > 1024
        for c in cases
    ):
        raise ValueError("duplicate identity or request outside the context limit")
    for i, target in enumerate(
        ("plain", "bounded", "bounded", "plain", "plain", "bounded")
    ):
        lane = "ranked" if i < 4 else "direct"
        label = f"{lane}-{i}-{target}"
        if (args.output / f"{label}.json").exists():
            raise FileExistsError(label)
        os.environ.pop("AX_TENDEM_BOUNDED_QSA", None)
        if target == "bounded":
            os.environ["AX_TENDEM_BOUNDED_QSA"] = "1"
        panel.run(args, label, cases, measurement=partial(measure, launch=i))
        print(label, flush=True)


if __name__ == "__main__":
    main()
