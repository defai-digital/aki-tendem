"""Replay the first CUDA native-MTP disagreements on identical prompt token IDs."""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.evolution_panel import PLAN
from stable.native_mtp import check_models

LANES = ("mtp-1", "direct-0", "mtp-2", "mtp-4")


def streams(directory, label, length):
    rows = json.loads((directory / f"{label}.json").read_bytes())
    result = {}
    for row in rows:
        key = row["domain"], row["id"]
        if (
            key in result
            or len(row["token_ids"]) != length
            or row["meta"]["completion_tokens"] != length
        ):
            raise ValueError("missing tokens or duplicate request")
        if (row["meta"].get("spec_verify_ct", 0) > 0) != label.startswith("mtp-"):
            raise ValueError("unexpected verification counter")
        result[key] = row["token_ids"]
    return result


def first_disagreements(directory, cases):
    reference = streams(directory, "direct-0", 64)
    if reference.keys() != {(c["domain"], c["id"]) for c in cases}:
        raise ValueError("missing direct control")
    offsets = defaultdict(set)
    for label in LANES:
        if label == "direct-0":
            continue
        candidate = streams(directory, label, 64)
        if candidate.keys() != reference.keys():
            raise ValueError("incomplete MTP launch")
        for key, ids in reference.items():
            for i, (left, right) in enumerate(zip(ids, candidate[key], strict=True)):
                if left != right:
                    offsets[key].add(i)
                    break
    probes = []
    for case in cases:
        key = case["domain"], case["id"]
        for offset in sorted(offsets[key]):
            for before in (0, 1):
                at = offset - before
                if at >= 0:
                    probes.append(
                        {
                            "domain": key[0],
                            "id": json.dumps([*key, offset, before]),
                            "request": {
                                "token_ids": case["request"]["token_ids"]
                                + reference[key][:at],
                                "max_new_tokens": 4,
                            },
                        }
                    )
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--initial", type=Path, help="use this 64-token audit to replay disagreements"
    )
    parser.add_argument("--port", type=int, default=31465)
    args = parser.parse_args()
    panel.validate_target(args.target)
    plan = json.loads(args.plan.read_bytes())
    if panel.digest(args.plan) != PLAN or plan["tokenizer_sha256"] != panel.digest(
        args.target / "tokenizer-compat/tokenizer.json"
    ):
        raise ValueError("unexpected frozen requests")
    cases = plan["cases"]
    cap = 64
    if args.initial:
        cases = first_disagreements(args.initial, cases)
        cap = 4
    args.paired_shortlist = None
    args.output.mkdir()
    for flag in (
        "TENDEM_DRAFT_CALIB",
        "TENDEM_DRAFT_QUANT",
        "TENDEM_DRAFT_CHECK_QWEN35",
        "AX_TENDEM_BOUNDED_QSA",
    ):
        os.environ.pop(flag, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    for label in ("direct-0", "mtp-1", "mtp-2", "mtp-4") if args.initial else LANES:
        route, steps = label.split("-")
        args.mtp_steps = int(steps)

        def measure(base, requests, control, log, route=route):
            check_models(log.read_text(), route)
            return [
                panel.generate(base, case, cap, ignore_eos=True) for case in requests
            ]

        panel.run(args, label, cases, measurement=measure)
        if len(streams(args.output, label, cap)) != len(cases):
            raise ValueError("incomplete native MTP audit")


if __name__ == "__main__":
    main()
