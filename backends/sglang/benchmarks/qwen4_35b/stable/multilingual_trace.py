"""Collect untimed natural rounds and matched-prefix probes from the stable CUDA graph."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable.compare_drafters import check_draft_load, check_quantized_artifacts, panel


def cases_for_trace(args, evidence):
    direct_file = args.direct / "direct-0-stable.json"
    if panel.digest(direct_file) != evidence["direct_control_sha256"][direct_file.stem]:
        raise ValueError("direct reference differs from the second-host experiment")
    direct = {
        (r["panel"], r["id"]): r["token_ids"]
        for r in json.loads(direct_file.read_text())
        if r["domain"] == "multilingual" and r["mode"] == "natural"
    }
    cases = []
    for path in args.plans:
        if panel.digest(path) != evidence["plans"][path.stem]:
            raise ValueError("unexpected prompt plan")
        plan = json.loads(path.read_text())
        if (
            panel.digest(args.target / "tokenizer-compat/tokenizer.json")
            != plan["tokenizer_sha256"]
        ):
            raise ValueError("unexpected tokenizer")
        for c in plan["cases"]:
            if c["domain"] != "multilingual":
                continue
            request = c["request"]
            key = (path.stem, c["id"])
            reference = direct.pop(key)
            cases.append((*key, -1, request["token_ids"], request["max_new_tokens"]))
            for offset in range(0, min(48, len(reference) - 1), 4):
                cases.append(
                    (*key, offset, request["token_ids"] + reference[:offset], 2)
                )
    if direct or not cases:
        raise ValueError("unpaired direct references")
    return cases


def collect(base, cases, control, log, *, lane):
    check_draft_load(log, lane=lane, quantized=True)
    records = []
    for index, (name, idx, offset, tokens, cap) in enumerate(cases):
        rid = f"tendemtrace-{index}"
        response = json.loads(
            panel.query(
                base,
                "/generate",
                {
                    "rid": rid,
                    "input_ids": tokens,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": cap,
                        "ignore_eos": offset >= 0,
                    },
                },
            )
        )
        ids, meta = response["output_ids"], response["meta_info"]
        if meta["id"] != rid or not ids or len(ids) != meta["completion_tokens"]:
            raise ValueError("unexpected trace response")
        records.append(
            {
                "rid": rid,
                "panel": name,
                "id": idx,
                "offset": offset,
                "output": ids,
                "rounds": meta["spec_verify_ct"],
                "histogram": meta["spec_correct_drafts_histogram"],
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "quantized", "direct", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plans", type=Path, nargs=2, required=True)
    parser.add_argument("--port", type=int, default=31465)
    args = parser.parse_args()
    panel.validate_artifacts(args)
    check_quantized_artifacts(args.quantized)
    evidence = json.loads(
        Path(__file__).with_name("combined-host-results.json").read_text()
    )
    cases = cases_for_trace(args, evidence)
    args.output.mkdir()
    args.paired_shortlist = None
    for key in (
        "AX_TENDEM_BOUNDED_QSA",
        "TENDEM_DRAFT_CALIB",
        "TENDEM_DRAFT_QUANT",
        "TENDEM_DRAFT_CHECK_QWEN35",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    for lane in ("stock", "ranked"):
        if lane == "ranked":
            args.parent = args.quantized
            os.environ.update(TENDEM_DRAFT_QUANT="1", TENDEM_DRAFT_CHECK_QWEN35="1")
        panel.run(
            args,
            lane,
            cases,
            measurement=partial(collect, lane=lane),
            fp8_nomination=lane == "ranked",
        )


if __name__ == "__main__":
    main()
