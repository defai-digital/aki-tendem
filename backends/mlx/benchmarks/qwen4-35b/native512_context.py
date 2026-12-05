"""Compare the released native Qwen affine4 MTP and direct on frozen retrieval tasks."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from compact_context import PLAN, make_case
from compact_mtp import HERE, digest, validate_target
from compact_pair import stream_digest, validate
from compact_prepack import ORIGINAL_PACKED_Q4
from native_pair import invoke, write
from original512_affine4 import Q4
from original512_prepacked import measure
from transformers import AutoTokenizer


def run(engine, target, four, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("expected released 512-channel affine4 checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = [
        make_case(tokenizer, domain, n)
        for n in (384, 896, 1920)
        for domain in ("code", "tools", "zh")
    ]
    encoded = (json.dumps(cases, indent=2, ensure_ascii=False) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != PLAN or any(
        c["request"]["max_new_tokens"] != 32
        or len(c["request"]["token_ids"]) + 32 > 2048
        for c in cases
    ):
        raise ValueError("retrieval plan differs from the original probe")

    measure(
        engine,
        target,
        cases,
        None,
        None,
        ("direct", Q4),
        {"direct": ["direct"], Q4: [Q4, four]},
        [(Q4, "direct")],
        output,
    )
    summarize(engine, target, four, tokenizer, cases, output)


def summarize(engine, target, four, tokenizer, cases, output):
    # A research binary with a different context bound must not label its run as this trial.
    try:
        invoke(
            engine,
            target,
            ["direct"],
            [{"token_ids": [1] * 2048, "max_new_tokens": 1}],
            False,
        )
    except RuntimeError as exc:
        if "at most 2048 total tokens" not in str(exc):
            raise
    else:
        raise ValueError("benchmark admitted 2049 total tokens")
    edge = {"token_ids": [1] * 2047, "max_new_tokens": 1}
    accepted = {}
    for arm, args in (("direct", ["direct"]), (Q4, [Q4, four])):
        (row,) = invoke(engine, target, args, [edge], arm != "direct")
        validate(row, arm, 1)
        accepted[arm] = row["token_ids"]
    if accepted[Q4] != accepted["direct"]:
        raise ValueError("native and direct disagree at the 2048-token boundary")
    before = json.loads((HERE / "compact-context-results.json").read_bytes())
    summary = json.loads((output / "summary.json").read_bytes())
    order = ["direct", Q4, Q4, "direct"]
    expected_files = {"plan.json", *(f"{i}-{arm}.json" for i, arm in enumerate(order))}
    if summary["launch_order"] != order or set(summary["raw_sha256"]) != expected_files:
        raise ValueError("missing or unexpected retrieval launch")
    launches = {}
    for name, hash_value in summary["raw_sha256"].items():
        path = output / name
        if digest(path) != hash_value:
            raise ValueError(f"launch changed: {name}")
        if name == "plan.json":
            continue
        rows = json.loads(path.read_bytes())
        if name.endswith(f"-{Q4}.json") and not any(
            row["stats"]["proposed"] > 0 for row in rows
        ):
            raise ValueError(f"no native proposals in {name}")
        tokens = [row["token_ids"] for row in rows]
        if stream_digest(tokens) != before["direct_stream_sha256"]:
            raise ValueError(f"historical direct stream differs on {name}")
        answers = [
            tokenizer.decode(ids).strip() == case["expected"]
            for ids, case in zip(tokens, cases, strict=True)
        ]
        if answers != before["exact_answer"]["0-direct.json"]:
            raise ValueError("retrieval grades changed")
        launches[name] = {
            "correct": answers,
            "elapsed_ns": [r["elapsed_ns"] for r in rows],
            "token_ids": tokens,
            "rounds": [r["stats"]["rounds"] if r["stats"] else None for r in rows],
        }
    write(
        output / "retrieval.json",
        {
            "device": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "rejected_total_tokens": 2049,
            "accepted_2048_total_token_ids": accepted,
            "plan_sha256": PLAN,
            "weights_sha256": ORIGINAL_PACKED_Q4,
            "engine_sha256": digest(engine),
            "case_ids": [c["id"] for c in cases],
            "input_lengths": [len(c["request"]["token_ids"]) for c in cases],
            "launches": launches,
            "panels": {
                k: {arm: v["tokens_per_second"] for arm, v in panel["arms"].items()}
                for k, panel in summary["panels"].items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "four", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
