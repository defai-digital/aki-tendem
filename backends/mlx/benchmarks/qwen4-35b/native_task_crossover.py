"""Compare native, compatible, public and direct decoding on new graded requests."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from calibrate import CONFIG
from calibrate import PARENT as PUBLIC
from compact_handoff import counts
from compact_mtp import HERE, digest, requests, validate_target
from compact_pair import aggregate, plan, validate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import DISK
from compact_workflow import grade, prepare
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from mtp_mixed_experts import DOWN8
from native_pair import invoke, write
from original512_affine4 import Q4

PANEL = "c60d90cf9734bbd51b4ae5f8fb9f527083a56ecadbf840febbb051d999d2d264"


def validate_comparators(public, tendem):
    for path, cfg, weight in (
        (public, CONFIG, PUBLIC),
        (tendem, AFFINE_CONFIG, RELEASE_ARTIFACT["weights"]),
    ):
        if (
            digest(path / "config.json") != cfg
            or digest(path / "model.safetensors") != weight
        ):
            raise ValueError("unexpected DFlash2 comparator")


def run(engine, compatible_engine, target, four, down, public, tendem, output):
    validate_target(target)
    source = HERE / "native-task-crossover.json"
    if (
        digest(source) != PANEL
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
        or digest(down / "mtp.safetensors") != DOWN8
    ):
        raise ValueError("unexpected panel or native checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = json.loads(source.read_bytes())
    seen = {tuple(c["request"]["token_ids"]) for c in prepare(tokenizer)}
    seen.update(tuple(c["request"]["token_ids"]) for c in plan())
    holdout = json.loads((HERE / "multilingual-holdout.json").read_bytes())
    seen.update(tuple(c["request"]["token_ids"]) for c in holdout["cases"])
    for split in ("train", "validation"):
        for mixed in (False, True):
            seen.update(
                tuple(c["token_ids"]) for c in requests(split, mixed_train=mixed)
            )
    if len({c["id"] for c in cases}) != 12 or Counter(c["domain"] for c in cases) != {
        "code": 4,
        "tools": 4,
        "multilingual": 4,
    }:
        raise ValueError("unexpected crossover task mix")
    for c in cases:
        ids = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": c["prompt"]
                    + "\nReturn only valid JSON without Markdown or explanations.",
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if not ids or len(ids) + 64 > 512 or tuple(ids) in seen:
            raise ValueError("invalid or overlapping crossover prompt")
        seen.add(tuple(ids))
        c["request"] = {"token_ids": list(ids), "max_new_tokens": 64}
        c["panel"] = "fresh"
    args = {
        "direct": ["direct"],
        "public": ["public", public],
        Q4: [Q4, four],
        "tendem": ["tendem", tendem],
        "mixed-down8": ["mixed-down8", down],
    }
    measure_tasks(
        engine,
        compatible_engine,
        target,
        cases,
        tokenizer,
        args,
        "mixed-down8",
        PANEL,
        output,
    )


def measure_tasks(
    engine,
    compatible_engine,
    target,
    cases,
    tokenizer,
    args,
    candidate,
    panel_digest,
    output,
    *,
    additional_native=(),
    grader=grade,
):
    if next(iter(args), None) != "direct":
        raise ValueError("first crossover route must supply the direct reference")
    native_routes = (Q4, candidate, *additional_native)
    validate_comparators(args["public"][1], args["tendem"][1])
    arms = {arm: [] for arm in args}
    perm = list(range(len(cases)))
    random.Random(1712).shuffle(perm)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", cases)
    for index, arm in enumerate((*args, *reversed(args))):
        order = perm if index < len(args) else perm[::-1]
        native = arm in native_routes
        binary = compatible_engine if arm in ("tendem", "public") else engine
        warm, *rows = invoke(
            binary,
            target,
            args[arm],
            [
                dict(cases[0]["request"], max_new_tokens=2),
                *[cases[i]["request"] for i in order],
            ],
            native,
        )
        rows = [row for _, row in sorted(zip(order, rows, strict=True))]
        validate(warm, DISK if native else arm, 2)
        baseline = arms["direct"][0] if arms["direct"] else rows
        if warm["token_ids"] != baseline[0]["token_ids"][:2]:
            raise ValueError(f"warmup output differs on {arm}")
        for i, row in enumerate(rows):
            validate(
                row, DISK if native else arm, cases[i]["request"]["max_new_tokens"]
            )
            if (native or arm == "direct") and row["token_ids"] != baseline[i][
                "token_ids"
            ]:
                raise ValueError(f"direct token mismatch on {arm}, {cases[i]['id']}")
            if arms[arm]:
                previous = arms[arm][0][i]
                if row["token_ids"] != previous["token_ids"] or (
                    native and counts(row) != counts(previous)
                ):
                    raise ValueError(
                        f"repeated launch differs on {arm}, {cases[i]['id']}"
                    )
        arms[arm].append(rows)
        write(output / f"{index}-{arm}.json", rows)
        print(index, arm, flush=True)
    metrics = aggregate(
        cases,
        arms,
        [(arm, ref) for arm in native_routes for ref in ("direct", "public", "tendem")]
        + [(arm, Q4) for arm in (candidate, *additional_native)],
    )
    grades = {
        arm: [
            [
                grader(tokenizer.decode(r["token_ids"]), c["expected"])
                for r, c in zip(rows, cases, strict=True)
            ]
            for rows in batches
        ]
        for arm, batches in arms.items()
    }
    write(
        output / "summary.json",
        {
            "panel_sha256": panel_digest,
            "engine": digest(engine),
            "compatible_engine": digest(compatible_engine),
            "metrics": metrics,
            "grades": grades,
            "raw_sha256": {f.name: digest(f) for f in sorted(output.glob("*.json"))},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "compatible-engine",
        "target",
        "four",
        "down",
        "public",
        "tendem",
        "output",
    ):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
