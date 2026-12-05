"""Measure how the output budget changes native MTP performance at fixed input."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from native_pair import write
from native_suffix_retrieval import PLAN, Q4
from original512_prepacked import measure


def cases_and_prefixes(reference):
    evidence = json.loads((HERE / "native-prompt-history-results.json").read_bytes())
    saved = evidence["six-records"]["raw_sha256"]
    inputs = archived(reference / "plan.json", PLAN)
    original = archived(reference / "0-direct.json", saved["0-direct.json"])
    # Every original answer stopped naturally. Caps below 43 isolate truncated generation.
    if len(inputs) != 9 or [len(r["token_ids"]) for r in original] != [48, 53, 43] * 3:
        raise ValueError("unexpected reference lengths for this plan")
    cases, expected = [], []
    for cap in (4, 12, 24, 96):
        for task, row in zip(inputs, original, strict=True):
            cases.append(
                dict(
                    task,
                    id=f"{task['id']}-cap{cap}",
                    panel=f"cap-{cap}",
                    request=dict(task["request"], max_new_tokens=cap),
                )
            )
            expected.append({"token_ids": row["token_ids"][:cap]})
    return cases, expected


def run(engine, target, four, reference, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected native checkpoint")
    cases, expected = cases_and_prefixes(reference)
    commands = {"direct": ["direct"], Q4: [Q4, four]}
    measure(
        engine,
        target,
        cases,
        expected,
        None,
        tuple(commands),
        commands,
        [(Q4, "direct")],
        output,
    )
    summarize(output, cases, expected)


def summarize(output, cases, expected):
    result = json.loads((output / "summary.json").read_bytes())
    if result["launch_order"] != ["direct", Q4, Q4, "direct"]:
        raise ValueError("missing or unexpected launch")
    if archived(output / "plan.json", result["raw_sha256"]["plan.json"]) != cases:
        raise ValueError("measured plan differs")
    raw = {}
    for index, arm in enumerate(result["launch_order"]):
        name = f"{index}-{arm}.json"
        rows = archived(output / name, result["raw_sha256"][name])
        observations = []
        for case, row, ref in zip(cases, rows, expected, strict=True):
            if row["token_ids"] != ref["token_ids"]:
                raise ValueError(f"prefix mismatch on {case['id']}")
            entry = {
                "id": case["id"],
                "tokens": len(row["token_ids"]),
                "elapsed_ns": row["elapsed_ns"],
            }
            if arm == Q4:
                entry.update(
                    {k: row["stats"][k] for k in ("rounds", "proposed", "accepted")}
                )
                if entry["proposed"] == 0:
                    raise ValueError(f"native route did not draft on {case['id']}")
            observations.append(entry)
        raw[name] = observations
    write(
        output / "budget-results.json",
        {
            "plan_sha256": PLAN,
            "weights_sha256": ORIGINAL_PACKED_Q4,
            "summary": result,
            "requests": raw,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "four", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
