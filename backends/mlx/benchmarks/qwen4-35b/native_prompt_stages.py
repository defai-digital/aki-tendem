"""Attribute time spent before the first verification on the frozen retrieval inputs."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from compact_context import PLAN
from compact_handoff import counts
from compact_mtp import digest, serving_env, validate_target
from compact_pair import validate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import DISK, archived
from native_pair import write
from native_suffix64 import Q4, SUFFIX


def run(engine, target, four, retrieval, serving, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected weights")
    cases = archived(retrieval, PLAN)
    timed = json.loads((serving / "summary.json").read_bytes())
    reference = {}
    for index, arm in ((1, Q4), (2, SUFFIX)):
        name = f"{index}-{arm}.json"
        plan = archived(serving / "plan.json", timed["raw_sha256"]["plan.json"])
        if plan[: len(cases)] != cases:
            raise ValueError("profile and uninstrumented request sets differ")
        reference[arm] = archived(serving / name, timed["raw_sha256"][name])[
            : len(cases)
        ]
    env = serving_env()
    env["AX_FLASH_NEXT_MTP_VERIFIER"] = "batched"
    launches = []
    for i, arm in enumerate((Q4, SUFFIX, SUFFIX, Q4)):
        order = list(range(len(cases)))
        if i >= 2:
            order.reverse()
        warm = dict(cases[0]["request"], max_new_tokens=4)
        requests = [warm, *[cases[j]["request"] for j in order]]
        proc = subprocess.run(
            [engine, target, arm, four],
            env=env,
            input=json.dumps(requests),
            text=True,
            capture_output=True,
            check=False,
            timeout=300,
        )
        if proc.returncode:
            raise ValueError(proc.stderr[-1200:])
        rows = [json.loads(line) for line in proc.stdout.splitlines()]
        stages = [
            list(map(int, match))
            for match in re.findall(
                r"^mtp_prompt_stages (\d+) (\d+) (\d+) (\d+)$",
                proc.stderr,
                re.MULTILINE,
            )
        ]
        if (
            len(rows) != len(requests)
            or len(stages) != len(rows)
            or rows[0]["token_ids"] != reference[arm][0]["token_ids"][:4]
        ):
            raise ValueError("missing stage records or wrong warmup")
        raw = {}
        for j, row, (length, prefill, draft, skipped) in zip(
            order, rows[1:], stages[1:], strict=True
        ):
            case = cases[j]
            validate(row, DISK, case["request"]["max_new_tokens"])
            elapsed = row["elapsed_ns"]
            expected = reference[arm][j]
            if (
                length != len(case["request"]["token_ids"])
                or min(prefill, draft) <= 0
                or prefill + draft > elapsed
                or skipped != (max(0, length - 65) if arm == SUFFIX else 0)
                or row["token_ids"] != expected["token_ids"]
                or counts(row) != counts(expected)
            ):
                raise ValueError(f"bad stage record for {arm} {case['id']}")
            raw[case["id"]] = {
                "elapsed_ns": elapsed,
                "target_to_first_token_ns": prefill,
                "draft_prompt_ns": draft,
                "omitted_prompt_rows": skipped,
            }
        launches.append({"arm": arm, "requests": raw})
    write(
        output,
        {
            "engine": digest(engine),
            "weights": ORIGINAL_PACKED_Q4,
            "plan": PLAN,
            "launches": launches,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "four", "retrieval", "serving", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
