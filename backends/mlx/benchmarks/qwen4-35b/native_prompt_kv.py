"""Check prompt cache values and measure the released affine4 MTP with cache-only priming."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from compact_context import PLAN
from compact_handoff import counts
from compact_mtp import HERE, digest, serving_env, validate_target
from compact_pair import validate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import DISK, archived
from native_pair import write
from original512_affine4 import Q4
from original512_prepacked import measure


def boundary_checks(baseline, audit, target, four):
    # Two prompt tokens yield one KV row, keeping the fused one-row fallback.
    prompts = [
        {"token_ids": [42] * n, "max_new_tokens": 4} for n in (1, 2, 3, 4, 5, 6, 17, 65)
    ]
    env = serving_env()
    env["AX_FLASH_NEXT_MTP_VERIFIER"] = "batched"
    result = {}
    for sparse in (False, True):
        if sparse:
            env["AX_MLX_FLASH_NEXT_QSA_DENSE_SHORT_CONTEXT"] = "0"
        runs = []
        for binary in (baseline, audit):
            p = subprocess.run(
                [binary, target, Q4, four],
                input=json.dumps(prompts),
                text=True,
                capture_output=True,
                env=env,
                timeout=300,
                check=False,
            )
            if p.returncode:
                raise ValueError(p.stderr[-1500:])
            rows = [json.loads(line) for line in p.stdout.splitlines()]
            for row, req in zip(rows, prompts, strict=True):
                validate(row, DISK, req["max_new_tokens"])
            runs.append([(r["token_ids"], counts(r)) for r in rows])
        markers = [
            (int(n), int(m))
            for n, m in re.findall(
                r"^prompt_cache_equal rows=(\d+) arrays=(\d+)$", p.stderr, re.MULTILINE
            )
        ]
        if runs[0] != runs[1] or [n for n, _ in markers] != [2, 3, 4, 5, 16, 64]:
            raise ValueError("cache boundary or serving parity check failed")
        if [m for n, m in markers] != [
            4 if sparse and n >= 4 else 3 for n, _ in markers
        ]:
            raise ValueError("unexpected number of index cache arrays")
        result["forced_sparse" if sparse else "shipped_dense"] = {
            "rows_and_arrays": markers,
            "streams_and_counters": runs[0],
        }
    return result


def run(engine, baseline, audit, target, four, retrieval, fresh, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("expected the full-width native affine4 checkpoint")
    report = json.loads((HERE / "native512-context-results.json").read_bytes())
    if len({digest(binary) for binary in (baseline, engine, audit)}) != 3:
        raise ValueError("expected distinct control, candidate and audit executables")
    cases = archived(retrieval, PLAN)
    refs = report["launches"]["1-original512-affine4.json"]
    direct = [{"token_ids": ids} for ids in refs["token_ids"]]
    rounds = list(refs["rounds"])
    checks = json.loads((HERE / "native-precision-results.json").read_bytes())["fresh"][
        "raw_sha256"
    ]
    cases.extend(archived(fresh / "plan.json", checks["plan.json"]))
    fresh_control = archived(fresh / f"2-{Q4}.json", checks[f"2-{Q4}.json"])
    direct.extend(archived(fresh / "0-direct.json", checks["0-direct.json"]))
    rounds.extend(r["stats"]["rounds"] for r in fresh_control)
    env = serving_env()
    env["AX_FLASH_NEXT_MTP_VERIFIER"] = "batched"
    args = [audit, target, Q4, four]
    proc = subprocess.run(
        args,
        input=json.dumps([c["request"] for c in cases]),
        env=env,
        text=True,
        capture_output=True,
        timeout=600,
        check=False,
    )
    if proc.returncode:
        raise ValueError(proc.stderr[-1500:])
    audit_rows = [json.loads(line) for line in proc.stdout.splitlines()]
    markers = [
        (int(n), int(m))
        for n, m in re.findall(
            r"^prompt_cache_equal rows=(\d+) arrays=(\d+)$", proc.stderr, re.MULTILINE
        )
    ]
    if [n for n, _ in markers] != [
        len(c["request"]["token_ids"]) - 1 for c in cases
    ] or any(m < 3 for _, m in markers):
        raise ValueError("missing per-request cache comparison")
    for i, (row, case, ref, expected_rounds) in enumerate(
        zip(audit_rows, cases, direct, rounds, strict=True)
    ):
        validate(row, DISK, case["request"]["max_new_tokens"])
        if (
            row["token_ids"] != ref["token_ids"]
            or row["stats"]["rounds"] != expected_rounds
        ):
            raise ValueError(
                f"audited native stream or schedule differs on {case['id']}"
            )
        if i >= len(refs["rounds"]) and counts(row) != counts(
            fresh_control[i - len(refs["rounds"])]
        ):
            raise ValueError(f"graded schedule differs on {case['id']}")
    candidate = "prompt-kv"
    measure(
        engine,
        target,
        cases,
        direct,
        None,
        (Q4, candidate),
        {Q4: [Q4, four], candidate: [Q4, four]},
        [(candidate, Q4)],
        output,
        candidates={Q4: baseline},
        counts_by_arm={Q4: audit_rows, candidate: audit_rows},
    )
    write(
        output / "audit.json",
        {
            "binary": digest(audit),
            "cases": [c["id"] for c in cases],
            "prompt_cache_rows_and_arrays": markers,
            "verified_token_count": sum(len(r["token_ids"]) for r in audit_rows),
            "counters": [counts(r) for r in audit_rows],
        },
    )

    write(output / "boundaries.json", boundary_checks(baseline, audit, target, four))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "baseline",
        "audit",
        "target",
        "four",
        "retrieval",
        "fresh",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
