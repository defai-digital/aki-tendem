"""Test a bounded initial draft history while the verifier processes the entire prompt."""

import argparse
import json
from pathlib import Path

from compact_buffered_tail import cases as tail_cases
from compact_context import PLAN
from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_pair import validate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import DISK, archived
from native_pair import invoke, write
from original512_affine4 import Q4
from original512_prepacked import measure

SUFFIX = "native-suffix64"


def check_edges(engine, target, four):
    natural = tail_cases()[-1][1]
    end = invoke(engine, target, ["direct"], [natural], False)[0]["token_ids"]
    if not 0 < len(end) < natural["max_new_tokens"]:
        raise ValueError("expected naturally stopped output")
    requests = [
        {"token_ids": [42] * n, "max_new_tokens": cap}
        for n in (1, 64, 65, 66, 129)
        for cap in (1, 2, 4)
    ]
    requests += [
        {"token_ids": natural["token_ids"] + end[:-1], "max_new_tokens": 2},
        {"token_ids": natural["token_ids"] + end, "max_new_tokens": 4},
    ]
    direct = invoke(engine, target, ["direct"], requests, False)
    full = invoke(engine, target, [Q4, four], requests, True)
    suffix = invoke(engine, target, [SUFFIX, four], requests, True)
    if [r["token_ids"] for r in direct[-2:]] != [end[-1:], []]:
        raise ValueError("expected last-slot and first-slot EOS")
    result = []
    for req, ref, old, new in zip(requests, direct, full, suffix, strict=True):
        ids = ref["token_ids"]
        for row in (old, new):
            validate(row, DISK, req["max_new_tokens"])
            if row["token_ids"] != ids:
                raise ValueError("boundary output mismatch")
        skipped = (
            max(0, len(req["token_ids"]) - 65)
            if ids and req["max_new_tokens"] > 2
            else 0
        )
        if new["stats"]["omitted_prompt_rows"] != skipped or (
            skipped == 0 and counts(new) != counts(old)
        ):
            raise ValueError("unexpected suffix boundary schedule")
        if req["max_new_tokens"] <= 2 and new["stats"]["proposed"]:
            raise ValueError("drafted on a terminal-only budget")
        result.append(
            {
                "input_tokens": len(req["token_ids"]),
                "cap": req["max_new_tokens"],
                "ids": ids,
                "skipped": skipped,
                "counters": counts(new),
            }
        )
    return result


def run(engine, target, four, retrieval, fresh, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected native MTP checkpoint")
    cases = archived(retrieval, PLAN)
    old = json.loads((HERE / "native512-context-results.json").read_bytes())["launches"]
    ref = [{"token_ids": v} for v in old["0-direct.json"]["token_ids"]]
    historical_rounds = old["1-original512-affine4.json"]["rounds"].copy()
    keys = json.loads((HERE / "native-precision-results.json").read_bytes())["fresh"][
        "raw_sha256"
    ]
    cases.extend(archived(fresh / "plan.json", keys["plan.json"]))
    ref.extend(archived(fresh / "0-direct.json", keys["0-direct.json"]))
    historical_rounds.extend(
        r["stats"]["rounds"]
        for r in archived(fresh / f"2-{Q4}.json", keys[f"2-{Q4}.json"])
    )
    commands = {"direct": ["direct"], Q4: [Q4, four], SUFFIX: [SUFFIX, four]}
    measure(
        engine,
        target,
        cases,
        ref,
        None,
        tuple(commands),
        commands,
        [(SUFFIX, Q4), (SUFFIX, "direct")],
        output,
    )
    summary = json.loads((output / "summary.json").read_bytes())
    checked = {}
    for filename, sha in summary["raw_sha256"].items():
        if filename == "plan.json" or "direct" in filename:
            continue
        arm = filename.split("-", 1)[1][:-5]
        batch = archived(output / filename, sha)
        values = []
        for case, row, old_rounds in zip(cases, batch, historical_rounds, strict=True):
            stats = row["stats"]
            if arm == Q4:
                if "omitted_prompt_rows" in stats or stats["rounds"] != old_rounds:
                    raise ValueError("full-history reference differs")
            else:
                skipped = max(0, len(case["request"]["token_ids"]) - 65)
                if stats["omitted_prompt_rows"] != skipped:
                    raise ValueError("unexpected initial draft history length")
                if not skipped and stats["rounds"] != old_rounds:
                    raise ValueError(
                        "untruncated request changed its verifier schedule"
                    )
            values.append([*counts(row), stats.get("omitted_prompt_rows", 0)])
        checked[filename] = values
    write(output / "counts.json", checked)
    write(output / "edges.json", check_edges(engine, target, four))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "four", "retrieval", "fresh", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
