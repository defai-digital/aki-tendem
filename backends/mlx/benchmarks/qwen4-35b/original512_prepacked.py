"""Time the original Qwen MTP and fitted compact MTP with identical expert precision."""

import argparse
import json
import random
import re
import subprocess
from pathlib import Path

from compact_anchor_dispatch import REFERENCES
from compact_handoff import counts
from compact_mtp import HERE, digest, serving_env, validate_target
from compact_pair import aggregate, validate
from compact_prepack import DISK_WEIGHT, ORIGINAL_PACKED
from compact_prepacked_study import DISK, archived
from native_pair import write

ORIGINAL = "original512-prepacked"
ARMS = ("direct", DISK, ORIGINAL)


def in_multilingual_split(case_id, confirmation):
    _, topic, language = case_id.split("-")
    offset = (int(topic) - int(language)) % 4
    return offset in (2, 3) if confirmation else offset == 1


def cases_and_references(workflow, multilingual, confirmation):
    cases, direct, control = [], [], []
    if not confirmation:
        wh = json.loads((HERE / "compact-workflow-results.json").read_bytes())["ranks"][
            "workflow_sha256"
        ]
        cases = archived(workflow / "plan.json", wh["plan.json"])
        direct = archived(workflow / "00-direct.json", wh["00-direct.json"])
        control = archived(workflow / "02-control.json", wh["02-control.json"])
    protocol, ref, filename, native = REFERENCES["long"]
    for c, row, old in zip(
        archived(multilingual / "protocol.json", protocol)["plan"],
        archived(multilingual / "0-direct.json", ref),
        archived(multilingual / filename, native),
        strict=True,
    ):
        if in_multilingual_split(c["id"], confirmation):
            cases.append(dict(c, panel="multilingual", domain=c["id"].split("-")[1]))
            direct.append(row)
            control.append(old)
    return cases, direct, control


def run(
    engine, target, fitted, original, workflow, multilingual, output, confirmation=False
):
    validate_target(target)
    if (
        digest(fitted / "mtp.safetensors") != DISK_WEIGHT
        or digest(original / "mtp.safetensors") != ORIGINAL_PACKED
    ):
        raise ValueError("unexpected packed weights")
    cases, direct, control = cases_and_references(workflow, multilingual, confirmation)
    routes = ("direct", ORIGINAL, DISK) if confirmation else ARMS
    commands = {
        "direct": ["direct"],
        DISK: [DISK, fitted],
        ORIGINAL: [ORIGINAL, original],
    }
    measure(
        engine,
        target,
        cases,
        direct,
        control,
        routes,
        commands,
        [(ORIGINAL, DISK), (ORIGINAL, "direct")],
        output,
    )


def measure(
    engine,
    target,
    cases,
    direct,
    control,
    routes,
    commands,
    comparisons,
    output,
    *,
    candidates=None,
    same_counts=(DISK,),
    counts_by_arm=None,
):
    expected = dict.fromkeys(same_counts, control) if control is not None else {}
    if counts_by_arm is not None:
        expected.update(counts_by_arm)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", cases)
    arms = {a: [] for a in routes}
    peaks = {a: [] for a in routes}
    footprints = {a: [] for a in routes}
    order = list(range(len(cases)))
    random.Random(512).shuffle(order)
    for idx, arm in enumerate((*routes, *reversed(routes))):
        perm = order if idx < len(routes) else order[::-1]
        binary = candidates.get(arm, engine) if candidates else engine
        args = [binary, target, *commands[arm]]
        env = serving_env()
        if arm != "direct":
            env["AX_FLASH_NEXT_MTP_VERIFIER"] = "batched"
        requests = [
            dict(cases[0]["request"], max_new_tokens=4),
            *[cases[i]["request"] for i in perm],
        ]
        proc = subprocess.run(
            ["/usr/bin/time", "-l", *args],
            input=json.dumps(requests),
            env=env,
            capture_output=True,
            check=False,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr[-2400:])
        rss = re.findall(
            r"^\s*(\d+)\s+maximum resident set size\s*$", proc.stderr, re.MULTILINE
        )
        if len(rss) != 1 or int(rss[0]) <= 0:
            raise ValueError("missing peak RSS")
        footprint = re.findall(
            r"^\s*(\d+)\s+peak memory footprint\s*$", proc.stderr, re.MULTILINE
        )
        if len(footprint) != 1 or int(footprint[0]) <= 0:
            raise ValueError("missing process footprint")
        footprints[arm].append(int(footprint[0]))
        peaks[arm].append(int(rss[0]))
        warmup, *batch = map(json.loads, proc.stdout.splitlines())
        rows = [r for _, r in sorted(zip(perm, batch, strict=True))]
        if direct is None:
            if arm != "direct":
                raise ValueError("missing direct reference")
            direct = rows
        if warmup["token_ids"] != direct[0]["token_ids"][:4]:
            raise ValueError("warmup differs from known direct tokens")
        for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
            validate(
                row,
                "direct" if arm == "direct" else DISK,
                case["request"]["max_new_tokens"],
            )
            if row["token_ids"] != direct[i]["token_ids"]:
                raise ValueError(f"{arm} differs from direct on {case['id']}")
            if arm in expected and counts(row) != counts(expected[arm][i]):
                raise ValueError(f"{arm} schedule differs from archived control")
            if arms[arm] and arm != "direct" and counts(row) != counts(arms[arm][0][i]):
                raise ValueError("native schedule differs between repetitions")
        arms[arm].append(rows)
        write(output / f"{idx}-{arm}.json", rows)
        print(idx, arm, peaks[arm][-1], flush=True)
    result = {}
    for panel in sorted({case["panel"] for case in cases}):
        indices = [i for i, c in enumerate(cases) if c["panel"] == panel]
        result[panel] = aggregate(
            [cases[i] for i in indices],
            {
                a: [[batch[i] for i in indices] for batch in runs]
                for a, runs in arms.items()
            },
            comparisons,
            direct_ids=[direct[i]["token_ids"] for i in indices],
        )
    write(
        output / "summary.json",
        {
            "engine": digest(engine),
            "alternate_binaries": {
                a: digest(binary) for a, binary in (candidates or {}).items()
            },
            "launch_order": [*routes, *reversed(routes)],
            "peak_rss_bytes": peaks,
            "peak_footprint_bytes": footprints,
            "panels": result,
            "raw_sha256": {p.name: digest(p) for p in sorted(output.glob("*.json"))},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "target",
        "fitted",
        "original",
        "workflow",
        "multilingual",
        "output",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--confirmation",
        action="store_true",
        help="time the other 24 multilingual translations with reversed native launch order",
    )
    run(**vars(parser.parse_args()))
