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
from compact_prepacked_study import DISK, DISK_WEIGHT, archived
from native_pair import write

ORIGINAL = "original512-prepacked"
WEIGHT = "4667aa5557c984c92d032d7d4cf359d243c748959c65d1409c28f9952771aae1"
ARMS = ("direct", DISK, ORIGINAL)


def cases_and_references(workflow, multilingual):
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
        _, topic, lang = c["id"].split("-")
        if int(topic) == (int(lang) + 1) % 4:
            cases.append(dict(c, panel="multilingual", domain=topic))
            direct.append(row)
            control.append(old)
    return cases, direct, control


def run(engine, target, fitted, original, workflow, multilingual, output):
    validate_target(target)
    if (
        digest(fitted / "mtp.safetensors") != DISK_WEIGHT
        or digest(original / "mtp.safetensors") != WEIGHT
    ):
        raise ValueError("unexpected packed weights")
    cases, direct, control = cases_and_references(workflow, multilingual)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", cases)
    arms = {a: [] for a in ARMS}
    peaks = {a: [] for a in ARMS}
    footprints = {a: [] for a in ARMS}
    order = list(range(len(cases)))
    random.Random(512).shuffle(order)
    for idx, arm in enumerate((*ARMS, *reversed(ARMS))):
        perm = order if idx < len(ARMS) else order[::-1]
        args = [engine, target, arm]
        env = serving_env()
        if arm != "direct":
            args.append(fitted if arm == DISK else original)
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
        if warmup["token_ids"] != direct[0]["token_ids"][:4]:
            raise ValueError("warmup differs from known direct tokens")
        rows = [r for _, r in sorted(zip(perm, batch, strict=True))]
        for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
            validate(
                row,
                "direct" if arm == "direct" else DISK,
                case["request"]["max_new_tokens"],
            )
            if row["token_ids"] != direct[i]["token_ids"]:
                raise ValueError(f"{arm} differs from direct on {case['id']}")
            if arm == DISK and counts(row) != counts(control[i]):
                raise ValueError("compact schedule differs from archived control")
            if arms[arm] and arm != "direct" and counts(row) != counts(arms[arm][0][i]):
                raise ValueError("native schedule differs between repetitions")
        arms[arm].append(rows)
        write(output / f"{idx}-{arm}.json", rows)
        print(idx, arm, peaks[arm][-1], flush=True)
    result = {}
    for panel in ("multilingual", "workflow"):
        indices = [i for i, c in enumerate(cases) if c["panel"] == panel]
        result[panel] = aggregate(
            [cases[i] for i in indices],
            {
                a: [[batch[i] for i in indices] for batch in runs]
                for a, runs in arms.items()
            },
            [(ORIGINAL, DISK), (ORIGINAL, "direct")],
        )
    write(
        output / "summary.json",
        {
            "engine": digest(engine),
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
    run(**vars(parser.parse_args()))
