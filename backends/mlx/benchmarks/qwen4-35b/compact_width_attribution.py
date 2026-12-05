"""Compare Qwen MTP capacity and quantization on committed compact proposal prefixes."""

import argparse
import json
from pathlib import Path

from compact_anchor_dispatch import REFERENCES
from compact_expert_precision import WEIGHT
from compact_handoff import counts
from compact_mtp import digest, validate_target
from compact_pair import EOS
from compact_prefix_attribution import replay
from compact_prepacked_study import DISK_WEIGHT, archived
from compact_workflow import PANEL
from native_pair import invoke, write


def attempted(anchors, cap):
    offsets = []
    i = 0
    while i < len(anchors) and cap - i > 2:
        _, target, draft, _, _ = anchors[i]
        if target not in EOS:
            offsets.append(i)
        i += 1 + int(target == draft and target not in EOS)
    return offsets


def compare(rows):
    names = ("packed", "fitted", "full", "full_bf16")
    result = {"attempted_nonterminal": len(rows), "top_k": {}, "paired": {}}
    for name in names:
        ranks = [r[name] for r in rows]
        result["top_k"][name] = {
            str(k): sum(v <= k for v in ranks) for k in (1, 2, 4, 8, 16)
        }
    for old, new in (
        ("packed", "fitted"),
        ("fitted", "full"),
        ("packed", "full"),
        ("full", "full_bf16"),
        ("packed", "full_bf16"),
    ):
        result["paired"][old + "_to_" + new] = {
            "gained": sum(r[old] > 1 and r[new] == 1 for r in rows),
            "lost": sum(r[old] == 1 and r[new] > 1 for r in rows),
            "both_wrong": sum(r[old] > 1 and r[new] > 1 for r in rows),
        }
    return result


def run(engine, target, packed, fitted, workflow, multilingual, output):
    validate_target(target)
    if (
        digest(packed / "mtp.safetensors") != DISK_WEIGHT
        or digest(fitted / "mtp.safetensors") != WEIGHT
    ):
        raise ValueError("unexpected compact checkpoint")
    cases = json.loads((workflow / "plan.json").read_bytes())
    reference = json.loads((workflow / "00-direct.json").read_bytes())
    live = json.loads((workflow / "02-control.json").read_bytes())
    serving = json.loads((workflow / "summary.json").read_bytes())
    panel = json.loads(PANEL.read_bytes())
    if (
        serving["hashes"]["panel"] != digest(PANEL)
        or [{k: case[k] for k in spec} for case, spec in zip(cases, panel, strict=True)]
        != panel
    ):
        raise ValueError("workflow reference differs from registered tasks")
    protocol, direct_sha, native_file, native_sha = REFERENCES["long"]
    holdout = archived(multilingual / "protocol.json", protocol)["plan"]
    direct = archived(multilingual / "0-direct.json", direct_sha)
    native = archived(multilingual / native_file, native_sha)
    # Select one of the four topics per language, rotating topic by language index.
    for c, r, b in zip(holdout, direct, native, strict=True):
        _, topic, lang = c["id"].split("-")
        if int(topic) == int(lang) % 4:
            cases.append(dict(c, panel="multilingual"))
            reference.append(r)
            live.append(b)
    if len(cases) != 30 or len({tuple(c["request"]["token_ids"]) for c in cases}) != 30:
        raise ValueError("unexpected matched-prefix panel")
    output.mkdir(parents=True, exist_ok=False)
    scored = {}
    for name, flags in {
        "packed": ["prepacked384-affine4", packed],
        "fitted": ["fitted384-affine4", fitted],
        "full": ["affine4"],
        "full_bf16": ["bf16"],
    }.items():
        batch = invoke(engine, target, flags, [c["request"] for c in cases], True)
        write(output / (name + ".json"), batch)
        for c, ref, record, observed in zip(cases, reference, batch, live, strict=True):
            sch = replay(record, ref["token_ids"], c["request"]["max_new_tokens"])
            if name == "packed" and sch != counts(observed):
                raise ValueError(
                    f"replay disagrees with live compact trajectory on {c['id']}"
                )
        scored[name] = batch
        print(name, flush=True)
    matched = []
    for i, case in enumerate(cases):
        columns = {k: v[i]["anchors"] for k, v in scored.items()}
        gold = [v[:2] for v in columns["packed"]]
        if any([v[:2] for v in anchors] != gold for anchors in columns.values()):
            raise ValueError("target histories differ between draft heads")
        for pos in attempted(columns["packed"], case["request"]["max_new_tokens"]):
            matched.append(
                {
                    "case": case["id"],
                    "panel": case["panel"],
                    "domain": case["domain"],
                    "offset": pos,
                    **{k: a[pos][3] for k, a in columns.items()},
                }
            )
    write(output / "offsets.json", matched)
    groups = {
        s: compare([r for r in matched if r["panel"] == s])
        for s in ("workflow", "multilingual")
    }
    write(
        output / "summary.json",
        {
            "panels": groups,
            "workflow_sha256": {
                name: digest(workflow / name)
                for name in (
                    "summary.json",
                    "plan.json",
                    "00-direct.json",
                    "02-control.json",
                )
            },
            "multilingual_sha256": {
                "protocol.json": protocol,
                "0-direct.json": direct_sha,
                native_file: native_sha,
            },
            "binary": digest(engine),
            "raw_sha256": {p.name: digest(p) for p in sorted(output.glob("*.json"))},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "target",
        "packed",
        "fitted",
        "workflow",
        "multilingual",
        "output",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
