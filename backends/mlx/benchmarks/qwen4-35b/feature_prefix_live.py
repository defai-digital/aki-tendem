"""Compare copy-assisted feature proposals with the published student, native MTP and direct."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, requests, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from feature_prefix_copy import PARENT
from native_pair import write
from original512_affine4 import Q4
from original512_prepacked import measure


def feature_policy(trained):
    mask = trained["mask"]
    if type(mask) is not int or not 0 <= mask <= 255 or trained["weights"] != PARENT:
        raise ValueError("unexpected feature policy")
    return str(mask) if mask else "off"


def heldout(evidence):
    cases, refs = [], []
    prior = json.loads((HERE / "native-prompt-history-results.json").read_bytes())
    for folder, label in (("initial-history", "fresh"), ("six-records", "six-records")):
        hashes = prior[folder]["raw_sha256"]
        plan = archived(evidence / folder / "plan.json", hashes["plan.json"])
        stream = archived(evidence / folder / "0-direct.json", hashes["0-direct.json"])
        for c, row in zip(plan, stream, strict=True):
            if c["panel"] == label:
                cases.append(c)
                refs.append(row)
    return cases, refs


def run(engine, target, parent, four, fit, evidence, validation, output):
    validate_target(target)
    if (
        digest(parent / "token_fit.safetensors") != PARENT
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected drafter")
    trained = json.loads(fit.read_bytes())
    policy = feature_policy(trained)
    meta = json.loads((validation / "validation.json").read_bytes())
    cases = [
        {
            "id": f"validation-{i}",
            "domain": "validation",
            "panel": "validation",
            "request": r,
        }
        for i, r in enumerate(requests("validation"))
    ]
    if (
        meta["requests"] != [c["request"] for c in cases]
        or meta["sha256"] != trained["captures"]["validation"]
        or digest(validation / "validation.bin") != meta["sha256"]
    ):
        raise ValueError("wrong validation captures")
    refs = [{"token_ids": ids} for ids in meta["output_ids"]]
    held_cases, held_refs = heldout(evidence)
    cases.extend(held_cases)
    refs.extend(held_refs)
    if len(cases) != 33 or len({tuple(c["request"]["token_ids"]) for c in cases}) != 33:
        raise ValueError("unexpected or duplicate evaluation requests")
    commands = {
        "direct": ["direct"],
        "feature": ["feature-prefix", parent, "off"],
        Q4: [Q4, four],
        "copy": ["feature-prefix", parent, policy],
    }
    measure(
        engine,
        target,
        cases,
        refs,
        None,
        tuple(commands),
        commands,
        [("copy", "feature"), ("copy", "direct"), ("copy", Q4), (Q4, "direct")],
        output,
    )
    verify_live(fit, output)


def verify_live(fit, output):
    trained = json.loads(fit.read_bytes())
    mask = trained["mask"]
    summary = json.loads((output / "summary.json").read_bytes())
    cases = archived(output / "plan.json", summary["raw_sha256"]["plan.json"])
    indices = [i for i, c in enumerate(cases) if c["panel"] == "validation"]
    for arm, ref in (("feature", "control"), ("copy", "learned")):
        keys = ["rounds", "proposed", "accepted"]
        if arm == "copy" and mask:
            keys.append("copied")
        expected = trained["validation_requests"][ref]
        if len(expected) != len(indices) or summary["launch_order"].count(arm) != 2:
            raise ValueError("missing validation cases or launches")
        for i, route in enumerate(summary["launch_order"]):
            if route != arm:
                continue
            name = f"{i}-{arm}.json"
            rows = archived(output / name, summary["raw_sha256"][name])
            for row, offline in zip((rows[j] for j in indices), expected, strict=True):
                if any(row["stats"][k] != offline[k] for k in keys):
                    raise ValueError(f"{arm} differs from offline validation")
    write(output / "training.json", {"fit_sha256": digest(fit), "mask": mask})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "target",
        "parent",
        "four",
        "fit",
        "evidence",
        "validation",
        "output",
    ):
        p.add_argument("--" + k, required=True, type=Path)
    run(**vars(p.parse_args()))
