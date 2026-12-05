"""Compare six routes on twelve held-out exact JSON edits and derived answers."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_pair import aggregate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from feature_prefix_copy import PARENT
from feature_prefix_live import feature_policy
from feature_streams import plans
from native_pair import write
from native_task_crossover import measure_tasks
from original512_affine4 import Q4
from transformers import AutoTokenizer

PANEL = "7d89b8d0bebcdcb7344d2dbcbf950e6ca2fd36558264742141babc01a6e4df9c"


def run(engine, compatible_engine, target, parent, four, public, tendem, fit, output):
    validate_target(target)
    source = HERE / "feature-copy-workflows.json"
    if (
        digest(source) != PANEL
        or digest(parent / "token_fit.safetensors") != PARENT
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected workflow panel or weights")
    mask = feature_policy(json.loads(fit.read_bytes()))
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = json.loads(source.read_bytes())
    seen = {tuple(r["token_ids"]) for rs in plans().values() for r in rs}
    for c in cases:
        ids = tk.apply_chat_template(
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
        if not ids or len(ids) + 96 > 512 or tuple(ids) in seen:
            raise ValueError("unexpected workflow size")
        seen.add(tuple(ids))
        c["request"] = {"token_ids": list(ids), "max_new_tokens": 96}
        c["panel"] = c["kind"]
    commands = {
        "direct": ["direct"],
        "public": ["public", public],
        "copy": ["feature-prefix", parent, mask],
        Q4: [Q4, four],
        "tendem": ["tendem", tendem],
        "copy-only": ["target-copy", "0" if mask == "off" else mask],
    }
    measure_tasks(
        engine,
        compatible_engine,
        target,
        cases,
        tk,
        commands,
        "copy",
        PANEL,
        output,
        additional_native=("copy-only",),
    )

    summarize(output)


def summarize(output):
    result = json.loads((output / "summary.json").read_bytes())
    if result["panel_sha256"] != PANEL:
        raise ValueError("unexpected panel")
    cases = archived(output / "plan.json", result["raw_sha256"]["plan.json"])
    arms = {}
    names = sorted(
        (name for name in result["raw_sha256"] if name != "plan.json"),
        key=lambda name: int(name.split("-", 1)[0]),
    )
    for filename in names:
        sha = result["raw_sha256"][filename]
        arm = filename.split("-", 1)[1][:-5]
        arms.setdefault(arm, []).append(archived(output / filename, sha))
    kinds = {}
    for kind in ("edit", "derive"):
        indices = [i for i, c in enumerate(cases) if c["kind"] == kind]
        if len(indices) != 6:
            raise ValueError("unexpected number of workflows")
        batches = {
            arm: [[rows[i] for i in indices] for rows in launches]
            for arm, launches in arms.items()
        }
        kinds[kind] = aggregate(
            [cases[i] for i in indices],
            batches,
            [
                (arm, ref)
                for arm in ("copy", "copy-only", Q4)
                for ref in ("public", "tendem", "direct")
            ]
            + [("copy-only", Q4)],
        )
        kinds[kind]["correct_by_launch"] = {
            arm: [sum(grades[i] for i in indices) for grades in launches]
            for arm, launches in result["grades"].items()
        }
    write(output / "by-kind.json", kinds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "compatible-engine",
        "target",
        "parent",
        "four",
        "public",
        "tendem",
        "fit",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
