"""Measure native drafters on twelve original multilingual prompts about different topics."""

import argparse
import json
from pathlib import Path

from compact_diagonal_readout import SCALED, panels
from compact_mtp import HERE, digest, validate_target
from compact_pair import plan
from compact_prepack import DISK_WEIGHT, ORIGINAL_PACKED
from compact_prepacked_study import DISK
from compact_workflow import prepare
from original512_prepacked import ORIGINAL, measure
from transformers import AutoTokenizer

PANEL_SHA = "b4d07fbbe0839b8393b3a5a79a827b1a3924bd8afdcff3dc0d4b31ab9afd131c"


def run(engine, target, fitted, original, study, output):
    validate_target(target)
    source = HERE / "native-distinct-topics.json"
    if (
        digest(source) != PANEL_SHA
        or digest(fitted / "mtp.safetensors") != DISK_WEIGHT
        or digest(original / "mtp.safetensors") != ORIGINAL_PACKED
    ):
        raise ValueError("unexpected panel or native weights")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    excluded = {
        tuple(c["request"]["token_ids"])
        for c in [
            *plan(),
            *prepare(tokenizer),
            *json.loads((HERE / "multilingual-holdout.json").read_bytes())["cases"],
        ]
    }
    excluded.update(tuple(c["token_ids"]) for group in panels().values() for c in group)
    specs = json.loads(source.read_bytes())
    if (
        len(specs) != 12
        or len({c["topic"] for c in specs}) != 12
        or len({c["lang"] for c in specs}) != 12
    ):
        raise ValueError("expected twelve distinct languages and topics")
    cases = []
    for c in specs:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": c["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if tuple(ids) in excluded or not ids or len(ids) + 96 > 512:
            raise ValueError("overlap or invalid request")
        excluded.add(tuple(ids))
        cases.append(
            dict(
                c,
                panel="distinct",
                domain="distinct",
                id=c["lang"],
                request={"token_ids": list(ids), "max_new_tokens": 96},
            )
        )
    routes = ["direct", DISK, ORIGINAL]
    commands = {
        "direct": ["direct"],
        DISK: [DISK, fitted],
        ORIGINAL: [ORIGINAL, original],
    }
    comparisons = [(ORIGINAL, DISK), (ORIGINAL, "direct"), (DISK, "direct")]
    summary = json.loads((study / "screen.json").read_bytes())
    fits = json.loads((study / "fit.json").read_bytes())
    for arm in ("linear", "aware"):
        if summary["candidates"][arm]["passed"]:
            path = study / (arm + "-gain.json")
            if digest(path) != fits[arm]["gain_sha256"]:
                raise ValueError("gain digest mismatch")
            routes.append(arm)
            commands[arm] = [SCALED, fitted, path]
            comparisons.extend([(arm, DISK), (arm, "direct")])
    measure(
        engine, target, cases, None, None, tuple(routes), commands, comparisons, output
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "fitted", "original", "study", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
