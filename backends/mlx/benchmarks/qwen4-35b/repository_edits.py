"""Measure warm greedy serving on five pinned edits to repository functions."""

import argparse
import ast
import json
from pathlib import Path

from transformers import AutoTokenizer

from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from feature_prefix_copy import PARENT
from native_task_crossover import measure_tasks
from original512_affine4 import Q4

PANEL = "032dffb747dca8a10228075987291da5e074606d8d837b95e64b8f0865ab52ee"
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
CAP = 128


def reference_ast(text, expected):
    """Match the full historical AST, ignoring comments and formatting."""
    try:
        return ast.dump(ast.parse(text.strip("\r\n"))) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError, RecursionError):
        return False


def prepare(tokenizer):
    path = HERE / "repository-edits.json"
    if digest(path) != PANEL:
        raise ValueError("repository edit panel differs from the frozen tasks")
    cases = []
    for spec in json.loads(path.read_bytes()):
        prompt = (
            "Update the following Python function. "
            + spec["instruction"]
            + "\nReturn only the complete Python function without Markdown or commentary."
            + "\n\n"
            + spec["before"]
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if (
            len(ids) + CAP > 512
            or len(tokenizer.encode(spec["expected"], add_special_tokens=False)) >= CAP
        ):
            raise ValueError(
                "edit or historical reference exceeds the evaluation budget"
            )
        cases.append(
            {
                **spec,
                "domain": "code",
                "panel": "repository-edits",
                "request": {"token_ids": list(ids), "max_new_tokens": CAP},
            }
        )
    return cases


def run(engine, compatible_engine, target, four, parent, public, tendem, output):
    validate_target(target)
    if (
        digest(target / "tokenizer.json") != TOKENIZER
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
        or digest(parent / "token_fit.safetensors") != PARENT
    ):
        raise ValueError("unexpected tokenizer or native comparison weights")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    args = {
        "direct": ["direct"],
        "public": ["public", public],
        "feature-copy": ["feature-prefix", parent, "234"],
        Q4: [Q4, four],
        "tendem": ["tendem", tendem],
        "copy-only": ["target-copy", "234"],
    }
    measure_tasks(
        engine,
        compatible_engine,
        target,
        prepare(tokenizer),
        tokenizer,
        args,
        "copy-only",
        PANEL,
        output,
        additional_native=("feature-copy",),
        grader=reference_ast,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "compatible-engine",
        "target",
        "four",
        "parent",
        "public",
        "tendem",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
