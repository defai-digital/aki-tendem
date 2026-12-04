"""Collect the public context projections used by the Qwen4 BF16 distillation run."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import CONFIG, PARENT, digest
from distill_context import capture_rows


def collect(engine, parent, target, plan, split, output):
    if output.exists():
        raise FileExistsError(output)
    if (
        digest(parent / "model.safetensors") != PARENT
        or digest(parent / "config.json") != CONFIG
    ):
        raise ValueError("unexpected public draft checkpoint")
    for name, key in (
        ("tokenizer.json", "tokenizer_sha256"),
        ("model.safetensors.index.json", "target_index_sha256"),
    ):
        if digest(target / name) != plan[key]:
            raise ValueError(f"unexpected target file {name}")
    requests = plan[split]
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "capture"
        work.mkdir()
        raw = work / "context.bf16"
        run = subprocess.run(
            [engine, target, "--dflash2", parent],
            input=json.dumps(requests),
            stdout=subprocess.PIPE,
            text=True,
            check=True,
            env=dict(os.environ, AX_TENDEM_FC_CAPTURE=str(raw.resolve())),
        )
        answers = [json.loads(row) for row in run.stdout.splitlines()]
        capture_rows(raw, requests, answers)
        receipt = {
            "requests": requests,
            "answers": answers,
            "engine_sha256": digest(engine),
            "parent_sha256": PARENT,
            "capture_sha256": digest(raw),
            "tokenizer_sha256": plan["tokenizer_sha256"],
            "target_index_sha256": plan["target_index_sha256"],
        }
        (work / "receipt.json").write_text(json.dumps(receipt) + "\n")
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "parent", "target", "plan", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--split", choices=("train", "validation"), required=True)
    args = p.parse_args()
    collect(
        args.engine,
        args.parent,
        args.target,
        json.loads(args.plan.read_text()),
        args.split,
        args.output,
    )
