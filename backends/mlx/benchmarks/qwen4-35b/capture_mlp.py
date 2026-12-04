"""Collect the five public MLP activation streams for one frozen Qwen4 request split."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import CONFIG, PARENT, digest


def collect(engine, parent, target, plan, split, output):
    if output.exists():
        raise FileExistsError(output)
    if (
        digest(parent / "model.safetensors") != PARENT
        or digest(parent / "config.json") != CONFIG
    ):
        raise ValueError("unexpected draft checkpoint")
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
        with (work / "stderr.log").open("w") as log:
            proc = subprocess.run(
                [engine, target, "--dflash2", parent],
                input=json.dumps(requests),
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                env=dict(os.environ, AX_TENDEM_MLP_CAPTURE=str(work.resolve())),
                check=True,
            )
        answers = [json.loads(s) for s in proc.stdout.splitlines()]
        rounds = [r["dflash2"]["rounds"] for r in answers]
        if len(answers) != len(requests) or not rounds or min(rounds) <= 0:
            raise ValueError("capture counters differ from the frozen panel")
        for layer in range(5):
            if (work / f"layer-{layer}.bf16").stat().st_size != sum(
                rounds
            ) * 8 * 6144 * 2:
                raise ValueError(f"incomplete capture for layer {layer}")
        info = {
            "requests": requests,
            "rounds": rounds,
            "answers": answers,
            "engine_sha256": digest(engine),
            "parent_sha256": PARENT,
            "tokenizer_sha256": plan["tokenizer_sha256"],
            "target_index_sha256": plan["target_index_sha256"],
        }
        (work / "receipt.json").write_text(json.dumps(info, separators=(",", ":")))
        work.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "parent", "target", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--plan", type=Path, default=Path(__file__).with_name("mlp-calibration.json")
    )
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    args = parser.parse_args()
    collect(
        args.engine,
        args.parent,
        args.target,
        json.loads(args.plan.read_text()),
        args.split,
        args.output,
    )
