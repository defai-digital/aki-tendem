"""Fit a full-vocabulary, two-stage BF16 draft readout and its equal-rank random control."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from calibrate import CONFIG, PARENT, digest
from safetensors.torch import load_file, save_file

HIDDEN = 2048
SLOTS = 7
RANK = 512
POOL = 1024


def check_parent(parent):
    if (
        digest(parent / "model.safetensors") != PARENT
        or digest(parent / "config.json") != CONFIG
    ):
        raise ValueError("unexpected public drafter")


def capture(engine, target, parent, plan, output, split="train"):
    check_parent(parent)
    if output.exists():
        raise FileExistsError(output)
    for name, key in (
        ("tokenizer.json", "tokenizer_sha256"),
        ("model.safetensors.index.json", "target_index_sha256"),
    ):
        if digest(target / name) != plan[key]:
            raise ValueError(f"unexpected target {name}")
    requests = plan[split]
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "capture"
        work.mkdir()
        raw = work / "hidden.bf16"
        env = dict(os.environ, AX_TENDEM_HEAD_CAPTURE=str(raw.resolve()))
        if split == "validation":
            env["AX_TENDEM_SELECTOR_TRACE"] = "1"
        with (work / "trace.log").open("w") as trace:
            proc = subprocess.run(
                [engine, target, "--dflash2", parent],
                input=json.dumps(requests),
                stdout=subprocess.PIPE,
                stderr=trace,
                text=True,
                check=True,
                env=env,
            )
        answers = [json.loads(line) for line in proc.stdout.splitlines()]
        rounds = [r["dflash2"]["rounds"] for r in answers]
        if (
            len(rounds) != len(requests)
            or not rounds
            or min(rounds) < 1
            or raw.stat().st_size != sum(rounds) * SLOTS * HIDDEN * 2
        ):
            raise ValueError("incomplete ranked-head training capture")
        receipt = {
            "parent_sha256": PARENT,
            "engine_sha256": digest(engine),
            "requests": requests,
            "answers": answers,
            "rounds": rounds,
            "sha256": digest(raw),
            "tokenizer_sha256": plan["tokenizer_sha256"],
            "target_index_sha256": plan["target_index_sha256"],
        }
        (work / "receipt.json").write_text(json.dumps(receipt) + "\n")
        work.rename(output)


def learn_basis(states, rounds, rank):
    if not len(rounds) or min(rounds) < 1 or len(states) != sum(rounds) * SLOTS:
        raise ValueError("expected seven hidden vectors per verified draft round")
    total = len(rounds)
    weights = torch.cat(
        [torch.full((int(n) * SLOTS,), 1 / (int(n) * SLOTS * total)) for n in rounds]
    )
    _, directions = torch.linalg.eigh(states.T @ (weights[:, None] * states))
    return directions[:, -rank:].contiguous().bfloat16()


RELEASE_BASIS = "f26c6f78c9298e53752416150c42412063186335bcb4b2b21bbe15f79f5c8760"
AFFINE_CONFIG = "612606f568cd300acd9d75aae0a2396a72a923abe084a4ac16ec85a8ccd3f73e"
WIDE_CONFIG = "4b46a49df70383f86f8de0edf61b6b29c2aaf18b2bed79d2a32f314d3a5c09dd"
RELEASE_ARTIFACT = {
    "weights": "5c8dae0ae4d85a3d1f57fcf60f5c3ad0778ceacf4348d75fa395ca32eecefee6",
    "config": "0f61cb6b3c743e8e20fce81a1b8c3ea422c49b52d8ec759f20d3c802a1161ca2",
}


def write_model(dest, state, config, basis):
    if basis.shape != (HIDDEN, RANK) or basis.dtype != torch.bfloat16:
        raise ValueError("expected a 2048 by 512 BF16 readout basis")
    dest.mkdir()
    weights = dest / "model.safetensors"
    save_file({**state, "tendem.readout_basis": basis}, weights)
    cfg = dest / "config.json"
    cfg.write_text(
        json.dumps(
            dict(config, tendem_readout_rank=RANK, tendem_readout_pool=POOL), indent=2
        )
        + "\n"
    )
    return {"weights": digest(weights), "config": digest(cfg)}


def materialize(parent, basis, output, *, affine8=False, wide_candidates=False):
    if wide_candidates and not affine8:
        raise ValueError("wide candidates require the measured affine8 readout")
    if output.exists():
        raise FileExistsError(output)
    if digest(basis) != RELEASE_BASIS:
        raise ValueError("unexpected release basis digest")
    check_parent(parent)
    tensor = load_file(basis)["tendem.readout_basis"]
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "student"
        result = write_model(
            bundle,
            load_file(parent / "model.safetensors"),
            json.loads((parent / "config.json").read_text()),
            tensor,
        )
        if result != RELEASE_ARTIFACT:
            raise ValueError("reconstructed student differs from the measured artifact")
        if affine8:
            cfg = bundle / "config.json"
            config = json.loads(cfg.read_text())
            config["tendem_readout_quantization"] = {
                "format": "affine",
                "bits": 8,
                "group_size": 64,
            }
            if wide_candidates:
                config["tendem_candidate_width"] = 32
            cfg.write_text(json.dumps(config, indent=2) + "\n")
            if digest(cfg) != (WIDE_CONFIG if wide_candidates else AFFINE_CONFIG):
                raise ValueError("unexpected affine readout configuration")
        bundle.rename(output)


def export(parent, capture_dir, plan, output):
    check_parent(parent)
    if output.exists():
        raise FileExistsError(output)
    raw = capture_dir / "hidden.bf16"
    rec = json.loads((capture_dir / "receipt.json").read_text())
    if (
        rec["parent_sha256"] != PARENT
        or rec["sha256"] != digest(raw)
        or rec["requests"] != plan["train"]
        or any(rec[k] != plan[k] for k in ("target_index_sha256", "tokenizer_sha256"))
    ):
        raise ValueError("capture does not match the pinned training split")
    data = np.fromfile(raw, dtype="<u2").reshape(-1, HIDDEN)
    learned = learn_basis(
        torch.from_numpy(data).view(torch.bfloat16).float(), rec["rounds"], RANK
    )
    random, _ = torch.linalg.qr(
        torch.randn(HIDDEN, RANK, generator=torch.Generator().manual_seed(350417))
    )
    state = load_file(parent / "model.safetensors")
    config = json.loads((parent / "config.json").read_text())
    meta = {
        "parent_sha256": PARENT,
        "training_sha256": rec["sha256"],
        "training_requests": len(rec["rounds"]),
        "training_blocks": sum(rec["rounds"]),
        "artifacts": {},
    }
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "fit"
        bundle.mkdir()
        for name, basis in (
            ("student", learned),
            ("random", random.bfloat16().contiguous()),
        ):
            meta["artifacts"][name] = write_model(bundle / name, state, config, basis)
        (bundle / "fit.json").write_text(json.dumps(meta, indent=2) + "\n")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fields in (("capture", ("engine", "target")), ("fit", ("capture-dir",))):
        p = commands.add_parser(name)
        for key in ("parent", "output", *fields):
            p.add_argument("--" + key, type=Path, required=True)
        p.add_argument(
            "--plan",
            type=Path,
            default=Path(__file__).with_name("mlp-multilingual-calibration.json"),
        )
        if name == "capture":
            p.add_argument("--split", choices=("train", "validation"), default="train")
    m = commands.add_parser(
        "materialize", help="reconstruct the released student from its BF16 basis"
    )
    m.add_argument(
        "--affine8",
        action="store_true",
        help="use 8-bit group-affine weights for the MLX nomination table",
    )
    m.add_argument(
        "--wide-candidates",
        action="store_true",
        help="test 32 candidates with the frozen selector",
    )
    for field in ("parent", "basis", "output"):
        m.add_argument("--" + field, type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if "plan" in args:
        args["plan"] = json.loads(args["plan"].read_text())
    torch.set_num_threads(4)
    {"capture": capture, "fit": export, "materialize": materialize}[command](**args)
