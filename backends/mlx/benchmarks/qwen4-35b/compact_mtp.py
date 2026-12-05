"""Capture native Qwen MTP expert inputs and fit a half-width routed MLP sidecar."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
PLAN = "e3586109ec7c012c2d289983bd10f1a246d8ef722d3ad647d4197f0a0008928b"
MIXED_PLAN = "508da1e60fb1a2cfc0d96ccf96555c31a3677635df66631a16a790da99fcfc10"
PARENT = "d010f6c531bdff3db48de090fdc9d41dcb75a546cec910bb927e62b556cb610b"
INDEX = "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d"
RUNTIME = "7da8fde052c125b5e242a493d6b142c080576d61bfde165ca8fa1b9616a9f567"
GATE_UP = "mtp.layers.0.mlp.experts.gate_up_proj"
DOWN = "mtp.layers.0.mlp.experts.down_proj"
ROW = np.dtype([("ids", "<u4", (8,)), ("input", "<f4", (2048,))])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calibration(split, mixed_train):
    if split not in ("train", "validation"):
        raise ValueError("unknown capture split")
    if split == "train" and mixed_train:
        return HERE / "mlp-multilingual-calibration.json", MIXED_PLAN
    return HERE / "mlp-calibration.json", PLAN


def requests(split, *, mixed_train=False):
    path, expected = calibration(split, mixed_train)
    if digest(path) != expected:
        raise ValueError("unexpected calibration plan")
    return [dict(r, max_new_tokens=32) for r in json.loads(path.read_bytes())[split]]


def serving_env():
    return {k: v for k, v in os.environ.items() if not k.startswith(("AX_", "TENDEM_"))}


def validate_target(target):
    for name, expected in (
        ("mtp.safetensors", PARENT),
        ("model.safetensors.index.json", INDEX),
        ("mtplx_runtime.json", RUNTIME),
    ):
        if digest(target / name) != expected:
            raise ValueError(f"unexpected Qwen4-35B reference file {name}")


def capture(args, work):
    validate_target(args.target)
    engine_sha = digest(args.engine)
    for split in ("train", "validation"):
        path = work / f"{split}.bin"
        path.touch(exist_ok=False)
        cases = requests(split, mixed_train=args.mixed_train)
        result = subprocess.run(
            [args.engine, args.target, "mtp"],
            check=False,
            input=json.dumps(cases),
            text=True,
            capture_output=True,
            env=dict(serving_env(), AX_TENDEM_MTP_CAPTURE=str(path.resolve())),
        )
        if result.returncode:
            raise RuntimeError(result.stderr[-1600:])
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        counts = [r["mtp"]["proposed"] for r in rows]
        if (
            len(counts) != len(cases)
            or path.stat().st_size != sum(counts) * ROW.itemsize
            or not sum(counts)
        ):
            raise ValueError("native proposal counters disagree with captured rows")
        (work / f"{split}.json").write_text(
            json.dumps(
                {
                    "plan": calibration(split, args.mixed_train)[1],
                    "parent": PARENT,
                    "target_index": INDEX,
                    "engine": engine_sha,
                    "sha256": digest(path),
                    "rows_per_request": counts,
                },
                indent=2,
            )
            + "\n"
        )


def read_capture(root, split, *, mixed_train=False):
    path = root / f"{split}.bin"
    info = json.loads((root / f"{split}.json").read_bytes())
    rows = np.memmap(path, mode="r", dtype=ROW)
    counts = info["rows_per_request"]
    if (
        info["plan"] != calibration(split, mixed_train)[1]
        or info["parent"] != PARENT
        or info["target_index"] != INDEX
        or digest(path) != info["sha256"]
        or any(type(n) is not int or not 0 <= n <= 32 for n in counts)
        or len(rows) != sum(counts)
        or len(counts) != len(requests(split, mixed_train=mixed_train))
        or (rows["ids"] >= 256).any()
        or (np.diff(np.sort(rows["ids"], axis=1), axis=1) == 0).any()
        or not np.isfinite(rows["input"]).all()
    ):
        raise ValueError("invalid or mismatched capture")
    return rows


def fit_expert(gate_up, down, x, validation, keep, *, prior_rows=0, auxiliary=None):
    """Distill the omitted teacher channels into a regularized residual on retained channels."""
    gate, up = gate_up.float().chunk(2, dim=0)
    down = down.float()

    def activate(rows):
        gates = (rows @ gate.T).bfloat16().float()
        ups = (rows @ up.T).bfloat16().float()
        return (
            (torch.nn.functional.silu(gates).bfloat16().float() * ups)
            .bfloat16()
            .float()
        )

    train = activate(x)
    # For an expert absent from the small panel, fall back to weight energy.
    energy = (
        train.square().mean(0)
        if len(train)
        else gate.square().mean(1) * up.square().mean(1)
    )
    if len(train) and prior_rows:
        prior = gate.square().mean(1) * up.square().mean(1)
        prior *= energy.mean() / prior.mean().clamp_min(1e-30)
        energy = (len(train) * energy + prior_rows * prior) / (len(train) + prior_rows)
    importance = energy * down.square().sum(0)
    ids = torch.argsort(importance, descending=True, stable=True)[:keep].sort().values
    routed_count = len(train)
    if auxiliary is not None and len(auxiliary):
        # Scale both the regression design and its teacher output by sqrt(weight).
        # Keep channel selection on the original routed distribution.
        weight = 0.25 * max(1, len(train)) / len(auxiliary)
        train = torch.cat([train, activate(auxiliary) * weight**0.5])
    retained = train[:, ids]
    plain = down[:, ids].contiguous()
    fitted = plain
    if len(train) and retained.abs().max() > 0:
        omitted = train @ down.T - retained @ plain.T
        gram = retained @ retained.T
        diagonal = gram.diagonal()
        ridge_scale = diagonal[:routed_count] if routed_count else diagonal
        diagonal.add_(0.1 * ridge_scale.mean().clamp_min(1e-12))
        fitted = plain + (retained.T @ torch.linalg.solve(gram, omitted)).T
    plain, fitted = plain.bfloat16(), fitted.bfloat16()
    held = activate(validation)
    target = held @ down.T
    errors = [
        float((held[:, ids] @ w.float().T - target).square().sum())
        for w in (plain, fitted)
    ]
    return ids, plain, fitted, [float(target.square().sum()), *errors]


def fit(args, work):
    teacher = args.target / "mtp.safetensors"
    validate_target(args.target)
    train, valid = [
        read_capture(args.capture, split, mixed_train=args.mixed_train)
        for split in ("train", "validation")
    ]
    receipts = [
        json.loads((args.capture / f"{split}.json").read_bytes())
        for split in ("train", "validation")
    ]
    if receipts[0]["engine"] != receipts[1]["engine"]:
        raise ValueError("capture engine differs across splits")
    weights = load_file(teacher)
    full_gate, full_down = weights.pop(GATE_UP), weights.pop(DOWN)
    if full_gate.shape != (256, 1024, 2048) or full_down.shape != (256, 2048, 512):
        raise ValueError("unexpected teacher expert geometry")
    width = args.channels
    packed = torch.empty((256, 2 * width, 2048), dtype=torch.bfloat16)
    plain = torch.empty((256, 2048, width), dtype=torch.bfloat16)
    fitted = torch.empty_like(plain)
    error = np.zeros(3)
    groups = {k: np.zeros(3) for k in ("unseen", "1-8", "9+")}
    counts = {
        split: np.bincount(data["ids"].ravel(), minlength=256).tolist()
        for split, data in (("train", train), ("validation", valid))
    }
    seen = counts["train"]

    def selected(data, expert):
        return torch.from_numpy(
            data["input"][(data["ids"] == expert).any(axis=1)].copy()
        )

    for e in range(256):
        x, validation = selected(train, e), selected(valid, e)
        ids, plain[e], fitted[e], losses = fit_expert(
            full_gate[e],
            full_down[e],
            x,
            validation,
            width,
            prior_rows=args.channel_prior_rows,
        )
        packed[e] = full_gate[e, torch.cat([ids, ids + 512])]
        error += losses
        group = "unseen" if not len(x) else "1-8" if len(x) <= 8 else "9+"
        groups[group] += losses
    if not np.isfinite(error).all() or error[0] <= 0:
        raise ValueError("invalid held-out expert reconstruction")
    checkpoint_digests = {}
    for lane, proj in (("pruned", plain), ("fitted", fitted)):
        dest = work / lane
        dest.mkdir()
        checkpoint = dest / "mtp.safetensors"
        save_file({**weights, GATE_UP: packed, DOWN: proj}, checkpoint)
        checkpoint_digests[lane] = digest(checkpoint)
        shutil.copyfile(args.target / "mtplx_runtime.json", dest / "mtplx_runtime.json")
        (dest / "compact-mtp.json").write_text(
            json.dumps(
                {
                    "schema": "ax-tendem.compact-mtp.v1",
                    "ranked_channels": width,
                    "parent_sha256": PARENT,
                    "target_index_sha256": INDEX,
                    "sha256": checkpoint_digests[lane],
                    "fit": lane,
                },
                indent=2,
            )
            + "\n"
        )
    (work / "fit-results.json").write_text(
        json.dumps(
            {
                "checkpoints": checkpoint_digests,
                "capture_sha256": {
                    key: rec["sha256"]
                    for key, rec in zip(("train", "validation"), receipts, strict=True)
                },
                "train_plan": receipts[0]["plan"],
                "validation_plan": receipts[1]["plan"],
                "train_rows": len(train),
                "validation_rows": len(valid),
                "rows_per_expert": counts,
                "experts_without_rows": {k: v.count(0) for k, v in counts.items()},
                "expert_train_min_median_max": [
                    min(seen),
                    float(np.median(seen)),
                    max(seen),
                ],
                "channel_prior_rows": args.channel_prior_rows,
                "fitted_error_by_train_count": {
                    group: (float(loss[2] / loss[0]) if loss[0] > 0 else None)
                    for group, loss in groups.items()
                },
                "relative_squared_error": dict(
                    zip(("pruned", "fitted"), (error[1:] / error[0]).tolist())
                ),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, extra in (("capture", "engine"), ("fit", "capture")):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--mixed-train",
            action="store_true",
            help="replace half the training prompts and retain the original validation split",
        )
        if name == "fit":
            sub.add_argument(
                "--channel-prior-rows", type=int, choices=(0, 8), default=0
            )
            sub.add_argument("--channels", type=int, choices=(256, 384), default=256)
        for key in ("target", "output", extra):
            sub.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output directory")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp) / "complete"
        work.mkdir()
        if args.command == "capture":
            capture(args, work)
        else:
            torch.set_num_threads(4)
            fit(args, work)
        work.rename(args.output)
