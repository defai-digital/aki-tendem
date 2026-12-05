"""Fit the affine4 native MTP's down-projection scales and biases on routed inputs."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from compact_mtp import (
    DOWN,
    GATE_UP,
    INDEX,
    PARENT,
    digest,
    read_capture,
    validate_target,
)
from compact_prepack import ORIGINAL_PACKED_Q4, RUNTIME
from native_pair import write
from safetensors.torch import load_file, save_file

TRAIN = "118a6b6db99bb66100d3be6eea0bfd44c3b3c26ad7101566b9e58b1348938303"


def unpack(words):
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    return ((words.to(torch.int64).unsqueeze(-1) >> shifts) & 15).flatten(-2).float()


def grids(codes, scales, biases):
    width = codes.shape[-1]
    return (
        codes.reshape(*scales.shape, 64) * scales.float().unsqueeze(-1)
        + biases.float().unsqueeze(-1)
    ).reshape(-1, width)


def activate(x, gate_up):
    gate, up = (x @ gate_up.T).bfloat16().float().chunk(2, dim=1)
    return (torch.nn.functional.silu(gate).bfloat16().float() * up).bfloat16().float()


def calibrate(hidden, wanted, codes, scales, biases):
    """Return BF16 grid parameters; a code, group or output never changes identity."""
    rows = hidden.shape[0]
    outputs, groups = scales.shape
    h = hidden.reshape(rows, groups, 64)
    c = codes.reshape(outputs, groups, 64)
    centered = (c - 7.5) / 7.5
    unit = scales.float().abs()
    slopes = torch.einsum("ngi,ogi->ong", h, centered)
    offsets = h.sum(-1).unsqueeze(0).expand(outputs, -1, -1)
    design = torch.cat((slopes * unit[:, None, :], offsets * unit[:, None, :]), -1)
    base = hidden @ grids(codes, scales, biases).T
    residual = (wanted - base).T
    normal = design.transpose(1, 2) @ design
    ridge = normal.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-20)
    normal.diagonal(dim1=1, dim2=2).add_(ridge[:, None])
    rhs = design.transpose(1, 2) @ residual.unsqueeze(-1)
    beta = torch.linalg.solve(normal, rhs).squeeze(-1).clamp(-0.5, 0.5)
    slope, offset = beta.split(groups, 1)
    new_scale = (scales.float() + unit * slope / 7.5).bfloat16()
    new_bias = (biases.float() + unit * (offset - slope)).bfloat16()
    test = hidden @ grids(codes, new_scale, new_bias).T
    before = (base - wanted).square().sum(0)
    after = (test - wanted).square().sum(0)
    if not torch.isfinite(after).all() or not torch.isfinite(before).all():
        raise ValueError("nonfinite fitted expert output")
    keep = (after < before)[:, None]
    return torch.where(keep, new_scale, scales), torch.where(keep, new_bias, biases)


def fit(target, bundle, capture, output):
    validate_target(target)
    weight = bundle / "mtp.safetensors"
    if (
        digest(weight) != ORIGINAL_PACKED_Q4
        or digest(bundle / "mtplx_runtime.json") != RUNTIME
    ):
        raise ValueError("expected released affine4 sidecar")
    train = read_capture(capture, "train")
    if digest(capture / "train.bin") != TRAIN:
        raise ValueError("expected the frozen original expert calibration")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    parent = load_file(target / "mtp.safetensors")
    packed = load_file(weight)
    scale_key, bias_key = DOWN + ".scales", DOWN + ".biases"
    packed[scale_key] = packed[scale_key].clone()
    packed[bias_key] = packed[bias_key].clone()
    experts = 0
    changed = 0
    for e in range(256):
        x = torch.from_numpy(np.array(train["input"][(train["ids"] == e).any(1)]))
        if len(x) < 16:
            continue
        teacher = activate(x, parent[GATE_UP][e].float()) @ parent[DOWN][e].float().T
        gate_up = grids(
            unpack(packed[GATE_UP][e]),
            packed[GATE_UP + ".scales"][e],
            packed[GATE_UP + ".biases"][e],
        )
        hidden = activate(x, gate_up)
        scale, bias = packed[scale_key][e], packed[bias_key][e]
        a, b = calibrate(hidden, teacher, unpack(packed[DOWN][e]), scale, bias)
        changed += ((a != scale) | (b != bias)).sum().item()
        scale.copy_(a)
        bias.copy_(b)
        experts += 1
    if not changed:
        raise ValueError("fit changed no affine groups")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        save_file(packed, stage / weight.name)
        checksum = digest(stage / weight.name)
        if (
            stage / weight.name
        ).stat().st_size != weight.stat().st_size or checksum == ORIGINAL_PACKED_Q4:
            raise ValueError("unexpected recovered checkpoint size or identity")
        meta = {
            "schema": "ax-tendem.compact-mtp.affine4.v1",
            "parent_sha256": PARENT,
            "target_index_sha256": INDEX,
            "ranked_channels": 512,
            "fit": "affine4-down-recovery",
            "sha256": checksum,
            "source_sha256": PARENT,
            "calibration_sha256": TRAIN,
            "packed_parent_sha256": ORIGINAL_PACKED_Q4,
        }
        write(stage / "compact-mtp.json", meta)
        shutil.copyfile(bundle / "mtplx_runtime.json", stage / "mtplx_runtime.json")
        write(
            stage / "recovery.json",
            {
                "experts": experts,
                "groups_changed": changed,
                "train_rows": len(train),
                "sha256": checksum,
            },
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "bundle", "capture", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    fit(**vars(parser.parse_args()))
