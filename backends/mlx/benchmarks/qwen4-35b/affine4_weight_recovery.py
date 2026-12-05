"""Refit the BF16 grid and four-bit codes against each original expert weight group."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from affine4_expert_recovery import unpack
from compact_mtp import DOWN, GATE_UP, INDEX, PARENT, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4, RUNTIME
from native_pair import write
from safetensors.torch import load_file, save_file


def fit_grid(weight, words, scales, biases):
    w = weight.float().reshape(*scales.shape, 64)
    q = unpack(words).reshape_as(w)
    s, b = scales.float().unsqueeze(-1), biases.float().unsqueeze(-1)
    source_s = s
    mean = w.mean(-1, keepdim=True)
    error = (s * q + b - w).square().sum(-1, keepdim=True)
    original_error = error.sum(dtype=torch.float64).item()
    for _ in range(3):
        qm = q.mean(-1, keepdim=True)
        centered = q - qm
        var = centered.square().sum(-1, keepdim=True)
        slope = ((w - mean) * centered).sum(-1, keepdim=True) / var.clamp_min(1e-20)
        new_s = slope.bfloat16().float()
        valid = (var > 0) & (new_s * source_s > 0)
        new_b = (mean - new_s * qm).bfloat16().float()
        new_q = ((w - new_b) / torch.where(valid, new_s, 1.0)).round().clamp(0, 15)
        next_err = (new_s * new_q + new_b - w).square().sum(-1, keepdim=True)
        accept = valid & (next_err < error)
        q, s, b, error = (
            torch.where(accept, new, old)
            for new, old in ((new_q, q), (new_s, s), (new_b, b), (next_err, error))
        )
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    encoded = (q.reshape(*words.shape, 8).long() << shifts).sum(-1).to(torch.uint32)
    return (
        encoded,
        s.squeeze(-1).bfloat16(),
        b.squeeze(-1).bfloat16(),
        original_error,
        error.sum(dtype=torch.float64).item(),
    )


def fit(target, bundle, output):
    validate_target(target)
    if (
        digest(bundle / "mtp.safetensors") != ORIGINAL_PACKED_Q4
        or digest(bundle / "mtplx_runtime.json") != RUNTIME
    ):
        raise ValueError("expected released original affine4 bundle")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    src = load_file(target / "mtp.safetensors")
    weights = load_file(bundle / "mtp.safetensors")
    report = {}
    for k in (GATE_UP, DOWN):
        keys = (k, k + ".scales", k + ".biases")
        result = [torch.empty_like(weights[name]) for name in keys]
        before = after = 0.0
        for e in range(src[k].shape[0]):
            codes, scale, bias, old, new = fit_grid(
                src[k][e], *(weights[name][e] for name in keys)
            )
            for buf, val in zip(result, (codes, scale, bias), strict=True):
                buf[e].copy_(val)
            before += old
            after += new
        if not 0 < after < before:
            raise ValueError("expert weight reconstruction did not improve")
        report[k] = {"initial_sse": before, "final_sse": after}
        weights.update(zip(keys, result, strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        out = stage / "mtp.safetensors"
        save_file(weights, out)
        checksum = digest(out)
        if (
            out.stat().st_size != (bundle / "mtp.safetensors").stat().st_size
            or checksum == ORIGINAL_PACKED_Q4
        ):
            raise ValueError("unexpected precision or unchanged model")
        write(
            stage / "compact-mtp.json",
            {
                "schema": "ax-tendem.compact-mtp.affine4.v1",
                "ranked_channels": 512,
                "fit": "affine4-weight-recovery",
                "source_sha256": PARENT,
                "parent_sha256": PARENT,
                "target_index_sha256": INDEX,
                "sha256": checksum,
                "packed_parent_sha256": ORIGINAL_PACKED_Q4,
            },
        )
        write(stage / "recovery.json", {"tensors": report, "sha256": checksum})
        shutil.copyfile(bundle / "mtplx_runtime.json", stage / "mtplx_runtime.json")
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "bundle", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    fit(**vars(p.parse_args()))
