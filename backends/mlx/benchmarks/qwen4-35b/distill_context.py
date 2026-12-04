"""Distill DFlash2's verified-context projections into a narrower BF16 bottleneck."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from calibrate import CONFIG, PARENT, digest
from safetensors.torch import load_file, save_file

HIDDEN = 2048
EPS = 1e-6
RANKS = (512, 1024, 1536)


def capture_rows(path, requests, answers):
    """Check each prefill and decode frame against the public engine's output."""
    data = path.read_bytes()
    offset = 0
    groups = []
    weights = []
    for request, answer in zip(requests, answers, strict=True):
        prompt = len(request["token_ids"])
        tokens = len(answer["token_ids"])
        cap = request["max_new_tokens"]
        if prompt < 1 or cap < 1 or tokens > cap:
            raise ValueError("invalid context capture request or answer")
        # The engine does not project the last token at the output cap.
        # Early EOS is omitted from the answer after projecting the preceding token.
        updates = tokens - int(tokens == cap)
        for expected in [prompt] + [1] * updates:
            if offset + 4 > len(data):
                raise ValueError("truncated context frame")
            count = int.from_bytes(data[offset : offset + 4], "little")
            offset += 4
            end = offset + count * HIDDEN * 2
            if count != expected or end > len(data):
                raise ValueError("context frame differs from recorded engine answer")
            arr = np.frombuffer(data, dtype="<u2", count=count * HIDDEN, offset=offset)
            groups.append(
                torch.from_numpy(arr.copy()).view(torch.bfloat16).reshape(count, HIDDEN)
            )
            offset = end
        n = prompt + updates
        weights.append(torch.full((n,), 1 / n))
    if offset != len(data) or not groups:
        raise ValueError("unexpected extra frames or empty capture")
    weights = torch.cat(weights)
    return torch.cat(groups).float(), weights / weights.sum()


def read_capture(directory, plan, split):
    receipt = json.loads((directory / "receipt.json").read_text())
    raw = directory / "context.bf16"
    if (
        receipt["parent_sha256"] != PARENT
        or receipt["requests"] != plan[split]
        or receipt["capture_sha256"] != digest(raw)
        or any(
            receipt[key] != plan[key]
            for key in ("tokenizer_sha256", "target_index_sha256")
        )
    ):
        raise ValueError("capture receipt differs from the frozen split or raw bytes")
    return capture_rows(raw, receipt["requests"], receipt["answers"])


def fused_projection(x, weights, basis, stacked_kv, hidden_gain):
    """Initialize from orthogonal projection, then fit residuals in normalized rank space."""
    width, rank = basis.shape
    z = (x @ basis).bfloat16().float()
    scale = torch.rsqrt(z.square().mean(-1, keepdim=True) + EPS * width / rank)
    design = (z * scale).bfloat16().float()
    normalized = (
        (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * hidden_gain)
        .bfloat16()
        .float()
    )
    teacher = normalized @ stacked_kv.T
    folded = (stacked_kv * hidden_gain) @ basis * math.sqrt(width / rank)
    gram = design.T @ (weights[:, None] * design)
    gram.diagonal().add_(0.03 * gram.diagonal().mean())
    residual = teacher - design @ folded.T
    delta = torch.linalg.solve(gram, design.T @ (weights[:, None] * residual))
    return (folded + delta.T).bfloat16().contiguous()


def output_aware_basis(x, weights, leading, kv, gain):
    """Preserve the leading input subspace, then minimize normalized K/V residuals."""
    # Each layer's K and V block gets equal weight, independent of its RMS scale.
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    readout = kv * gain
    teacher = normalized @ readout.T
    block_size = kv.shape[0] // 10
    block_energy = teacher.reshape(len(x), 10, block_size).square().mean(2)
    scales = (weights[:, None] * block_energy).sum(0).clamp_min(1e-10).rsqrt()
    balanced = readout * scales.repeat_interleave(block_size)[:, None]
    residual = balanced - (balanced @ leading) @ leading.T
    output = normalized @ residual.T
    _, directions = torch.linalg.eigh(output.T @ (weights[:, None] * output))
    extra = residual.T @ directions[:, -leading.shape[1] :]
    extra -= leading @ (leading.T @ extra)
    orthogonal, _ = torch.linalg.qr(extra)
    return torch.cat([leading, orthogonal], dim=1)


def fit(parent, capture, plan, output, kv_aware=False):
    if (
        digest(parent / "model.safetensors") != PARENT
        or digest(parent / "config.json") != CONFIG
    ):
        raise ValueError("expected pinned public DFlash2")
    if output.exists():
        raise FileExistsError(output)
    x, weights = read_capture(capture, plan, "train")
    state = load_file(parent / "model.safetensors")
    fc = state["fc.weight"].float()
    gain = state["hidden_norm.weight"].float()
    kv = torch.cat(
        [
            state[f"layers.{i}.self_attn.{name}_proj.weight"]
            for i in range(5)
            for name in ("k", "v")
        ]
    ).float()
    eigenvalues, basis = torch.linalg.eigh(x.T @ (weights[:, None] * x))
    if eigenvalues.sum() <= 0 or not torch.isfinite(eigenvalues).all():
        raise ValueError("invalid training covariance")
    config = json.loads((parent / "config.json").read_text())
    report = {
        "parent_sha256": PARENT,
        "capture_sha256": digest(capture / "context.bf16"),
        "training_requests": len(plan["train"]),
        "training_states": len(x),
        "ranks": {},
    }
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        if kv_aware:
            report["basis"] = "kv-aware"
        for rank in (1024,) if kv_aware else RANKS:
            u = basis[:, -rank:].contiguous()
            energy = eigenvalues[-rank:].sum() / eigenvalues.sum()
            if kv_aware:
                leading = basis[:, -rank // 2 :].contiguous()
                u = output_aware_basis(x, weights, leading, kv, gain)
                energy = (weights * (x @ u).square().sum(1)).sum() / eigenvalues.sum()
            tensors = dict(state)
            tensors["fc.weight"] = (u.T @ fc).bfloat16().contiguous()
            tensors["tendem.context_kv.weight"] = fused_projection(
                x, weights, u, kv, gain
            )
            dest = bundle / str(rank)
            dest.mkdir()
            (dest / "config.json").write_text(
                json.dumps(dict(config, tendem_context_rank=rank), indent=2) + "\n"
            )
            save_file(tensors, dest / "model.safetensors")
            report["ranks"][rank] = {
                "weights": digest(dest / "model.safetensors"),
                "config": digest(dest / "config.json"),
                "parameters": sum(t.numel() for t in tensors.values()),
                "training_energy_retained": float(energy),
            }
        (bundle / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "capture", "plan", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--kv-aware", action="store_true", help="fit the output-aware rank-1024 pilot"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    fit(
        args.parent,
        args.capture,
        json.loads(args.plan.read_text()),
        args.output,
        args.kv_aware,
    )
