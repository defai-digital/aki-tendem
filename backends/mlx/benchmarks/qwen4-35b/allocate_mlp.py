"""Screen per-layer dense draft widths at the same total parameter count on public traces."""

import argparse
import json
from pathlib import Path

import torch
from calibrate import PARENT, digest
from distill_mlp import LAYERS, WIDTH, activations, receipt
from safetensors import safe_open

WIDTHS = tuple(range(3072, WIDTH + 1, 384))


def choose_widths(curves, budget):
    """Minimize summed per-layer relative squared error for a fixed channel budget."""
    states = {0: (0.0, ())}
    for curve in curves:
        options = {}
        for subtotal, (error, widths) in states.items():
            for width, residual in curve.items():
                total = subtotal + width
                if total > budget:
                    continue
                candidate = (error + residual, (*widths, width))
                if total not in options or candidate < options[total]:
                    options[total] = candidate
        states = options
    if budget not in states:
        raise ValueError("no allocation fits the exact budget")
    return states[budget][1]


def residual_curve(x, down, order, widths):
    """Accumulate the dropped output in channel order, preserving cross-channel terms."""
    total = (x @ down.T).square().sum().item()
    if total <= 0:
        raise ValueError("layer has no reference output energy")
    lost = torch.zeros((len(x), len(down)), dtype=x.dtype)
    end = len(order)
    result = {}
    for width in sorted(widths, reverse=True):
        dropped = order[width:end]
        if len(dropped):
            lost += x[:, dropped] @ down[:, dropped].T
        result[width] = lost.square().sum().item() / total
        end = width
    return result


def screen(parent, train, validation):
    if digest(parent / "model.safetensors") != PARENT:
        raise ValueError("expected the pinned public draft")
    tr, val = receipt(train), receipt(validation)
    if any(
        tr.get(k) != val.get(k)
        for k in ("engine_sha256", "target_index_sha256", "tokenizer_sha256")
    ):
        raise ValueError("incompatible calibration captures")
    if {tuple(r["token_ids"]) for r in tr["requests"]} & {
        tuple(r["token_ids"]) for r in val["requests"]
    }:
        raise ValueError("overlapping calibration requests")
    training, validation_curves = [], []
    with safe_open(parent / "model.safetensors", framework="pt") as weights:
        for layer in range(LAYERS):
            down = weights.get_tensor(f"layers.{layer}.mlp.down_proj.weight").float()
            x = activations(train, layer, tr["rounds"])
            v = activations(validation, layer, val["rounds"])
            order = (x.square().mean(0) * down.square().sum(0)).argsort(
                descending=True, stable=True
            )
            training.append(residual_curve(x, down, order, WIDTHS))
            validation_curves.append(residual_curve(v, down, order, WIDTHS))
    allocations = {}
    for uniform in (4608, 5376):
        selected = choose_widths(training, LAYERS * uniform)
        base = sum(c[uniform] for c in validation_curves)
        fitted = sum(c[w] for c, w in zip(validation_curves, selected, strict=True))
        allocations[uniform] = {
            "widths": selected,
            "total_channels": sum(selected),
            "uniform_validation_layer_mean_relative_mse": base / LAYERS,
            "selected_validation_layer_mean_relative_mse": fitted / LAYERS,
            "relative_change_pct": 100 * (fitted / base - 1),
        }
    return {
        "parent_sha256": PARENT,
        "train_receipt_sha256": digest(train / "receipt.json"),
        "validation_receipt_sha256": digest(validation / "receipt.json"),
        "scope": "Public trajectories, prompt-weighted activations, BF16 public weights in FP32 arithmetic. Per-layer uncorrected output error before compensation. This screen does not measure student trajectories, task quality or speed.",
        "train_curves": training,
        "validation_curves": validation_curves,
        "allocations": allocations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "train", "validation"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    print(json.dumps(screen(args.parent, args.train, args.validation), indent=2))
