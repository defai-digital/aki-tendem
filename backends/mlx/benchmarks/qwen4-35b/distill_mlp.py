"""Fit and export narrower Qwen4 draft MLPs from on-policy BF16 activations."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from calibrate import CONFIG, PARENT, digest
from safetensors.torch import load_file, save_file

WIDTH = 6144
LAYERS = 5
SLOTS = 8


def matched_blocks(source, reference):
    """Preserve shared requests, then apportion the remaining reference blocks."""
    lookup = dict(
        zip(
            (tuple(r["token_ids"]) for r in reference["requests"]),
            reference["rounds"],
            strict=True,
        )
    )
    keys = [tuple(r["token_ids"]) for r in source["requests"]]
    if (
        len(lookup) != len(reference["requests"])
        or len(set(keys)) != len(keys)
        or len(keys) != len(lookup)
    ):
        raise ValueError(
            "block matching requires equally sized panels of distinct requests"
        )
    capacities = np.array(source["rounds"], dtype=np.int64)
    shared = np.array([key in lookup for key in keys])
    if any(
        lookup[key] != n
        for key, n in zip(keys, capacities, strict=True)
        if key in lookup
    ):
        raise ValueError("different round counts on a shared request")
    total = sum(reference["rounds"])
    quotas = np.where(shared, capacities, 1)
    remaining = total - int(quotas.sum())
    available = capacities - quotas
    if not 0 <= remaining <= available.sum():
        raise ValueError("capture cannot match the reference block budget")
    if remaining:
        numerator = remaining * available
        quotas += numerator // available.sum()
        order = np.argsort(-(numerator % available.sum()), kind="stable")
        quotas[order[: total - int(quotas.sum())]] += 1
    # Sample midpoints of equal intervals without repeating any block.
    return [
        ((2 * np.arange(q) + 1) * n // (2 * q)).tolist()
        for n, q in zip(capacities, quotas, strict=True)
    ]


def activations(root, layer, rounds, selected_blocks=None):
    data = np.memmap(root / f"layer-{layer}.bf16", dtype="<u2", mode="r")
    if data.size != sum(rounds) * SLOTS * WIDTH:
        raise ValueError("capture length does not match verification rounds")
    blocks = data.reshape(-1, SLOTS, WIDTH)
    if selected_blocks is not None:
        offsets = np.cumsum([0, *rounds[:-1]])
        indices = np.concatenate(
            [
                offset + np.asarray(ids)
                for offset, ids in zip(offsets, selected_blocks, strict=True)
            ]
        )
        blocks = blocks[indices]
        rounds = list(map(len, selected_blocks))
    values = torch.from_numpy(np.array(blocks)).view(torch.bfloat16).reshape(-1, WIDTH)
    # Equal aggregate importance per request, including the anchor of every block.
    repeats = np.array(rounds) * SLOTS
    weights = np.repeat(1 / np.array(rounds, dtype="float32"), repeats)
    return values.float() * torch.tensor(weights / weights.mean()).sqrt()[:, None]


def fit_layer(weight, train, validation, width, rank, seed):
    """Choose channels by activation energy and fit the lost output on retained inputs."""
    if not 0 < width < weight.shape[1] or not 0 < rank <= min(width, len(train)):
        raise ValueError("invalid student width or regression rank")
    importance = train.square().mean(0) * weight.square().sum(0)
    kept = importance.topk(width).indices.sort().values
    discarded = torch.ones(weight.shape[1], dtype=torch.bool)
    discarded[kept] = False
    x, v = train[:, kept], validation[:, kept]
    lost = train[:, discarded] @ weight[:, discarded].T
    target = validation[:, discarded] @ weight[:, discarded].T

    torch.manual_seed(seed)
    _, _, basis = torch.pca_lowrank(x, q=rank, center=False, niter=2)
    features = x @ basis
    gram = features.T @ features
    gram.diagonal().add_(gram.diag().mean() * 0.015)
    correction = basis @ torch.linalg.solve(gram, features.T @ lost)
    down = (weight[:, kept] + correction.T).bfloat16()

    total = float((validation @ weight.T).square().sum())
    if total <= 0:
        raise ValueError("validation captures have no output energy")

    def relative_error(residual):
        return (float(residual.square().sum()) / total) ** 0.5

    rounded_delta = down.float() - weight[:, kept]
    errors = {
        "uncorrected": relative_error(target),
        "compensated": relative_error(target - v @ rounded_delta.T),
        "unrounded": relative_error(target - v @ correction),
    }
    return kept, down, errors


def receipt(root):
    info = json.loads((root / "receipt.json").read_text())
    rounds = info["rounds"]
    if (
        info["parent_sha256"] != PARENT
        or not rounds
        or len(rounds) != len(info["requests"])
        or any(type(n) is not int or n <= 0 for n in rounds)
    ):
        raise ValueError("inconsistent public-drafter capture")
    return info


def allocation_widths(report, width, train, validation):
    if (
        report["parent_sha256"] != PARENT
        or report["train_receipt_sha256"] != digest(train / "receipt.json")
        or report["validation_receipt_sha256"] != digest(validation / "receipt.json")
    ):
        raise ValueError("allocation and calibration receipts differ")
    widths = report["allocations"][str(width)]["widths"]
    if (
        len(widths) != LAYERS
        or any(
            type(w) is not int or w not in range(3072, WIDTH + 1, 384) for w in widths
        )
        or sum(widths) != LAYERS * width
    ):
        raise ValueError("invalid per-layer channel budget")
    return widths


def fit(
    parent,
    train,
    validation,
    width,
    output,
    allocation=None,
    match_training_capture=None,
):
    if width not in (5376, 4608) or output.exists():
        raise ValueError("use a supported width and a new output directory")
    if (
        digest(parent / "model.safetensors") != PARENT
        or digest(parent / "config.json") != CONFIG
    ):
        raise ValueError("expected the pinned public checkpoint")
    tr, val = receipt(train), receipt(validation)
    if tr["engine_sha256"] != val["engine_sha256"]:
        raise ValueError("the capture binaries differ")
    for key in ("target_index_sha256", "tokenizer_sha256"):
        # Early receipts recorded only the capture engine and draft identity.
        if tr.get(key) != val.get(key):
            raise ValueError(f"training and validation captures differ in {key}")
    training_ids = {tuple(x["token_ids"]) for x in tr["requests"]}
    if training_ids.intersection(tuple(x["token_ids"]) for x in val["requests"]):
        raise ValueError("training and validation requests overlap")
    selection = None
    if match_training_capture is not None:
        ref = receipt(match_training_capture)
        if ref["engine_sha256"] != tr["engine_sha256"] or any(
            tr.get(key) and ref.get(key) and tr[key] != ref[key]
            for key in ("target_index_sha256", "tokenizer_sha256")
        ):
            raise ValueError("mismatched reference capture identity")
        selection = matched_blocks(tr, ref)
    widths = (
        allocation_widths(json.loads(allocation.read_text()), width, train, validation)
        if allocation is not None
        else [width] * LAYERS
    )

    tensors = load_file(parent / "model.safetensors")
    students = {key: dict(tensors) for key in ("student", "uncorrected", "random")}
    metrics = []
    for i, layer_width in enumerate(widths):
        if layer_width == WIDTH:
            metrics.append({"uncorrected": 0.0, "compensated": 0.0, "unrounded": 0.0})
            continue
        prefix = f"layers.{i}.mlp."
        down_key = prefix + "down_proj.weight"
        kept, down, errors = fit_layer(
            tensors[down_key].float(),
            activations(train, i, tr["rounds"], selection),
            activations(validation, i, val["rounds"]),
            layer_width,
            128,
            52840 + i,
        )
        metrics.append(errors)
        random_rows = (
            torch.randperm(WIDTH, generator=torch.Generator().manual_seed(14310 + i))[
                :layer_width
            ]
            .sort()
            .values
        )
        for mode, dest in students.items():
            rows = random_rows if mode == "random" else kept
            for key in ("gate_proj.weight", "up_proj.weight"):
                dest[prefix + key] = tensors[prefix + key][rows].contiguous()
            dest[down_key] = (
                down if mode == "student" else tensors[down_key][:, rows]
            ).contiguous()

    config = json.loads((parent / "config.json").read_text())
    config["intermediate_size"] = width
    if len(set(widths)) > 1:
        config["tendem_layer_intermediate_sizes"] = widths
    artifacts = {}
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for mode, tensors_out in students.items():
            dest = bundle / mode
            dest.mkdir()
            (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            path = dest / "model.safetensors"
            save_file(tensors_out, path)
            check = load_file(path)
            if check.keys() != tensors_out.keys() or any(
                not torch.equal(value, check[k]) for k, value in tensors_out.items()
            ):
                raise ValueError("student tensor round trip differs")
            artifacts[mode] = {
                "width": width,
                "config": digest(dest / "config.json"),
                "weights": digest(path),
                "parameters": sum(t.numel() for t in tensors_out.values()),
            }
            if len(set(widths)) > 1:
                artifacts[mode]["layer_widths"] = widths
        result = {
            "parent_sha256": PARENT,
            "parent_parameters": sum(t.numel() for t in tensors.values()),
            "train_receipt_sha256": digest(train / "receipt.json"),
            "validation_receipt_sha256": digest(validation / "receipt.json"),
            "artifacts": artifacts,
            "validation": metrics,
        }
        if selection is not None:
            result["matched_training_receipt_sha256"] = digest(
                match_training_capture / "receipt.json"
            )
            result["selected_training_blocks"] = selection
        (bundle / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "train", "validation", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(5376, 4608), required=True)
    parser.add_argument(
        "--allocation", type=Path, help="layer-width report from allocate_mlp.py"
    )
    parser.add_argument(
        "--match-training-capture",
        type=Path,
        help="match its block count while preserving shared requests",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    fit(
        args.parent,
        args.train,
        args.validation,
        args.width,
        args.output,
        args.allocation,
        args.match_training_capture,
    )
