"""Probe which target labels the fixed student readout can express at a bounded latent norm."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
import torch
from compact_mtp import digest
from direct_features import read
from feature_basis import exposure_counts, inputs
from feature_distill import multilingual
from feature_student import features, norm, pairs, tensor
from safetensors.torch import load_file, save_file


def bounded(value, radius):
    length = mx.sqrt(mx.sum(value * value, axis=-1, keepdims=True))
    return value * mx.minimum(1.0, radius / mx.maximum(length, 1e-12))


def check(coords, decoder, bias, head):
    hidden = (coords @ decoder + bias).astype(mx.bfloat16)
    return mx.argmax(hidden @ head.T, axis=1)


def witnesses(labels, projected, offset, decoder, bias, head, radius):
    coords = np.zeros((len(labels), decoder.shape[0]), dtype=np.float32)
    hit = np.zeros(len(labels), dtype=bool)
    for start in range(0, len(labels), 32):
        ids = mx.array(labels[start : start + 32].astype(np.int32))
        z = mx.zeros((len(ids), decoder.shape[0]))
        found = mx.zeros((len(ids),), dtype=mx.bool_)
        target = projected[ids]
        # Each row gets its own supervised latent. Freeze the first witness that
        # succeeds under the actual two-stage readout, including its BF16 cast.
        for step in range(25):
            found = found | (check(z, decoder, bias, head) == ids)
            if step == 24 or mx.all(found).item():
                break
            logits = z @ projected.T + offset
            direction = target - mx.softmax(logits, axis=-1, precise=True) @ projected
            step_size = radius if step == 0 else radius * 0.20
            delta = direction * (
                step_size
                / mx.maximum(
                    mx.sqrt(mx.sum(direction**2, axis=1, keepdims=True)), 1e-12
                )
            )
            z = mx.where(found[:, None], z, bounded(z + delta, radius))
            mx.eval(z, found)
        coords[start : start + len(ids)] = np.asarray(z)
        hit[start : start + len(ids)] = np.asarray(found)
    return coords, hit


def run(rows, extra, fresh, target, models, output):
    if output.exists():
        raise FileExistsError(output)
    groups, receipts, _, _, head = inputs(rows, extra, target)
    groups["multilingual"] = read(fresh, "multilingual", multilingual())
    report = json.loads((models / "results.json").read_bytes())
    captures = {s: r["sha256"] for s, r in receipts.items()}
    captures["multilingual"] = digest(fresh / "multilingual.bin")
    if captures != report["captures"]:
        raise ValueError("oracle capture differs from serving study")
    path = models / "sampled/token_fit.safetensors"
    if digest(path) != report["arms"]["sampled"]["bundle"]["weights"]["token_fit"]:
        raise ValueError("unexpected witness reference model")
    model = load_file(path)
    for arm in ("hard", "soft"):
        p = models / arm / "token_fit.safetensors"
        if digest(p) != report["arms"][arm]["bundle"]["weights"]["token_fit"]:
            raise ValueError("different fitted checkpoint")
        other = load_file(p)
        if any(not torch.equal(model[k], other[k]) for k in ("decoder", "bias")):
            raise ValueError("students do not share their readout")
    D = model["decoder"].float()
    b = model["bias"].float()
    decoder, bias = mx.array(D.numpy()), mx.array(b.numpy())
    projected = head.astype(mx.float32) @ decoder.T
    offset = head.astype(mx.float32) @ bias
    a, _ = pairs(groups["train"] + groups["extra_train"])
    radius = torch.quantile(
        torch.linalg.vector_norm(
            features(a, "joint") @ model["encoder"].float(), dim=1
        ),
        0.95,
    ).item()
    panels = (
        "validation",
        "confirmation",
        "evolution-panel",
        "ranked-head-holdout",
        "multilingual",
    )
    labels = np.unique(np.concatenate([pairs(groups[s])[1]["token"] for s in panels]))
    coords, hit = witnesses(labels, projected, offset, decoder, bias, head, radius)
    vocabs = [np.unique(pairs(groups[s])[1]["token"]) for s in ("train", "extra_train")]
    stats = {}
    inverse = torch.linalg.pinv(D)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "witness"
        work.mkdir()
        archive = work / "witnesses.safetensors"
        save_file(
            {
                "token_ids": torch.tensor(labels.astype(np.int32)),
                "coordinate": torch.from_numpy(coords),
            },
            archive,
        )
        saved = load_file(archive)
        actual = []
        if not np.array_equal(saved["token_ids"].numpy(), labels):
            raise ValueError("witness ID map changed")
        for chunk in saved["coordinate"].split(32):
            actual.extend(check(mx.array(chunk.numpy()), decoder, bias, head).tolist())
        if (
            not np.array_equal(np.asarray(actual) == labels, hit)
            or np.linalg.norm(coords, axis=1).max() > radius * 1.00001
        ):
            raise ValueError("exported witness or norm constraint failed")
        for s in panels:
            _, g = pairs(groups[s])
            gold = g["token"]
            # Give the oracle the actual future target state and find the closest
            # normalized hidden vector in the student's affine output subspace.
            nearest = (norm(tensor(g, "hidden")) - b) @ inverse
            pred = []
            for chunk in nearest.split(32):
                pred.extend(
                    check(mx.array(chunk.numpy()), decoder, bias, head).tolist()
                )
            ids = np.searchsorted(labels, gold)
            stats[s] = {
                "transitions": len(g),
                "unique_labels": len(np.unique(gold)),
                "reachable_unique_labels": int(hit[np.unique(ids)].sum()),
                "witness": exposure_counts(gold, np.asarray(actual)[ids], *vocabs),
                "projected_future": exposure_counts(gold, np.asarray(pred), *vocabs),
            }
        out = {
            "method": "one supervised coordinate per label; 24 bounded updates; deployed BF16 readout",
            "coordinate_radius_train_p95": radius,
            "unique_labels": len(labels),
            "recovered_unique_labels": int(hit.sum()),
            "fits_sha256": digest(models / "results.json"),
            "witness_sha256": digest(archive),
            "panels": stats,
        }
        (work / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("rows", "extra", "fresh", "target", "models", "output"):
        p.add_argument("--" + flag, required=True, type=Path)
    torch.set_num_threads(4)
    run(**vars(p.parse_args()))
