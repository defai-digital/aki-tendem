"""Fit a narrower proposal Q4 gated MLP to the full draft's own updates."""
import hashlib
import json

import mlx.core as mx
import numpy as np


PREFIX = "layers.0.mlp."
GATE, UP, DOWN = (PREFIX + name + "_proj" for name in ("gate", "up", "down"))
GROUP = 64


def screen(evaluate, train, dev, held, raw, manifest, destination, wide_positions):
    def matrix(name):
        return raw["mtp." + name + ".weight"]

    _, reached = evaluate(train, capture_ffn=True)
    activations = np.concatenate([x for x, _ in reached])
    updates = np.concatenate([y for _, y in reached])
    del reached
    down = np.asarray(matrix(DOWN).astype(mx.float32))
    # Keep whole original 64-column affine groups in their original order.
    # The prune-only control therefore retains their quantization scales.
    energy = np.mean(activations**2, axis=0) * np.mean(down**2, axis=0)
    group_order = np.argsort(-energy.reshape(-1, GROUP).sum(axis=1), kind="stable")

    def fitted_weights(width):
        groups = np.sort(group_order[:width // GROUP])
        indices = (groups[:, None] * GROUP + np.arange(GROUP)).ravel()
        original = down[:, indices].copy()
        features = activations[:, indices].copy()
        scale = np.maximum(np.sqrt(np.mean(features**2, axis=0)), 1e-5)
        features /= scale
        gram = features.T @ features
        gram.flat[::width + 1] += len(features) * 0.1
        residual = updates - features @ (original * scale).T
        delta = np.linalg.solve(gram, features.T @ residual).T / scale
        return indices, original, delta

    def tensors(indices, weights):
        ix = mx.array(indices.astype(np.int32))
        return {GATE: matrix(GATE)[ix], UP: matrix(UP)[ix], DOWN: mx.array(weights).astype(mx.bfloat16)}

    def score(keys, weights):
        packed = {k: mx.quantize(w, group_size=GROUP, bits=4) for k, w in weights.items()}
        result, _ = evaluate(keys, ffn=packed)
        return result

    baseline = evaluate(dev)[0]
    scores = {}
    best = None
    best_weights = None
    best_score = -1.
    for width in (1024, 2048, 4096):
        indices, original, delta = fitted_weights(width)
        for blend in (0., 0.5, 1.):
            weights = tensors(indices, original + blend * delta)
            result = score(dev, weights)
            assert result['prefix_hits'][:wide_positions] == baseline['prefix_hits'][:wide_positions]
            scores[f"{width}/{blend}"] = result
            print("selection", width, blend, result["mean_prefix"], flush=True)
            # Visit smaller widths first, breaking equal quality in their favor.
            if result["mean_prefix"] > best_score:
                best_score, best, best_weights = result["mean_prefix"], (width, blend), weights
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=False)
        path = destination / "ax-draft.safetensors"
        merged = dict(raw)
        for name, value in best_weights.items():
            merged["mtp." + name + ".weight"] = value
        mx.save_safetensors(str(path), merged)
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        (destination / "ax-draft.json").write_text(json.dumps(
            dict(manifest, inner_size=best[0], student_sha256=sha), indent=2) + "\n")
    held_control = evaluate(held)[0]
    held_selected = score(held, best_weights)
    assert held_selected["prefix_hits"][:wide_positions] == held_control["prefix_hits"][:wide_positions]
    return dict(scope="Recorded code. The configured leading positions use the full draft; subsequent positions use the same fitted narrow FFN. Task-weighted four-token accepted prefixes. Diagnostic task splits; speed requires a native serving test.",
                wide_positions=wide_positions, fit_tasks=len(train), selection_tasks=len(dev), held_tasks=len(held),
                fit_reached_rows=len(activations), selection_baseline=baseline, selection=scores,
                selected_width=best[0], selected_blend=best[1],
                held_baseline=held_control, held_candidate=held_selected)
