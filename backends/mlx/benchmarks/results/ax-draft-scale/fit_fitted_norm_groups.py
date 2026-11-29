"""Fit the final draft RMSNorm scale against native target-verified proposal rivals."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from fit_fitted_candidate_bias import load_examples


def read_group_scores(log):
    rows = {}
    pattern = re.compile(r'prompt="?([0-9a-f]{64})"? offset=(\d+) groups=(\[[^\]]+\])')
    with log.open() as stream:
        for line in stream:
            if "AX fitted first-proposal group scores" not in line:
                continue
            match = pattern.search(line)
            if not match:
                raise ValueError("malformed group-score trace")
            key = (match[1], int(match[2]))
            scores = np.asarray(json.loads(match[3]), dtype=np.float32)
            if scores.shape != (8 * 80,) or not np.isfinite(scores).all():
                raise ValueError(f"invalid group scores for {key}")
            scores = scores.reshape(8, 80)
            if key in rows and not np.array_equal(rows[key], scores):
                raise ValueError(f"conflicting repeated features at {key}")
            rows[key] = scores
    if not rows:
        raise ValueError("no fitted group scores")
    return rows


def fit(samples):
    ids, logits, labels, features = samples
    match = ids == labels[:, None]
    eligible = match.any(axis=1)
    if not eligible.any():
        raise ValueError("no reachable training labels")
    features = features[eligible]
    scores = logits[eligible]
    labels = match[eligible].argmax(axis=1)
    # Only relative logits affect this objective. Center before computing
    # gradients and leave positions with missing rivals in the evaluation.
    features = features - features.mean(axis=1, keepdims=True)
    delta = np.zeros(features.shape[2])
    moment = np.zeros_like(delta)
    variance = np.zeros_like(delta)
    for step in range(1, 81):
        pred = scores + features @ delta
        prob = np.exp(pred - pred.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        prob[np.arange(len(labels)), labels] -= 1
        gradient = np.einsum("nkg,nk->g", features, prob) / len(labels) + 0.25 * delta
        moment = 0.9 * moment + 0.1 * gradient
        variance = 0.99 * variance + 0.01 * gradient**2
        delta -= 0.01 * (moment / (1 - 0.9**step)) / (np.sqrt(variance / (1 - 0.99**step)) + 1e-8)
        delta = np.clip(delta, -0.125, 0.125)
    return delta


def correct(samples, delta):
    ids, scores, labels, features = samples
    chosen = (scores + features @ delta).argmax(axis=1)
    return int((ids[np.arange(len(ids)), chosen] == labels).sum())


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("head", "prompts", "generated", "teacher", "log", "parent", "target", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    runtime = json.loads((args.target / "mtplx_runtime.json").read_text())
    manifest = json.loads((args.parent / "ax-draft.json").read_text())
    source = args.parent / "ax-draft.safetensors"
    if runtime.get("mtp_norm_layout") != "raw_hf_delta" or manifest["student_sha256"] != file_hash(
        source
    ):
        parser.error("expected the bound parent checkpoint and raw Hugging Face MTP norms")
    if manifest["target_sha256"] != file_hash(args.target / "axquant_manifest.json"):
        parser.error("target manifest differs from the parent binding")
    head = json.loads(args.head.read_text())
    vocab = {t: i for i, t in enumerate(head["tokens"])}
    if head["tokens"] != sorted(vocab) or len(vocab) != len(head["bias"]):
        parser.error("expected a sorted compact readout with one bias per token")
    samples, dev, skipped = load_examples(args, vocab, read_group_scores(args.log))
    delta = fit(samples["fit"])
    scales = [0.0, 0.5, 1.0]
    trials = [
        {split: correct(rows, delta * scale) for split, rows in samples.items()} for scale in scales
    ]
    best = max(range(len(scales)), key=lambda i: trials[i]["development"])
    scale = scales[best]
    report = dict(
        scale=scale,
        trials=dict(zip(scales, trials, strict=True)),
        development_groups=dev,
        positions={k: len(v[2]) for k, v in samples.items()},
        excluded_after_divergence=skipped,
        source_checkpoint=manifest["student_sha256"],
        source_readout=file_hash(args.head),
        source_log=file_hash(args.log),
        relative_norm_gain=(delta * scale).tolist(),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    if scale:
        import mlx.core as mx

        mx.set_default_device(mx.cpu)
        weights = mx.load(str(source))
        key = "mtp.norm.weight"
        original = weights[key]
        gain = mx.array(np.repeat(1.0 + delta * scale, 64).astype(np.float32))
        if original.shape != gain.shape:
            raise ValueError("normalization channels do not match recorded features")
        weights[key] = ((1 + original.astype(mx.float32)) * gain - 1).astype(original.dtype)
        checkpoint = args.output / "ax-draft.safetensors"
        mx.save_safetensors(str(checkpoint), weights, metadata={"format": "mlx"})
        manifest["student_sha256"] = file_hash(checkpoint)
        (args.output / "ax-draft.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"positions": report["positions"], "scale": scale, "trials": trials}))


if __name__ == "__main__":
    main()
