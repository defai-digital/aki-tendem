"""Screen PCA candidate retrieval and exact Q3 reranking on reached draft states."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def qmm(x, packed, bits):
    return mx.quantized_matmul(x, packed[0], scales=packed[1], biases=packed[2],
                               group_size=64, bits=bits)


def basis_from_fit(x, max_rank, domains=None):
    if domains is None:
        mean = x.mean(axis=0)
        centered = x - mean
    else:
        _, labels, counts = np.unique(domains, return_inverse=True, return_counts=True)
        weights = (1. / counts[labels]).astype(np.float32)
        mean = np.average(x, axis=0, weights=weights)
        centered = (x - mean) * np.sqrt(weights[:, None])
    rng = np.random.default_rng(64113)
    omega = rng.standard_normal((x.shape[1], max_rank + 16), dtype=np.float32)
    q = np.linalg.qr(centered @ omega, mode="reduced")[0]
    q = np.linalg.qr(centered @ (centered.T @ q), mode="reduced")[0]
    _, _, vt = np.linalg.svd(q.T @ centered, full_matrices=False)
    return mean, np.ascontiguousarray(vt[:max_rank].T)


def logit_basis(basis, keys, coordinates, row_weights, vocab_weights):
    """Factor the vocabulary and queries to minimize weighted logit error."""
    covariance = coordinates.T.astype(np.float64) @ (coordinates * row_weights[:, None])
    variance = np.trace(covariance) / len(covariance)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("logit fitting requires finite, nonconstant training features")
    covariance.flat[::len(covariance) + 1] += 1e-8 * variance
    lower = np.linalg.cholesky(covariance)
    weighted_keys = keys @ lower
    _, vectors = np.linalg.eigh(weighted_keys.T @ (vocab_weights[:, None] * weighted_keys))
    directions = vectors[:, ::-1]
    encoder = basis @ np.linalg.solve(lower.T, directions)
    return encoder.astype(np.float32), (weighted_keys @ directions).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rows", "head", "readout", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--export", type=Path, help="Write a native MLX retrieval sidecar in a new directory")
    parser.add_argument("--selection-recall", type=float, default=0.99,
                        help="Minimum selection-set parent-token coverage used to choose a sidecar")
    parser.add_argument("--candidate-counts", nargs="+", type=int, default=[32, 128, 512])
    parser.add_argument("--balance-domains", action="store_true", help="Give each training domain equal PCA weight")
    parser.add_argument("--basis-objective", choices=("hidden", "logits", "winners"), default="hidden",
                        help="Order coarse directions by hidden variance or weighted logit reconstruction")
    a = parser.parse_args()
    if not 0 < a.selection_recall <= 1:
        parser.error("--selection-recall must be in (0, 1]")
    provenance = json.loads((a.rows / "provenance.json").read_text())
    assert digest(a.head) == provenance["head_sha256"] and digest(a.readout) == provenance["readout_sha256"]
    splits = {name: set(tasks) for name, tasks in provenance["tasks"].items()}
    assert sum(map(len, splits.values())) == len(set.union(*splits.values()))
    def load(name):
        with np.load(a.rows / (name + ".npz")) as f:
            return f["hidden"], f["token"], f["depth"]
    vocab = json.loads(a.readout.read_text())
    ids = np.asarray(vocab["tokens"])
    token_index = {int(v): i for i, v in enumerate(ids)}
    bias = mx.array(vocab["bias"], mx.float32)
    src = mx.load(str(a.head))
    w8 = tuple(src[k] for k in ("weight", "scales", "biases"))
    full = mx.quantize(mx.dequantize(*w8, group_size=64, bits=8).astype(mx.bfloat16), group_size=64, bits=3)
    mx.eval(full)
    ranks, counts = (64, 128, 256, 512), sorted(set(a.candidate_counts))
    if not all(8 <= k <= len(ids) for k in counts):
        parser.error("candidate count must be at least eight and fit the compact vocabulary")
    with np.load(a.rows / "fit.npz") as fit:
        mean, basis = basis_from_fit(fit["hidden"], max(ranks), fit["domain"] if a.balance_domains else None)
    # Low-rank scoring is quantized in the same format used in the timed graph.
    b = mx.array(basis)
    center = mx.array(mean)
    coarse_chunks, offsets = [], []
    for start in range(0, len(ids), 2048):
        rows = tuple(v[start:start + 2048] for v in full)
        dense = mx.dequantize(*rows, group_size=64, bits=3).astype(mx.float32)
        coarse_chunks.append((dense @ b).astype(mx.bfloat16))
        offsets.append(dense @ center)
        mx.eval(coarse_chunks[-1], offsets[-1])
    projections = mx.concatenate(coarse_chunks)
    intercept = mx.concatenate(offsets) + bias
    encoder = basis
    if a.basis_objective != "hidden":
        # Whiten query coordinates, then retain the right singular directions
        # of vocabulary rows in those coordinates. The inverse factors cancel
        # when all dimensions are retained. Both transformations are fitted
        # offline and folded into the same two inference matrices.
        with np.load(a.rows / "fit.npz") as fit:
            z = (fit["hidden"] - mean) @ basis
            row_weights = np.full(len(z), 1./len(z))
            if a.balance_domains:
                _, inverse, freqs = np.unique(fit["domain"], return_inverse=True, return_counts=True)
                row_weights = 1./(len(freqs)*freqs[inverse])
            importance = np.full(len(ids), 1. / len(ids))
            if a.basis_objective == "winners":
                winners = np.array([token_index.get(int(v), -1) for v in fit["token"]])
                if np.any(winners < 0):
                    raise ValueError("training winners must belong to the parent compact readout")
                freq = np.bincount(winners, weights=row_weights, minlength=len(ids))
                importance = .5 * importance + .5 * freq
        encoder, keys = logit_basis(basis, np.asarray(projections.astype(mx.float32)),
                                    z, row_weights, importance)
        projections = mx.array(keys).astype(mx.bfloat16)
    encoders = {r: mx.array(encoder[:, :r]).astype(mx.bfloat16) for r in ranks}
    heads = {r: mx.quantize(projections[:, :r], group_size=64, bits=8) for r in ranks}
    mx.eval(heads, intercept, encoders)
    def coarse(h, r):
        z = (h.astype(mx.float32) - center).astype(mx.bfloat16) @ encoders[r]
        return qmm(z, heads[r], 8).astype(mx.float32) + intercept
    def recall(data, rank, counts):
        h, tokens, depth = data
        labels = np.array([token_index[int(v)] for v in tokens])
        positions = []
        for i in range(0, len(h), 16):
            score = np.asarray(coarse(mx.array(h[i:i+16]), rank))
            y = labels[i:i+len(score)]
            gold = score[np.arange(len(score)), y, None]
            # Adversely rank ties for the recall estimate.
            positions.extend((score >= gold).sum(axis=1).tolist())
        places = np.asarray(positions)
        return {k: dict(count=len(h), covered=int((places<=k).sum()),
                        covered_by_depth=[int(((places<=k)&(depth==j)).sum()) for j in range(4)],
                        rows_by_depth=[int((depth==j).sum()) for j in range(4)]) for k in counts}
    selection = load("selection")
    metrics = {r: recall(selection, r, counts) for r in ranks}
    candidates = [(r,k) for r in ranks for k in counts]
    def read_bytes(pair):
        r,k = pair
        return r*(len(ids)+2*len(mean)) + k*len(mean)*3/8
    eligible = [(r,k) for r,k in candidates if metrics[r][k]["covered"] >= a.selection_recall*len(selection[1])]
    selected = min(eligible, key=read_bytes) if eligible else min(
        candidates, key=lambda p: (-metrics[p[0]][p[1]]["covered"], read_bytes(p)))
    r,k = selected
    if a.export is not None:
        a.export.mkdir(parents=True, exist_ok=False)
        path = a.export / "retrieval.safetensors"
        w, scales, biases = heads[r]
        mx.save_safetensors(str(path), dict(center=center, encoder=encoders[r],
                                            weight=w, scales=scales, biases=biases, intercept=intercept))
        artifact = dict(version=1, rank=r, candidates=k, parent_sha256=digest(a.readout),
                        payload_sha256=digest(path))
        (a.export/"retrieval.json").write_text(json.dumps(artifact,indent=2)+"\n")
    diagnostic = load("diagnostic")
    held = recall(diagnostic, r, [k])[k]
    # Each candidate gather stays on the device. Ascending compact-row order
    # preserves the parent's first-index argmax rule on a fine-score tie.
    def predict(h, approximate):
        if not approximate:
            return mx.argmax(qmm(h, full, 3).astype(mx.float32) + bias, axis=-1)
        candidates = mx.argpartition(-coarse(h, r)[0], kth=k-1)[:k]
        ordered = mx.sort(candidates)
        refined = qmm(h, tuple(w[ordered] for w in full), 3).astype(mx.float32) + bias[ordered]
        return ordered[mx.argmax(refined, axis=-1)]
    rng = np.random.default_rng(6831)
    ms = {False: [], True: []}
    matches = 0
    for i, ix in enumerate(rng.choice(len(diagnostic[0]), 92, replace=False)):
        h = mx.array(diagnostic[0][ix:ix+1]).astype(mx.bfloat16)
        mx.eval(h)
        outputs = {}
        for mode in rng.permutation([False, True]):
            start = time.perf_counter_ns()
            val = predict(h, bool(mode))
            mx.eval(val)
            elapsed = (time.perf_counter_ns()-start)/1e6
            outputs[bool(mode)] = val.item()
            if i>=12:
                ms[bool(mode)].append(elapsed)
        if i>=12:
            matches += outputs[True] == outputs[False]
    result = dict(scope="M4 development device. Frozen reached MTP states, not an autoregressive rollout or server benchmark. Coverage counts include the first rejected draft position. Matched singleton readout timings in randomized order.",
                  fit_rows=len(load("fit")[1]), source=provenance, selection=metrics, selected_rank=r,
                  selected_candidates=k, basis_objective=a.basis_objective, balanced_domains=a.balance_domains, required_selection_recall=a.selection_recall, selection_met_target=bool(eligible), diagnostic=held,
                  singleton=dict(measured=80, matching_parent=matches, full_median_ms=float(np.median(ms[False])),
                                 candidate_median_ms=float(np.median(ms[True])),
                                 paired_delta_ms=float(np.median(np.array(ms[True])-ms[False]))))
    a.output.write_text(json.dumps(result, indent=2)+"\n")
    print(r,k,held,result["singleton"],flush=True)


if __name__ == "__main__":
    main()
