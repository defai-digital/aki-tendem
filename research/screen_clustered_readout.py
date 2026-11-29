"""Fit fixed vocabulary shortlists to clusters of reached draft states."""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from screen_factorized_readout import basis_from_fit, digest, qmm


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def fit_centers(x, domains, groups):
    """Spherical k-means with equal total training weight per domain."""
    _, domain, counts = np.unique(domains, return_inverse=True, return_counts=True)
    weights = 1. / counts[domain]
    rng = np.random.default_rng(934 + groups)
    centers = x[rng.choice(len(x), groups, replace=False, p=weights / weights.sum())].copy()
    for _ in range(16):
        labels = np.argmax(x @ centers.T, axis=1)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, x * weights[:, None])
        active = np.bincount(labels, minlength=groups) > 0
        centers[active] = unit(sums[active])
    return centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rows", "head", "readout", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.rows / "provenance.json").read_text())
    assert digest(args.head) == meta["head_sha256"] and digest(args.readout) == meta["readout_sha256"]
    splits = list(map(set, meta["tasks"].values()))
    assert sum(map(len, splits)) == len(set.union(*splits))
    vocab = json.loads(args.readout.read_text())
    ids = np.array(vocab["tokens"])
    mapping = {int(v): i for i, v in enumerate(ids)}
    bias = mx.array(vocab["bias"], mx.float32)
    packed = mx.load(str(args.head))
    w = mx.quantize(mx.dequantize(*[packed[k] for k in ("weight", "scales", "biases")],
                                 group_size=64, bits=8).astype(mx.bfloat16), group_size=64, bits=3)
    def load(split):
        with np.load(args.rows / (split + ".npz")) as f:
            return f["hidden"], np.array([mapping[int(i)] for i in f["token"]]), f["domain"]
    train, labels, domains = load("fit")
    dev, dev_labels, dev_domains = load("selection")
    mean, basis = basis_from_fit(train, 64, domains)
    def project(x):
        return unit((x - mean) @ basis)
    x = project(train)
    options = (1, 4, 16)
    centers = {n: fit_centers(x, domains, n) for n in options}
    membership = {n: (x @ c.T).argmax(axis=1) for n, c in centers.items()}
    # Keep the closest approach to the winning logit for every vocabulary row,
    # including tokens which never won in this finite training sample.
    peaks = {n: np.full((n, len(ids)), -np.inf, np.float32) for n in options}
    for i in range(0, len(train), 24):
        h = mx.array(train[i:i+24]).astype(mx.bfloat16)
        scores = np.asarray(qmm(h, w, 3).astype(mx.float32) + bias)
        margins = scores - scores.max(axis=1, keepdims=True)
        for n in options:
            part = membership[n][i:i+len(h)]
            for cluster in np.unique(part):
                peaks[n][cluster] = np.maximum(peaks[n][cluster], margins[part == cluster].max(axis=0))
    tables = {}
    for n in options:
        # A small global margin contribution generalizes to sparse clusters.
        ranking = np.maximum(peaks[n], peaks[1][0] - 1.0)
        # Include observed winners even when batched projection flips a near tie.
        ranking[membership[n], labels] = np.inf
        tables[n] = np.argsort(-ranking, axis=1, kind="stable")
    def measure(split, tokens, names, n, k):
        groups = (project(split) @ centers[n].T).argmax(axis=1)
        covered = (tables[n][groups, :k] == tokens[:, None]).any(axis=1)
        return {str(name): [int(covered[names == name].sum()), int(sum(names == name))]
                for name in np.unique(names)}
    candidates = [(n, k) for n in options for k in (512, 1024, 2048, 4096, 8192)]
    development = {(n,k): measure(dev, dev_labels, dev_domains, n, k) for n,k in candidates}
    def criterion(pair):
        recalls = [a / b for a,b in development[pair].values()]
        return (min(recalls) < .995, -min(recalls) if min(recalls) < .995 else 0, pair[1], pair[0])
    n, k = min(candidates, key=criterion)
    test, target, names = load("diagnostic")
    held = measure(test, target, names, n, k)
    # Fixed indices in ascending compact-row order preserve the parent tie rule.
    rows = mx.array(np.sort(tables[n][:,:k], axis=1).astype(np.int32))
    mu, encoder, routes = mx.array(mean), mx.array(basis), mx.array(centers[n].T.copy())
    mx.eval(rows, mu, encoder, routes, w, bias)
    def pick(h, clustered):
        if not clustered:
            return mx.argmax(qmm(h, w, 3).astype(mx.float32) + bias)
        cluster = mx.argmax(((h.astype(mx.float32) - mu) @ encoder) @ routes)
        ix = rows[cluster]
        score = qmm(h, tuple(a[ix] for a in w), 3).astype(mx.float32) + bias[ix]
        return ix[mx.argmax(score)]
    def audit(values, expected):
        reference_route = (project(values) @ centers[n].T).argmax(axis=1)
        qc = {"rows": len(values), "same_routing": 0, "same_q3_winner": 0, "full_q3_matches_recorded": 0}
        for i, vector in enumerate(values):
            query = mx.array(vector[None, :]).astype(mx.bfloat16)
            route = mx.argmax(((query.astype(mx.float32) - mu) @ encoder) @ routes)
            full, limited = pick(query, False), pick(query, True)
            mx.eval(route, full, limited)
            qc["same_routing"] += int(route.item() == reference_route[i])
            qc["same_q3_winner"] += int(full.item() == limited.item())
            qc["full_q3_matches_recorded"] += int(full.item() == expected[i])
        return qc

    audits = {"selection": audit(dev, dev_labels), "diagnostic": audit(test, target)}
    rng = np.random.default_rng(868)
    ms = [[], []]
    agree = 0
    for i, j in enumerate(rng.choice(len(test), 92, replace=False)):
        h = mx.array(test[j:j+1]).astype(mx.bfloat16)
        mx.eval(h)
        output = {}
        for arm in rng.permutation(2):
            start = time.perf_counter_ns()
            pred = pick(h, arm)
            mx.eval(pred)
            duration = (time.perf_counter_ns() - start) / 1e6
            output[arm] = pred.item()
            if i >= 12:
                ms[arm].append(duration)
        if i >= 12:
            agree += output[0] == output[1]
    report = dict(scope="Development device, recorded draft states. Only training rows form cluster tables; selection maximizes worst-domain coverage when the 99.5% per-domain gate is missed. Diagnostic rows used once for the selected configuration. Timings are component-only and exclude target verification.",
                  device=mx.device_info()["device_name"], mlx=mx.__version__, head_sha256=meta["head_sha256"], readout_sha256=meta["readout_sha256"],
                  splits=meta["tasks"], routing_rank=64, selected_clusters=n, selected_rows=k,
                  selection={f"{n}x{k}": v for (n,k),v in development.items()}, diagnostic=held,
                  full_singleton_audit=audits, singleton=dict(measured=80, matching_full_q3=agree, full_ms=float(np.median(ms[0])),
                                 clustered_ms=float(np.median(ms[1]))))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(n, k, held, report["singleton"], flush=True)


if __name__ == "__main__":
    main()
