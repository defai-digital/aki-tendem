"""Compare deployed and preprojected vocabulary readouts at identical four-stream prefixes."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from compact_mtp import digest
from direct_features import read
from feature_basis import inputs, score_predictions
from feature_distill import multilingual
from feature_streams import load_streams, prefix_features
from feature_student import pairs
from safetensors.torch import load_file
from stream_verify_budget import budget


def run(rows, extra, fresh, streams, target, models, gate, output):
    if output.exists():
        raise FileExistsError(output)
    orig, _, _, _, head = inputs(rows, extra, target)
    orig["multilingual"] = read(fresh, "multilingual", multilingual())
    data, meta = load_streams(streams, orig)
    fit = json.loads((models / "results.json").read_bytes())
    if meta["sha256"] != fit["stream_capture"]:
        raise ValueError("unexpected prefix capture")
    name = fit["selected_on_validation"]
    bundle = fit["arms"][name]["bundle"]
    path = models / name / "token_fit.safetensors"
    if digest(path) != bundle["weights"]["token_fit"]:
        raise ValueError("unexpected stream student")
    model = load_file(path)
    enc, D, b = [
        mx.array(model[k].float().numpy()) for k in ("encoder", "decoder", "bias")
    ]
    A = (head.astype(mx.float32) @ D.T).astype(mx.bfloat16)
    offset = (head.astype(mx.float32) @ b).astype(mx.bfloat16)
    mx.eval(A, offset, head, enc, D, b)
    cost = json.loads(gate.read_bytes())
    s = cost["single_ms"]
    t = cost["pair_ms"]

    def readout(xs, fused):
        z = xs @ enc
        return (
            z.astype(mx.bfloat16) @ A.T + offset
            if fused
            else (z @ D + b).astype(mx.bfloat16) @ head.T
        )

    def top(logits):
        # Two parallel reductions determine the maximum and the best remaining
        # score. The argmax tie-break is the first vocabulary ID.
        ids = mx.argmax(logits, axis=1, keepdims=True)
        first = mx.take_along_axis(logits, ids, axis=1)
        masked = mx.put_along_axis(
            logits, ids, mx.array(-float("inf"), dtype=logits.dtype), axis=1
        )
        return ids.flatten(), (
            first.flatten().astype(mx.float32)
            - mx.max(masked, axis=1).astype(mx.float32)
        )

    panels = (
        "validation",
        "confirmation",
        "evolution-panel",
        "ranked-head-holdout",
        "multilingual",
    )
    results = {}
    for panel in panels:
        runs = data[panel]
        before, _ = pairs(runs)
        x = mx.array(prefix_features(before, bundle["prefix_input"]).numpy())
        layout = np.cumsum([len(g) - 1 for g in runs])
        all_preds = []
        for fused in (False, True):
            pred = []
            margins = []
            for i in range(0, len(before), 32):
                ids, delta = top(readout(x[i : i + 32], fused))
                pred.extend(ids.tolist())
                margins.extend(delta.tolist())
            all_preds.append((np.array(pred), np.array(margins)))
        base, alt = all_preds
        if (
            score_predictions(runs, base[0])["per_request"]
            != fit["arms"][name][panel]["per_request"]
        ):
            raise ValueError("canonical readout changed live replay")

        cut = layout[:-1]
        alt_runs = list(zip(np.split(alt[0], cut), np.split(alt[1], cut), strict=True))
        if panel == "validation":
            thresholds = [np.inf, *np.unique(alt[1])[::-1]]
            selected = max(
                thresholds,
                key=lambda th: budget(runs, alt_runs, th, s, t)["target_ms_saved"],
            )
        res = budget(runs, alt_runs, selected, s, t)
        results[panel] = {
            "agreement": int((base[0] == alt[0]).sum()),
            "positions": len(before),
            "fused_proposals": score_predictions(runs, alt[0]),
            "gated_target": res,
        }
        if panel != "validation":
            continue
        elapsed = [[], []]
        observed = [[], []]
        warmup = mx.array(np.array(x[:1]))
        for _ in range(4):
            for fused in (False, True):
                mx.eval(*top(readout(warmup, fused)))
        # Each request contributes its first four available transitions. Explicit
        # host synchronization includes the greedy ID and confidence result.
        for j, (start, stop) in enumerate(
            zip(np.r_[0, layout[:-1]], layout, strict=True)
        ):
            for offset_in_prompt in range(min(4, stop - start)):
                row = mx.array(
                    np.array(x[start + offset_in_prompt : start + offset_in_prompt + 1])
                )
                mx.eval(row)
                for arm in (
                    (0, 1, 1, 0) if (j + offset_in_prompt) % 2 == 0 else (1, 0, 0, 1)
                ):
                    begin = perf_counter_ns()
                    token, margin = top(readout(row, bool(arm)))
                    out = (token.item(), margin.item())
                    elapsed[arm].append(perf_counter_ns() - begin)
                    observed[arm].append(out)
        results[panel]["microbenchmark"] = {
            "calls_per_arm": len(elapsed[0]),
            "elapsed_ns": elapsed,
            "mean_ms": [1e-6 * np.mean(v) for v in elapsed],
            "singleton_id_agreement": sum(
                a[0] == b[0] for a, b in zip(*observed, strict=True)
            ),
            "includes": "encoder, readout, argmax, top-two margin, host synchronization; excludes feature extraction and verifier",
        }
    report = {
        "fits_sha256": digest(models / "results.json"),
        "gate_sha256": digest(gate),
        "fused_matrix_and_bias_bytes": A.nbytes + offset.nbytes,
        "threshold": None if np.isinf(selected) else float(selected),
        "panels": results,
    }
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "rows",
        "extra",
        "fresh",
        "streams",
        "target",
        "models",
        "gate",
        "output",
    ):
        p.add_argument("--" + flag, type=Path, required=True)
    run(**vars(p.parse_args()))
