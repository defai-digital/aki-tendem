"""Time just the context projections on Metal for one token and a short prefill."""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from calibrate import CONFIG, PARENT, digest


def measure(parent, fit, rank):
    if (
        digest(parent / "model.safetensors") != PARENT
        or digest(parent / "config.json") != CONFIG
    ):
        raise ValueError("unexpected parent")
    candidate = fit / str(rank)
    meta = json.loads((fit / "fit.json").read_text())["ranks"][str(rank)]
    if (
        digest(candidate / "model.safetensors") != meta["weights"]
        or digest(candidate / "config.json") != meta["config"]
    ):
        raise ValueError("unexpected fitted model")
    public = mx.load(str(parent / "model.safetensors"))
    student = mx.load(str(candidate / "model.safetensors"))
    full_kv = mx.concatenate(
        [
            public[f"layers.{i}.self_attn.{key}_proj.weight"]
            for i in range(5)
            for key in ("k", "v")
        ]
    )
    a, b, gain = public["fc.weight"].T, full_kv.T, public["hidden_norm.weight"]
    c, d = student["fc.weight"].T, student["tendem.context_kv.weight"].T
    mx.eval(a, b, c, d, gain)

    def stock(x):
        return mx.fast.rms_norm(x @ a, gain, 1e-6) @ b

    def reduced(x):
        return mx.fast.rms_norm(x @ c, None, 1e-6 * 2048 / rank) @ d

    mx.random.seed(20261204)
    result = {}
    for length in (1, 48):
        x = mx.random.normal((1, length, 10240)).astype(mx.bfloat16)
        mx.eval(x)
        for fn in (stock, reduced):
            for _ in range(10):
                mx.eval(fn(x))
        times = [[], []]
        for repeat in range(40):
            for slot in range(2):
                lane = (repeat + slot) % 2
                fn = (stock, reduced)[lane]
                start = time.perf_counter_ns()
                for _ in range(8):
                    mx.eval(fn(x))
                times[lane].append((time.perf_counter_ns() - start) / 8000)
        result[str(length)] = {
            "median_us_stock_then_student": [statistics.median(t) for t in times],
            "mean_us_stock_then_student": [statistics.mean(t) for t in times],
            "paired_blocks": len(times[0]),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--rank", type=int, required=True)
    args = p.parse_args()
    print(json.dumps(measure(args.parent, args.fit, args.rank), indent=2))
