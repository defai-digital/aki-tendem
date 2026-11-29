"""Compare indexed Q3 matrix-vector products with the parent's singleton scores."""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from screen_factorized_readout import digest, qmm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rows", "head", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--kernel", type=Path, default=Path(__file__).resolve().parents[1] /
                        "backends/mlx/crates/ax-engine-mlx/src/mtp/indexed_q3.metal")
    args = parser.parse_args()
    meta = json.loads((args.rows / "provenance.json").read_text())
    assert digest(args.head) == meta["head_sha256"]
    w = mx.load(str(args.head))
    packed = mx.quantize(mx.dequantize(*[w[k] for k in ("weight", "scales", "biases")],
                                      group_size=64, bits=8).astype(mx.bfloat16), group_size=64, bits=3)
    width = packed[1].shape[1] * 64
    assert width % 512 == 0
    with np.load(args.rows / "diagnostic.npz") as source:
        h = mx.array(source["hidden"]).astype(mx.bfloat16)
    kernel = mx.fast.metal_kernel(name="tendem_indexed_affine_q3",
                                  input_names=["x","rows","packed","scales","offsets"],
                                  output_names=["score"],source=args.kernel.read_text())
    rng = np.random.default_rng(87219)
    result = {}
    for size in (512, 2048, 4096, 8192):
        methods = ("gather_then_qmm", "gather_qmm", "indexed_metal")
        times = {m: [] for m in methods}
        differences = {m: 0 for m in methods}
        argmax_diff = dict(differences)
        worst = dict(differences)
        for iteration in range(36):
            query = h[int(rng.integers(len(h)))][None,:]
            ix = mx.array(rng.choice(len(packed[0]), size, replace=False).astype(np.uint32))
            reference = qmm(query, packed, 3)[0, ix]
            mx.eval(reference, ix, query)
            for m in rng.permutation(methods):
                start = time.perf_counter_ns()
                if m == "gather_then_qmm":
                    out = qmm(query, tuple(v[ix] for v in packed), 3).reshape(-1)
                elif m == "gather_qmm":
                    # Each parent row is an expert with one output channel.
                    parts = [v[:,None,:] for v in packed]
                    out = mx.gather_qmm(query[None,:,:], parts[0], scales=parts[1], biases=parts[2],
                                        rhs_indices=ix, lhs_indices=mx.zeros_like(ix), group_size=64,
                                        bits=3, transpose=True).reshape(-1)
                else:
                    out, = kernel(inputs=[query, ix, *packed], template=[("D",width)],
                                  output_shapes=[(size,)], output_dtypes=[mx.bfloat16],
                                  grid=(32 * (size // 4),1,1), threadgroup=(64,1,1))
                mx.eval(out)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if iteration >= 4:
                    times[m].append(elapsed)
                    differences[m] += int(mx.sum(out.view(mx.uint16) != reference.view(mx.uint16)).item())
                    argmax_diff[m] += int(mx.argmax(out).item() != mx.argmax(reference).item())
                    worst[m] = max(worst[m], float(mx.max(mx.abs(out.astype(mx.float32)-reference)).item()))
        result[size] = {m: dict(median_ms=float(np.median(times[m])), changed_scores=differences[m],
                                checked_scores=size*len(times[m]), changed_winners=argmax_diff[m],
                                max_abs_error=worst[m]) for m in methods}
        print(size,result[size],flush=True)
    args.output.write_text(json.dumps(dict(scope="Indexed Q3 fine projection only. Distinct random parent rows and real diagnostic hidden states, paired and shuffled per trial. Excludes coarse selection, readout bias, verification and server overhead.", device=mx.device_info()["device_name"],
        kernel_sha256=digest(args.kernel), head_sha256=meta["head_sha256"], mlx=mx.__version__, runs=result), indent=2)+"\n")


if __name__ == "__main__":
    main()
