"""Time the DFlash2 drafter's matrix products in BF16 and as NVFP4 GEMMs at draft-block row counts.

The drafter's five layers are served in BF16. This times each of their projections as `F.linear` in
BF16 and as `flashinfer.mm_fp4` (4-bit weights and 4-bit activations, the format of the target pack's
MLP), plus the activation quantization an NVFP4 product needs first, at the rows of a draft block.
The sum over a forward pass is an upper bound on what a 4-bit drafter can take off a round: it
leaves out attention, normalisation, the output head and the selector, which do not change.

    python draft_gemm.py --rows 16 32 --out draft-gemm.json

Weights and activations are random (the time does not depend on the values). Every product cycles
through weight copies of at least four times the L2 cache, so weights stream from device memory as
in a forward pass. Method and timing loop follow ax-engine-sglang's `nvfp4_gemm_backends.py`.
"""
import argparse
import json
from pathlib import Path

import torch

# (rows out, columns in), and how many of each one forward pass runs
SHAPES = {
    "mlp.gate_proj": ((17408, 5120), 5), "mlp.up_proj": ((17408, 5120), 5), "mlp.down_proj": ((5120, 17408), 5),
    "attn.q_proj": ((4096, 5120), 5), "attn.k_proj": ((1024, 5120), 5), "attn.v_proj": ((1024, 5120), 5),
    "attn.o_proj": ((5120, 4096), 5), "conv.kernel_projection": ((1280, 5120), 10), "fc": ((5120, 25600), 1),
}
FP4_MAX, FP8_MAX = 6.0, 448.0


def quantize(x):
    import flashinfer
    global_sf = (FP8_MAX * FP4_MAX / x.float().abs().max()).to(torch.float32)
    packed, sf = flashinfer.fp4_quantize(x, global_sf, 16, False, True)
    return packed, sf, global_sf


def time_graph(run, reps, trials):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(reps):
            run(i)
    samples = []
    for _ in range(trials):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / reps)
    samples.sort()
    return samples[len(samples) // 2]


def measure(run, reps, trials):
    try:
        for i in range(3):
            run(i)
        torch.cuda.synchronize()
        return {"us": time_graph(run, reps, trials)}
    except Exception as error:  # a backend that does not support the shape or the GPU
        return {"error": f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"}


def main():
    import flashinfer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--backends", nargs="+", default=["cutlass", "cute-dsl"])
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(0)
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "flashinfer", flashinfer.__version__, flush=True)
    results = []
    for name, ((n, k), count) in SHAPES.items():
        w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
        w_fp4, w_sf, w_gs = quantize(w)
        dense = [w] + [w.clone() for _ in range(max(2, -(-4 * l2 // (w.numel() * 2))) - 1)]
        size = w_fp4.numel() * w_fp4.element_size() + w_sf.numel() * w_sf.element_size()
        packed = [(w_fp4, w_sf)] + [(w_fp4.clone(), w_sf.clone()) for _ in range(max(2, -(-4 * l2 // size)) - 1)]
        for rows in args.rows:
            x = torch.randn(rows, k, device="cuda").to(torch.bfloat16)
            x_fp4, x_sf, x_gs = quantize(x)
            alpha = (1.0 / (x_gs * w_gs)).to(torch.float32)
            out = torch.empty(rows, n, dtype=torch.bfloat16, device="cuda")
            row = {"name": name, "rows": rows, "n": n, "k": k, "per_forward": count,
                   "bf16": measure(lambda i=0: torch.nn.functional.linear(x, dense[i % len(dense)]), args.reps, args.trials),
                   "activation_quantize": measure(lambda i=0: flashinfer.fp4_quantize(x, x_gs, 16, False, True), args.reps, args.trials),
                   "fp4": {}}
            for backend in args.backends:
                def run(i=0, backend=backend):
                    b_fp4, b_sf = packed[i % len(packed)]
                    return flashinfer.mm_fp4(x_fp4, b_fp4.T, x_sf, b_sf.T, alpha, torch.bfloat16, out, block_size=16, backend=backend)
                row["fp4"][backend] = measure(run, args.reps, args.trials)
            results.append(row)
            print(json.dumps({k_: v for k_, v in row.items() if k_ not in ("n", "k")}), flush=True)
        del dense, packed
        torch.cuda.empty_cache()
    summary = {}
    for rows in args.rows:
        cell = [r for r in results if r["rows"] == rows]
        if any("us" not in r["bf16"] for r in cell):
            continue
        bf16 = sum(r["bf16"]["us"] * r["per_forward"] for r in cell) / 1000
        entry = {"bf16_ms": bf16}
        for backend in args.backends:
            if all("us" in r["fp4"][backend] and "us" in r["activation_quantize"] for r in cell):
                gemm = sum(r["fp4"][backend]["us"] * r["per_forward"] for r in cell) / 1000
                quant = sum(r["activation_quantize"]["us"] * r["per_forward"] for r in cell) / 1000
                mlp = [r for r in cell if r["name"].startswith("mlp.")]
                entry[backend] = {
                    "gemm_ms": gemm, "activation_quantize_ms": quant, "saved_ms_all": bf16 - gemm - quant,
                    "saved_ms_mlp_only": sum((r["bf16"]["us"] - r["fp4"][backend]["us"] - r["activation_quantize"]["us"])
                                             * r["per_forward"] for r in mlp) / 1000,
                }
        summary[str(rows)] = entry
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.write_text(json.dumps({
            "scope": "Microbenchmark on one rented RTX PRO 6000, a development host: matrix products of the DFlash2 drafter's "
                     "shapes with random values, per forward pass. An upper bound on the round time a 4-bit drafter could "
                     "save; not a served measurement, and it counts one activation quantization per product.",
            "gpu": torch.cuda.get_device_name(), "flashinfer": flashinfer.__version__, "torch": torch.__version__,
            "reps": args.reps, "trials": args.trials, "summary_ms_per_forward": summary, "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
