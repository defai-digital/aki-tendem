import argparse
import json
import statistics
from pathlib import Path

import torch
from safetensors import safe_open
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
from stable_hc import stable_hc_mix

parser = argparse.ArgumentParser(
    description="Compare isolated stock and ordered SM120 hyper-connection kernels under CUDA graphs"
)
parser.add_argument("--target", type=Path, required=True)
p = parser.parse_args().target
if torch.cuda.get_device_capability() != (12, 0):
    raise ValueError("this comparison is scoped to SM120")
idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
weights = []
for t in ("down", "up"):
    k = f"model.language_model.layers.0.attn_hyper_connection.input_mix_weight_{t}.weight"
    with safe_open(p / idx[k], framework="pt", device="cpu") as f:
        weights.append(f.get_tensor(k).cuda().contiguous())
d, u = weights
records = {}
torch.manual_seed(42)
for rows in (1, 8, 16):
    x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
    y = torch.nn.functional.silu((x.float() @ d.float().T) * 0.25).bfloat16()
    ref = (
        ((y.float() @ u.float().T).sigmoid() * x.float()).reshape(rows, 4, 2048).sum(1)
        * 0.25
    ).bfloat16()
    bucket = {}
    graphs = {}
    for name, fn in [("stock", fused_hc_mix), ("stable", stable_hc_mix)]:
        for _ in range(3):
            res = fn(x, d, u, 4, 2048)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res = fn(x, d, u, 4, 2048)
        graphs[name] = (graph, res)
        copies = []
        for _ in range(80):
            graph.replay()
            copies.append(res.clone())
        vals = torch.stack(copies)
        bucket[name] = {
            "distinct_elements_across_replays": int(
                (vals.amin(0) != vals.amax(0)).sum()
            ),
            "reference_max_error": float((ref.float() - vals[0].float()).abs().max()),
            "reference_rms_error": float(
                (ref.float() - vals[0].float()).square().mean().sqrt()
            ),
        }
    samples = {k: [] for k in bucket}
    for rep in range(40):
        for name in list(graphs)[:: 1 if rep % 2 else -1]:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(30):
                graphs[name][0].replay()
            b.record()
            b.synchronize()
            samples[name].append(a.elapsed_time(b) / 30)
    for k, values in bucket.items():
        values["median_us"] = 1000 * statistics.median(samples[k])
    records[rows] = bucket

print(json.dumps(records, indent=2))
