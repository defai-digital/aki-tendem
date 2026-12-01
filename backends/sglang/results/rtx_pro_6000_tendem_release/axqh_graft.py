"""AX Quant pack with the output head quantized too: axqh_graft.py SOURCE_PACK OUT_PACK [--device cuda:0]

`ax-quant plan-cuda` keeps lm_head at source precision and `convert-cuda` refuses an edited plan, so this
copies a converted pack and quantizes the one tensor with AX Quant's own quantizer
(`axquant.nvfp4.quantize_nvfp4_cuda`, RTN, block 16, weights only), stores it under the names the pack
uses for its other linears and takes `lm_head` off the ignore list. A study pack, not an AX Quant release.
"""
import argparse, hashlib, json, os, shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from axquant.nvfp4 import dequantize_nvfp4, quantize_nvfp4_cuda

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--device", default="cuda:0")
args = parser.parse_args()

args.out.mkdir(parents=True)
index = json.loads((args.source / "model.safetensors.index.json").read_text())
shard = index["weight_map"]["lm_head.weight"]
for path in args.source.iterdir():
    if path.name != shard:
        os.link(path, args.out / path.name) if path.suffix == ".safetensors" else shutil.copy2(path, args.out / path.name)
tensors = {}
with safe_open(args.source / shard, "pt") as handle:
    metadata = handle.metadata()
    for key in handle.keys():
        tensors[key] = handle.get_tensor(key)
weight = tensors.pop("lm_head.weight")
packed = quantize_nvfp4_cuda(weight, device=args.device, rows_per_chunk=256)
tensors["lm_head.weight_packed"] = torch.from_numpy(packed.packed)
tensors["lm_head.weight_scale"] = torch.from_numpy(packed.scale_bytes).view(torch.float8_e4m3fn)
tensors["lm_head.weight_global_scale"] = torch.tensor(packed.global_scale, dtype=torch.float32)
save_file(tensors, args.out / shard, metadata=metadata)
restored = torch.from_numpy(dequantize_nvfp4(packed)).float()
reference = weight.float()
error = (restored - reference).pow(2).sum().sqrt() / reference.pow(2).sum().sqrt()
del index["weight_map"]["lm_head.weight"]
for suffix in ("weight_packed", "weight_scale", "weight_global_scale"):
    index["weight_map"]["lm_head." + suffix] = shard
(args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
config = json.loads((args.source / "config.json").read_text())
ignore = config["quantization_config"]["ignore"]
dropped = [name for name in ignore if name.split(".")[-1] == "lm_head"]
config["quantization_config"]["ignore"] = [name for name in ignore if name not in dropped]
(args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
report = {"scope": "Study pack on a rented RTX PRO 6000 development host: an AX Quant 3.1.0 W4A16 RTN pack of Qwen 3.8 27B whose "
                   "output head is quantized by AX Quant's NVFP4 quantizer outside the CLI. Not an AX Quant release; shows the "
                   "weight error of the head only, nothing about serving, speed or quality.",
          "source_pack": str(args.source), "shard": shard, "shape": list(weight.shape), "global_scale": packed.global_scale,
          "backend": packed.backend, "relative_frobenius_error": float(error), "ignore_entries_dropped": dropped,
          "shard_sha256": hashlib.sha256((args.out / shard).read_bytes()).hexdigest()}
(args.out / "axqh-graft.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report))
