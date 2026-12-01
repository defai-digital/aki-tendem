"""Round a DFlash2 drafter's matrices to NVFP4 with AX Quant's RTN codec and store the decoded values.

The output is an ordinary BF16 drafter checkpoint whose selected matrices hold the values an NVFP4
pack of them decodes to (weight = E2M1 * E4M3 block scale / FP32 global scale), rounded once more to
BF16. An engine that serves BF16 drafters therefore serves the weights of a 4-bit drafter at 16-bit
activations: it measures what weight rounding costs in acceptance and nothing about speed.

    python round_drafter.py --source DIR --out DIR --groups mlp [attn] [fc] [conv] --report rtn.json

Quantization and decoding are `axquant.nvfp4` (torch reference path and `dequantize_nvfp4`); this
file adds no codec of its own.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from axquant import nvfp4
from safetensors import safe_open
from safetensors.torch import save_file

GROUPS = {
    "mlp": r"layers\.\d+\.mlp\.(gate|up|down)_proj\.weight",
    "attn": r"layers\.\d+\.self_attn\.[qkvo]_proj\.weight",
    "fc": r"fc\.weight",
    "conv": r"layers\.\d+\.(attention|mlp)_conv\.kernel_projection\.weight",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def axquant_commit(root):
    """Commit of the checkout, or of the export it was copied from (a SOURCE_COMMIT file)."""
    if (root / "SOURCE_COMMIT").exists():
        return (root / "SOURCE_COMMIT").read_text().strip()
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=sorted(GROUPS), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--axquant", type=Path, required=True, help="AX Quant checkout the codec came from")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    patterns = {g: re.compile(GROUPS[g]) for g in args.groups}
    tensors, rows = {}, []
    with safe_open(args.source / "model.safetensors", "pt") as handle:
        metadata = handle.metadata() or {}
        for name in handle.keys():
            weight = handle.get_tensor(name)
            group = next((g for g, p in patterns.items() if p.fullmatch(name)), None)
            if group is None:
                tensors[name] = weight
                continue
            source = weight.float().numpy()
            packed = nvfp4._quantize_nvfp4_torch(weight, torch=torch, target=torch.device("cpu"), rows_per_chunk=512)
            decoded = nvfp4.dequantize_nvfp4(packed)
            stored = torch.from_numpy(decoded).to(weight.dtype)
            norm = float(np.linalg.norm(source.astype(np.float64)))
            rows.append({
                "name": name, "group": group, "shape": list(weight.shape),
                "relative_error": float(np.linalg.norm((decoded - source).astype(np.float64))) / norm,
                "relative_error_stored": float(np.linalg.norm((stored.float().numpy() - source).astype(np.float64))) / norm,
                "storage_rounding": float(np.linalg.norm((stored.float().numpy() - decoded).astype(np.float64))) / norm,
                "global_scale": packed.global_scale,
            })
            print(f"{name} {rows[-1]['relative_error']:.4f} stored {rows[-1]['relative_error_stored']:.4f}", flush=True)
            tensors[name] = stored
    save_file(tensors, args.out / "model.safetensors", metadata=metadata)
    for extra in ("config.json",):
        if (args.source / extra).exists():
            shutil.copy(args.source / extra, args.out / extra)
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append(row["relative_error"])
    report = {
        "scope": "Weight rounding only, computed on a CPU (development host). Relative Frobenius error of AX Quant's "
                 "NVFP4 RTN codec on a DFlash2 drafter's matrices; it says nothing about acceptance, task quality or speed.",
        "source_sha256": sha256(args.source / "model.safetensors"),
        "output_sha256": sha256(args.out / "model.safetensors"),
        "axquant_commit": axquant_commit(args.axquant),
        "codec": "axquant.nvfp4._quantize_nvfp4_torch (CPU) and dequantize_nvfp4; block 16, scales from the block maximum",
        "groups": args.groups,
        "quantized_tensors": len(rows),
        "quantized_parameters": int(sum(np.prod(r["shape"]) for r in rows)),
        "mean_relative_error": {g: float(np.mean(v)) for g, v in by_group.items()},
        "max_relative_error": {g: float(np.max(v)) for g, v in by_group.items()},
        "max_storage_rounding": max(r["storage_rounding"] for r in rows),
        "tensors": rows,
    }
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("quantized_tensors", "quantized_parameters", "mean_relative_error",
                                             "max_relative_error", "max_storage_rounding", "output_sha256")}, indent=1))


if __name__ == "__main__":
    main()
