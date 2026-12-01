"""Write a DFlash2 drafter with NVFP4 MLP matrices in the ModelOpt layout SGLang's dense NVFP4 loader reads.

Per quantized matrix: `weight` (uint8, two E2M1 codes a byte), `weight_scale` (E4M3 per block of 16),
`weight_scale_2` (FP32, the reciprocal of AX Quant's inverse global scale) and `input_scale` (FP32).
gate_proj and up_proj of a layer share one global scale, because SGLang serves them as one matrix.
`config.json` gains a `quantization_config` naming the algorithm and the modules left in BF16.

    python nvfp4_drafter.py --source DIR --out DIR --algo W4A16_NVFP4 --axquant CHECKOUT
    python nvfp4_drafter.py --source DIR --out DIR --algo NVFP4 --input-ranges calib.json --axquant CHECKOUT

`--input-ranges` holds, per layer, the largest magnitude seen at the MLP input and at the down_proj
input; `input_scale` is that times `--headroom` over 2688 (6 * 448), the convention of the target pack.
Rounding is `axquant.nvfp4` (round to nearest, scales from the block maximum); no codec of its own.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import torch
from axquant import nvfp4
from safetensors import safe_open
from safetensors.torch import save_file

MLP = re.compile(r"layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight")
EXCLUDE = ["fc", "self_attn", "lm_head", "embed_tokens"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="drafter config.json to extend")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algo", choices=["NVFP4", "W4A16_NVFP4"], required=True)
    parser.add_argument("--input-ranges", type=Path)
    parser.add_argument("--headroom", type=float, default=1.25)
    parser.add_argument("--axquant", type=Path, required=True)
    args = parser.parse_args()
    if (args.algo == "NVFP4") != (args.input_ranges is not None):
        parser.error("--input-ranges is required with NVFP4 and unused with W4A16_NVFP4")
    ranges = json.loads(args.input_ranges.read_text())["layers"] if args.input_ranges else None
    args.out.mkdir(parents=True)
    cpu = torch.device("cpu")
    tensors, record = {}, []
    with safe_open(args.source / "model.safetensors", "pt") as handle:
        names = list(handle.keys())
        shared = {}
        for name in names:      # gate and up of a layer: the smaller inverse scale clips neither
            match = MLP.fullmatch(name)
            if match and match.group(2) in ("gate", "up"):
                own = nvfp4._global_scale(float(handle.get_tensor(name).float().abs().max()))
                shared[match.group(1)] = min(own, shared.get(match.group(1), own))
        for name in names:
            weight = handle.get_tensor(name)
            match = MLP.fullmatch(name)
            if match is None:
                tensors[name] = weight
                continue
            layer, part = match.group(1), match.group(2)
            packed = nvfp4._quantize_nvfp4_torch(weight, torch=torch, target=cpu, rows_per_chunk=512,
                                                 global_scale=shared.get(layer) if part != "down" else None)
            stem = name[: -len(".weight")]
            tensors[name] = torch.from_numpy(packed.packed)
            tensors[stem + ".weight_scale"] = torch.from_numpy(packed.scale_bytes).view(torch.float8_e4m3fn)
            tensors[stem + ".weight_scale_2"] = torch.tensor(1.0 / packed.global_scale, dtype=torch.float32)
            if ranges is None:
                input_scale = 1.0
            else:
                seen = ranges[int(layer)]["down_input" if part == "down" else "mlp_input"]
                input_scale = seen * args.headroom / 2688.0
            tensors[stem + ".input_scale"] = torch.tensor(input_scale, dtype=torch.float32)
            record.append({"name": name, "inverse_global_scale": packed.global_scale, "input_scale": input_scale})
            print(name, packed.global_scale, input_scale, flush=True)
    save_file(tensors, args.out / "model.safetensors")
    config = json.loads(args.config.read_text())
    config["quantization_config"] = {"quant_algo": args.algo, "group_size": 16, "exclude_modules": EXCLUDE,
                                     "producer": {"name": "ax-tendem nvfp4_drafter.py, axquant.nvfp4 RTN"}}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if (args.axquant / "SOURCE_COMMIT").exists():   # an export records the commit it was copied from
        commit = (args.axquant / "SOURCE_COMMIT").read_text().strip()
    else:
        commit = subprocess.run(["git", "-C", str(args.axquant), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    (args.out / "conversion.json").write_text(json.dumps({
        "source_sha256": sha256(args.source / "model.safetensors"), "output_sha256": sha256(args.out / "model.safetensors"),
        "algo": args.algo, "headroom": args.headroom if ranges else None, "axquant_commit": commit,
        "input_ranges": str(args.input_ranges) if args.input_ranges else None, "tensors": record}, indent=1) + "\n")
    print("wrote", args.out, len(record), "matrices")


if __name__ == "__main__":
    main()
