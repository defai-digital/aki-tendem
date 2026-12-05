"""Export fitted or original Qwen4 MTP weights with affine-quantized routed experts."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from compact_expert_precision import WEIGHT
from compact_mtp import DOWN, GATE_UP, INDEX, PARENT, digest
from safetensors.torch import load_file, save_file

ORIGINAL_PACKED = "4667aa5557c984c92d032d7d4cf359d243c748959c65d1409c28f9952771aae1"
ORIGINAL_PACKED_Q4 = "eef7709632d24944322b747417f18ac6db99635811ca11a7918e7f30ddbc6f0a"
DISK_WEIGHT = "a32d2ea108e47714856530f7987ed7d40342e9c6c5d541a0021309a21cfd5f80"
RUNTIME = "7da8fde052c125b5e242a493d6b142c080576d61bfde165ca8fa1b9616a9f567"
SCHEMA = "ax-tendem.compact-mtp.affine8.v1"
SOURCE_META = "5b3afb295b3713e593788769169e5bcb1683a856e4dd13652a44f25d6be4883c"


def export(source, output, *, original=False, bits=8):
    if (original, bits) not in {(False, 8), (True, 8), (True, 4)}:
        raise ValueError(
            "expected affine8, or affine4 with the original 512-channel source"
        )
    weight = source / "mtp.safetensors"
    metadata = source / "compact-mtp.json"
    if original:
        if (
            digest(weight) != PARENT
            or digest(source / "model.safetensors.index.json") != INDEX
        ):
            raise ValueError(
                "expected the original 512-channel Qwen MTP and pinned target"
            )
        meta = {
            "parent_sha256": PARENT,
            "target_index_sha256": INDEX,
            "ranked_channels": 512,
            "fit": "original",
            "source_sha256": PARENT,
        }
    else:
        if digest(weight) != WEIGHT or digest(metadata) != SOURCE_META:
            raise ValueError("expected the fitted 384-channel BF16 checkpoint")
        meta = dict(json.loads(metadata.read_bytes()), source_sha256=WEIGHT)
    runtime = source / "mtplx_runtime.json"
    if digest(runtime) != RUNTIME:
        raise ValueError("unexpected compact runtime metadata")
    if output.exists():
        raise FileExistsError(output)
    values = load_file(weight)
    for name in (GATE_UP, DOWN):
        bf16 = values.pop(name)
        x = mx.array(bf16.view(torch.uint16).numpy()).view(mx.bfloat16)
        payload, scales, biases = mx.quantize(x, group_size=64, bits=bits)
        values[name] = torch.from_numpy(np.array(payload))
        for suffix, array in ((".scales", scales), (".biases", biases)):
            values[name + suffix] = torch.from_numpy(
                np.array(array.view(mx.uint16))
            ).view(torch.bfloat16)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "bundle"
        staged.mkdir()
        packed = staged / weight.name
        save_file(values, packed)
        checksum = digest(packed)
        expected = ORIGINAL_PACKED if original else DISK_WEIGHT
        if bits == 4:
            expected = ORIGINAL_PACKED_Q4
        if checksum != expected:
            raise ValueError("packed tensors differ from the pinned MLX export")
        schema = SCHEMA if bits == 8 else "ax-tendem.compact-mtp.affine4.v1"
        meta.update(schema=schema, sha256=checksum)
        (staged / metadata.name).write_text(json.dumps(meta, indent=2) + "\n")
        shutil.copyfile(runtime, staged / runtime.name)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return meta["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--original", action="store_true", help="pack the full 512-channel Qwen MTP"
    )
    parser.add_argument("--bits", type=int, choices=(4, 8), default=8)
    print(export(**vars(parser.parse_args())))
