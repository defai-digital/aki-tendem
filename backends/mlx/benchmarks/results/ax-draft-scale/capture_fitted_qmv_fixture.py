"""Capture first-layer projection weights and normalized token embeddings from the target pack."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import mlx.core as mx


def capture(pack, tokens, output):
    if not 2 <= len(tokens) <= 8:
        raise ValueError("Supply two to eight target token IDs")
    cfg = json.loads((pack / "config.json").read_text())
    index = json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "language_model.model."
    embedding = prefix + "embed_tokens"
    if cfg["quantization"][embedding] != {"bits": 8, "group_size": 64, "mode": "affine"}:
        raise ValueError("Expected the 27B target's affine 8-bit embedding")
    shards = {}

    def tensor(key):
        shard = index[key]
        if shard not in shards:
            shards[shard] = mx.load(str(pack / shard))
        return shards[shard][key]

    ids = mx.array(tokens, mx.int32)
    packed = tensor(embedding + ".weight")
    if min(tokens) < 0 or max(tokens) >= packed.shape[0]:
        raise ValueError("Token outside the target vocabulary")
    embed = mx.dequantize(
        packed[ids],
        tensor(embedding + ".scales")[ids],
        tensor(embedding + ".biases")[ids],
        bits=8,
        group_size=64,
    ).astype(mx.float16)
    layer = prefix + "layers.0."
    norm = tensor(layer + "input_layernorm.weight").astype(mx.float16)
    inputs = mx.fast.rms_norm(embed, norm, cfg["text_config"]["rms_norm_eps"])
    fixture = {"inputs": inputs[None]}
    for name in ("in_proj_qkv", "in_proj_z"):
        for part in ("weight", "scales"):
            key = name + "." + part
            fixture[key] = tensor(layer + "linear_attn." + key)
    with tempfile.NamedTemporaryFile(dir=output.parent) as dest:
        mx.save_safetensors(dest, fixture)
        dest.flush()
        os.link(dest.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tokens", nargs="+", type=int)
    args = parser.parse_args()
    capture(args.pack, args.tokens, args.output)
