"""Gather Q8 embedding rows for all readout and rollout token IDs."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
for key in ("target", "readout", "rollouts", "output"):
    parser.add_argument("--" + key, type=Path, required=True)
args = parser.parse_args()
index = json.loads((args.target / "model.safetensors.index.json").read_text())["weight_map"]
tokens = set(json.loads(args.readout.read_text())["tokens"])
for path in args.rollouts.glob("*/*.npz"):
    with np.load(path) as record:
        tokens.update(record["tokens"].tolist())
ids = np.array(sorted(tokens), dtype="<i4")
if not len(ids) or ids[0] < 0:
    raise ValueError("Expected nonnegative token IDs")
parts = {"ids": ("I32", ids)}
for field in ("weight", "scales", "biases"):
    key = "language_model.model.embed_tokens." + field
    shard = args.target / index[key]
    with shard.open("rb") as src:
        length = struct.unpack("<Q", src.read(8))[0]
        info = json.loads(src.read(length))[key]
    dtype = {"BF16": "<u2", "U32": "<u4"}[info["dtype"]]
    rows = np.memmap(shard, dtype=dtype, mode="r", shape=tuple(info["shape"]),
                     offset=8 + length + info["data_offsets"][0])
    parts[field] = (info["dtype"], rows[ids])
header = {}
offset = 0
for name, (dtype, part) in parts.items():
    end = offset + part.nbytes
    header[name] = {"dtype": dtype, "shape": list(part.shape), "data_offsets": [offset, end]}
    offset = end
encoded = json.dumps(header, separators=(",", ":")).encode()
encoded += b" " * (-len(encoded) % 8)
with args.output.open("xb") as out:
    out.write(struct.pack("<Q", len(encoded)))
    out.write(encoded)
    for _, part in parts.values():
        part.tofile(out)
