"""Combine hash-pinned Qwen MTP expert projections at two existing precisions."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from compact_mtp import DOWN, GATE_UP, INDEX, PARENT, digest
from compact_prepack import ORIGINAL_PACKED, ORIGINAL_PACKED_Q4, RUNTIME
from native_pair import write
from safetensors.torch import load_file, save_file

DOWN8 = "8be6a3a4e90f54232888a7181f4eec789f68e1695899761f6687c25749002fa4"
GATE8 = "b1868994dfa0aaaf85117d2d88975798bf23880422c1fd3e1020dfcb84368e8e"


def export(four, eight, output, *, wide_gate=False):
    for root, sha in ((four, ORIGINAL_PACKED_Q4), (eight, ORIGINAL_PACKED)):
        if (
            digest(root / "mtp.safetensors") != sha
            or digest(root / "mtplx_runtime.json") != RUNTIME
        ):
            raise ValueError(
                "expected full-width pinned affine4 and affine8 checkpoints"
            )
    if output.exists():
        raise FileExistsError(output)
    a, b = (load_file(root / "mtp.safetensors") for root in (four, eight))
    expert = {
        key + suffix for key in (GATE_UP, DOWN) for suffix in ("", ".scales", ".biases")
    }
    if (
        a.keys() != b.keys()
        or len(a.keys() - expert) != 29
        or any(
            not torch.equal(a[key], b[key]) or a[key].dtype != b[key].dtype
            for key in a.keys() - expert
        )
    ):
        raise ValueError("expected identical non-expert tensors in both exports")
    high = GATE_UP if wide_gate else DOWN
    for suffix in ("", ".scales", ".biases"):
        a[high + suffix] = b[high + suffix]
    bits = [8, 4] if wide_gate else [4, 8]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        weight = stage / "mtp.safetensors"
        save_file(a, weight)
        sha = digest(weight)
        if sha != (GATE8 if wide_gate else DOWN8):
            raise ValueError(
                "mixed output differs from pinned constituent tensor export"
            )
        write(
            stage / "compact-mtp.json",
            {
                "schema": "ax-tendem.compact-mtp.mixed-affine.v1",
                "fit": "original",
                "ranked_channels": 512,
                "parent_sha256": PARENT,
                "target_index_sha256": INDEX,
                "source_sha256": PARENT,
                "sha256": sha,
                "gate_up_bits": bits[0],
                "down_bits": bits[1],
            },
        )
        shutil.copyfile(four / "mtplx_runtime.json", stage / "mtplx_runtime.json")
        stage.rename(output)
    return sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("four", "eight", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--wide-gate", action="store_true")
    print(export(**vars(p.parse_args())))
