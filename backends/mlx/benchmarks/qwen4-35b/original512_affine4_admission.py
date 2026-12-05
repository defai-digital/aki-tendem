"""Verify the affine4 sidecar layout and rejection of incompatible bundles."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from compact_mtp import DOWN, GATE_UP, PARENT, digest, serving_env
from compact_prepack import ORIGINAL_PACKED_Q4, RUNTIME
from native_pair import write
from original512_affine4 import ORIGINAL, Q4
from safetensors import safe_open


def run(engine, target, four_bit, original, output):
    new = four_bit / "mtp.safetensors"
    source = target / "mtp.safetensors"
    if (
        digest(new) != ORIGINAL_PACKED_Q4
        or digest(source) != PARENT
        or digest(four_bit / "mtplx_runtime.json") != RUNTIME
    ):
        raise ValueError("unexpected source, sidecar or runtime")
    with (
        safe_open(str(source), framework="pt") as parent,
        safe_open(str(new), framework="pt") as packed,
    ):
        routed = {DOWN, GATE_UP}
        dense = set(parent.keys()) - routed
        affine = {k + s for k in routed for s in (".scales", ".biases")}
        if len(dense) != 29 or set(packed.keys()) != dense | routed | affine:
            raise ValueError("unexpected MTP tensor set")
        for k in dense:
            a, b = parent.get_tensor(k), packed.get_tensor(k)
            if a.dtype != b.dtype or not torch.equal(a, b):
                raise ValueError(f"changed dense tensor {k}")
        for k in routed:
            experts, out, width = parent.get_slice(k).get_shape()
            for suffix, dtype, divisor in (
                ("", torch.uint32, 8),
                (".scales", torch.bfloat16, 64),
                (".biases", torch.bfloat16, 64),
            ):
                tensor = packed.get_tensor(k + suffix)
                if (
                    tensor.shape != (experts, out, width // divisor)
                    or tensor.dtype != dtype
                ):
                    raise ValueError(f"bad affine layout for {k}{suffix}")

    rejections = []

    def reject(label, route, bundle, diagnostic):
        result = subprocess.run(
            [engine, target, route, bundle],
            input="[]",
            text=True,
            capture_output=True,
            check=False,
            timeout=180,
            env=serving_env(),
        )
        if result.returncode == 0 or diagnostic not in result.stderr:
            raise ValueError(
                f"{label}: unexpected admission result {result.stderr[-300:]}"
            )
        rejections.append(label)

    meta = json.loads((four_bit / "compact-mtp.json").read_bytes())
    reject("four-bit bundle on eight-bit route", ORIGINAL, four_bit, "provenance")
    reject("eight-bit bundle on four-bit route", Q4, original, "provenance")
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)
        for key, value in (
            ("fit", "fitted"),
            ("ranked_channels", 384),
            ("source_sha256", "0" * 64),
            ("schema", "ax-tendem.compact-mtp.affine8.v1"),
            ("sha256", "0" * 64),
        ):
            write(bundle / "compact-mtp.json", dict(meta, **{key: value}))
            reject("wrong " + key, Q4, bundle, "MTP")
        write(bundle / "compact-mtp.json", meta)
        shutil.copyfile(four_bit / "mtplx_runtime.json", bundle / "mtplx_runtime.json")
        # A valid safetensors header with altered payload must also fail.
        shutil.copyfile(new, bundle / new.name)
        with (bundle / new.name).open("r+b") as f:
            f.seek(-1, 2)
            byte = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([byte ^ 1]))
        reject("changed payload", Q4, bundle, "hash differs")
    write(
        output,
        {
            "weight": digest(new),
            "bytes": new.stat().st_size,
            "unchanged_dense_tensors": len(dense),
            "rejected": rejections,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "four-bit", "original", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
