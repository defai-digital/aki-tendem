"""Check the tensor origin and the engine's bundle admission for both MTP hybrids."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from compact_mtp import DOWN, GATE_UP, digest, serving_env
from compact_prepack import ORIGINAL_PACKED, ORIGINAL_PACKED_Q4
from mtp_mixed_experts import DOWN8, GATE8
from native_pair import write
from safetensors.torch import load_file


def audit(engine, target, four, eight, down, gate, output):
    bundles = (four, eight, down, gate)
    for path, sha in zip(
        bundles, (ORIGINAL_PACKED_Q4, ORIGINAL_PACKED, DOWN8, GATE8), strict=True
    ):
        if digest(path / "mtp.safetensors") != sha:
            raise ValueError("unexpected checkpoint")
    parents = [load_file(root / "mtp.safetensors") for root in bundles[:2]]
    output.parent.mkdir(parents=True, exist_ok=True)
    rejected = []
    for arm, path, high, swap in (
        ("mixed-down8", down, DOWN, gate),
        ("mixed-gate8", gate, GATE_UP, down),
    ):
        values = load_file(path / "mtp.safetensors")
        if (
            len(values) != 35
            or not values.keys() == parents[0].keys() == parents[1].keys()
        ):
            raise ValueError("incorrect tensor set")
        for k, t in values.items():
            expected = parents[int(k in (high, high + ".scales", high + ".biases"))][k]
            if t.dtype != expected.dtype or not torch.equal(t, expected):
                raise ValueError(f"bad tensor source on {arm} {k}")
        meta = json.loads((path / "compact-mtp.json").read_bytes())
        with TemporaryDirectory(dir=output.parent) as tmp:
            folder = Path(tmp)
            shutil.copyfile(swap / "mtp.safetensors", folder / "mtp.safetensors")
            (folder / "mtplx_runtime.json").write_bytes(
                (path / "mtplx_runtime.json").read_bytes()
            )
            cases = [
                (
                    "swapped_bits",
                    dict(
                        meta,
                        gate_up_bits=meta["down_bits"],
                        down_bits=meta["gate_up_bits"],
                    ),
                    "invalid mixed MTP expert precision",
                ),
                (
                    "absent_gate",
                    {k: v for k, v in meta.items() if k != "gate_up_bits"},
                    "invalid mixed MTP expert precision",
                ),
                (
                    "wrong_schema",
                    dict(meta, schema="ax-tendem.compact-mtp.affine4.v1"),
                    "provenance",
                ),
                ("wrong_source", dict(meta, source_sha256="0" * 64), "provenance"),
                ("wrong_payload", meta, "hash differs"),
            ]
            for label, record, diagnostic in cases:
                write(folder / "compact-mtp.json", record)
                result = subprocess.run(
                    [engine, target, arm, folder],
                    input="[]",
                    text=True,
                    capture_output=True,
                    timeout=180,
                    check=False,
                    env=serving_env(),
                )
                if result.returncode == 0 or diagnostic not in result.stderr:
                    raise ValueError(
                        f"{arm}/{label}: unexpected admission result {result.stderr[-300:]}"
                    )
                rejected.append([arm, label])
    write(output, {"matched_source_tensors_per_hybrid": 35, "rejected": rejected})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "four", "eight", "down", "gate", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    audit(**vars(p.parse_args()))
