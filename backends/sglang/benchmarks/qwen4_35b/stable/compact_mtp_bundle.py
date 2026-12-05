"""Prepare the published BF16 compact sidecar for a one-GPU SGLang NEXTN trial."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

SOURCE_CONFIG = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
FILES = {
    "config.json": "dbd5cc7df5a5b1c158c11607c47f1d611dcdb8c7d4a33f077f0596a2c649f5b6",
    "model.safetensors": "8f07e0c4e9fcc5b0997ec643e8856a640e6f27c5685b179d6b8286f3f74a9bf2",
    "compact-mtp.json": "d33d8fed7d03ce877abc2afb2e78c0faeea4b8686d7067dfd044739cf25e7ebc",
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    "NOTICE": "ca2aabc6071acf94802d1febc9280f658423e537c829de2c39231894a8f71e81",
}


def validate_bundle(directory):
    if {p.name for p in directory.iterdir()} != set(FILES):
        raise ValueError("unexpected compact CUDA bundle contents")
    for filename, expected in FILES.items():
        with (directory / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"unexpected compact CUDA artifact {filename}")


def prepare(config, bundle, output):
    official = config.read_bytes()
    if hashlib.sha256(official).hexdigest() != SOURCE_CONFIG:
        raise ValueError("expected the pinned unquantized Qwen4-35B-A3B config")
    cfg = json.loads(official)
    cfg["text_config"]["moe_intermediate_size"] = 256
    if output.exists():
        validate_bundle(output)
        return
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "compact"
        staged.mkdir()
        config_bytes = (json.dumps(cfg, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        (staged / "config.json").write_bytes(config_bytes)
        for name in ("compact-mtp.json", "LICENSE", "NOTICE", "model.safetensors"):
            source = "mtp.safetensors" if name == "model.safetensors" else name
            shutil.copyfile(bundle / source, staged / name)
        validate_bundle(staged)
        try:
            staged.rename(output)
        except OSError:
            if not output.exists():
                raise
            validate_bundle(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
