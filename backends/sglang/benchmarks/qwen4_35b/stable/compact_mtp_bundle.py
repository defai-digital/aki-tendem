"""Prepare a pinned BF16 compact sidecar for a one-GPU SGLang NEXTN trial."""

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


def expected_files(channels):
    if channels == 256:
        return FILES
    if channels == 384:
        return {
            **FILES,
            "config.json": "ab35c2a5792f0e663c8c90ac68fb51a06e44d789b3091301584f40e57353ee7f",
            "model.safetensors": "574815000fc611617d98d27225afd7d3a809c3c14ac93c24adb42c3ce635bb6c",
            "compact-mtp.json": "5b3afb295b3713e593788769169e5bcb1683a856e4dd13652a44f25d6be4883c",
        }
    raise ValueError("unsupported compact width")


def check_digest(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected compact CUDA artifact {path.name}")


def validate_bundle(directory, channels=256):
    files = expected_files(channels)
    if {p.name for p in directory.iterdir()} != set(files):
        raise ValueError("unexpected compact CUDA bundle contents")
    for filename, expected in files.items():
        check_digest(directory / filename, expected)


def prepare(config, bundle, output, channels=256):
    official = config.read_bytes()
    if hashlib.sha256(official).hexdigest() != SOURCE_CONFIG:
        raise ValueError("expected the pinned unquantized Qwen4-35B-A3B config")
    cfg = json.loads(official)
    cfg["text_config"]["moe_intermediate_size"] = channels
    if output.exists():
        validate_bundle(output, channels)
        for name, sha in expected_files(channels).items():
            if name != "config.json":
                source = "mtp.safetensors" if name == "model.safetensors" else name
                check_digest(bundle / source, sha)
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
        validate_bundle(staged, channels)
        try:
            staged.rename(output)
        except OSError:
            if not output.exists():
                raise
            validate_bundle(output, channels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--channels", type=int, choices=(256, 384), default=256)
    prepare(**vars(parser.parse_args()))
