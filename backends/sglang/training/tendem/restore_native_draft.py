"""Rebuild the training checkpoint from a Tendem package with its original canonical draft config.

The pinned DFlash2 exporter only renames owned weights. Invert its actual name map, check every shape
against the canonical model and compare every saved tensor before publishing the reconstructed parent.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from safetensors import safe_open
from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.formats.sglang import convert_config
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.config.draft.codec import decode_config
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draft-config", type=Path, help="canonical draft recipe for an upstream serving snapshot")
    args = parser.parse_args()
    cfg = decode_config(yaml.safe_load((args.draft_config or args.package / "draft-config.yaml").read_text()))
    serving = json.loads((args.package / "config.json").read_text())
    structural = convert_config(cfg, hf_metadata={})
    if cfg.architecture != "DFlash2DraftModel" or any(serving.get(k) != v for k, v in structural.items()):
        raise ValueError("saved serving configuration differs from the packaged draft structure")
    expected = build_draft_model(cfg, device="meta").state_dict()
    names = serving_weights(cfg, {k: k for k in expected})
    original = args.package / "model.safetensors"
    with safe_open(original, framework="pt", device="cpu") as tensors:
        if set(names) != set(tensors.keys()):
            raise ValueError("the export does not contain exactly the recoverable owned tensors")
        state = {name: tensors.get_tensor(key) for key, name in names.items()}
        if any(value.shape != expected[k].shape for k, value in state.items()):
            raise ValueError("incompatible tensor shapes")
        def verify(path):
            actual_config = json.loads((path / "config.json").read_text())
            hf_config = SpecForgeDraftConfig(cfg).to_dict()
            for key in ("specforge_artifact", "torch_dtype", "dtype", "transformers_version"):
                actual_config.pop(key, None)
                hf_config.pop(key, None)
            if actual_config != hf_config:
                raise ValueError("recovered configuration differs from the training architecture")
            with safe_open(path / "model.safetensors", framework="pt", device="cpu") as saved:
                if set(saved.keys()) != set(state):
                    raise ValueError("recovered tensor names differ")
                for name, value in state.items():
                    recovered = saved.get_tensor(name)
                    if recovered.dtype != value.dtype or not torch.equal(recovered.view(torch.uint8), value.view(torch.uint8)):
                        raise ValueError(f"tensor round-trip differs: {name}")
        if args.out.exists():
            verify(args.out)
        else:
            with TemporaryDirectory(dir=args.out.parent) as tmp:
                path = Path(tmp) / "canonical"
                write_artifact(path, SpecForgeDraftConfig(cfg).to_dict(), state)
                verify(path)
                path.rename(args.out)
    print(f"Recovered and verified {len(names)} owned tensors")


if __name__ == "__main__":
    main()
