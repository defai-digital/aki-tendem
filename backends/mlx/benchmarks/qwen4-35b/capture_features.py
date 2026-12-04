"""Capture Qwen4 attention inputs and ordinary layer outputs on identical token IDs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from calibrate import digest
from mlx import nn
from mlx_vlm.utils import load_model

TAPS = (19, 23, 27, 31, 35)


class ObserveRead(nn.Module):
    """Preserve the target computation and keep its prepared attention input."""

    def __init__(self, original, observe):
        super().__init__()
        self.original = original
        self.observe = observe

    def __call__(self, hidden):
        result = self.original(hidden)
        self.observe(result[0])
        return result


def capture(target, requests, out):
    lm = load_model(target, lazy=True).language_model
    trunk = lm.model
    observed = {}
    for k in TAPS:
        layer = trunk.layers[k + 1]
        layer.attn_hyper_connection = ObserveRead(
            layer.attn_hyper_connection, lambda x, key=k: observed.__setitem__(key, x)
        )
    for i, request in enumerate(json.loads(requests.read_text())):
        observed.clear()
        ids = mx.array([request["token_ids"]])
        ordinary = []
        # Capture both definitions in one teacher forward. Neither branch sees generated tokens.
        hidden = trunk(
            ids,
            cache=lm.make_cache(),
            capture_layer_ids=list(TAPS),
            hidden_sink=ordinary,
        )
        if set(observed) != set(TAPS) or len(ordinary) != len(TAPS):
            raise ValueError("incomplete teacher features")
        anchor = mx.argmax(lm.lm_head(hidden[:, -1]), axis=-1)
        tensors = {"input_ids": ids, "anchor": anchor}
        for k, default in zip(TAPS, ordinary, strict=True):
            tensors[f"tap_{k}"] = observed[k]
            tensors[f"default_{k}"] = default
        mx.save_safetensors(str(out / f"teacher-{i}.safetensors"), tensors)
    # SpecForge binds a dense floating point target table. Materialize the same AXQ rows.
    table = trunk.embed_tokens(mx.arange(lm.args.vocab_size)).astype(mx.bfloat16)
    mx.save_safetensors(str(out / "embedding.safetensors"), {"embedding": table})

    provenance = {
        "target_index_sha256": digest(target / "model.safetensors.index.json"),
        "target_config_sha256": digest(target / "config.json"),
        "requests_sha256": digest(requests),
    }
    (out / "capture.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "requests", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "captures"
        out.mkdir()
        capture(args.target, args.requests, out)
        out.rename(args.out)


if __name__ == "__main__":
    main()
