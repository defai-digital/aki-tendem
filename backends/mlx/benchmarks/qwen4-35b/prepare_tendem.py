"""Materialize the small Qwen4 Tendem adapter on the pinned local parent and target."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import PARENT, PROJECTION, digest, export_scaled_weights


def token_ids(recipe):
    base = recipe["prefix_size"]
    extra = recipe["additional_token_ids"]
    if (
        type(base) is not int
        or not 16 <= base <= 248077
        or not isinstance(extra, list)
        or any(type(t) is not int or not base <= t <= 248076 for t in extra)
        or sorted(set(extra)) != extra
    ):
        raise ValueError("invalid compact vocabulary")
    return [*range(base), *extra]


def materialize(parent, target, recipe, out):
    import torch

    if out.exists():
        raise FileExistsError(out)
    for file, key in (
        ("tokenizer.json", "tokenizer_sha256"),
        ("model.safetensors.index.json", "target_index_sha256"),
    ):
        if digest(target / file) != recipe[key]:
            raise ValueError(f"target file differs: {file}")
    if (
        type(recipe["version"]) is not int
        or recipe["version"] != 1
        or recipe["parent_sha256"] != PARENT
        or type(recipe["mxfp4_projections"]) is not bool
    ):
        raise ValueError("invalid draft recipe")
    gains = recipe["channel_gains"]
    if len(gains) != 256 or any(
        not math.isfinite(g) or not 0.6 <= g <= 1.4 for g in gains
    ):
        raise ValueError("invalid channel gains")
    spec = {
        "version": 1,
        "target_index_sha256": recipe["target_index_sha256"],
        "mxfp4_projections": recipe["mxfp4_projections"],
        "token_ids": token_ids(recipe),
    }
    with TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "draft"
        receipt = export_scaled_weights(
            parent,
            dest,
            PROJECTION,
            (256, 2048),
            torch.tensor(gains, dtype=torch.float32)[:, None],
            {"target_index_sha256": spec["target_index_sha256"]},
        )
        if receipt["candidate_sha256"] != recipe["candidate_sha256"]:
            raise ValueError("exported model hash differs from the measured candidate")
        for name, sha in (
            ("tendem.json", receipt["candidate_sha256"]),
            ("public-control.json", PARENT),
        ):
            (dest / name).write_text(
                json.dumps(dict(spec, draft_sha256=sha), separators=(",", ":")) + "\n"
            )
        dest.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "target", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--recipe", type=Path, default=Path(__file__).with_name("tendem-shortlist.json")
    )
    args = parser.parse_args()
    materialize(args.parent, args.target, json.loads(args.recipe.read_text()), args.out)


if __name__ == "__main__":
    main()
