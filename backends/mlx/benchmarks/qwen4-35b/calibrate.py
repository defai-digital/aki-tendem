"""Fit a scalar on verified Qwen4 draft decisions and export the local BF16 candidate."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

PARENT = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
CONFIG = "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"
PROJECTION = "candidate_selector.hidden_projection.weight"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def loss(row, scale):
    scores = [a + scale * b for a, b in zip(row["unary"], row["edge"], strict=True)]
    peak = max(scores)
    return (
        peak
        - scores[row["ids"].index(row["gold"])]
        + math.log(sum(math.exp(s - peak) for s in scores))
    )


def fit(panel):
    if panel["split"] != "calibration" or panel["draft_sha256"] != PARENT:
        raise ValueError("expected public-parent calibration traces")
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())[
        "calibration"
    ]
    if [r["prompt"] for r in panel["runs"]] != prompts:
        raise ValueError("calibration prompts do not match")
    groups = [
        [r for r in run["decisions"] if r["gold"] in r["ids"]] for run in panel["runs"]
    ]
    if any(not group for group in groups):
        raise ValueError("each calibration prompt needs a covered target decision")
    # Each prompt receives equal weight. Resolve equal loss in favour of the public scale.
    grid = [i / 16 for i in range(8, 25)]
    losses = {
        s: sum(sum(loss(r, s) for r in g) / len(g) for g in groups) / len(groups)
        for s in grid
    }
    return min(grid, key=lambda s: (losses[s], abs(s - 1.0))), losses


def export_scaled_weights(parent, out, name, shape, multiplier, fit_record):
    import torch
    from safetensors.torch import load_file, save_file

    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        bundle = Path(tmp) / "draft"
        bundle.mkdir()
        weights = parent / "model.safetensors"
        shutil.copyfile(parent / "config.json", bundle / "config.json")
        if digest(weights) != PARENT or digest(bundle / "config.json") != CONFIG:
            raise ValueError("unexpected public Qwen4 checkpoint")
        tensors = load_file(weights)
        weight = tensors[name]
        if weight.shape != shape or weight.dtype != torch.bfloat16:
            raise ValueError(f"unexpected selector tensor: {name}")
        tensors[name] = (weight.float() * multiplier).bfloat16()
        # Deterministic output file with the serving tensor names; verify the actual reload.
        destination = bundle / "model.safetensors"
        save_file(tensors, destination)
        recovered = load_file(destination)
        if tensors.keys() != recovered.keys() or any(
            not torch.equal(t.view(torch.uint8), recovered[k].view(torch.uint8))
            for k, t in tensors.items()
        ):
            raise ValueError("candidate weight round trip differs")
        receipt = {
            "parent_sha256": PARENT,
            "config_sha256": CONFIG,
            **fit_record,
            "candidate_sha256": digest(destination),
        }
        (bundle / "calibration.json").write_text(json.dumps(receipt, indent=2) + "\n")
        bundle.rename(out)
    return receipt


def export(parent, out, scale, trace, losses):
    return export_scaled_weights(
        parent,
        out,
        PROJECTION,
        (256, 2048),
        scale,
        {"scale": scale, "grid_mean_nll": losses, "calibration_sha256": digest(trace)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("parent", "trace", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    scale, losses = fit(json.loads(args.trace.read_text()))
    print(
        json.dumps(export(args.parent, args.out, scale, args.trace, losses), indent=2)
    )


if __name__ == "__main__":
    main()
