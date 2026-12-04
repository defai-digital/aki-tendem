"""Measure validation energy loss and normalized K/V reconstruction after context distillation."""

import argparse
import json
from pathlib import Path

import torch
from calibrate import PARENT, digest
from distill_context import EPS, HIDDEN, output_aware_basis, read_capture
from safetensors.torch import load_file


def diagnostics(x, weights, basis, kv, gain, fitted):
    rank = basis.shape[1]
    z = (x @ basis).bfloat16().float()
    norm = torch.rsqrt(z.square().mean(-1, keepdim=True) + EPS * HIDDEN / rank)
    predicted = (z * norm).bfloat16().float() @ fitted.T
    hidden = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * gain
    teacher = hidden.bfloat16().float() @ kv.T
    energy = z.square().sum(-1) / x.square().sum(-1).clamp_min(1e-10)
    order = energy.argsort()
    cum = weights[order].cumsum(0)
    result = {
        "energy_percentiles": [
            float(energy[order[torch.searchsorted(cum, q)]]) for q in (0.05, 0.5, 0.95)
        ]
    }
    for i, key in enumerate(("key", "value")):
        gold = teacher.reshape(len(x), 5, 2, -1)[:, :, i]
        candidate = predicted.reshape(len(x), 5, 2, -1)[:, :, i]

        def mse(a):
            return (weights * a.square().mean((1, 2))).sum()

        result[key] = {
            "relative_mse": float(mse(candidate - gold) / mse(gold)),
            "rms_ratio": float((mse(candidate) / mse(gold)).sqrt()),
        }
    return result


def run(parent, fit, train, panels):
    def plan(path):
        return json.loads(path.read_text())

    if digest(parent / "model.safetensors") != PARENT:
        raise ValueError("unexpected teacher weights")
    bench = Path(__file__).parent
    mixed = plan(bench / "mlp-multilingual-calibration.json")
    x, w = read_capture(train, mixed, "train")
    _, basis = torch.linalg.eigh(x.T @ (w[:, None] * x))
    state = load_file(parent / "model.safetensors")
    kv = torch.cat(
        [
            state[f"layers.{i}.self_attn.{k}_proj.weight"]
            for i in range(5)
            for k in ("k", "v")
        ]
    ).float()
    report = {}
    fit_report = plan(fit / "fit.json")
    alternate = None
    if fit_report.get("basis") == "kv-aware":
        alternate = output_aware_basis(
            x, w, basis[:, -512:].contiguous(), kv, state["hidden_norm.weight"].float()
        )
    for name, directory in panels.items():
        requests = (
            mixed if name == "multilingual" else plan(bench / "mlp-calibration.json")
        )
        val, weights = read_capture(directory, requests, "validation")
        report[name] = {}
        for key, meta in fit_report["ranks"].items():
            path = fit / key / "model.safetensors"
            if digest(path) != meta["weights"]:
                raise ValueError("unexpected fitted weights")
            fitted = load_file(path)
            u = (
                alternate
                if alternate is not None
                else basis[:, -int(key) :].contiguous()
            )
            if not torch.equal(
                (u.T @ state["fc.weight"].float()).bfloat16(), fitted["fc.weight"]
            ):
                raise ValueError(
                    "reconstructed basis differs from fitted input projection"
                )
            report[name][key] = diagnostics(
                val,
                weights,
                u,
                kv,
                state["hidden_norm.weight"].float(),
                fitted["tendem.context_kv.weight"].float(),
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "fit", "train", "ordinary", "multilingual"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    print(
        json.dumps(
            run(
                a.parent,
                a.fit,
                a.train,
                {"ordinary": a.ordinary, "multilingual": a.multilingual},
            ),
            indent=2,
        )
    )
