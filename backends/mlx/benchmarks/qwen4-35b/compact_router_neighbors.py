"""Screen additional expert supervision while preserving the released 384 channel masks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compact_mtp import DOWN, GATE_UP, fit_expert, read_capture, validate_target
from native_pair import write
from safetensors import safe_open


def neighbors(x, selected, logits, boundary, expert):
    candidates = np.flatnonzero(~selected)
    scores = logits[candidates, expert] - boundary[candidates]
    count = min(24, len(candidates))
    chosen = candidates[np.argsort(-scores, kind="stable")[:count]]
    random = np.random.default_rng(1701 + expert).choice(
        candidates, size=count, replace=False
    )
    return x[chosen], x[random]


def run(target, capture, output):
    validate_target(target)
    torch.set_num_threads(2)
    train, valid = (read_capture(capture, split) for split in ("train", "validation"))
    x = torch.from_numpy(train["input"].copy())
    v = torch.from_numpy(valid["input"].copy())
    with safe_open(str(target / "mtp.safetensors"), framework="pt") as f:
        router = f.get_tensor("mtp.layers.0.mlp.gate.weight").float()
        logits = (x @ router.T).bfloat16().float().numpy()
        boundary = np.partition(logits, -8, axis=1)[:, -8]
        observed = np.take_along_axis(logits, train["ids"].astype(np.intp), axis=1)
        matched = int((observed >= boundary[:, None]).sum())
        if matched < 0.99 * observed.size:
            raise ValueError(
                "offline router is inconsistent with captured expert selection"
            )
        n = np.bincount(train["ids"].ravel(), minlength=256)
        # Order by routed sample count, then take one in every eight experts.
        experts = np.argsort(n, kind="stable")[4::8]
        results = []
        for eid in experts:
            e = int(eid)
            mask = (train["ids"] == e).any(1)
            cal = x[mask]
            held = v[(valid["ids"] == e).any(1)]
            if not len(held):
                continue
            near, random = neighbors(x, mask, logits, boundary, e)
            gate = f.get_slice(GATE_UP)[e]
            down = f.get_slice(DOWN)[e]
            losses = {}
            for lane, aux in (("control", None), ("near", near), ("random", random)):
                _, _, _, (energy, _, err) = fit_expert(
                    gate, down, cal, held, 384, auxiliary=aux
                )
                losses[lane] = err
            results.append(
                {
                    "expert": e,
                    "routed_train": len(cal),
                    "routed_validation": len(held),
                    "energy": energy,
                    "loss": losses,
                }
            )
    errors = {
        k: sum(r["loss"][k] for r in results) / sum(r["energy"] for r in results)
        for k in ("control", "near", "random")
    }
    passed = (
        errors["near"] < 0.98 * errors["control"] and errors["near"] < errors["random"]
    )
    write(
        output,
        {
            "errors": errors,
            "passed": passed,
            "experts": results,
            "router_matches": [matched, observed.size],
        },
    )
    print(errors, passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "capture", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
