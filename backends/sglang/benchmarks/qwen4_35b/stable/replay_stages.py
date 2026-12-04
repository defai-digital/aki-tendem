"""Replay the two Marlin GEMMs with recorded layer-zero weights and routed inputs."""

import argparse
import importlib
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from stable_marlin import canonicalize

MODULE = "sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe"


def measure(module, args, alignment, gate_atomic, down_atomic, repeats):
    gemm = module.moe_wna16_marlin_gemm
    reference = {}
    cached = None
    unequal = defaultdict(int)
    max_abs = defaultdict(float)

    def traced(*pos, **kw):
        nonlocal cached
        pos = list(pos)
        rows, experts, size = pos[10:13]
        block = kw["moe_block_size"]
        first = "gate_up" not in stages
        if first:
            if alignment == "canonical":
                canonicalize(
                    rows, experts, size, block, args["topk_ids"], args["w1"].shape[0]
                )
            if alignment in ("frozen", "canonical", "sort"):
                if alignment == "sort":
                    idx = torch.arange(rows.numel(), device=rows.device)
                    n = args["topk_ids"].numel()
                    groups = torch.where(
                        idx < size[0],
                        experts[idx // block] + 1,
                        args["w1"].shape[0] + 1,
                    )
                    keys = groups.long() * (n + 1) + torch.where(idx < size[0], rows, n)
                    rows = (keys.sort().values % (n + 1)).int()
                if alignment != "frozen" or cached is None:
                    cached = (rows.clone(), experts.clone(), size.clone())
            if cached is not None:
                rows, experts, size = cached
            nvalid = size[0].item()
            stages["aligned_tokens"] = rows[:nvalid].clone()
            stages["aligned_experts"] = experts[: nvalid // block].clone()
        else:
            stages["activated"] = pos[0].clone()
        if cached is not None:
            pos[10:13] = cached
        kw["use_atomic_add"] = gate_atomic if first else down_atomic
        output = gemm(*pos, **kw)
        stages["gate_up" if first else "down"] = output.clone()
        return output

    with patch.object(module, "moe_wna16_marlin_gemm", traced):
        for rep in range(repeats):
            stages = {}
            stages["output"] = module.fused_marlin_moe(**args).clone()
            if set(stages) != {
                "aligned_tokens",
                "aligned_experts",
                "gate_up",
                "activated",
                "down",
                "output",
            }:
                raise RuntimeError("expected exactly two observed Marlin GEMMs")
            if not rep:
                reference = stages
                continue
            for k, value in stages.items():
                unequal[k] += int(not torch.equal(reference[k], value))
                max_abs[k] = max(
                    max_abs[k],
                    (reference[k].float() - value.float()).abs().max().item(),
                )
    return {"unequal_repeats": dict(unequal), "max_abs": dict(max_abs)}, reference[
        "output"
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("--repeats", type=int, default=8)
    a = p.parse_args()
    if a.repeats < 2:
        p.error("at least two repeats are required")
    module = importlib.import_module(MODULE)
    if getattr(module, "STABLE_NVFP4_ROUTES", False) or getattr(
        module, "ORDERED_NVFP4_REDUCE", False
    ):
        p.error(
            "unset both target arithmetic switches before replaying stock alignment"
        )
    payload = torch.load(a.weights, map_location="cpu", weights_only=True)
    args = {
        k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in payload.items()
    }
    if args["inplace"] or args["no_combine"] or args["expert_map"] is not None:
        raise ValueError(
            "expected a non-aliased, combined, single-device expert capture"
        )
    paths = {}
    for f in sorted(a.inputs.glob("*.pt")):
        paths.setdefault(f.name.split("_")[0], f)
    if not paths:
        raise ValueError("missing expert input captures")
    result = {}
    for case, path in paths.items():
        sample = torch.load(path, map_location="cpu", weights_only=True)
        for name, key in (
            ("hidden_states", "hidden"),
            ("gating_output", "router_logits"),
            ("topk_ids", "topk_ids"),
            ("topk_weights", "topk_weights"),
        ):
            args[name] = sample[key].cuda()
        cases = {}
        for mode, gate, down in (
            ("stock", True, True),
            ("frozen", True, True),
            ("stock", False, True),
            ("stock", True, False),
            ("stock", False, False),
            ("frozen", False, False),
            ("sort", True, True),
            ("canonical", True, True),
        ):
            report, output = measure(module, args, mode, gate, down, a.repeats)
            if mode == "sort":
                oracle = output
            if mode == "canonical":
                report["matches_sort_output"] = torch.equal(output, oracle)
            cases[f"{mode}_gate{int(gate)}_down{int(down)}"] = report
        result[case] = cases
    print(json.dumps({"repeats": a.repeats, "cases": result}, indent=2))


if __name__ == "__main__":
    main()
