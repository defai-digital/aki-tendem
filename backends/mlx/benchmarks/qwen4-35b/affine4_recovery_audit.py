"""Measure teacher-output errors on held-out routed rows and audit the recovery export."""

import argparse
from pathlib import Path

import numpy as np
import torch
from affine4_expert_recovery import activate, grids, unpack
from affine4_recovery_screen import RECOVERED, WEIGHT_RECOVERY
from compact_mtp import DOWN, GATE_UP, digest, read_capture, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from native_pair import write
from safetensors.torch import load_file


def expert_weights(packed, expert, key):
    return grids(
        unpack(packed[key][expert]),
        packed[key + ".scales"][expert],
        packed[key + ".biases"][expert],
    )


def audit(target, bundle, fitted, capture, output, weight_only=False):
    validate_target(target)
    if digest(bundle / "mtp.safetensors") != ORIGINAL_PACKED_Q4 or digest(
        fitted / "mtp.safetensors"
    ) != (WEIGHT_RECOVERY if weight_only else RECOVERED):
        raise ValueError("unexpected affine4 checkpoint")
    parent = load_file(target / "mtp.safetensors")
    control, candidate = [load_file(x / "mtp.safetensors") for x in (bundle, fitted)]
    allowed = {DOWN + ".scales", DOWN + ".biases"}
    if weight_only:
        allowed = {
            k + suffix for k in (GATE_UP, DOWN) for suffix in ("", ".scales", ".biases")
        }
    if control.keys() != candidate.keys() or any(
        a.dtype != candidate[k].dtype
        or a.shape != candidate[k].shape
        or (k not in allowed and not torch.equal(a, candidate[k]))
        for k, a in control.items()
    ):
        raise ValueError("unexpected recovered tensor change")
    torch.set_num_threads(1)
    panels = {s: read_capture(capture, s) for s in ("train", "validation")}
    metrics = {
        s: dict.fromkeys(
            ("control_sse", "recovered_sse", "teacher_energy", "expert_rows"), 0
        )
        for s in panels
    }
    changed = 0
    for e in range(256):
        old_gate = expert_weights(control, e, GATE_UP)
        new_gate = expert_weights(candidate, e, GATE_UP) if weight_only else old_gate
        old, new = (expert_weights(w, e, DOWN) for w in (control, candidate))
        changed += int(not torch.equal(old, new) or not torch.equal(old_gate, new_gate))
        for name, rows in panels.items():
            x = torch.from_numpy(np.array(rows["input"][(rows["ids"] == e).any(1)]))
            if len(x) == 0:
                continue
            teacher = (
                activate(x, parent[GATE_UP][e].float()) @ parent[DOWN][e].float().T
            )
            for key, gate, mat in (
                ("control_sse", old_gate, old),
                ("recovered_sse", new_gate, new),
            ):
                h = activate(x, gate)
                metrics[name][key] += (
                    (h @ mat.T - teacher).double().square().sum().item()
                )
            metrics[name]["teacher_energy"] += teacher.double().square().sum().item()
            metrics[name]["expert_rows"] += len(x)
    for s, m in metrics.items():
        if (
            m["expert_rows"] != 8 * len(panels[s])
            or m["teacher_energy"] <= 0
            or m["control_sse"] <= 0
        ):
            raise ValueError("missing routed rows or zero reference error")
        m["squared_error_change_pct"] = 100 * (
            m["recovered_sse"] / m["control_sse"] - 1
        )
    write(
        output,
        {
            "changed_experts": changed,
            "identical_tensors": len(control) - len(allowed),
            "metrics": metrics,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "bundle", "fitted", "capture", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--weight-only", action="store_true")
    audit(**vars(parser.parse_args()))
