"""Record a private Marlin replay payload on an eager prefill matching a prior trace."""

import os
from functools import cache
from pathlib import Path

import torch


@cache
def references(path):
    files = sorted(Path(path).glob("*.pt"))
    if not files:
        raise ValueError("missing all-position expert input captures")
    by_prompt = {}
    for f in files:
        by_prompt.setdefault(f.name.split("_")[0], f)
    return [
        torch.load(f, weights_only=True, map_location="cpu") for f in by_prompt.values()
    ]


def capture_call(op, **kwargs):
    dest = Path(os.environ["AX_TENDEM_CAPTURE_WEIGHTS"])
    hidden = kwargs["hidden_states"]
    if (
        hidden.shape[0] > 2
        and not torch.cuda.is_current_stream_capturing()
        and not dest.exists()
    ):
        on_cpu = hidden.detach().cpu()
        for ref in references(os.environ["AX_TENDEM_CAPTURE_INPUTS"]):
            if torch.equal(on_cpu, ref["hidden"]) and all(
                torch.equal(kwargs[name].detach().cpu(), ref[field])
                for name, field in (
                    ("gating_output", "router_logits"),
                    ("topk_ids", "topk_ids"),
                    ("topk_weights", "topk_weights"),
                )
            ):
                torch.save(
                    {
                        k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                        for k, v in kwargs.items()
                    },
                    dest,
                )
                break
    return op(**kwargs)
