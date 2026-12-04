"""Private harness for capturing alternative DFlash readouts in one SGLang server."""

import dataclasses
import hashlib
import json
import logging
import mmap
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from sglang.kernels.ops.sampling.topk import radix_topk

logger = logging.getLogger(__name__)
SHORTLIST_SHA256 = "c4db29f32286f587c0384e0079db231014c6eb70ab3150a20bc01da22719b75d"


class CompactReadout:
    def __init__(self, head, path):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHORTLIST_SHA256:
            raise ValueError("unexpected Qwen4 multilingual shortlist")
        spec = json.loads(raw)
        ids = list(range(spec["prefix_size"])) + spec["additional_token_ids"]
        if (
            ids != sorted(set(ids))
            or ids[-1] >= head.org_vocab_size
            or head.tp_size != 1
        ):
            raise ValueError("invalid shortlist or vocabulary layout")
        self.ids = torch.tensor(ids, dtype=torch.long, device=head.weight.device)
        self.head = head.weight.index_select(0, self.ids).contiguous()

    def __call__(self, hidden):
        scores, local = radix_topk(F.linear(hidden, self.head), 16)
        return self.ids[local], scores


class PairedGraphs:
    """Keep the independent graph allocations alive and select them at request boundaries."""

    def __init__(self, control):
        with open(control, "r+b") as f:
            self.control = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE)
        self.keys = []
        self.readouts = []
        self.seen = set()

    def capture(self, model, backend, base_key, run, post_warmup):
        if self.keys or base_key.size != 1 or base_key.variant_label is not None:
            raise ValueError("paired measurement requires one batch-one draft graph")
        basis = model._tendem_basis_path
        if not basis:
            raise ValueError("missing trained readout")
        alternative = os.environ.get("AX_TENDEM_GRAPH_THIRD_HEAD", "compact")
        if alternative not in ("compact", "fp8_r512"):
            raise ValueError("unexpected third draft graph")
        for lane in ("stock", "ranked", alternative, "stock_repeat"):
            key = (
                base_key
                if lane == "stock"
                else dataclasses.replace(base_key, variant_label=lane)
            )
            model._tendem_basis_path = None if lane.startswith("stock") else basis
            model._tendem_ranked = None
            if lane == "compact":
                model._tendem_ranked = CompactReadout(
                    model.lm_head, os.environ["AX_TENDEM_COMPACT_PATH"]
                )
            elif lane == "fp8_r512":
                from fp8_ranked import FP8Ranked
                from ranked_cuda import RankedReadout

                model._tendem_ranked = FP8Ranked(
                    RankedReadout.from_checkpoint(model.lm_head, basis), 512
                )
            backend.capture_one(
                key, run, capture_inputs=None, post_warmup_hook=post_warmup
            )
            self.keys.append(key)
            self.readouts.append(model._tendem_ranked)
            logger.info("TENDEM_CAPTURED %s %s", lane, key)
        model._tendem_basis_path = None
        model._tendem_ranked = None

    def select(self, base_key):
        if base_key != self.keys[0]:
            raise RuntimeError("unexpected draft graph during paired replay")
        index = self.control[0]
        if len(self.control) == 2:
            # The single outstanding request clears this byte before HTTP submission.
            self.control[1] = index
        if index not in self.seen:
            self.seen.add(index)
            logger.info("TENDEM_REPLAY %d", index)
        return self.keys[index]
