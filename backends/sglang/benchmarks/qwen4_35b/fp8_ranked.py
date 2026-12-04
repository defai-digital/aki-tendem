"""Tensor-scaled FP8 PCA nomination with the original BF16 union reranker on SM120."""

import torch
import torch.nn.functional as F
from ranked_cuda import rerank_union
from sglang.kernels.ops.sampling.topk import radix_topk


class FP8Ranked:
    def __init__(self, ranked, rank):
        if rank not in (256, 512) or torch.cuda.get_device_capability(
            ranked.weight.device
        ) != (12, 0):
            raise ValueError("expected rank 256 or 512 on a single SM120 GPU")
        self.weight = ranked.weight
        self.basis = ranked.basis[:, -rank:].contiguous()
        table = ranked.coarse[:, -rank:].contiguous()
        self.scale_w = table.float().abs().max().clamp_min(1e-8) / 448
        self.table = (
            (table.float() / self.scale_w).clamp(-448, 448).to(torch.float8_e4m3fn).T
        )

    def __call__(self, h):
        if h.shape != (7, 2048) or h.dtype != torch.bfloat16:
            raise ValueError("expected seven BF16 draft positions")
        # The FP8 matrix kernel requires 16 rows. Only the seven real slots nominate IDs.
        q = F.pad(h @ self.basis, (0, 0, 0, 9))
        scale = q.float().abs().max().clamp_min(1e-8) / 448
        q8 = (q.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        approx = torch._scaled_mm(
            q8,
            self.table,
            scale_a=scale,
            scale_b=self.scale_w,
            out_dtype=torch.bfloat16,
        )[:7]
        _, ids = radix_topk(approx, 1024)
        return rerank_union(h, self.weight, ids, 16)
