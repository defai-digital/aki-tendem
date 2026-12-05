"""Tensor-scaled FP8 PCA nomination with the original BF16 union reranker on SM120."""

import torch
import torch.nn.functional as F
from ranked_cuda import rerank_union
from sglang.kernels.ops.sampling.topk import radix_topk


class FP8Ranked:
    def __init__(self, ranked, rank, nominees=1024):
        if nominees not in (512, 1024):
            raise ValueError("expected 512 or 1024 nominees per slot")
        self.nominees = nominees
        if rank not in (256, 512) or torch.cuda.get_device_capability(
            ranked.weight.device
        ) != (12, 0):
            raise ValueError("expected rank 256 or 512 on a single SM120 GPU")
        self.weight = ranked.weight
        self.basis = ranked.basis[:, -rank:].contiguous()
        table = ranked.coarse[:, -rank:]
        # BF16 extrema are exactly representable in FP32. Keep one scale for every row.
        magnitude = torch.maximum(table.amax(), -table.amin()).float()
        self.scale_w = magnitude.clamp_min(1e-8) / 448
        packed = torch.empty(
            table.shape, device=table.device, dtype=torch.float8_e4m3fn
        )
        # Limit the FP32 workspace to 8 MiB at rank 512 during CUDA graph warmup.
        for start in range(0, table.shape[0], 4096):
            rows = table[start : start + 4096].float()
            packed[start : start + 4096].copy_(
                rows.div_(self.scale_w).clamp_(-448, 448)
            )
            del rows
        self.table = packed.T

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
        _, ids = radix_topk(approx, self.nominees)
        return rerank_union(h, self.weight, ids, 16)
