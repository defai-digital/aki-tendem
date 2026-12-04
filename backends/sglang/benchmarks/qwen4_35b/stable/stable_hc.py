"""Deterministic short-row hyper-connection mix for the pinned Qwen4-35B SM120 study."""

import torch
import triton
import triton.language as tl


@triton.jit
def _down(X, W, P, R: tl.constexpr, K: tl.constexpr, N: tl.constexpr, SK: tl.constexpr):
    chunk = tl.program_id(0)
    rank = tl.program_id(1) * 32 + tl.arange(0, 32)
    k = chunk * SK + tl.arange(0, SK)
    row = tl.arange(0, 16)
    x = tl.load(X + row[:, None] * K + k[None, :], mask=row[:, None] < R, other=0)
    w = tl.load(W + rank[:, None] * K + k[None, :])
    acc = tl.dot(x, tl.trans(w))
    tl.store(
        P + (chunk * R + row[:, None]) * N + rank[None, :], acc, mask=row[:, None] < R
    )


@triton.jit
def _reduce(P, H, R: tl.constexpr, N: tl.constexpr, CHUNKS: tl.constexpr):
    row = tl.program_id(0)
    rank = tl.program_id(1) * 16 + tl.arange(0, 16)
    chunk = tl.arange(0, CHUNKS)
    partial = tl.load(P + (chunk[:, None] * R + row) * N + rank[None, :])
    total = tl.sum(partial, 0) * 0.25
    tl.store(H + row * N + rank, total * tl.sigmoid(total))


@triton.jit
def _up(X, W, H, Y, R: tl.constexpr, HS: tl.constexpr, N: tl.constexpr):
    row = tl.arange(0, 16)
    j = tl.program_id(0) * 32 + tl.arange(0, 32)
    branch = tl.arange(0, 4)
    out_idx = tl.reshape(branch[:, None] * HS + j[None, :], (128,))
    rank = tl.arange(0, 64)
    acc = tl.full((16, 128), 0, tl.float32)
    for rank_start in range(0, N, 64):
        r = rank_start + rank
        h = tl.load(H + row[:, None] * N + r[None, :], mask=row[:, None] < R, other=0.0)
        w = tl.load(W + out_idx[:, None] * N + r[None, :])
        acc = tl.dot(h, tl.trans(w), acc)
    gates = tl.sigmoid(tl.reshape(acc, (16, 4, 32)))
    x = tl.load(
        X + row[:, None, None] * HS * 4 + branch[None, :, None] * HS + j[None, None, :],
        mask=row[:, None, None] < R,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        Y + row[:, None] * HS + j[None, :],
        tl.sum(gates * x, 1) * 0.25,
        mask=row[:, None] < R,
    )


def stable_hc_mix(x, down, up, hc, hs):
    rows, width = x.shape
    if (width, down.shape, up.shape, hc, hs) != (
        8192,
        (256, 8192),
        (8192, 256),
        4,
        2048,
    ):
        raise ValueError("unsupported Qwen4 hyper-connection weights")
    if not (
        0 < rows <= 16
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and all(
            v.dtype == x.dtype and v.device == x.device and v.is_contiguous()
            for v in (x, down, up)
        )
    ):
        raise ValueError("expected one to sixteen contiguous CUDA BF16 rows")
    chunks = width // 256
    partial = torch.empty((chunks, rows, 256), device=x.device, dtype=torch.float32)
    hidden = torch.empty((rows, 256), device=x.device, dtype=x.dtype)
    out = torch.empty((rows, hs), device=x.device, dtype=x.dtype)
    _down[(chunks, 8)](x, down, partial, rows, width, 256, 256, num_warps=4)
    _reduce[(rows, 16)](partial, hidden, rows, 256, chunks, num_warps=4)
    _up[(hs // 32,)](x, up, hidden, out, rows, hs, 256, num_warps=4)
    return out
