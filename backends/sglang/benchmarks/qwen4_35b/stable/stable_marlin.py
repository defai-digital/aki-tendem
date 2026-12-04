"""Canonicalize the order of routed token rows for the pinned BS1 NVFP4 study."""

import triton
import triton.language as tl


@triton.jit
def _write_expert_rows(
    routes, rows, experts, size, n_routes, block: tl.constexpr, lanes: tl.constexpr
):
    expert = tl.program_id(0) - 1  # The upstream layout places filtered routes first.
    lo = 0
    hi = tl.load(size) // block
    while lo < hi:
        mid = (lo + hi) // 2
        before = tl.load(experts + mid) < expert
        lo = tl.where(before, mid + 1, lo)
        hi = tl.where(before, hi, mid)
    start = lo * block
    idx = tl.arange(0, lanes)
    selected = tl.load(routes + idx, mask=idx < n_routes, other=-2) == expert
    ranks = tl.cumsum(selected.to(tl.int32), 0) - 1
    tl.store(rows + start + ranks, idx, mask=selected)
    # Upstream fills the live bucket's trailing block padding with n_routes.
    # Keep that padding and both size words unchanged.


def canonicalize(rows, experts, size, block, routes, n_experts):
    count = routes.numel()
    if count <= 64 and n_experts + 1 > 64:
        # The pinned single-CTA aligner already uses ascending pair indices.
        return rows
    if not routes.is_contiguous() or count > 16384:
        raise ValueError(
            "stable Marlin expects contiguous routes and at most 16384 pairs"
        )
    _write_expert_rows[(n_experts + 1,)](
        routes, rows, experts, size, count, block, triton.next_power_of_2(count)
    )
    return rows
