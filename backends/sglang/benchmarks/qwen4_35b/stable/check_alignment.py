"""Check live padded rows against an independently constructed CPU reference."""

import json
import random

import torch
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from stable_marlin import canonicalize


def reference(ids, experts, block):
    rows, labels = [], []
    by_expert = {i: [] for i in range(-1, experts)}
    for idx, expert in enumerate(ids):
        by_expert[expert].append(idx)
    for expert, bucket in by_expert.items():
        rows.extend(bucket)
        rows.extend([len(ids)] * (-len(bucket) % block))
        labels.extend([expert] * ((len(bucket) + block - 1) // block))
    return rows, labels, (len(by_expert[-1]) + block - 1) // block


def main():
    rng = random.Random(42)
    tested = 0
    for n in (1, 63, 64, 65, 72, 256, 512, 2232, 8192, 16384):
        for block in (8, 16, 32, 48, 64):
            for distribution in ("single", "skewed", "mixed"):
                experts = 256
                ids = [rng.randrange(-1, experts) for _ in range(n)]
                if distribution == "single":
                    ids = [7] * n
                elif distribution == "skewed":
                    ids[::2] = [-1] * len(ids[::2])
                    ids[1::4] = [7] * len(ids[1::4])
                expected_rows, expected_labels, inactive = reference(
                    ids, experts, block
                )
                routes = torch.tensor(ids, dtype=torch.int32, device="cuda").view(1, -1)
                for _ in range(3):
                    rows, labels, size = moe_align_block_size(
                        routes, block, experts, return_inactive_prefix_count=True
                    )
                    rows = canonicalize(rows, labels, size, block, routes, experts)
                    assert size.tolist() == [len(expected_rows), inactive]
                    assert labels[: len(expected_labels)].tolist() == expected_labels
                    assert rows[: len(expected_rows)].tolist() == expected_rows
                    tested += 1
    print(json.dumps({"verified_alignments": tested}))


if __name__ == "__main__":
    main()
