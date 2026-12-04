import tempfile
import unittest
from pathlib import Path

import torch
from distill_context import EPS, HIDDEN, capture_rows, fused_projection


class ContextProjectionTests(unittest.TestCase):
    def test_single_token_prefill_early_eos_and_prompt_weight(self):
        def frame(n):
            return n.to_bytes(4, "little") + bytes(n * HIDDEN * 2)

        requests = [
            {"token_ids": [1], "max_new_tokens": 3},
            {"token_ids": [1, 2], "max_new_tokens": 2},
        ]
        answers = [{"token_ids": [1]}, {"token_ids": [2, 3]}]
        data = frame(1) + frame(1) + frame(2) + frame(1)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "context.bf16"
            path.write_bytes(data)
            x, w = capture_rows(path, requests, answers)
            self.assertEqual(x.shape, (5, HIDDEN))
            self.assertAlmostEqual(float(w[:2].sum()), 0.5)
            self.assertAlmostEqual(float(w[2:].sum()), 0.5)
            for bad in (data[:-1], data + frame(1), frame(2) + data):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    capture_rows(path, requests, answers)

    def test_full_rank_with_nonuniform_gain_and_low_rank_norm_loss(self):
        gen = torch.Generator().manual_seed(35)
        x = torch.randn(128, 8, generator=gen).bfloat16().float()
        kv = torch.randn(10, 8, generator=gen)
        gain = torch.linspace(0.5, 1.8, 8)
        teacher = (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * gain
        ).bfloat16().float() @ kv.T
        errors = []
        for rank in (8, 2):
            basis = torch.eye(8)[:, :rank]
            fitted = fused_projection(
                x, torch.full((len(x),), 1 / len(x)), basis, kv, gain
            )
            z = x @ basis
            norm = torch.rsqrt(z.square().mean(-1, keepdim=True) + EPS * 8 / rank)
            predicted = (z * norm).bfloat16().float() @ fitted.float().T
            errors.append(float((predicted - teacher).norm() / teacher.norm()))
        self.assertLess(errors[0], 0.01)
        self.assertGreater(errors[1], 0.1)

    def test_selection_requires_each_group_and_exact_tokens(self):
        from measure_context import rounds, select_rank

        groups = {
            "a": {"stock": 100, 512: 103, 1024: 102, 1536: 100},
            "b": {"stock": 50, 512: 49, 1024: 51, 1536: 51},
        }
        self.assertEqual(select_rank(groups), 1024)
        groups["b"][1024] = 52
        self.assertEqual(select_rank(groups), 1536)
        with self.assertRaises(ValueError):
            rounds([{"token_ids": [1], "dflash2": {"rounds": 1}}], [{"token_ids": [2]}])
