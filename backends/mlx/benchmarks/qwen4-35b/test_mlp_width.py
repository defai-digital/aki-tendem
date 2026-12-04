import unittest

import torch
from distill_mlp import fit_layer


class DenseMLPTest(unittest.TestCase):
    def test_recoverable_channel_is_folded_into_matching_retained_columns(self):
        torch.manual_seed(24)
        x = torch.randn(60, 4)
        # The removed activation is predictable from two retained channels.
        x[:, 1] = 0.10 * x[:, 0] - 0.05 * x[:, 3]
        weight = torch.tensor([[1.0, 0.15, -0.9, 1.2], [0.8, -0.25, 0.4, -1.1]])
        kept, down, errors = fit_layer(weight, x[:40], x[40:], 3, 3, 182)
        self.assertEqual(kept.tolist(), [0, 2, 3])
        self.assertEqual(down.dtype, torch.bfloat16)
        residual = x[40:] @ weight.T - x[40:, kept] @ down.float().T
        expected = residual.norm() / (x[40:] @ weight.T).norm()
        self.assertAlmostEqual(errors["compensated"], float(expected), places=6)
        self.assertLess(errors["compensated"], errors["uncorrected"])

    def test_rejects_invalid_width_and_empty_feature_rank(self):
        x = torch.ones(3, 4)
        w = torch.ones(2, 4)
        for width, rank in ((4, 1), (0, 1), (2, 0), (2, 3)):
            with self.subTest(width=width, rank=rank), self.assertRaises(ValueError):
                fit_layer(w, x, x, width, rank, 3)
