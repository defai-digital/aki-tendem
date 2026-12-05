import unittest

import torch
from selector_conditioned import advances, coordinates, correction, metrics, pca_basis


class ConditionedTests(unittest.TestCase):
    def test_whitening_uses_training_weights_and_is_row_local_at_evaluation(self):
        train = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]])
        weights = torch.tensor([0.1, 0.2, 0.7])
        mean, projection = pca_basis(train, weights, 2)
        torch.testing.assert_close(mean, weights @ train)
        standardized = (train - mean) @ projection
        torch.testing.assert_close(
            standardized.T @ (weights[:, None] * standardized), torch.eye(2)
        )
        torch.testing.assert_close(
            coordinates(train, (mean, projection))[:1],
            coordinates(train[:1], (mean, projection)),
        )
        torch.testing.assert_close(
            coordinates(mean[None, :], (mean, projection)), torch.zeros(1, 2)
        )
        with self.assertRaises(ValueError):
            pca_basis(torch.ones_like(train), weights, 2)

    def test_context_toggle_preserves_bias_and_bounds_each_update(self):
        features = torch.tensor([[[1.0, 2.0], [3.0, 1.0]]] * 2)
        bias = torch.tensor([0.1, 0.02])
        mixing = torch.tensor([[40.0, -40.0]])
        c = torch.tensor([[1.0], [-1.0]])
        full, g = correction(features, c, bias, mixing)
        zero, _ = correction(features, c * 0, bias, mixing)
        torch.testing.assert_close(zero, features @ (0.4 * bias.tanh()))
        self.assertTrue((g.abs() <= 0.4).all())
        self.assertFalse(torch.equal(full[0], full[1]))

    def test_recoveries_require_strict_gap_and_gate_all_controls(self):
        base = torch.tensor([[1.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
        data = (None, base, torch.tensor([1, 1, 0]), torch.ones(3) / 3, None)
        m = metrics(data, base.flip(1))
        self.assertEqual(
            (m["recovered"], m["lost"], m["high_gap_recovered"]), (2, 1, 1)
        )
        panel = {
            "conditioned": dict(m, conditional_nll=0.3),
            "released": {"conditional_nll": 0.5},
            "static": {"net": 0},
            "zero_context": {"net": 0},
        }
        self.assertTrue(advances(panel))
        panel["zero_context"]["net"] = 1
        self.assertFalse(advances(panel))
