import unittest

import mlx.core as mx
import numpy as np
import torch
from feature_streams import (
    STREAM_ROW,
    correct_coordinates,
    prefix_features,
    shift_within_step,
    signed_sketch,
)
from stream_verify_budget import budget


class StreamInputTests(unittest.TestCase):
    def test_margin_gate_charges_skipped_proposals_and_preserves_progress(self):
        g = np.zeros(4, dtype=STREAM_ROW)
        g["token"] = [3, 4, 5, 6]
        out = budget(
            [g], [(np.array([4, 5, 9]), np.array([0.0, 1.0, 2.0]))], 0.5, 10.0, 16.0
        )
        self.assertEqual(out["direct_singleton_steps"], 3)
        self.assertEqual(out["draft_attempts"], 2)
        self.assertEqual(out["two_token_rounds"], 1)
        self.assertEqual(out["two_token_accepted"], 1)
        self.assertAlmostEqual(out["break_even_ms_per_attempt"], 2.0)

    def test_repeating_mixed_stream_preserves_the_ridge_gram(self):
        rng = np.random.default_rng(41)
        rows = np.zeros(6, dtype=STREAM_ROW)
        rows["hidden"] = rng.normal(size=(6, 2048))
        rows["streams"] = rows["hidden"][:, None, :]
        rows["embedding"] = rng.normal(size=(6, 2048))
        mixed = prefix_features(rows, "mixed")
        full = prefix_features(rows, "all")
        torch.testing.assert_close(
            mixed @ mixed.T, full @ full.T, atol=0.003, rtol=1e-5
        )
        torch.testing.assert_close(mixed, prefix_features(rows, "first"))
        rows["streams"][:, 1, :] = 0
        torch.testing.assert_close(prefix_features(rows, "first"), mixed)
        self.assertFalse(torch.equal(full, prefix_features(rows, "all")))

    def test_shuffle_controls_preserve_step_and_embedding(self):
        steps = np.array([0, 1, 2, 0, 1, 0])
        donor = shift_within_step(steps)
        np.testing.assert_array_equal(steps[donor], steps)
        self.assertEqual(sum(donor == np.arange(len(steps))), 1)
        x = torch.arange(3 * 20).reshape(3, 20).float()
        a = signed_sketch(x, width=4)
        b = signed_sketch(x, width=4)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a[:, -4:], x[:, -4:])

    def test_corrected_training_coordinates_hold_fixed_hits_and_bound_changes(self):
        D = mx.eye(3)
        bias = mx.zeros(3)
        head = D.astype(mx.bfloat16)
        z = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        gold = np.array([0, 2, 1], dtype=np.int32)
        corrected, record = correct_coordinates(z, gold, D, bias, head, 3.0)
        self.assertEqual(record["initially_correct"], 1)
        self.assertEqual(record["finally_correct"], 3)
        torch.testing.assert_close(z[0], corrected[0])
        self.assertLessEqual(
            torch.max(torch.linalg.vector_norm(corrected - z, dim=1)).item(), 3.00001
        )
        same, record = correct_coordinates(z, gold, D, bias, head, 0.0)
        torch.testing.assert_close(same, z)
        self.assertEqual(record["finally_correct"], 1)
