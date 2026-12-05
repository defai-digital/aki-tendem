import unittest

import numpy as np
import torch
from direct_features import EOS, ROW, groups
from feature_student import (
    features,
    fit,
    pairs,
    predict,
    replay_singletons,
    target_basis,
)


def group(tokens):
    data = np.zeros(len(tokens), dtype=ROW)
    data["step"] = np.arange(len(tokens))
    data["token"] = tokens
    for i in range(len(tokens)):
        data["hidden"][i, i] = 1
        data["embedding"][i, -1 - i] = 2
    return data


class FeatureStudentTests(unittest.TestCase):
    def test_trace_alignment_and_eos(self):
        rows = np.concatenate(
            [group([10, 12, EOS[0]]), group([EOS[1]]), group([9, 8, 7])]
        )
        result = groups(rows, [[10, 12], [], [9, 8, 7]], [{"max_new_tokens": 3}] * 3)
        a, b = pairs(result)
        np.testing.assert_array_equal(a["token"], [10, 12, 9, 8])
        np.testing.assert_array_equal(b["token"], [12, EOS[0], 8, 7])
        original = features(a, "joint")
        b["hidden"].fill(42)
        self.assertTrue(torch.equal(original, features(a, "joint")))

    def test_singleton_schedule_skips_bonus_and_final_budget(self):
        rows = group([3, 4, 5, 6])
        self.assertEqual(replay_singletons(rows, [4, 0, 6], 4).tolist(), [2, 1, 1])
        self.assertEqual(
            replay_singletons(group([2, EOS[0]]), [EOS[0]], 32).tolist(), [1, 1, 0]
        )

    def test_early_stop_needs_target_eos(self):
        with self.assertRaisesRegex(ValueError, "direct output"):
            groups(group([2]), [[2]], [{"max_new_tokens": 4}])

    def test_count_cannot_skip_or_repeat_step(self):
        row = group([1, 2, 3])
        row["step"][1] = 2
        with self.assertRaisesRegex(ValueError, "direct output"):
            groups(row, [[1, 2, 3]], [{"max_new_tokens": 3}])

    def test_ridge_factorization_recovers_prediction_and_intercept(self):
        gen = torch.Generator().manual_seed(4)
        x = torch.randn(128, 20, generator=gen) + 0.4
        y = x[:, :2] @ torch.randn(2, 24, generator=gen) + torch.arange(24)
        projection = target_basis(y[:96], 2, 14)
        model = fit(x[:96], projection)
        result = predict(x[96:], model)
        self.assertLess((result - y[96:]).square().mean().item(), 0.03)
        self.assertEqual(model["encoder"].dtype, torch.bfloat16)
