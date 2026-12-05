import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from pairwise_boundary import coverage, features, fit, group_products


def boundary_case(gold):
    n = len(gold)
    return {
        "gold": torch.tensor(gold),
        "proposal": torch.full((n,), 15),
        "ids": torch.arange(32).repeat(n, 1),
        "ordinary": torch.ones(n, 18, dtype=torch.bool),
        "unary": torch.zeros(n, 18),
        "matched": torch.zeros(n, 18, 32),
        "shifted": torch.zeros(n, 18, 32),
    }


class PairwiseBoundaryTests(unittest.TestCase):
    def test_matched_channels_and_candidate_identity(self):
        x = torch.zeros(2, 2048)
        x[0, 63:65] = torch.tensor([2, 3])
        x[1, 65] = 5
        weights = torch.zeros(2, 2, 2048)
        weights[:, 0, 63:66] = 2
        weights[:, 1, 63:66] = -1
        actual = group_products(x, weights)
        self.assertEqual(
            actual[:, :, :2].tolist(), [[[4, 6], [-2, -3]], [[0, 10], [0, -5]]]
        )
        self.assertFalse(actual[:, :, 2:].any())

    def test_ties_special_candidates_prefix_and_accepted_displacement(self):
        case = boundary_case([16, 15, 0, 16, 16])
        gain = torch.ones(32)
        self.assertEqual(coverage(case, gain)["changed"], 0)
        case["matched"][:, 2, 0] = 1
        case["ordinary"][3, 0] = False
        case["ordinary"][4, 2] = False
        actual = coverage(case, gain)
        self.assertEqual(
            (
                actual["changed"],
                actual["recovered"],
                actual["lost"],
                actual["accepted_displaced"],
            ),
            (3, 1, 1, 1),
        )

    def test_bf16_rounding_tie_preserves_both_incumbents(self):
        case = boundary_case([14, 15, 16])
        case["unary"][:, :3] = torch.tensor([1, 1, 1 + 2**-9]).bfloat16().float()
        tied = coverage(case, torch.zeros(32))
        self.assertEqual((tied["changed"], tied["recovered"], tied["lost"]), (0, 0, 0))
        case["unary"][:, 2] = 1 + 2**-7
        promoted = coverage(case, torch.zeros(32))
        self.assertEqual(
            (promoted["changed"], promoted["recovered"], promoted["lost"]), (3, 1, 1)
        )

    def test_hidden_shift_is_within_reached_positions_across_rounds(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX is needed to reconstruct the candidate pool")
        hidden = np.zeros((2, 7, 2048), dtype=np.float32)
        hidden[:, :, 0] = 40
        hidden[0, :2, 0] = [1, 2]
        hidden[1, 0, 0] = 3
        head = np.zeros((32, 2048), dtype=np.float32)
        head[:, 0] = np.arange(32, 0, -1)
        top = list(range(32))
        rows = [
            {
                "slot": slot,
                "ids": top[:16],
                "top32": top,
                "unary": list(range(32 * value, 16 * value, -value)),
                "gold": 16,
                "proposal": 0,
            }
            for slot, value in [(0, 1), (1, 2), (0, 3)]
        ]
        weight = mx.array(head).astype(mx.bfloat16)

        def readout(x):
            return [top] * 7, (x @ weight.T).astype(mx.float32).tolist()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hidden.bf16"
            (hidden.view("uint32") >> 16).astype("<u2").tofile(path)
            case = features(rows, path, weight, readout, 32, training=True)
            self.assertEqual(case["matched"][:, 0, 0].tolist(), [18, 36, 54])
            self.assertEqual(case["shifted"][:, 0, 0].tolist(), [54, 18, 36])
            rows[1]["unary"][0] += 1
            with self.assertRaisesRegex(ValueError, "released selector"):
                features(rows, path, weight, readout, 32, training=False)

    def test_fit_uses_training_features_and_equal_prompt_weights(self):
        a = boundary_case([16])
        a["matched"][0, 2, 3] = 12.0
        b = boundary_case([17])
        b["matched"][0, 3, 3] = -3.0
        repeated = {k: v.repeat_interleave(9, dim=0) for k, v in b.items()}
        gains, stats = fit([a, b], "matched")
        duplicate, _ = fit([a, repeated], "matched")
        shifted, _ = fit([a, b], "shifted")
        self.assertEqual((stats["prompts"], stats["pairs"]), (2, 34))
        self.assertGreater(gains[3].item(), 0)
        torch.testing.assert_close(gains, duplicate, atol=1e-5, rtol=1e-5)
        self.assertFalse(shifted.any())

    def test_impossible_accepted_proposal_is_rejected_before_attribution(self):
        case = boundary_case([20])
        case["proposal"][0] = 20
        with self.assertRaisesRegex(ValueError, "released proposal"):
            coverage(case, torch.zeros(32))

    def test_ineligible_rows_cannot_train_the_fit(self):
        case = boundary_case([5, 36, 16, 16])
        case["ordinary"][2, 0] = False
        case["ordinary"][3, 2] = False
        with self.assertRaisesRegex(ValueError, "no eligible"):
            fit([case], "matched")
