import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from nomination_boundary import admit, bounded_admission, rank_and_pair, unary_rows


class BoundaryTests(unittest.TestCase):
    def test_local_win_can_still_fail_global_nomination(self):
        scores = torch.tensor([0.2, 0.4, 0.9, 0.8, 0.7, 0.4])
        self.assertEqual(rank_and_pair(scores, 5, 0), (5, "win"))
        self.assertEqual(rank_and_pair(scores, 5, 1), (5, "tie"))
        self.assertEqual(rank_and_pair(scores, 5, 2), (5, "loss"))
        self.assertEqual(rank_and_pair(scores, 5, 8), (5, None))
        self.assertEqual(rank_and_pair(scores, 8, 3), (None, None))

    def test_admission_preserves_incumbents_on_ties_and_counts_duplicates_once(self):
        values = {14: 3.0, 7: 2.0, 3: 2.0, 2: 2.0, 8: 4.0}
        self.assertEqual(admit([14, 7, 3], [7, 2], values), [14, 7, 3])
        self.assertEqual(admit([14, 7, 3], [2, 8], values), [8, 14, 7])

    def test_bounded_tail_protects_prefix_and_incumbents_on_ties(self):
        scores = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 3.0, 3.0])
        self.assertEqual(bounded_admission([0, 1, 2, 3, 4], 4, scores), [0, 1, 2, 3])
        self.assertEqual(bounded_admission([0, 1, 2, 3, 6, 5], 4, scores), [0, 1, 5, 6])
        self.assertEqual(bounded_admission([0, 1, 2, 7, 5], 4, scores), [0, 1, 2, 7])

    def test_round_reset_uses_the_new_hidden_state(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX is required for unary replay")
        # Two rounds of seven states. The first verifies two slots and the next one.
        states = np.zeros((2, 7, 2048), dtype="float32")
        states[:, :, 0] = np.array([[1, 2, 0, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0, 0]])
        top = list(range(32))
        head = np.zeros((34, 2048), dtype="float32")
        head[:, 0] = np.arange(34, 0, -1)
        head = mx.array(head).astype(mx.bfloat16)
        rows = [
            {
                "slot": slot,
                "ids": top[:16],
                "top32": top,
                "unary": [v * scale for v in range(34, 18, -1)],
                "gold": 33,
            }
            for slot, scale in ((0, 1), (1, 2), (0, 3))
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "states"
            (states.view("uint32") >> 16).astype("<u2").tofile(path)
            proposals = {"matched": [[32, 33]] * 3}

            def readout(x):
                scores = (x @ head.T).astype(mx.float32)
                ids = mx.argsort(-scores, axis=1)[:, :32]
                return ids.tolist(), mx.take_along_axis(scores, ids, axis=1).tolist()

            got = unary_rows(path, rows, proposals, head, readout)
            self.assertEqual([unary[33] for unary, _ in got], [1.0, 2.0, 3.0])
            rows[-1]["unary"][0] = -5.0
            with self.assertRaisesRegex(ValueError, "unary scores"):
                unary_rows(path, rows, proposals, head, readout)
