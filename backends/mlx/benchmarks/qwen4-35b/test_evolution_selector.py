import unittest

import torch
from fit_evolution_selector import aligned_run, fit_weights, plans


class SelectorTests(unittest.TestCase):
    def test_weights_preserve_prompt_balance_and_ignore_uncovered_misses(self):
        hit = {"proposal": 2, "gold": 2, "ids": [1, 2]}
        miss = dict(hit, proposal=1)
        outside = dict(hit, gold=3)
        runs = [{"decisions": [hit, miss, outside]}, {"decisions": [hit]}]
        torch.testing.assert_close(
            fit_weights(runs), torch.tensor([1 / 6, 1 / 3, 1 / 2])
        )
        with self.assertRaisesRegex(ValueError, "covered verifier"):
            fit_weights([{"decisions": [outside]}])
        splits, cases = plans()
        self.assertEqual(
            (len(splits["train"]), len(splits["validation"]), len(cases)), (48, 12, 12)
        )

    def test_labelled_positions_after_correction_and_eos(self):
        run = {
            "decisions": [
                {"slot": 0, "proposal": 5, "gold": 5},
                {"slot": 1, "proposal": 1, "gold": 8},
                {"slot": 0, "proposal": 9, "gold": 248046},
            ]
        }
        self.assertEqual(list(aligned_run(run, [3, 5, 8])), [(0, 0), (0, 1), (2, 0)])
        with self.assertRaisesRegex(ValueError, "committed stream"):
            aligned_run(run, [3, 5, 7])

    def test_seven_matches_advance_to_uncompared_bonus_anchor(self):
        rows = [
            {"slot": slot, "proposal": slot + 1, "gold": slot + 1} for slot in range(7)
        ]
        rows.append({"slot": 0, "proposal": 9, "gold": 9})
        matches = aligned_run({"decisions": rows}, list(range(10)))
        self.assertEqual(list(matches)[-1], (8, 0))
