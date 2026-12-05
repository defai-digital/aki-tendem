import unittest

import numpy as np
from feature_basis import exposure_counts, extra_plans, validation_winner
from feature_basis_live import timing, verify


class BasisTests(unittest.TestCase):
    def test_winner_is_locked_to_validation_verifier_rounds(self):
        arms = {
            "base": {
                "validation": {"totals": [15, 9, 11, 11, 4]},
                "confirmation": {"totals": [15, 15, 8, 6, 5]},
            },
            "expanded": {"validation": {"totals": [15, 8, 10, 8, 5]}},
            "tie": {"validation": {"totals": [15, 8, 10, 8, 5]}},
        }
        self.assertEqual(validation_winner(arms), "expanded")
        arms["tie"]["validation"]["totals"][1] += 1
        self.assertEqual(validation_winner(arms), "tie")

    def test_extra_gold_counts_exclude_tokens_already_in_original_training(self):
        values = exposure_counts(
            np.array([2, 2, 4, 8]), np.array([2, 4, 4, 9]), [2], [2, 4]
        )
        self.assertEqual(
            values, {"original": [2, 1], "only_extra": [1, 1], "neither": [1, 0]}
        )

    def test_extra_requests_are_disjoint_from_existing_panels(self):
        plan = extra_plans()
        self.assertEqual(
            [len(plan[s]) for s in ("extra_train", "confirmation")], [48, 12]
        )

    def test_live_request_needs_both_target_ids_and_replay_counts(self):
        r = {
            "mtp": {"accepted": 1, "proposed": 2, "rounds": 2},
            "elapsed_ns": 123,
            "token_ids": [4, 5, 6],
        }
        verify(r, "selected", [4, 5, 6], [2, 1, 2, 2, 1])
        with self.assertRaisesRegex(ValueError, "live output"):
            verify(r, "selected", [4, 5, 7], [2, 1, 2, 2, 1])
        with self.assertRaisesRegex(ValueError, "live proposal"):
            verify(r, "selected", [4, 5, 6], [2, 1, 2, 2, 0])

    def test_rates_pool_request_and_pass_time(self):
        times = {
            "parent": [[8, 32], [12, 48]],
            "direct": [[4, 16], [6, 24]],
            "selected": [[4, 16], [6, 24]],
        }
        result = timing(times, [2, 3], ["code", "chat"])
        self.assertAlmostEqual(result["tokens_per_second"]["selected"], 2e8)
        self.assertEqual(result["selected_vs"]["parent"]["paired_95_pct"], [100, 100])
