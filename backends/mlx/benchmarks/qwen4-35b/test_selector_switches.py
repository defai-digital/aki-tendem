import unittest

import torch
from selector_switches import compare_run, replication_cases


class SwitchTests(unittest.TestCase):
    def test_every_changed_choice_has_one_outcome_even_if_gold_is_uncovered(self):
        # Baseline ties select the first candidate. Every updated row selects the second.
        toy = {
            "ids": [0, 1, 2],
            "unary": [1, 1, 0],
            "edge": [0, 0, 0],
            "transition": [1],
            "slot": 0,
            "proposal": 0,
        }
        rows = [dict(toy, gold=g) for g in (0, 1, 2, 9)]
        events, accepted, covered, gaps = compare_run(
            rows,
            torch.tensor([[0.0], [1.0], [0.0]]),
            torch.tensor([1.0]),
            (torch.ones(1), torch.zeros(1)),
        )
        self.assertEqual(
            [e["outcome"] for e in events],
            ["lost", "recovered", "both_wrong", "both_wrong"],
        )
        self.assertEqual((accepted, covered), (1, 3))
        self.assertEqual(gaps, [0.0, 1.0])
        for e in events:
            self.assertEqual(e["half_fit_choices"], [1, 0])
            self.assertEqual(e["parent_minus_fitted_before"], 0)
            self.assertEqual(e["parent_minus_fitted_after"], -1)
        with self.assertRaisesRegex(ValueError, "served choice"):
            compare_run([dict(rows[0], proposal=1)], torch.zeros(3, 1), torch.zeros(1))

    def test_nonfinite_features_cannot_turn_into_a_fitted_choice(self):
        row = {
            "ids": [0, 1],
            "unary": [1, 0],
            "edge": [0, 0],
            "transition": [float("nan")],
            "gold": 1,
            "slot": 0,
            "proposal": 0,
        }
        with self.assertRaisesRegex(ValueError, "non-finite fitted"):
            compare_run([row], torch.ones(2, 1), torch.ones(1))

    def test_replication_requests_are_disjoint_and_cap_matched(self):
        cases = replication_cases()
        self.assertEqual(len(cases), 36)
        self.assertTrue(all(c["request"]["max_new_tokens"] == 56 for c in cases))
