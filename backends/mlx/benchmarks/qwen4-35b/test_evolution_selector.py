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
        torch.testing.assert_close(
            fit_weights(runs, 1), torch.tensor([1 / 4, 1 / 4, 1 / 2])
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
        self.assertEqual(
            list(aligned_run(run, [3, 5, 8], 10)), [(0, 0), (0, 1), (2, 0)]
        )
        with self.assertRaisesRegex(ValueError, "committed stream"):
            aligned_run(run, [3, 5, 7], 10)

    def test_seven_matches_advance_to_uncompared_bonus_anchor(self):
        rows = [
            {"slot": slot, "proposal": slot + 1, "gold": slot + 1} for slot in range(7)
        ]
        rows.append({"slot": 0, "proposal": 9, "gold": 9})
        matches = aligned_run({"decisions": rows}, list(range(10)), 10)
        self.assertEqual(list(matches)[-1], (8, 0))

    def test_fit_rejects_a_wrong_gold_even_with_matching_counters(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from fit_evolution_selector import reached
        from test_selector import slots

        with TemporaryDirectory() as temp:
            d = Path(temp)
            (d / "train.trace").write_text(
                "TENDEM_CASE 0\n" + "\n".join(slots() + ["TENDEM_VERIFY 0 3"])
            )
            (d / "train.jsonl").write_text(
                json.dumps(
                    {
                        "dflash2": {"compared": 1, "rounds": 1, "accepted": 0},
                        "token_ids": [77, 4],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "committed stream"):
                reached(d, "train", [{"max_new_tokens": 2}])

    def test_trace_cannot_restart_early_or_continue_after_eos(self):
        def row(slot, proposal, gold):
            return {"slot": slot, "proposal": proposal, "gold": gold}

        for rows, tokens in [
            ([row(0, 5, 5), row(0, 9, 9)], [3, 5, 7, 9]),
            ([row(0, 5, 248046), row(0, 1, 248046)], [3]),
            ([row(0, 248046, 248046), row(1, 1, 248046)], [3]),
            ([row(0, 2, 2)], [1, 2, 3, 4]),
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                aligned_run({"decisions": rows}, tokens, 10)

    def test_cap_and_implicit_bonus_eos(self):
        rows = [{"slot": i, "proposal": i + 1, "gold": i + 1} for i in range(7)]
        for tokens, limit in [
            (list(range(8)), 8),
            (list(range(8)), 20),
            (list(range(9)), 9),
        ]:
            self.assertEqual(len(aligned_run({"decisions": rows}, tokens, limit)), 7)
        with self.assertRaises(ValueError):
            aligned_run({"decisions": rows}, list(range(9)), 20)
        with self.assertRaises(ValueError):
            aligned_run(
                {"decisions": [{"slot": 0, "proposal": 1, "gold": 248046}]}, [0], 1
            )
        self.assertEqual(aligned_run({"decisions": []}, [0], 1), {})
        self.assertEqual(aligned_run({"decisions": []}, [], 10), {})
