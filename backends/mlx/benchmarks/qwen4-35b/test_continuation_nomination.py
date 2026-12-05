import unittest

from continuation_nomination import advances, evaluate_prompt, fit, insert, nominate


class NominationTests(unittest.TestCase):
    def test_keys_stop_at_request_boundaries_and_require_distinct_prompts(self):
        answers = [
            {"token_ids": ids}
            for ids in ([5, 6, 9, 5, 6, 9, 8, 8, 8], [5, 6, 9, 5, 6, 7], [4, 6, 7])
        ]
        table, _, _, support = fit([{"max_new_tokens": 12}] * 3, answers)
        self.assertEqual(nominate(table, [5, 6]), [9])
        self.assertEqual(nominate(table, [1, 6]), [9, 7])
        self.assertEqual(nominate(table, [8]), [])
        self.assertNotIn(((8,), 5), support)
        self.assertNotIn(((7,), 4), support)

    def test_rank_boundaries_deduplication_and_abstention(self):
        top = list(range(32))
        self.assertEqual(insert(top, []), top)
        self.assertEqual(insert(top, [2, 14]), top)
        changed = insert(top, [31, 91])
        self.assertEqual(changed[:16], [*range(14), 31, 91])
        self.assertEqual(len(set(changed)), 32)
        self.assertIn(29, changed)
        self.assertNotIn(30, changed)

    def test_lookup_uses_only_tokens_before_verified_label(self):
        top = list(range(32))
        row = {"slot": 0, "proposal": 0, "ids": top[:16], "top32": top}
        run = {"decisions": [dict(row, gold=40), dict(row, proposal=1, gold=1)]}
        # The second lookup can see token 40. The first one cannot.
        model = ({(40,): [40]}, [19], {40}, {})
        counts = evaluate_prompt(run, [60, 40, 1], 3, model)
        self.assertEqual(counts["triggered"], 1)
        self.assertEqual(counts["context_recovered32"], 0)
        model = ({(60,): [40]}, [19], {40}, {})
        counts = evaluate_prompt(run, [60, 40, 1], 3, model)
        self.assertEqual(counts["context_net16"], 1)
        self.assertEqual(counts["context_net32"], 1)
        self.assertEqual(counts["frequency_net32"], 0)

    def test_displacing_an_accepted_token_blocks_promotion(self):
        top = list(range(32))
        run = {
            "decisions": [
                {"slot": 0, "proposal": 15, "gold": 15, "ids": top[:16], "top32": top}
            ]
        }
        model = ({(60,): [90]}, [0], set(), {})
        c = evaluate_prompt(run, [60, 15], 2, model)
        self.assertEqual(c["context_accepted_displaced"], 1)
        self.assertEqual(c["context_net16"], -1)
        self.assertEqual(c["context_net32"], 0)
        passing = {
            "context_net16": 2,
            "context_net32": 1,
            "frequency_net16": 1,
            "frequency_net32": 0,
            "context_accepted_displaced": 0,
        }
        self.assertTrue(advances(passing, passing))
        self.assertFalse(advances(dict(passing, context_accepted_displaced=1), passing))
        self.assertFalse(advances(passing, dict(passing, frequency_net32=1)))
