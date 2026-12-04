import unittest

from prepare_tendem import token_ids
from shortlist_results import summarize


class ShortlistTest(unittest.TestCase):
    def test_compact_vocabulary_is_sorted_unique_and_representable(self):
        def expand(extra):
            return token_ids({"prefix_size": 16, "additional_token_ids": extra})

        self.assertEqual(expand([20, 248076]), [*range(16), 20, 248076])
        for invalid in ([15], [248077], [18, 17], [20, 20], [20.5], [True]):
            with self.subTest(extra=invalid), self.assertRaises(ValueError):
                expand(invalid)

    def test_crossed_uses_both_passes_and_checks_output_ids(self):
        cases = [{"domain": "chat", "id": "a", "request": {"max_new_tokens": 2}}]
        direct = [{"token_ids": [7, 4]}]
        rows = [
            {
                "pass": p,
                "order": order,
                "index": 0,
                "lane": (p + order) % 2,
                "token_ids": [7, 4],
                "rounds": 1,
                "elapsed_ns": 10 if order == p else 8,
            }
            for p in (0, 1)
            for order in (0, 1)
        ]
        result = summarize(cases, direct, rows)
        self.assertAlmostEqual(result["change_pct"], 25.0)
        self.assertEqual(result["both_passes_match_direct"], [1, 1])
        rows[1]["token_ids"] = [4, 7]
        self.assertEqual(
            summarize(cases, direct, rows)["both_passes_match_direct"], [1, 0]
        )
        with self.assertRaises(ValueError):
            summarize(cases, direct, [*rows[:-1], rows[0]])
