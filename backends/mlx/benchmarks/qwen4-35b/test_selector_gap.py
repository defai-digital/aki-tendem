import unittest

from selector_gap import matched_samples


class GapSamplingTests(unittest.TestCase):
    def test_quota_accepts_threshold_and_uncovered(self):
        # ID 0 wins each row. Gap exactly one is outside the enriched group.
        rows = [
            {
                "ids": [0, 1],
                "proposal": 0,
                "gold": gold,
                "unary": [0, 0],
                "edge": [gap, 0],
                "row_id": i,
            }
            for i, (gold, gap) in enumerate(
                [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 1.5), (1, 2), (7, 3)]
            )
        ]
        runs = [{"decisions": rows}, {"decisions": [rows[0]]}, {"decisions": [rows[4]]}]
        for seed in (17, 29, 43):
            arms, counts = matched_samples(runs, seed)
            self.assertEqual(counts["accepted"], 3)
            self.assertEqual(counts["misses"], 3)
            self.assertEqual(counts["high_gap_high"], 2)

            a, b = [
                [r["row_id"] for r in arms[k][0]["decisions"]]
                for k in ("uniform", "high_gap")
            ]
            self.assertEqual(len(set(a)), len(set(b)))
            self.assertEqual(len(a), 4)
            self.assertEqual(set(a) & {0, 1, 2}, set(b) & {0, 1, 2})
            self.assertEqual(set(b) - {0, 1, 2}, {5, 6})
            self.assertNotIn(7, a + b)
            self.assertEqual((arms, counts), matched_samples(runs, seed))
