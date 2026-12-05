import unittest

from selector_head_audit import matched_counts


class HeadAuditTests(unittest.TestCase):
    def test_rank_outcomes_and_unmatched_slots(self):
        def row(gold, start=0):
            top = list(range(start, start + 32))
            return {
                "top32": top,
                "ids": top[:16],
                "gold": gold,
                "proposal": top[0],
                "transition": [0.25],
            }

        released = {(i, 0): row(gold) for i, gold in enumerate([0, 40, 60, 75, 99])}
        stock = {(i, 0): row(gold, 40) for i, gold in enumerate([0, 40, 60, 75])}
        stock[100, 1] = row(2)
        counts = matched_counts(released, stock)
        self.assertEqual(counts["released_outside32"], 4)
        self.assertEqual(counts["matched_outside32"], 3)
        for name in (
            "public_only_reached",
            "released_only_reached",
            "outside32_in_neither",
            "outside32_in_public16",
            "outside32_in_public17_32",
            "matched_misses_accepted_by_public",
            "matched_correct_lost_by_public",
        ):
            self.assertEqual(counts[name], 1, name)
        stock[0, 0]["transition"] = [0.0]
        with self.assertRaisesRegex(ValueError, "common slot"):
            matched_counts(released, stock)
