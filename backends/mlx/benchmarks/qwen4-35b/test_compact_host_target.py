import unittest

from compact_host_target import passed_screen


class ShortScreenTests(unittest.TestCase):
    def test_both_held_out_groups_and_finite_positive_interval_required(self):
        key = "candidate_vs_control"
        interval = [0.1, 1.0]
        report = {
            "overall": {"comparisons": {key: {"paired_95_pct": interval}}},
            "panels": {
                name: {"comparisons": {key: {"pct": 0.5}}}
                for name in ("confirmation", "multilingual")
            },
        }
        self.assertTrue(passed_screen(report))
        for lower, upper in ((float("nan"), 1), (0, 1), (1, 0.5), (1, float("inf"))):
            interval[:] = [lower, upper]
            self.assertFalse(passed_screen(report))
        interval[:] = [0.1, 1.0]
        report["panels"]["confirmation"]["comparisons"][key]["pct"] = 0
        self.assertFalse(passed_screen(report))
        del report["panels"]["confirmation"]
        self.assertFalse(passed_screen(report))
