import unittest

from compact_margin_verify import select_threshold, validate_history


class ProposalHistoryTests(unittest.TestCase):
    def test_accept_reject_and_terminal_correction(self):
        request = {"token_ids": [1, 2]}
        row = {"token_ids": [10, 20, 30, 40]}
        events = [
            (2, 10, 20, 2.0, 1, 100),
            (4, 30, 50, 0.3, 0, 100),
            (5, 40, 248046, 0.1, 0, 100),
        ]
        validate_history(request, row, events)
        for invalid in [(3, 10, 20, 2.0, 1, 100), (2, 10, 20, 2.0, 0, 100)]:
            with self.assertRaisesRegex(ValueError, "committed token history"):
                validate_history(request, row, [invalid, *events[1:]])

    def test_minimum_cost_uses_both_passes_and_favors_smaller_threshold_at_tie(self):
        pair = [[(1, 5, 7, 0.3, 0, 30), (2, 4, 3, 1.5, 1, 20)]]
        serial = [[(1, 5, 7, 0.3, 0, 20), (2, 4, 3, 1.5, 1, 40)]]
        self.assertEqual(
            select_threshold([pair, serial, serial, pair])["selected"], 0.5
        )
        self.assertEqual(select_threshold([pair] * 4)["selected"], 0)
        with self.assertRaisesRegex(ValueError, "proposal history"):
            changed = [[(1, 5, 8, 0.3, 0, 20), serial[0][1]]]
            select_threshold([pair, serial, changed, pair])
