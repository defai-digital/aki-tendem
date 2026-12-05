import unittest

from compact_margin_verify import select_threshold, validate_history, validate_trace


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

    def test_live_and_archived_records_reject_impossible_timings_and_counts(self):
        request = {"token_ids": [1], "max_new_tokens": 3}
        row = {
            "token_ids": [10, 20, 30],
            "elapsed_ns": 1000,
            "stats": {
                "rounds": 1,
                "proposed": 1,
                "accepted": 1,
                "draft_us": 1,
                "verify_us": 1,
                "rejection_us": 0,
            },
        }
        event = [1, 10, 20, 0.5, 1, 100]
        validate_trace(request, row, [event])
        for index, value in (
            (2, 999999),
            (3, float("nan")),
            (3, True),
            (4, True),
            (5, 0),
            (5, -10),
            (5, 1.5),
        ):
            invalid = event.copy()
            invalid[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                validate_trace(request, row, [invalid])
        with self.assertRaisesRegex(ValueError, "serving counters"):
            validate_trace(request, row, [])

    def test_trace_accounts_for_prefill_stop_and_unproposed_cap_step(self):
        def check(tokens, cap, rounds, events):
            validate_trace(
                {"token_ids": [1], "max_new_tokens": cap},
                {
                    "token_ids": tokens,
                    "elapsed_ns": 1000,
                    "stats": {
                        "rounds": rounds,
                        "proposed": len(events),
                        "accepted": sum(e[4] for e in events),
                        "draft_us": 0,
                        "verify_us": 0,
                        "rejection_us": 0,
                    },
                },
                events,
            )

        check([], 4, 0, [])
        check([10], 1, 0, [])
        check([10], 2, 1, [])
        check([10, 20], 2, 1, [])
        check([10, 20], 4, 1, [[1, 10, 20, 0.5, 1, 5]])
        with self.assertRaisesRegex(ValueError, "cover the serving trajectory"):
            check([10, 20, 30], 4, 0, [])
        with self.assertRaisesRegex(ValueError, "final singleton"):
            check([10, 20], 2, 1, [[1, 10, 9, 0.5, 0, 5]])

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
