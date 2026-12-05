import unittest

from window_replay_cost import replay_rounds


def forward(rows, base, prefill=False):
    return [
        f"TENDEM_PHASE {phase} {1 if prefill and phase == 'greedy' else rows} {base + i}"
        for i, phase in enumerate(("target", "greedy", "context"))
    ]


class WindowReplayCostTests(unittest.TestCase):
    def test_prefill_staged_and_draft_time_excluded_from_replay(self):
        phases = [
            "TENDEM_CASE 0",
            *forward(43, 1000, prefill=True),
            "TENDEM_PHASE draft 7 502",
            *forward(4, 103),
            *forward(1, 7),
            *forward(1, 13),
            "TENDEM_PHASE draft 7 501",
            *forward(4, 102),
        ]
        first, second = replay_rounds(phases)[0]
        self.assertEqual(
            first,
            {
                "staged": 4,
                "staged_phase_ns": {"target": 103, "greedy": 104, "context": 105},
                "draft_ns": 502,
                "replay_rows": 2,
                "replay_ns": 66,
            },
        )
        self.assertEqual(
            second,
            {
                "staged": 4,
                "staged_phase_ns": {"target": 102, "greedy": 103, "context": 104},
                "draft_ns": 501,
                "replay_rows": 0,
                "replay_ns": 0,
            },
        )

    def test_truncated_or_reordered_phases_fail(self):
        for incomplete in (["TENDEM_PHASE target 1 5"], ["TENDEM_PHASE greedy 1 1"]):
            with self.assertRaises(ValueError):
                replay_rounds(
                    [
                        "TENDEM_CASE 0",
                        *forward(40, 10, prefill=True),
                        "TENDEM_PHASE draft 7 9",
                        *incomplete,
                    ]
                )

    def test_inconsistent_replay_greedy_width_fails(self):
        trace = [
            "TENDEM_CASE 0",
            *forward(43, 11, prefill=True),
            "TENDEM_PHASE draft 7 9",
            *forward(4, 14),
            "TENDEM_PHASE target 1 20",
            "TENDEM_PHASE greedy 4 1",
            "TENDEM_PHASE context 1 1",
        ]
        with self.assertRaisesRegex(ValueError, "phase width"):
            replay_rounds(trace)

    def test_draft_without_staged_window_at_end_or_before_next_case(self):
        prefix = [
            "TENDEM_CASE 0",
            *forward(43, 1000, prefill=True),
            "TENDEM_PHASE draft 7 9",
        ]
        for rest in (
            [],
            ["TENDEM_CASE 1"],
            ["TENDEM_PHASE draft 7 12", *forward(4, 10)],
        ):
            with self.assertRaisesRegex(ValueError, "missing its staged"):
                replay_rounds(prefix + rest)

    def test_draft_before_prefill_and_missing_case_index_fail(self):
        with self.assertRaisesRegex(ValueError, "before target prefill"):
            replay_rounds(["TENDEM_CASE 0", "TENDEM_PHASE draft 7 1"])
        with self.assertRaisesRegex(ValueError, "nonsequential"):
            replay_rounds(["TENDEM_CASE 1"])
