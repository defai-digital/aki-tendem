import unittest

from stable.analyze_multilingual_trace import validate_request


class MultilingualTraceTests(unittest.TestCase):
    def setUp(self):
        self.event = {
            "draft": [5, *range(7)],
            "pool": [list(range(16)) for _ in range(7)],
            "accepted": 2,
            "bonus": 8,
        }
        self.row = {"output": [5, 0, 1, 8], "rounds": 1, "histogram": [0, 0, 1]}

    def test_slot_at_first_rejection_and_final_cap(self):
        result = validate_request([self.event], self.row)
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["miss_inside_pool"], 1)
        short = dict(self.row, output=[5, 0])
        self.assertEqual(validate_request([self.event], short)["miss_inside_pool"], 0)

    def test_different_slot_does_not_rescue_missing_gold(self):
        self.event["pool"][2] = [t for t in range(17) if t != 8]
        self.assertEqual(
            validate_request([self.event], self.row)["miss_outside_pool"], 1
        )

    def test_trailing_graph_must_continue_last_anchor(self):
        extra = dict(self.event, draft=[8, *range(7)])
        self.assertEqual(
            validate_request([self.event, extra], self.row)["discarded_graphs"], 1
        )
        with self.assertRaisesRegex(ValueError, "anchor"):
            validate_request([self.event, self.event], self.row)
        with self.assertRaisesRegex(ValueError, "incomplete trace"):
            validate_request([self.event, extra, extra], self.row)

    def test_wrong_selected_path_and_corrupt_histogram_fail(self):
        with self.assertRaisesRegex(ValueError, "selected path"):
            validate_request([dict(self.event, draft=[5, 50, *range(1, 7)])], self.row)
        with self.assertRaisesRegex(ValueError, "histogram"):
            validate_request([self.event], dict(self.row, histogram=[1]))
