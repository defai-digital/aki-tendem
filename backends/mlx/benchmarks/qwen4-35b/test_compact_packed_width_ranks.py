import unittest

from compact_packed_width_ranks import paired_case


class MatchedRejectionTests(unittest.TestCase):
    def test_oracle_reaches_anchors_skipped_by_one_native_schedule(self):
        ids = list(range(10, 17))

        def trajectory(hits):
            return {
                "first": ids[0],
                "anchors": [
                    [ids[i], gold, gold if i in hits else 77, 1 if i in hits else 3, 1]
                    for i, gold in enumerate(ids[1:])
                ],
            }

        heads = {"384": trajectory({0, 4}), "512": trajectory({1, 2, 4})}
        counts = {"384": (4, 4, 2), "512": (4, 4, 2)}
        result = paired_case(heads, ids, counts, 7)
        self.assertEqual(result["rounds"], {"384": 4, "512": 4, "ideal_union": 3})
        self.assertEqual(
            result["transitions"]["both_attempted"],
            {
                "only_384_correct": 1,
                "same_wrong": 1,
                "shared_miss_in_either_top4": 1,
                "both_correct": 1,
            },
        )
        first = result["first_rejection"]
        self.assertEqual(first["384"]["anchor_offset"], 2)
        self.assertFalse(first["384"]["attempted_by_both"])
        self.assertEqual(first["512"]["anchor_offset"], 0)
        self.assertTrue(first["512"]["attempted_by_both"])
        counts["512"] = (4, 3, 2)
        with self.assertRaisesRegex(ValueError, "512 disagrees"):
            paired_case(heads, ids, counts, 7)
