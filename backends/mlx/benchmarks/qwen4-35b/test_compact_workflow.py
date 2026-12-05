import unittest

from compact_pair import EOS
from compact_width_attribution import attempted, compare
from compact_workflow import grade


class WorkflowGrading(unittest.TestCase):
    def test_object_order_and_whitespace(self):
        self.assertTrue(
            grade(' {"b":[1,true],"a":"木"}\n', {"a": "木", "b": [1, True]})
        )

    def test_invalid_or_structurally_different(self):
        expected = {"a": [1, True]}
        for answer in (
            '{"a":[true,1]}',
            '{"a":[1,1]}',
            '{"a":["1",true]}',
            '{"a":[1.0,true]}',
            '{"a":[1,true],"a":[1,true]}',
            '{"a":[1,true]} trailing',
            '{"a":[1,true],"b":null}',
            '{"a":[NaN,true]}',
        ):
            with self.subTest(answer=answer):
                self.assertFalse(grade(answer, expected))
        self.assertFalse(grade('[{"a":0,"a":1}]', [{"a": 1}]))


class MatchedPrefixAttribution(unittest.TestCase):
    def test_bonus_cap_and_stop_boundaries(self):
        stop = next(iter(EOS))
        # A hit consumes the next anchor as a bonus. A miss advances by one.
        anchors = [
            (1, 2, 2, 1, 1),
            (2, 3, 1, 2, 1),
            (3, 4, 9, 2, 1),
            (4, 5, 8, 3, 1),
            (5, stop, 9, 4, 1),
        ]
        self.assertEqual(attempted(anchors, 20), [0, 2, 3])
        self.assertEqual(attempted(anchors[:4], 5), [0, 2])
        self.assertEqual(attempted(anchors[:1], 2), [])
        self.assertEqual(attempted([], 1), [])

    def test_gained_lost_and_ties_in_directional_comparison(self):
        ranks = [
            dict(zip(("packed", "fitted", "full", "full_bf16"), vals))
            for vals in ((1, 2, 2, 1), (2, 1, 1, 1), (9, 8, 4, 3))
        ]
        result = compare(ranks)
        self.assertEqual(result["top_k"]["packed"]["8"], 2)
        self.assertEqual(result["top_k"]["fitted"]["8"], 3)
        self.assertEqual(
            result["paired"]["packed_to_fitted"],
            {"gained": 1, "lost": 1, "both_wrong": 1},
        )
