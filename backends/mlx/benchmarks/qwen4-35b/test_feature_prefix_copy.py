import unittest

from direct_features import EOS
from feature_prefix_copy import PARENT, copy_candidate, replay
from feature_prefix_live import feature_policy
from target_prefix_copy import observations, schedule


class PrefixCopyTests(unittest.TestCase):
    def test_longest_suffix_recency_and_unanimity(self):
        self.assertEqual(copy_candidate([1]), (None, None))
        self.assertEqual(copy_candidate([1, 2, 9, 1, 2]), (9, 3))
        self.assertEqual(copy_candidate([1, 2, 9, 1, 2, 8, 1, 2]), (8, 2))
        self.assertEqual(copy_candidate([4, 4, 4]), (4, 3))

    def test_disabled_or_invalid_policy(self):
        self.assertEqual(feature_policy({"mask": 0, "weights": PARENT}), "off")
        self.assertEqual(feature_policy({"mask": 234, "weights": PARENT}), "234")
        for bad in (True, -1, 256):
            with self.assertRaises(ValueError):
                feature_policy({"mask": bad, "weights": PARENT})

    def test_cap_and_terminal_cannot_be_accepted(self):
        obs = observations([5, EOS[0], 5, 7], [5, EOS[0]])
        self.assertEqual(schedule(obs, 255, 4), (1, 1, 0))
        for cap, expected in [
            (1, (0, 0, 0)),
            (2, (1, 0, 0)),
            (3, (1, 1, 1)),
            (4, (2, 1, 1)),
        ]:
            tokens = [4] * cap
            obs = observations([4, 4], tokens)
            self.assertEqual(schedule(obs, 255, cap), expected)
            seq = [(a, 42, b, c) for a, b, c in obs]
            row = replay([(cap, seq)], 255)
            self.assertEqual(
                tuple(row[k] for k in ("rounds", "proposed", "accepted")), expected
            )
