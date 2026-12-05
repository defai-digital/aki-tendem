import unittest

from original512_prepacked import in_multilingual_split


class MultilingualSplitTests(unittest.TestCase):
    def test_confirmation_separates_screen_and_previous_attribution(self):
        for lang in range(12):
            self.assertEqual(
                sum(in_multilingual_split(f"test-{t}-{lang}", False) for t in range(4)),
                1,
            )
            self.assertEqual(
                sum(in_multilingual_split(f"test-{t}-{lang}", True) for t in range(4)),
                2,
            )
            for t in range(4):
                key = f"test-{t}-{lang}"
                self.assertEqual(
                    (t == lang % 4)
                    + in_multilingual_split(key, False)
                    + in_multilingual_split(key, True),
                    1,
                )
