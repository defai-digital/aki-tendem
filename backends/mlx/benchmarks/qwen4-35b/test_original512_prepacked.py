import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from original512_prepacked import in_multilingual_split, measure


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

    def test_new_panel_detects_repeated_direct_divergence(self):
        # The warmup remains unchanged. Corrupt only a measured request in pass two.
        case = {
            "panel": "new",
            "domain": "new",
            "id": "case",
            "request": {"token_ids": [1], "max_new_tokens": 8},
        }
        row = {"elapsed_ns": 100, "token_ids": [9, 8, 7, 6, 5], "stats": None}
        warm = dict(row, token_ids=row["token_ids"][:4])

        def response(ids):
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(warm)
                + "\n"
                + json.dumps(dict(row, token_ids=ids))
                + "\n",
                stderr="10 maximum resident set size\n12 peak memory footprint\n",
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "original512_prepacked.subprocess.run",
                side_effect=[response(row["token_ids"]), response([9, 8, 7, 6, 4])],
            ),
            self.assertRaisesRegex(ValueError, "differs from direct"),
        ):
            measure(
                Path("unused"),
                Path("unused"),
                [case],
                None,
                None,
                ("direct",),
                {"direct": ["direct"]},
                [],
                Path(tmp) / "results",
            )
