"""Regression checks for the per-request CUDA graph receipt and fixed-size control."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import crossover


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.control = Path(self.work.name) / "lane"
        self.control.write_bytes(bytes([0, 255]))
        self.log = Path(self.work.name) / "server.log"
        self.log.write_text("TENDEM_REPLAY 0\nTENDEM_REPLAY 1\n")
        self.cases = [
            {"request": {"token_ids": [3]}, "panel": "24", "domain": "chat", "id": "0"},
            {"request": {"token_ids": [3]}, "panel": "36", "domain": "chat", "id": "0"},
        ]

    def run_trial(self, serve):
        with patch.dict(os.environ, {"AX_TENDEM_BOUNDED_QSA": ""}), patch.object(
            crossover.panel, "generate", side_effect=serve
        ):
            return crossover.measure("", self.cases, self.control, self.log, 0)

    def test_graph_receipt_and_fixed_tokens(self):
        def serve(base, case, cap=None, *, ignore_eos=False):
            with self.control.open("r+b", buffering=0) as f:
                lane = f.read(1)
                f.write(lane)
            return {"token_ids": [2] * (64 if ignore_eos else 2)}

        rows = self.run_trial(serve)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({(r["panel"], r["mode"], r["arm"]) for r in rows}), 8)

    def test_missing_replay(self):
        def no_replay(*args, **kwargs):
            return {"token_ids": [3] * 64}

        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            self.run_trial(no_replay)

    def test_fixed_length_stopped_early(self):
        def truncated(*args, **kwargs):
            return {"token_ids": [3]}

        with self.assertRaisesRegex(ValueError, "fixed length mismatch"):
            self.run_trial(truncated)


if __name__ == "__main__":
    unittest.main()
