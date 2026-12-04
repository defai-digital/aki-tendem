"""Regression checks for the native speed gate and its independent diagnostic."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from tendem_native_gate import checked_lane, decision, metrics


class NativeGateTest(unittest.TestCase):
    def test_predeclared_boundaries_use_unrounded_ratios(self):
        self.assertEqual(decision(0.799999), "stop")
        self.assertEqual(decision(0.80), "diagnose-for-one-repair")
        self.assertEqual(decision(0.849999), "diagnose-for-one-repair")
        self.assertEqual(decision(0.85), "diagnose-for-scale")
        self.assertEqual(decision(0.949999), "diagnose-for-scale")
        self.assertEqual(decision(0.95), "repeat-speed-and-check-task-quality")

    def test_cost_identity(self):
        m = metrics([(0.25, 100, 10), (0.75, 150, 30)])
        self.assertEqual(m["tok_s"], 250)
        self.assertEqual(m["request_ms_per_verify"], 25)
        self.assertEqual(m["tokens_per_verify"], 6.25)

    def test_requires_complete_matching_speed_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            lane = Path(tmp) / "lane-N60K42-16x32"
            lane.mkdir()
            counts = dict.fromkeys(("chat", "code", "math"), 1)
            launch = {"block": 16, "nodes": 32, "draft": "N60K42", "prompt_sha256": "abc",
                      "command": ["--fp4-gemm-backend", "flashinfer_cutedsl"]}
            (lane / "launch.json").write_text(json.dumps(launch))
            row = {"wall_s": 0.1, "spec_verify_ct": 1, "output_ids": [42] * 256}
            parts = [{"family": f, "repeat": 0, "rows": [row]} for f in counts]
            def save(records):
                (lane / "passes.json").write_text(json.dumps(records))
            save(parts)
            self.assertEqual(set(checked_lane(lane, counts, "abc", False)), set(counts))
            with self.assertRaisesRegex(ValueError, "panel"):
                checked_lane(lane, counts, "other", False)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                checked_lane(lane, counts, "abc", True)
            save(parts[:-1])
            with self.assertRaisesRegex(ValueError, "family"):
                checked_lane(lane, counts, "abc", False)
            for field, value in (("spec_verify_ct", 0), ("wall_s", math.nan), ("output_ids", [42])):
                save([{**part, "rows": [{**row, field: value}]} for part in parts])
                with self.assertRaisesRegex(ValueError, "metrics"):
                    checked_lane(lane, counts, "abc", False)


if __name__ == "__main__":
    unittest.main()
