import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

from tendem_paired import load


class PairedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def lane(self, name, sizes):
        path = self.root / name
        path.mkdir(parents=True)
        row = {"wall_s": 1.0, "output_ids": [1], "spec_verify_ct": 1}
        parts = [{"family": "code", "repeat": repeat, "rows": [row] * count}
                 for repeat, count in enumerate(sizes)]
        (path / "passes.json").write_text(json.dumps(parts))
        return path

    def test_short_baseline_cannot_be_hidden_by_pooling(self):
        long = self.lane("before", [2])
        short = self.lane("after", [1])
        with self.assertRaisesRegex(ValueError, "coverage"):
            load([short, long])
        self.assertEqual(load([long]), {"code": [(1., 1., 1.), (1., 1., 1.)]})

    def test_rejects_partial_and_duplicate_passes(self):
        path = self.lane("candidate", [2, 1])
        with self.assertRaisesRegex(ValueError, "family counts"):
            load([path])
        data = path / "passes.json"
        parts = json.loads(data.read_text())
        data.write_text(json.dumps([parts[0], parts[0]]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load([path])
        data.write_text(json.dumps(parts[:1]))
        (path / "launch.json").write_text(json.dumps({"passes": 2}))
        with self.assertRaisesRegex(ValueError, "repeat"):
            load([path])

    def test_matching_counts_cannot_pair_different_prompt_sets(self):
        paths = [self.lane(name, [2]) for name in ("before", "candidate")]
        for path in paths:
            (path / "launch.json").write_text(json.dumps({"prompt_sha256": path.name}))
        out = self.root / "report.json"
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("tendem_paired.py")),
                                 "--base", str(paths[0]), "--lanes", str(paths[1]), "--scope", "test",
                                 "--out", str(out)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prompt fingerprints", result.stderr)
        self.assertFalse(out.exists())

    def test_same_named_lanes_cannot_overwrite_each_other_in_the_report(self):
        paths = [self.lane(name, [2]) for name in ("first/lane", "second/lane")]
        out = self.root / "report.json"
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("tendem_paired.py")),
                                 "--base", str(paths[0]), "--lanes", str(paths[1]), "--scope", "test",
                                 "--out", str(out)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("distinct names", result.stderr)
        self.assertFalse(out.exists())

    def test_rejects_nonfinite_request_time(self):
        path = self.lane("bad", [2])
        data = path / "passes.json"
        data.write_text(data.read_text().replace('"wall_s": 1.0', '"wall_s": NaN'))
        with self.assertRaisesRegex(ValueError, "metrics"):
            load([path])
