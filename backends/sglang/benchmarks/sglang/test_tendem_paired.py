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

    def test_dispatch_pairs_the_result_with_the_input_tokens(self):
        from types import SimpleNamespace
        from tendem_block_study import identified_pass
        from tendem_prompts import digest
        bench = SimpleNamespace(generate=lambda url, ids, length, speculative: {"output_ids": ids[::-1]},
                                summarize_pass=lambda rows, *args: rows)
        prompts = [[1, 2], [2, 1]]
        rows = identified_pass(bench, "fixture", prompts, 2)
        self.assertEqual(rows, [{"prompt_id": digest(ids), "output_ids": ids[::-1]} for ids in prompts])

    def test_request_ids_align_shuffled_rows_and_find_missing_or_repeated_requests(self):
        from tendem_native_gate import public_repeatability
        from tendem_paired import pairing_for
        from tendem_prompts import digest
        keys = [digest([i]) for i in range(4)]
        paths = [self.lane(name, [3]) for name in ("before", "after")]
        def save(path, ids):
            (path / "launch.json").write_text(json.dumps({"family_prompt_ids": {"code": keys[:3]}}))
            rows = [{"wall_s": float(keys.index(k) + 1), "prompt_id": k,
                     "output_ids": [keys.index(k)], "spec_verify_ct": 1} for k in ids]
            (path / "passes.json").write_text(json.dumps([{"family": "code", "repeat": 0, "rows": rows}]))
        save(paths[0], keys[:3])
        save(paths[1], keys[2::-1])
        self.assertEqual(pairing_for(paths, set(keys[:3])), "request-prompt-sha256")
        self.assertEqual(load([paths[0]]), load(paths))
        result = public_repeatability(paths)
        self.assertEqual((result["same_output_ids"], result["same_verify_count"], result["after_over_before"]),
                         (3, 3, 1))
        with self.assertRaisesRegex(ValueError, "frozen panel"):
            pairing_for(paths, set(keys))
        legacy = self.lane("old", [3])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            pairing_for([legacy, paths[0]])
        for bad_ids in (keys[:2], [keys[0], keys[0], keys[1]], keys[1:]):
            save(paths[1], bad_ids)
            with self.assertRaisesRegex(ValueError, "prompt IDs"):
                load(paths)
        save(paths[1], keys[:3])
        data = paths[1] / "passes.json"
        parts = json.loads(data.read_text())
        del parts[0]["rows"][0]["prompt_id"]
        data.write_text(json.dumps(parts))
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            load(paths)
