from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import tendem_exact as exact


class ExactRerunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_empty_reference_invalidates_old_summary(self):
        direct = self.root / "lane-ar"
        direct.mkdir()
        (direct / "passes.json").write_text('[{"concurrency": 1, "rows": []}]')
        report = self.root / "exact.json"
        report.write_text('{"all_exact": true}')
        with self.assertRaisesRegex(SystemExit, "empty stream"):
            exact.compare(SimpleNamespace(out=self.root))
        self.assertFalse(report.exists())

    def test_failed_quantized_rerun_invalidates_previous_passes_and_summary(self):
        draft = self.root / "drafter"
        draft.mkdir()
        (draft / "config.json").write_text('{"quantization_config":{"quant_algo":"NVFP4"}}')
        ids = self.root / "prompts.json"
        ids.write_text("[[1, 2]]")
        lane = self.root / "lane-chain8"
        lane.mkdir()
        passes = lane / "passes.json"
        passes.write_text('[{"concurrency":1,"rows":[{"output_ids":[3]}]}]')
        report = self.root / "exact.json"
        report.write_text('{"all_exact": true}')
        (lane / "server.log").write_text("ready\n")
        bench = Mock()
        bench.launch_config.return_value = ([], {}, "FC1_DFLASH_TREE")
        study = Mock()
        study.serve.return_value = (object(), {})
        args = SimpleNamespace(
            source=self.root, ids=ids, out=self.root, models=self.root, draft=draft,
            limit=1, output_tokens=1, repeat=1, concurrency=[1], lanes=["chain8"],
            tag="", port=1, slots=1, context_length=16, kv_tokens=16,
            profile="verified", mem_fraction=0.8, max_prefill_tokens=None,
        )
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch.dict(sys.modules, bench_27b_nvfp4=bench, tree_width_study=study),
            self.assertRaisesRegex(RuntimeError, "quantized drafter"),
        ):
            exact.run(args)
        bench.stop_server.assert_called_once_with(study.serve.return_value[0])
        bench.run_pass.assert_not_called()
        self.assertFalse(passes.exists())
        self.assertFalse(report.exists())
