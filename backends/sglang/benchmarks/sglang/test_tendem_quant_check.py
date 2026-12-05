import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tendem_quant_check import LIVE_MARKER, WEIGHT_MARKER, check_lane, expected, require

WEIGHT_LINE = f"Load weight end. rank=0 {WEIGHT_MARKER} dtype=torch.bfloat16"


class QuantCheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "server.log"

    def test_complete_log_passes(self):
        self.log.write_text(f"startup noise\n{LIVE_MARKER}\n{WEIGHT_LINE}\nready\n")
        require(self.log)

    def test_missing_live_marker_is_named(self):
        self.log.write_text(f"{WEIGHT_LINE}\n")
        with self.assertRaisesRegex(RuntimeError, "TENDEM_DRAFT_QUANT live"):
            require(self.log)

    def test_missing_weight_line_is_named(self):
        self.log.write_text(f"{LIVE_MARKER}\nLoad weight end. quant=None\n")
        with self.assertRaisesRegex(RuntimeError, "modelopt_fp4"):
            require(self.log)

    def test_empty_log_fails(self):
        self.log.write_text("")
        with self.assertRaises(RuntimeError):
            require(self.log)

    def test_a_different_quant_algo_does_not_pass(self):
        # A BF16 fallback or a renamed quantization method must not pass.
        self.log.write_text(
            f"{LIVE_MARKER}\n"
            "Load weight end. type=DFlash2DraftModel, quant=modelopt_fp4, quant_algo=W4A16\n"
        )
        with self.assertRaisesRegex(RuntimeError, "NVFP4"):
            require(self.log)

    def test_a_disabled_switch_line_does_not_pass(self):
        # A live line without `=True` must not satisfy the marker.
        self.log.write_text(
            "TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=False\n"
            f"{WEIGHT_LINE}\n"
        )
        with self.assertRaisesRegex(RuntimeError, "supports_quantization=True"):
            require(self.log)

    def test_checkpoint_binds_guard_to_actual_algorithm_even_without_switch(self):
        draft = self.log.parent
        for algo, other in (("NVFP4", "W4A16_NVFP4"), ("W4A16_NVFP4", "NVFP4")):
            with self.subTest(algo=algo), patch.dict(os.environ, clear=True):
                (draft / "config.json").write_text(json.dumps({"quantization_config": {"quant_algo": algo}}))
                for reported in (other, algo + "_OTHER"):
                    self.log.write_text(f"{LIVE_MARKER}\n{WEIGHT_LINE.replace('NVFP4', reported)}\n")
                    with self.assertRaisesRegex(RuntimeError, "quant_algo=" + algo):
                        check_lane(self.log, draft, {})
                self.log.write_text(f"{LIVE_MARKER}\n{WEIGHT_LINE.replace('NVFP4', algo)}\n")
                check_lane(self.log, draft, {"TENDEM_DRAFT_QUANT": "0"})

    def test_unquantized_checkpoint_needs_no_marker_unless_requested(self):
        draft = self.log.parent
        (draft / "config.json").write_text("{}")
        self.log.write_text("ready")
        with patch.dict(os.environ, clear=True):
            check_lane(self.log, draft, {})
            with self.assertRaises(RuntimeError):
                check_lane(self.log, draft, {"TENDEM_DRAFT_QUANT": "1"})

    def test_mixed_drafter_loads_fail_even_after_a_matching_load(self):
        self.log.write_text(f"{LIVE_MARKER}\n{WEIGHT_LINE}\nLoad weight end. type=DFlash2DraftModel, quant=None\n")
        with self.assertRaisesRegex(RuntimeError, "quant_algo=NVFP4"):
            require(self.log)

    def test_missing_or_invalid_config_fails_with_switch_unset(self):
        draft = self.log.parent
        with patch.dict(os.environ, clear=True):
            with self.assertRaises(FileNotFoundError):
                check_lane(self.log, draft, {})
            (draft / "config.json").write_text("{")
            with self.assertRaises(json.JSONDecodeError):
                check_lane(self.log, draft, {})

    def test_marker_must_come_from_weight_load(self):
        self.log.write_text(f"{LIVE_MARKER}\nexpected config: {WEIGHT_MARKER}\n")
        with self.assertRaisesRegex(RuntimeError, "modelopt_fp4"):
            require(self.log)

    def test_expected_reads_the_driver_environment(self):
        with patch.dict(os.environ, {"TENDEM_DRAFT_QUANT": "1"}, clear=True):
            self.assertTrue(expected())
        with patch.dict(os.environ, {"TENDEM_DRAFT_QUANT": "0"}, clear=True):
            self.assertFalse(expected())
        with patch.dict(os.environ, clear=True):
            self.assertFalse(expected())

    def test_server_env_overrides_the_driver_environment(self):
        with patch.dict(os.environ, clear=True):
            self.assertTrue(expected({"TENDEM_DRAFT_QUANT": "1"}))
        with patch.dict(os.environ, {"TENDEM_DRAFT_QUANT": "1"}, clear=True):
            self.assertFalse(expected({"TENDEM_DRAFT_QUANT": "0"}))


if __name__ == "__main__":
    unittest.main()
