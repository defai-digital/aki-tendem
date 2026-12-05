import json
import tempfile
import unittest
from pathlib import Path

from stable.native_mtp import NATIVE_MODEL, TARGET_MODEL, check_models
from stable.native_prefix import LANES, first_disagreements
from stable.tuning_panel import check_prior_requests, instruction_passes


class NativeMtpTests(unittest.TestCase):
    def test_provenance_excludes_a_substituted_or_extra_draft(self):
        loads = [
            f"Load weight end. type={t}, avail mem=1"
            for t in (TARGET_MODEL, NATIVE_MODEL, "DFlash2DraftModel")
        ]
        check_models("\n".join(loads[:2]), "mtp")
        check_models(loads[0], "direct")
        for selected in (
            [loads[0]],
            loads,
            [loads[0], loads[2]],
            [*loads[:2], loads[1]],
        ):
            with self.assertRaises(ValueError):
                check_models("\n".join(selected), "mtp")

    def test_prefix_replay_preserves_only_the_shared_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for lane in LANES:
                ids = list(range(64))
                if lane == "mtp-2":
                    ids[2] = 777
                row = {
                    "id": "x",
                    "domain": "math",
                    "token_ids": ids,
                    "meta": {
                        "completion_tokens": 64,
                        "spec_verify_ct": int(lane.startswith("mtp")),
                    },
                }
                (root / (lane + ".json")).write_text(json.dumps([row]))
            case = {"id": "x", "domain": "math", "request": {"token_ids": [80, 90]}}
            probes = first_disagreements(root, [case])
            self.assertEqual(
                [p["request"]["token_ids"] for p in probes],
                [[80, 90, 0, 1], [80, 90, 0]],
            )

    def test_nested_calibration_cannot_overlap_tuning(self):
        row = {
            "id": "6",
            "domain": "coding",
            "request": {"token_ids": [8, 9], "max_new_tokens": 2},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.json"
            for value in (dict(row, request={}), row["request"]):
                path.write_text(json.dumps({"train": [value]}))
                with self.assertRaises(ValueError):
                    check_prior_requests([row], [path])

    def test_structured_grades_preserve_types_and_duplicate_keys(self):
        self.assertTrue(instruction_passes('{"ok":true}', {"ok": True}))
        self.assertFalse(instruction_passes('{"ok":1}', {"ok": True}))
        self.assertFalse(instruction_passes('{"ok":true,"ok":true}', {"ok": True}))
        self.assertTrue(instruction_passes(" Noe\u0301mie\n", "Noémie"))
