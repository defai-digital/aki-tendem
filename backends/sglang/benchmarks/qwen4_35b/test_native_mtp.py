import json
import hashlib
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from stable.compact_mtp_bundle import prepare, validate_bundle
from stable.native_mtp import (
    NATIVE_MODEL,
    TARGET_MODEL,
    check_models,
    summarize_compact,
)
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

    def test_compact_provenance_requires_the_selected_draft_path(self):
        root = Path("/tmp/candidate")
        log = (
            "{'speculative_draft_model_path': '/tmp/candidate', 'tp_size': 1}\n"
            f"Load weight end. type={TARGET_MODEL}, avail mem=1\n"
            f"Load weight end. type={NATIVE_MODEL}, avail mem=1\n"
        )
        check_models(log, "mtp", root)
        with self.assertRaisesRegex(ValueError, "not selected"):
            check_models(log, "mtp", Path("/tmp/other"))
        with self.assertRaisesRegex(ValueError, "skipped"):
            check_models(
                log + "Parameter model.foo not found in params_dict, skip loading",
                "mtp",
                root,
            )

    def test_compact_bundle_rejects_extra_weights_or_changed_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "model.safetensors"
            weights.write_bytes(b"weights")
            expected = {weights.name: hashlib.sha256(b"weights").hexdigest()}
            with patch("stable.compact_mtp_bundle.FILES", expected):
                validate_bundle(root)
                weights.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "artifact"):
                    validate_bundle(root)
                (root / "other.safetensors").touch()
                with self.assertRaisesRegex(ValueError, "contents"):
                    validate_bundle(root)

    def test_cached_export_detects_changed_source_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "prepared"
            output.mkdir()
            config = root / "config.json"
            config.write_text('{"text_config": {}}')
            source = root / "mtp.safetensors"
            source.write_bytes(b"different")
            expected = hashlib.sha256(b"pinned").hexdigest()
            (output / "model.safetensors").write_bytes(b"pinned")
            with (
                patch(
                    "stable.compact_mtp_bundle.FILES", {"model.safetensors": expected}
                ),
                patch(
                    "stable.compact_mtp_bundle.SOURCE_CONFIG",
                    hashlib.sha256(config.read_bytes()).hexdigest(),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "mtp.safetensors"):
                    prepare(config, root, output)
                source.write_bytes(b"pinned")
                prepare(config, root, output)

    def test_compact_trial_pairs_reordered_rows_and_detects_direct_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = dict(id="x", domain="chat", panel="panel")
            for name, arm in (
                ("direct", "direct"),
                ("compact1", "compact-mtp"),
                ("compact384", "compact-mtp-384"),
            ):
                for rep in range(2):
                    rows = []
                    for mode in ("natural", "fixed64"):
                        ids = [2 if name == "direct" and rep else 1] * (
                            3 if mode == "natural" else 64
                        )
                        rows.append(
                            dict(
                                case,
                                arm=arm,
                                rep=rep,
                                mode=mode,
                                ns=10,
                                token_ids=ids,
                                meta={
                                    "completion_tokens": len(ids),
                                    "spec_verify_ct": 0 if name == "direct" else 2,
                                },
                            )
                        )
                    label = "direct" if name == "direct" else "mtp"
                    (root / f"{label}-{rep}-{name}.json").write_text(
                        json.dumps(rows[::-1] if rep else rows)
                    )
            out = summarize_compact(root, [case], ["direct", "compact1", "compact384"])[
                "modes"
            ]["natural"]
            self.assertEqual(out["compact1"]["exact_same_pass_direct"], [1, 0])
            self.assertEqual(out["direct"]["self_repeated"], 0)
            self.assertEqual(out["compact1"]["self_repeated"], 1)
            self.assertEqual(out["compact384"]["exact_same_pass_direct"], [1, 0])
            self.assertEqual(out["compact384"]["verify_rounds_by_launch"], [2, 2])
            (root / "mtp-0-compact384.json").write_bytes(
                (root / "mtp-0-compact1.json").read_bytes()
            )
            with self.assertRaisesRegex(ValueError, "invalid compact trial row"):
                summarize_compact(root, [case], ["direct", "compact1", "compact384"])
            (root / "mtp-1-compact1.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                summarize_compact(root, [case], ["direct", "compact1"])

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
