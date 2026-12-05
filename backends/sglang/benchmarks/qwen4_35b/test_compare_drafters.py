import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stable import compare_drafters as runner


class TestStandaloneDrafts(unittest.TestCase):
    def test_lane_checkpoints_and_switches(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            plans = [root / (name + ".json") for name in ("confirmation", "holdout")]
            case = {
                "id": "1",
                "domain": "math",
                "request": {"token_ids": [2], "max_new_tokens": 64},
            }
            for path in plans:
                path.write_text(
                    json.dumps({"tokenizer_sha256": "tokenizer", "cases": [case]})
                )
            digests = {
                "tokenizer.json": "tokenizer",
                "config.json": runner.QUANT_CONFIG,
                "model.safetensors": "9fdd116be15fa7caf7e6d0aa813147a770ad3f437ff642e27b5de42a8fe5bd49",
            }
            calls = []

            def capture(args, label, cases, *, measurement, fp8_nomination):
                switches = tuple(
                    os.getenv(k)
                    for k in (
                        "TENDEM_DRAFT_QUANT",
                        "TENDEM_DRAFT_CHECK_QWEN35",
                        "TENDEM_DRAFT_CALIB",
                    )
                )
                calls.append((label, args.parent.name, fp8_nomination, *switches))

            for variant, quant, fp8 in (
                ("combined", True, True),
                ("weightonly", True, False),
                ("fp8", False, True),
            ):
                with self.subTest(variant=variant):
                    calls.clear()
                    argv = [
                        "drafts",
                        "--target",
                        "target",
                        "--basis",
                        "basis",
                        "--parent",
                        "public",
                        "--output",
                        str(root / variant),
                        "--plans",
                        *map(str, plans),
                    ]
                    if quant:
                        argv.extend(["--quantized", "w4a16"])
                    if fp8:
                        argv.append("--fp8-head")
                    os.environ.update(
                        TENDEM_DRAFT_QUANT="1",
                        TENDEM_DRAFT_CHECK_QWEN35="1",
                        TENDEM_DRAFT_CALIB="unexpected",
                    )
                    with (
                        patch.object(sys, "argv", argv),
                        patch.object(runner.panel, "validate_artifacts") as validate,
                        patch.object(
                            runner.panel,
                            "digest",
                            side_effect=lambda path: digests[path.name],
                        ),
                        patch.object(runner.panel, "run", side_effect=capture),
                    ):
                        runner.main()
                    self.assertEqual(validate.call_args.args[0].parent, Path("public"))
                    for i, (call, lane) in enumerate(
                        zip(calls, ("ranked", "stock", "stock", "ranked"), strict=True)
                    ):
                        w4 = quant and lane == "ranked"
                        self.assertEqual(
                            call,
                            (
                                f"{lane}-{i}-{variant}",
                                "w4a16" if w4 else "public",
                                fp8 and lane == "ranked",
                                "1" if w4 else None,
                                "1" if w4 else None,
                                None,
                            ),
                        )

    def test_quantization_must_match_each_lane_before_timing(self):
        live = "TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True"
        mlp = "TENDEM_QUANT_MLP 5 ModelOptNvFp4A16LinearMethod"
        calib = "TENDEM_DRAFT_CALIB live: unexpected"
        public_load = "Load weight end. elapsed=0.07 s, type=DFlash2DraftModel, avail mem=69.53 GB, mem usage=1.28 GB."
        quant_load = "Load weight end. elapsed=0.08 s, type=DFlash2DraftModel, quant=modelopt_fp4, quant_algo=W4A16_NVFP4, avail mem=69.78 GB, mem usage=1.04 GB."
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "measure") as measure,
        ):
            log = Path(tmp) / "server.log"
            for lane, quantized, lines, valid in (
                ("stock", True, [public_load], True),
                ("ranked", False, [public_load], True),
                ("ranked", True, [live, mlp, quant_load], True),
                ("stock", True, [public_load, live], False),
                ("stock", True, [public_load, mlp], False),
                ("ranked", False, [public_load, live, mlp], False),
                ("ranked", True, [quant_load, live], False),
                (
                    "ranked",
                    True,
                    [quant_load, live.replace("True", "False"), mlp],
                    False,
                ),
                ("ranked", True, [quant_load, mlp], False),
                ("stock", False, [public_load, calib], False),
                ("stock", False, [], False),
                ("stock", True, [quant_load], False),
                ("ranked", True, [live, mlp, public_load], False),
                ("ranked", True, [live, mlp, quant_load, public_load], False),
                (
                    "ranked",
                    True,
                    [live, mlp, quant_load.replace("W4A16_NVFP4", "NVFP4")],
                    False,
                ),
            ):
                with self.subTest(lane=lane, lines=lines):
                    log.write_text("\n".join(lines))
                    measure.reset_mock()
                    if valid:
                        measure.return_value = [{}]
                        self.assertEqual(
                            runner.measure_draft(
                                None,
                                [],
                                None,
                                log,
                                rep=1,
                                lane=lane,
                                quantized=quantized,
                            ),
                            [{"arm": lane}],
                        )
                    else:
                        with self.assertRaises(RuntimeError):
                            runner.measure_draft(
                                None,
                                [],
                                None,
                                log,
                                rep=1,
                                lane=lane,
                                quantized=quantized,
                            )
                        measure.assert_not_called()


class TestDirectControl(unittest.TestCase):
    def test_requested_direct_control_cannot_be_empty(self):
        from stable.analyze_drafters import analyze

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            plan = base / "panel.json"
            plan.write_text(json.dumps({"cases": [{"domain": "math", "id": "0"}]}))
            for i, arm in enumerate(("ranked", "stock", "stock", "ranked")):
                rows = []
                for mode, length in (("natural", 1), ("fixed64", 64)):
                    rows.append(
                        {
                            "arm": arm,
                            "panel": plan.stem,
                            "domain": "math",
                            "id": "0",
                            "mode": mode,
                            "ns": 10,
                            "token_ids": [1] * length,
                            "meta": {"spec_verify_ct": 1, "completion_tokens": length},
                        }
                    )
                (base / f"{arm}-{i}-combined.json").write_text(json.dumps(rows))
            for rep in range(2):
                (base / f"direct-{rep}-stable.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "incomplete direct control"):
                analyze(base, [plan], direct_dir=base, variant="combined")


class NomineeWidthTests(unittest.TestCase):
    def test_standalone_fp8_request_cannot_use_a_control_or_paired_graph(self):
        for lane, shortlist in (
            ("stock", None),
            ("direct", None),
            ("ranked", "paired"),
        ):
            with (
                self.subTest(lane=lane),
                self.assertRaisesRegex(ValueError, "single ranked"),
            ):
                runner.panel.run(
                    runner.argparse.Namespace(paired_shortlist=shortlist),
                    lane,
                    [],
                    fp8_nomination=True,
                )

    def test_readout_marker_excludes_mixed_ranks_and_control_leaks(self):
        check = runner.panel.check_fp8_readout
        marker = "TENDEM_FP8_RANKED_HEAD_ACTIVE"
        actual = f"Capturing batches: {marker} rank=256 nominees=1024"
        check(actual, (256, 1024))
        check("", None)
        for text, expected in (
            (actual, None),
            (actual + f"\n{marker} rank=512 nominees=1024", (256, 1024)),
            (actual, (512, 1024)),
            (actual, (256, 512)),
            (actual + ".0", (256, 1024)),
            (marker, None),
        ):
            with (
                self.subTest(text=text, expected=expected),
                self.assertRaises(ValueError),
            ):
                check(text, expected)

    def test_width_marker_is_exact_and_matches_only_one_width(self):
        from stable import compare_nominees as experiment

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(experiment, "check_draft_load"),
            patch.object(experiment, "measure", return_value=[{"id": "a"}]) as measure,
        ):
            log = Path(tmp) / "server.log"
            for values in ((5120,), (), (512, 1024), (512,)):
                with self.subTest(values=values):
                    log.write_text(
                        "".join(
                            f"TENDEM_FP8_RANKED_HEAD_ACTIVE rank=512 nominees={v}\n"
                            for v in values
                        )
                    )
                    measure.reset_mock()
                    if values == (512,):
                        self.assertEqual(
                            experiment.measure_width(
                                None, [], None, log, rep=0, width=512
                            ),
                            [{"id": "a", "arm": "512"}],
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "width"):
                            experiment.measure_width(
                                None, [], None, log, rep=0, width=512
                            )
                        measure.assert_not_called()

    def test_both_widths_serve_the_pinned_w4_draft(self):
        from stable import compare_nominees as experiment

        plans_dir = Path(__file__).resolve().parents[3] / "mlx/benchmarks/qwen4-35b"
        plans = [
            plans_dir / f"ranked-head-{name}.json"
            for name in ("confirmation", "holdout")
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            quant = root / "w4"
            public = root / "public"
            argv = [
                "runner",
                "--target",
                str(root),
                "--parent",
                str(public),
                "--basis",
                "basis",
                "--quantized",
                str(quant),
                "--output",
                str(root / "out"),
                "--plans",
                *map(str, plans),
            ]
            real_digest = experiment.panel.digest

            def digest(path):
                if path.name == "tokenizer.json":
                    return json.loads(plans[0].read_text())["tokenizer_sha256"]
                return real_digest(path)

            with (
                patch.dict(
                    os.environ,
                    {"TENDEM_DRAFT_CALIB": "bad", "AX_TENDEM_BOUNDED_QSA": "1"},
                ),
                patch.object(sys, "argv", argv),
                patch.object(experiment.panel, "validate_artifacts") as validate,
                patch.object(experiment, "check_quantized_artifacts") as check_quant,
                patch.object(experiment.panel, "digest", side_effect=digest),
                patch.object(experiment.panel, "run") as run,
            ):
                experiment.main()
                self.assertNotIn("TENDEM_DRAFT_CALIB", os.environ)
                self.assertNotIn("AX_TENDEM_BOUNDED_QSA", os.environ)
                self.assertEqual(validate.call_args.args[0].parent, public)
                check_quant.assert_called_once_with(quant)
                self.assertEqual(
                    [
                        (
                            c.args[1],
                            c.args[0].parent,
                            c.args[0].fp8_nominees,
                            c.kwargs["fp8_nomination"],
                        )
                        for c in run.call_args_list
                    ],
                    [
                        (f"ranked-{i}-{w}", quant, w, True)
                        for i, w in enumerate((512, 1024, 1024, 512))
                    ],
                )
