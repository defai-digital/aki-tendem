import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from compact_pair import ARMS, launches, panel_metrics, validate
from compact_readout import select


class CompactPairTest(unittest.TestCase):
    def test_pair_rejects_unaccounted_replay(self):
        stats = {
            "proposed": 2,
            "accepted": 0,
            "rounds": 2,
            "verify_us": 20,
            "draft_us": 5,
            "rejection_us": 1,
        }
        row = {"elapsed_ns": 50_000, "token_ids": [4, 2], "stats": stats}
        with self.assertRaisesRegex(ValueError, "replayed"):
            validate(row, "compact-pair", 4)
        validate(row, "compact-single", 4)

    def test_released_control_counts_compared_tokens_and_readout_rejects_replay(self):
        row = {
            "token_ids": [4, 2],
            "elapsed_ns": 100,
            "stats": {"rounds": 1, "compared": 3, "accepted": 1},
        }
        validate(row, "tendem", 4)
        row["stats"] = {
            "rounds": 1,
            "accepted": 0,
            "proposed": 1,
            "verify_us": 2,
            "draft_us": 1,
            "rejection_us": 1,
        }
        with self.assertRaisesRegex(ValueError, "replayed"):
            validate(row, "compact-q4", 4)

    def test_two_runners_cannot_interleave_an_experiment(self):
        with TemporaryDirectory() as tmp:
            args = (Path("bin"), Path("target"), Path("fitted"), {}, Path(tmp), {})

            def contend(*unused):
                with self.assertRaisesRegex(ValueError, "active runner"):
                    launches(*args)

            with patch("compact_pair.run_order", side_effect=contend):
                launches(*args)
            with patch("compact_pair.run_order") as after:
                launches(*args)
                after.assert_called_once()

    def test_tied_selection_preserves_bf16(self):
        arms = {
            arm: {"tokens_per_second": 40.0}
            for arm in ("compact-pair", "compact-q8", "compact-q4")
        }
        report = {"panels": {"validation": {"arms": arms}}}
        self.assertEqual(select(report), "compact-pair")
        arms["compact-q8"]["tokens_per_second"] = 42.0
        self.assertEqual(select(report), "compact-q8")

    def test_mirrored_launches_restore_prompt_order_and_verify_reuse(self):
        rows = [
            {"request": {"token_ids": [i], "max_new_tokens": 8}} for i in (101, 102)
        ]
        arm = "compact-q4"
        receipt = {"plan": rows, "order": [arm, arm]}

        def fake(engine, target, args, reqs, batched):
            self.assertEqual(args, [arm, Path("fitted")])
            self.assertTrue(batched)
            return [
                {
                    "token_ids": req["token_ids"],
                    "elapsed_ns": 100,
                    "stats": {
                        "rounds": 1,
                        "accepted": 0,
                        "proposed": 1,
                        "verify_us": 2,
                        "draft_us": 1,
                        "rejection_us": 0,
                    },
                }
                for req in reqs
            ]

        with (
            TemporaryDirectory() as work,
            patch("compact_pair.invoke", side_effect=fake) as invoke,
        ):
            args = (
                Path("bin"),
                Path("target"),
                Path("fitted"),
                {},
                Path(work),
                receipt,
            )
            (Path(work) / "protocol.tmp").write_text("{")
            launches(*args)
            self.assertFalse((Path(work) / "protocol.tmp").exists())
            self.assertEqual(
                [req["token_ids"] for req in invoke.call_args_list[1].args[3][1:]],
                [[102], [101]],
            )
            raw = Path(work) / "1-compact-q4.json"
            self.assertEqual(
                [r["token_ids"] for r in json.loads(raw.read_bytes())], [[101], [102]]
            )
            invoke.reset_mock()
            launches(*args)
            invoke.assert_not_called()
            with self.assertRaisesRegex(ValueError, "incompatible existing"):
                launches(*args[:-1], dict(receipt, engine="other"))

    def test_rate_comparison_accounts_for_both_token_counts(self):
        cases = [{"domain": "code", "request": {"max_new_tokens": 4}}]
        arms = {}
        for arm in ARMS:
            n = 2 if arm == "public" else 4
            stats = None if arm == "direct" else {"rounds": 1, "accepted": 0}
            batch = [{"token_ids": list(range(n)), "elapsed_ns": 100, "stats": stats}]
            arms[arm] = [batch, batch]
        result = panel_metrics(cases, arms, None, None)
        self.assertEqual(result["arms"]["public"]["exact_direct"], [0, 0])
        comparison = result["comparisons"]["compact-pair_vs_public"]
        self.assertEqual(comparison, {"pct": 100.0, "paired_95_pct": [100.0, 100.0]})


if __name__ == "__main__":
    unittest.main()
