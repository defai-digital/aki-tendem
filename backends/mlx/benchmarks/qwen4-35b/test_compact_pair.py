import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from compact_caps import paired_interaction
from compact_conditional import audit_states
from compact_depth import MODES, RELEASED, validate_launches
from compact_depth import select as select_depth
from compact_handoff import check_handoff
from compact_mtp import digest
from compact_pair import ARMS, launches, panel_metrics, validate
from compact_prefix_attribution import replay
from compact_prompt_cache import CANDIDATE, passes_length_screen
from compact_readout import select


class CompactPairTest(unittest.TestCase):
    def test_native_only_comparison_uses_archived_direct_ids(self):
        cases = [{"domain": "code", "request": {"max_new_tokens": 2}}]
        row = {"token_ids": [1], "elapsed_ns": 10, "stats": {"rounds": 1}}
        arms = {"native": [[row]]}
        result = panel_metrics(cases, arms, None, None, [], direct_ids=[[2]])
        self.assertEqual(result["arms"]["native"]["exact_direct"], [0])
        self.assertNotIn("direct", result["arms"])
        with self.assertRaisesRegex(ValueError, "direct stream"):
            panel_metrics(cases, arms, None, None, [])
        with self.assertRaisesRegex(ValueError, "count"):
            panel_metrics(cases, arms, None, None, [], direct_ids=[])

    def test_prompt_cache_screen_requires_two_independent_wins(self):
        released = {"tps_by_launch": [2.0, 3.0]}
        candidate = {"tps_by_launch": [2.1, 3.1]}
        summary = {
            "panels": {
                "context-1920": {"arms": {RELEASED: released, CANDIDATE: candidate}}
            }
        }
        self.assertTrue(passes_length_screen(summary))
        candidate["tps_by_launch"][1] = 3.0
        self.assertFalse(passes_length_screen(summary))
        candidate["tps_by_launch"].pop()
        with self.assertRaisesRegex(ValueError, "two mirrored"):
            passes_length_screen(summary)

    def test_handoff_counts_stop_forward_and_handles_a_binding_cap(self):
        stats = {"rounds": 8, "proposed": 8, "accepted": 4, "direct_tail_steps": 3}
        row = {"stats": stats, "token_ids": [1] * 16}
        self.assertEqual(check_handoff(row, row, 16), 3)
        row["token_ids"].pop()
        self.assertEqual(check_handoff(row, row, 16), 3)
        stats["direct_tail_steps"] = 2
        with self.assertRaisesRegex(ValueError, "EOS"):
            check_handoff(row, row, 16)
        stats["accepted"] = 5
        with self.assertRaisesRegex(ValueError, "threshold"):
            check_handoff(row, row, 16)

    def test_prefix_replay_accepts_one_proposal_then_commits_singleton_at_cap(self):
        row = {
            "first": 10,
            "anchors": [[10, 20, 20, 1, 2], [20, 30, 8, 2, 1], [30, 40, 40, 1, 1]],
        }
        self.assertEqual(replay(row, [10, 20, 30, 40], 4), (2, 1, 1))
        row["anchors"][-1] = [30, 248046, 248046, 1, 1]
        self.assertEqual(replay(row, [10, 20, 30], 8), (2, 2, 1))
        row["anchors"][1][0] = 10
        with self.assertRaisesRegex(ValueError, "prefix"):
            replay(row, [10, 20, 30], 8)
        self.assertEqual(replay({"first": 248044, "anchors": []}, [], 2), (0, 0, 0))

    def test_depth_tie_favors_release(self):
        arms = {name: {"tokens_per_second": 41.0} for name in MODES}
        study = {"all_requests": {"arms": arms}}
        self.assertEqual(select_depth(study), RELEASED)
        arms["compact-prefix0"]["tokens_per_second"] = 42.0
        self.assertEqual(select_depth(study), "compact-prefix0")

    def test_depth_audit_checks_each_request_and_timing(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "0-compact-prefix0.json"
            stats = {
                "rounds": 3,
                "proposed": 3,
                "accepted": 1,
                "accepted_verify_us": 3,
                "rejected_verify_us": 7,
                "verify_us": 9,
            }
            path.write_text(json.dumps([{"stats": stats}]))
            study = {"raw_sha256": {path.name: digest(path)}}
            with self.assertRaisesRegex(ValueError, "schedule"):
                validate_launches(directory, study, [(3, 3, 2)])
            with self.assertRaisesRegex(ValueError, "attribution"):
                validate_launches(directory, study, [(3, 3, 1)])
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "digest"):
                validate_launches(directory, study, [])

    def test_cap_interaction_resamples_both_lengths_together(self):
        rows = [
            {"domain": "coding", "id": i, "panel": f"cap{cap}"}
            for i in (1, 2)
            for cap in (32, 128)
        ]
        direct = [{"elapsed_ns": n} for n in (100, 200, 30, 60)]
        draft = [{"elapsed_ns": n} for n in (120, 240, 20, 40)]
        interaction = paired_interaction(
            rows, {"direct": [direct] * 2, "compact-q4": [draft] * 2}
        )
        self.assertEqual(interaction["cap128_minus_cap32_pp"], 0.0)
        self.assertEqual(interaction["paired_95_pp"], [0.0, 0.0])
        rows[-1]["id"] = 1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            paired_interaction(
                rows, {"direct": [direct] * 2, "compact-q4": [draft] * 2}
            )

    def test_forced_rejection_detects_hidden_state_divergence_with_matching_tokens(
        self,
    ):
        row = {"target": 42, "observed": 42, "max_abs_logits": 0.0}
        state = {
            "arrays": 2,
            "same_layout": True,
            "same_text_history": True,
            "unequal_arrays": 0,
        }
        probe = {k: row for k in ("row0", "row1", "resumed", "rejected_resume")}
        probe.update(
            accepted_state=state,
            rollback_state={**state, "unequal_arrays": 1},
            serial_ns=1000,
            pair_ns=900,
        )
        with self.assertRaisesRegex(ValueError, "rollback_state"):
            audit_states([[probe]])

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
        for lane in (
            "compact-q4",
            "compact-width384-prior",
            "compact-width384-prepacked",
        ):
            with (
                self.subTest(lane=lane),
                self.assertRaisesRegex(ValueError, "replayed"),
            ):
                validate(row, lane, 4)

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
