import json
import unittest
from unittest.mock import patch

import torch
from compact_mtp import HERE, fit_expert, requests, serving_env
from compact_mtp_bench import cases, validate_row


class CompactMtpTests(unittest.TestCase):
    def test_correlated_pruned_channels_can_be_reconstructed(self):
        # Both channels have the same activation. Their teacher contributions add.
        gate_up = torch.tensor([[1.0], [1.0], [2.0], [2.0]])
        down = torch.tensor([[2.0, 1.0]])
        train = torch.tensor([[0.5], [1.0], [1.5]])
        held = torch.tensor([[0.7], [1.2]])
        ids, plain, fitted, losses = fit_expert(gate_up, down, train, held, 1)
        self.assertEqual(ids.tolist(), [0])
        self.assertEqual(plain.dtype, torch.bfloat16)
        self.assertGreater(fitted.item(), plain.item())
        self.assertLess(losses[2], losses[1])
        # Selection and training must be independent of validation features.
        changed = fit_expert(gate_up, down, train, -held, 1)
        for a, b in zip((ids, plain, fitted), changed[:3], strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_unseen_expert_uses_weight_only_pruning(self):
        data = torch.ones(4, 1)
        _, plain, fitted, losses = fit_expert(
            data, torch.ones(1, 2), torch.empty(0, 1), data, 1
        )
        self.assertTrue(torch.equal(plain, fitted))
        self.assertEqual(losses[1], losses[2])

    def test_channel_prior_affects_sparse_selection_but_not_unseen_experts(self):
        # Only the lower-energy first channel activates for this single observed input.
        gate = torch.diag(torch.tensor([1.0, 4.0]))
        gate_up = torch.cat([gate, gate])
        down = torch.ones(1, 2)
        observed = torch.tensor([[1.0, 0.0]])
        for train, before, after in ((observed, 0, 1), (observed[:0], 1, 1)):
            original = fit_expert(gate_up, down, train, observed, 1)
            prior = fit_expert(gate_up, down, train, observed, 1, prior_rows=8)
            self.assertEqual(original[0].item(), before)
            self.assertEqual(prior[0].item(), after)

    def test_auxiliary_teacher_rows_preserve_pruning_and_original_ridge_scale(self):
        gate = torch.diag(torch.tensor([1.0, 4.0]))
        gate_up = torch.cat([gate, gate])
        down = torch.ones(1, 2)
        routed = torch.tensor([[1.0, 0.0]])
        held = torch.tensor([[1.0, 1.0]])
        baseline = fit_expert(gate_up, down, routed, held, 1)
        weighted = fit_expert(gate_up, down, routed, held, 1, auxiliary=held)
        self.assertTrue(torch.equal(weighted[0], baseline[0]))
        self.assertTrue(torch.equal(weighted[1], baseline[1]))
        self.assertGreater(weighted[2].item(), baseline[2].item())
        neutral = fit_expert(
            gate_up, down, routed, held, 1, auxiliary=torch.zeros(8, 2)
        )
        self.assertTrue(torch.equal(neutral[2], baseline[2]))

    def test_pinned_splits_are_disjoint(self):
        prompts = [
            tuple(r["token_ids"]) for s in ("train", "validation") for r in requests(s)
        ]
        prompts.extend(tuple(c["request"]["token_ids"]) for c in cases())
        self.assertEqual(len(set(prompts)), 48 + 12 + 52)

    def test_mixed_fit_changes_only_training_and_excludes_serving(self):
        from compact_pair import plan

        original = {tuple(r["token_ids"]) for r in requests("train")}
        mixed = {tuple(r["token_ids"]) for r in requests("train", mixed_train=True)}
        valid = requests("validation", mixed_train=True)
        self.assertEqual(valid, requests("validation"))
        self.assertEqual((len(mixed), len(original & mixed)), (48, 24))
        holdout = json.loads((HERE / "multilingual-holdout.json").read_bytes())["cases"]
        excluded = {tuple(c["request"]["token_ids"]) for c in plan() + holdout}
        self.assertTrue(
            mixed.isdisjoint(excluded | {tuple(r["token_ids"]) for r in valid})
        )

    def test_rejects_impossible_acceptance_count(self):
        with self.assertRaisesRegex(ValueError, "counters"):
            validate_row(
                {
                    "elapsed_ns": 1,
                    "token_ids": [0],
                    "mtp": {"rounds": 1, "proposed": 1, "accepted": 2},
                },
                "fitted",
            )

    def test_filters_ambient_runtime_flags(self):
        with patch.dict(
            "os.environ",
            {
                "AX_TENDEM_MTP_CAPTURE": "unexpected",
                "TENDEM_TEST": "1",
                "MLX_LIB_DIR": "/mlx",
            },
        ):
            env = serving_env()
            self.assertNotIn("AX_TENDEM_MTP_CAPTURE", env)
            self.assertNotIn("TENDEM_TEST", env)
            self.assertEqual(env["MLX_LIB_DIR"], "/mlx")
