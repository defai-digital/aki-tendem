import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import torch
    from allocate_mlp import choose_widths, residual_curve
    from calibrate import CONFIG, PARENT
    from distill_mlp import allocation_widths, fit, fit_layer, matched_blocks
    missing = None
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "safetensors", "torch"}:
        raise
    missing = error.name


@unittest.skipIf(missing, f"missing optional training dependency: {missing}")
class DenseMLPTest(unittest.TestCase):
    def test_match_block_budget_preserves_shared_prompts_and_distinct_slots(self):
        def capture(keys, rounds):
            return {"requests": [{"token_ids": [k]} for k in keys], "rounds": rounds}

        reference = capture([1, 2, 3], [3, 2, 3])
        mixed = capture([4, 1, 5], [7, 3, 5])
        selected = matched_blocks(mixed, reference)
        self.assertEqual(selected[1], [0, 1, 2])
        self.assertEqual(sum(map(len, selected)), sum(reference["rounds"]))
        for indices, capacity in zip(selected, mixed["rounds"], strict=True):
            self.assertTrue(indices)
            self.assertEqual(indices, sorted(set(indices)))
            self.assertTrue(all(0 <= i < capacity for i in indices))
        self.assertEqual(
            matched_blocks(mixed, mixed), [list(range(n)) for n in mixed["rounds"]]
        )
        with self.assertRaisesRegex(ValueError, "budget"):
            matched_blocks(capture([4, 1, 5], [1, 3, 1]), reference)

    def test_allocation_must_match_exact_budget_and_source_captures(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("distill_mlp.digest", return_value="capture"):
                report = {
                    "parent_sha256": PARENT,
                    "train_receipt_sha256": "capture",
                    "validation_receipt_sha256": "capture",
                    "allocations": {"5376": {"widths": [5760, 5760, 4992, 5376, 4992]}},
                }
                self.assertEqual(
                    sum(allocation_widths(report, 5376, root, root)), 5 * 5376
                )
                report["allocations"]["5376"]["widths"][0] = 6144
                with self.assertRaisesRegex(ValueError, "budget"):
                    allocation_widths(report, 5376, root, root)
                report["validation_receipt_sha256"] = "other capture"
                with self.assertRaisesRegex(ValueError, "receipts"):
                    allocation_widths(report, 5376, root, root)

    def test_exact_budget_moves_width_to_the_sensitive_layer(self):
        curves = [{2: 0.9, 3: 0.4, 4: 0.0}, {2: 0.1, 3: 0.08, 4: 0.0}]
        self.assertEqual(choose_widths(curves, 6), (4, 2))
        with self.assertRaisesRegex(ValueError, "exact budget"):
            choose_widths(curves, 3)

    def test_residual_curve_preserves_correlated_channel_outputs(self):
        x = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 1.0]])
        down = torch.tensor([[2.0, -2.0, 3.0], [1.0, -1.0, 1.0]])
        order = torch.tensor([2, 0, 1])
        values = residual_curve(x, down, order, [1, 2, 3])
        self.assertEqual(values[3], 0)
        self.assertGreater(values[2], 0)
        self.assertEqual(values[1], 0)

    def test_fit_rejects_mismatched_capture_identities_before_loading_weights(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tr, val = root / "train", root / "validation"
            tr.mkdir()
            val.mkdir()
            receipt = {
                "parent_sha256": PARENT,
                "requests": [{"token_ids": [1]}],
                "rounds": [1],
                "engine_sha256": "engine",
                "target_index_sha256": "target",
                "tokenizer_sha256": "tokenizer",
            }
            (tr / "receipt.json").write_text(json.dumps(receipt))
            for key in ("target_index_sha256", "tokenizer_sha256"):
                other = dict(receipt, requests=[{"token_ids": [2]}])
                other[key] = "different"
                (val / "receipt.json").write_text(json.dumps(other))
                with (
                    self.subTest(key=key),
                    patch("distill_mlp.digest", side_effect=[PARENT, CONFIG]),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    fit(root, tr, val, 4608, root / "output")

    def test_recoverable_channel_is_folded_into_matching_retained_columns(self):
        torch.manual_seed(24)
        x = torch.randn(60, 4)
        # The removed activation is predictable from two retained channels.
        x[:, 1] = 0.10 * x[:, 0] - 0.05 * x[:, 3]
        weight = torch.tensor([[1.0, 0.15, -0.9, 1.2], [0.8, -0.25, 0.4, -1.1]])
        kept, down, errors = fit_layer(weight, x[:40], x[40:], 3, 3, 182)
        self.assertEqual(kept.tolist(), [0, 2, 3])
        self.assertEqual(down.dtype, torch.bfloat16)
        residual = x[40:] @ weight.T - x[40:, kept] @ down.float().T
        expected = residual.norm() / (x[40:] @ weight.T).norm()
        self.assertAlmostEqual(errors["compensated"], float(expected), places=6)
        self.assertLess(errors["compensated"], errors["uncorrected"])

    def test_rejects_invalid_width_and_empty_feature_rank(self):
        x = torch.ones(3, 4)
        w = torch.ones(2, 4)
        for width, rank in ((4, 1), (0, 1), (2, 0), (2, 3)):
            with self.subTest(width=width, rank=rank), self.assertRaises(ValueError):
                fit_layer(w, x, x, width, rank, 3)
