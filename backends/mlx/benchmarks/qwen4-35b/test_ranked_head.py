import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
    from fit_ranked_head import SLOTS, learn_basis, materialize
    missing = None
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "safetensors", "torch"}:
        raise
    missing = error.name


@unittest.skipIf(missing, f"missing optional training dependency: {missing}")
class RankedHeadTest(unittest.TestCase):
    def test_equal_prompt_weight_overrides_round_frequency(self):
        # Many rounds from the first prompt would dominate an unweighted fit.
        a = torch.tensor([1.0, 0.0]).repeat(8 * SLOTS, 1)
        b = torch.tensor([0.0, 2.0]).repeat(SLOTS, 1)
        basis = learn_basis(torch.cat([a, b]), [8, 1], 1)
        torch.testing.assert_close(
            basis[:, 0].abs(), torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
        )

    def test_partial_last_round_is_rejected(self):
        with self.assertRaises(ValueError):
            learn_basis(torch.ones(SLOTS - 1, 2), [1], 1)

    def test_changed_release_basis_cannot_create_a_partial_model(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            bad = root / "basis.safetensors"
            bad.write_bytes(b"unexpected")
            dest = root / "student"
            with self.assertRaisesRegex(ValueError, "basis digest"):
                materialize(root / "parent", bad, dest)
            self.assertFalse(dest.exists())
