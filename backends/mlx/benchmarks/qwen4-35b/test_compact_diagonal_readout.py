import unittest

import mlx.core as mx
import numpy as np
import torch
from compact_diagonal_readout import panels, rounded_table


class NativeReadoutFitTests(unittest.TestCase):
    def test_fold_identity_and_changed_column_scales(self):
        table = mx.array(
            np.random.default_rng(4021).normal(size=(8, 2048)).astype("float32")
        ).astype(mx.bfloat16)
        weights, scales, biases = mx.quantize(table, group_size=64, bits=4)
        expected = np.array(
            mx.dequantize(weights, scales, biases, group_size=64, bits=4).astype(
                mx.float32
            )
        )
        np.testing.assert_array_equal(
            rounded_table(table, torch.ones(2048)).numpy(), expected
        )
        gain = torch.linspace(0.875, 1.125, 2048)
        altered = rounded_table(table, gain).numpy()
        self.assertTrue(np.isfinite(altered).all())
        self.assertGreater(np.count_nonzero(altered != expected), 2048)

    def test_fitting_and_evaluation_exclude_shared_requests(self):
        groups = panels()
        self.assertEqual([len(g) for g in groups.values()], [72, 12, 12])
        self.assertEqual(
            len({tuple(c["token_ids"]) for g in groups.values() for c in g}), 96
        )
