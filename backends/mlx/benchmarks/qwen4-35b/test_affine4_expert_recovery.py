import unittest

import mlx.core as mx
import numpy as np
import torch
from affine4_expert_recovery import calibrate, grids, unpack
from affine4_weight_recovery import fit_grid


class AffineRecoveryTests(unittest.TestCase):
    def test_packed_nibbles_reconstruct_mlx_weights_with_signed_scales(self):
        rng = np.random.default_rng(17)
        data = rng.normal(size=(4, 128)).astype(np.float32)
        data[0, 0] = -11
        data[1, 64] = 12
        payload, scale, bias = mx.quantize(
            mx.array(data).astype(mx.bfloat16), group_size=64, bits=4
        )
        baseline = mx.dequantize(payload, scale, bias, group_size=64, bits=4).astype(
            mx.float32
        )
        words, scales, biases = (
            torch.from_numpy(np.array(v))
            for v in (payload, scale.astype(mx.float32), bias.astype(mx.float32))
        )
        torch.testing.assert_close(
            grids(unpack(words), scales, biases).bfloat16().float(),
            torch.from_numpy(np.array(baseline)),
            rtol=0,
            atol=0,
        )
        rec, s, b, old, new = fit_grid(
            torch.tensor(data).bfloat16(), words, scales.bfloat16(), biases.bfloat16()
        )
        self.assertLessEqual(new, old)
        self.assertTrue(torch.all(s.float() * scales >= 0))
        self.assertEqual(rec.dtype, torch.uint32)
        q = unpack(rec).reshape(4, 2, 64)
        ref = (
            (grids(q.flatten(-2), s, b) - torch.tensor(data).bfloat16().float())
            .double()
            .square()
            .sum()
            .item()
        )
        self.assertAlmostEqual(ref, new, places=5)

    def test_zero_hidden_or_constant_codes_preserve_finite_parameters(self):
        h = torch.zeros((10, 64))
        code = torch.zeros((3, 64))
        sc = torch.tensor([[0.0], [-1.0], [2.0]], dtype=torch.bfloat16)
        bs = torch.ones_like(sc)
        s, b = calibrate(h, torch.zeros((10, 3)), code, sc, bs)
        self.assertTrue(torch.equal(s, sc) and torch.equal(b, bs))
        rec, s, b, _, _ = fit_grid(
            torch.ones(3, 64), torch.zeros(3, 8, dtype=torch.uint32), sc, bs
        )
        self.assertTrue(torch.equal(rec, torch.zeros_like(rec)))
        self.assertTrue(torch.equal(s, sc) and torch.equal(b, bs))
