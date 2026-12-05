import unittest

import mlx.core as mx
import numpy as np
from feature_distill import moments, multilingual, objective
from feature_witness import bounded, check, witnesses


class DistillationTests(unittest.TestCase):
    def test_full_teacher_moments_preserve_dense_loss_and_gradient(self):
        mx.random.seed(271)
        x = mx.random.normal((5, 4))
        encoder = mx.random.normal((4, 3))
        projected = mx.random.normal((17, 3))
        bias = mx.random.normal((17,))
        teacher = mx.random.normal((5, 17))
        initial = mx.zeros((5, 3))

        def dense(e, t):
            z = x @ e
            logits = (z @ projected.T + bias) / t
            p = mx.softmax(teacher / t, axis=-1)
            return (
                -(p * (logits - mx.logsumexp(logits, axis=1, keepdims=True)))
                .sum(1)
                .mean()
                * t**2
                + 0.1 * mx.square(z - initial).mean()
            )

        for t in (1.0, 4.0):
            means, offsets = moments(teacher / t, projected, bias)
            for derivative in (False, True):
                f = mx.grad(dense) if derivative else dense
                g = mx.grad(objective) if derivative else objective
                np.testing.assert_allclose(
                    np.asarray(f(encoder, t)),
                    np.asarray(
                        g(encoder, x, initial, projected, bias, means, offsets, t)
                    ),
                    rtol=1e-5,
                    atol=2e-5,
                )
        gold = mx.argmax(teacher, axis=-1)
        loss_hard = objective(
            encoder, x, initial, projected, bias, projected[gold], bias[gold]
        )
        self.assertGreater(abs(loss_hard.item() - dense(encoder, 1.0).item()), 1e-5)

    def test_witness_requires_real_argmax_and_a_bounded_coordinate(self):
        eye = mx.eye(3)
        bias = mx.zeros((3,))
        labels = np.arange(3, dtype=np.int32)
        z, hits = witnesses(labels, eye, bias, eye, bias, eye.astype(mx.bfloat16), 2.0)
        np.testing.assert_array_equal(
            check(mx.array(z), eye, bias, eye.astype(mx.bfloat16)), labels
        )
        self.assertTrue(hits.all())
        self.assertLessEqual(np.linalg.norm(z, axis=1).max(), 2.00001)
        np.testing.assert_allclose(
            np.asarray(bounded(mx.array([[3.0, 4.0]]), 1.0)), [[0.6, 0.8]], atol=1e-6
        )

    def test_multilingual_confirmation_is_distinct(self):
        self.assertEqual(len(multilingual()), 12)
