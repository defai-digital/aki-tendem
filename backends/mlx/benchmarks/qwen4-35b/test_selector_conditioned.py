import unittest
from unittest.mock import patch

import torch
from fit_projection import solve
from selector_conditioned import (
    advances,
    coordinates,
    correction,
    cross_validate,
    dataset,
    metrics,
    pca_basis,
    replay,
    train,
)

VOCAB = 64
DIMS = 256


def synthetic_runs(prompts, rows_per_prompt, seed, separable=False):
    g = torch.Generator().manual_seed(seed)
    book = torch.randn(VOCAB, DIMS, generator=g) * 0.05
    # Context direction: orthogonal to the gold codebook row with matching
    # elementwise magnitudes, so the gold edge is zero in both clusters while
    # the gold features still flip sign with the context.
    direction = torch.zeros(DIMS)
    direction[:4] = torch.tensor([0.5, -0.5, 0.5, -0.5])
    if separable:
        book[0] = torch.zeros(DIMS)
        book[0][:4] = torch.tensor([0.5, 0.5, -0.5, -0.5])
        book[1] = torch.zeros(DIMS)
    runs = []
    for p in range(prompts):
        decisions = []
        for j in range(rows_per_prompt):
            ids = (
                list(range(16))
                if separable
                else torch.randperm(VOCAB, generator=g)[:16].tolist()
            )
            accepted = (p + j) % 3 == 0
            if separable:
                sign = 1.0 if (p + j) % 2 == 0 else -1.0
                transition = 2.0 * sign * direction
                unary = torch.full((16,), -5.0)
                unary[0] = 0.0
                # Accepted rows keep a margin no bounded gain can flip.
                unary[1] = 2.0 if accepted else 0.5
            else:
                transition = torch.randn(DIMS, generator=g)
                unary = torch.randn(16, generator=g)
            edge = (book[ids] * transition).sum(-1)
            proposal = ids[int((unary + edge).argmax())]
            if separable:
                # Every miss row wants token 0, whose features flip with the
                # context, so no single static gain lifts both clusters.
                gold = 1 if accepted else 0
            else:
                gold = proposal if accepted else ids[(ids.index(proposal) + 1) % 16]
            decisions.append(
                {
                    "ids": ids,
                    "gold": gold,
                    "proposal": proposal,
                    "unary": unary.tolist(),
                    "edge": edge.tolist(),
                    "transition": transition.tolist(),
                }
            )
        runs.append({"decisions": decisions})
    return book, runs


class ConditionedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)

    def test_whitening_uses_training_weights_and_is_row_local_at_evaluation(self):
        train = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]])
        weights = torch.tensor([0.1, 0.2, 0.7])
        mean, projection = pca_basis(train, weights, 2)
        torch.testing.assert_close(mean, weights @ train)
        standardized = (train - mean) @ projection
        torch.testing.assert_close(
            standardized.T @ (weights[:, None] * standardized), torch.eye(2)
        )
        torch.testing.assert_close(
            coordinates(train, (mean, projection))[:1],
            coordinates(train[:1], (mean, projection)),
        )
        torch.testing.assert_close(
            coordinates(mean[None, :], (mean, projection)), torch.zeros(1, 2)
        )
        with self.assertRaises(ValueError):
            pca_basis(torch.ones_like(train), weights, 2)

    def test_context_toggle_preserves_bias_and_bounds_each_update(self):
        features = torch.tensor([[[1.0, 2.0], [3.0, 1.0]]] * 2)
        bias = torch.tensor([0.1, 0.02])
        mixing = torch.tensor([[40.0, -40.0]])
        c = torch.tensor([[1.0], [-1.0]])
        full, g = correction(features, c, bias, mixing)
        zero, _ = correction(features, c * 0, bias, mixing)
        torch.testing.assert_close(zero, features @ (0.4 * bias.tanh()))
        self.assertTrue((g.abs() <= 0.4).all())
        self.assertFalse(torch.equal(full[0], full[1]))

    def test_recoveries_require_strict_gap_and_gate_all_controls(self):
        base = torch.tensor([[1.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
        data = (None, base, torch.tensor([1, 1, 0]), torch.ones(3) / 3, None)
        m = metrics(data, base.flip(1))
        self.assertEqual(
            (m["recovered"], m["lost"], m["high_gap_recovered"]), (2, 1, 1)
        )
        # Exhaustive truth table over the four gate conditions, including
        # negative control nets so the positivity floor in
        # `net > max(0, static, zero_context)` is load-bearing.
        for gap in (0, 1):
            for net in (-1, 0, 1, 2):
                for nll in (0.3, 0.5):
                    for static_net, zero_net in ((-3, -1), (0, 0), (2, 0), (0, 2)):
                        panel = {
                            "conditioned": {
                                "high_gap_recovered": gap,
                                "net": net,
                                "conditional_nll": nll,
                            },
                            "released": {"conditional_nll": 0.5},
                            "static": {"net": static_net},
                            "zero_context": {"net": zero_net},
                        }
                        expected = (
                            gap > 0 and net > max(0, static_net, zero_net) and nll < 0.5
                        )
                        self.assertEqual(advances(panel), expected, panel)

    def test_zero_mixing_reduces_to_a_static_gain_for_any_context(self):
        book, runs = synthetic_runs(5, 3, seed=13)
        data, states = dataset(runs, book)
        features = data[0]
        coords = coordinates(states, pca_basis(states, data[3]))
        bias = torch.linspace(-1, 1, DIMS)
        mixing = torch.zeros(8, DIMS)
        update, _ = correction(features, coords, bias, mixing)
        delta = 0.4 * bias.tanh()
        torch.testing.assert_close(update, features @ delta)
        zero = (bias, mixing)
        scores = replay(data, coords, delta, zero)
        # With no mixing the conditioned arm is the zero-context arm exactly
        # (same correction path), and matches the static path up to float
        # reduction order (bmm vs matmul differ by ~1 ulp on some seeds).
        self.assertEqual(scores["conditioned"], scores["zero_context"])
        for arm in ("conditioned", "zero_context"):
            self.assertEqual(scores[arm]["recovered"], scores["static"]["recovered"])
            self.assertEqual(scores[arm]["lost"], scores["static"]["lost"])
            self.assertAlmostEqual(
                scores[arm]["conditional_nll"],
                scores["static"]["conditional_nll"],
                places=6,
            )

    def test_dataset_aligns_states_with_example_rows(self):
        book, runs = synthetic_runs(6, 4, seed=7)
        # Hide an interior target so removing the covered-row filter shifts alignment.
        skipped = runs[1]["decisions"][2]
        skipped["gold"] = next(i for i in range(VOCAB) if i not in skipped["ids"])
        data, states = dataset(runs, book)
        features = data[0]
        self.assertEqual(features.shape[0], states.shape[0])
        covered = [r for run in runs for r in run["decisions"] if r["gold"] in r["ids"]]
        self.assertEqual(len(states), 23)
        for i, row in enumerate(covered):
            torch.testing.assert_close(states[i], torch.tensor(row["transition"]))
            expected = book[row["ids"]].float() * states[i]
            self.assertTrue(torch.allclose(features[i], expected, atol=1e-6))

    def test_zero_parameters_reproduce_the_released_selector(self):
        book, runs = synthetic_runs(6, 4, seed=11)
        data, states = dataset(runs, book)
        basis = pca_basis(states, data[3])
        coords = coordinates(states, basis)
        zero = (torch.zeros(DIMS), torch.zeros(8, DIMS))
        scores = replay(data, coords, torch.zeros(DIMS), zero)
        self.assertEqual(scores["conditioned"], scores["released"])
        self.assertEqual(scores["zero_context"], scores["released"])
        self.assertEqual(scores["released"]["recovered"], 0)
        self.assertEqual(scores["released"]["lost"], 0)

    def test_training_recovers_context_dependent_gains(self):
        # Two context clusters need opposite gold-channel gains, so no static
        # gain serves both; the conditioned fit must beat the static one.
        book, runs = synthetic_runs(8, 4, seed=17, separable=True)
        data, states = dataset(runs, book)
        basis = pca_basis(states, data[3], rank=1)
        coords = coordinates(states, basis)
        self.assertGreater(coords[:, 0].abs().min().item(), 0.5)
        static = solve(data, 1.0)
        params = train(data, coords)
        scores = replay(data, coords, static, params)
        self.assertGreater(scores["conditioned"]["net"], scores["static"]["net"])
        self.assertLess(
            scores["conditioned"]["conditional_nll"],
            scores["static"]["conditional_nll"],
        )
        # With fitted (non-degenerate) parameters the zero-context arm must
        # actually drop the context: wiring it to the real coords would
        # reproduce the conditioned arm and pass unnoticed otherwise.
        self.assertNotEqual(scores["zero_context"], scores["conditioned"])
        self.assertLess(scores["zero_context"]["net"], scores["conditioned"]["net"])

    def test_train_is_deterministic(self):
        book, runs = synthetic_runs(6, 4, seed=19)
        data, states = dataset(runs, book)
        coords = coordinates(states, pca_basis(states, data[3]))
        first = train(data, coords)
        second = train(data, coords)
        for a, b in zip(first, second, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(first[0].numel() + first[1].numel(), 2304)

    def test_cross_validation_partitions_prompts(self):
        book, runs = synthetic_runs(8, 3, seed=23)
        with patch("selector_conditioned.dataset", wraps=dataset) as build:
            folds = cross_validate(runs, book)
        self.assertEqual(build.call_count, 8)
        for fold in range(4):
            for offset, held_out in enumerate((False, True)):
                actual = build.call_args_list[2 * fold + offset].args[0]
                expected = [
                    r for i, r in enumerate(runs) if (i % 4 == fold) == held_out
                ]
                self.assertEqual([id(r) for r in actual], [id(r) for r in expected])
        self.assertEqual(len(folds), 4)
        self.assertEqual({f["fold"] for f in folds}, {0, 1, 2, 3})
        for fold in folds:
            self.assertEqual(fold["validation_prompts"], 2)
            for arm in (
                "released",
                "static",
                "static_penalty_1",
                "static_penalty_10",
                "penalty_1",
                "penalty_10",
            ):
                self.assertIn(arm, fold)
                self.assertEqual(fold[arm]["covered"], 6)
            # The unsuffixed static arm stays the penalty-1 fit.
            self.assertEqual(fold["static"], fold["static_penalty_1"])
            for arm in ("static_1", "static_10", "conditioned_1", "conditioned_10"):
                telemetry = fold["optimizer"][arm]
                self.assertGreaterEqual(telemetry["n_iter"], 1)
                self.assertLessEqual(telemetry["n_iter"], 65)
                self.assertGreaterEqual(telemetry["func_evals"], telemetry["n_iter"])
        # The penalty sweep must reach the solver: the two conditioned arms
        # cannot produce identical held-out scores on every fold.
        self.assertTrue(any(f["penalty_1"] != f["penalty_10"] for f in folds))
        # The protocol sweeps the static selector at penalty 1 and 10 too.
        self.assertTrue(
            any(f["static_penalty_1"] != f["static_penalty_10"] for f in folds)
        )

    def test_cross_validation_fits_each_labeled_penalty(self):
        book, runs = synthetic_runs(8, 3, seed=31)
        fitted = {"static": [], "conditioned": []}
        real_solve, real_train = solve, train

        def spy_solve(data, penalty, telemetry=None):
            fitted["static"].append(penalty)
            return real_solve(data, penalty, telemetry)

        def spy_train(data, coords, penalty=1.0, telemetry=None):
            fitted["conditioned"].append(penalty)
            return real_train(data, coords, penalty, telemetry)

        with (
            patch("selector_conditioned.solve", spy_solve),
            patch("selector_conditioned.train", spy_train),
        ):
            cross_validate(runs, book)
        # Fold after fold, each arm fits penalty 1 and then penalty 10 in the
        # order the keys are written; a swapped or collapsed sweep mislabels
        # the held-out scores.
        self.assertEqual(fitted["static"], [1, 10] * 4)
        self.assertEqual(fitted["conditioned"], [1, 10] * 4)

    def test_cross_validation_keys_bind_to_their_own_penalty(self):
        # Call order alone cannot catch a key written under the wrong label;
        # recompute fold 0 independently and require each labeled key to hold
        # exactly the metrics of a fit at its own penalty.
        book, runs = synthetic_runs(8, 3, seed=23)
        folds = cross_validate(runs, book)
        training = [r for i, r in enumerate(runs) if i % 4 != 0]
        validation = [r for i, r in enumerate(runs) if i % 4 == 0]
        fit, states = dataset(training, book)
        basis = pca_basis(states, fit[3])
        coords = coordinates(states, basis)
        val, held_states = dataset(validation, book)
        held_coords = coordinates(held_states, basis)
        features, base, *_ = val
        for penalty in (1, 10):
            static = solve(fit, penalty)
            self.assertEqual(
                folds[0][f"static_penalty_{penalty}"],
                metrics(val, base + features @ static),
            )
            update, _ = correction(features, held_coords, *train(fit, coords, penalty))
            self.assertEqual(
                folds[0][f"penalty_{penalty}"], metrics(val, base + update)
            )

    def test_solvers_report_optimizer_telemetry(self):
        book, runs = synthetic_runs(6, 4, seed=29)
        data, states = dataset(runs, book)
        coords = coordinates(states, pca_basis(states, data[3]))
        fits = (
            lambda t: solve(data, 1.0, t),
            lambda t: train(data, coords, 1.0, t),
        )
        for fit in fits:
            telemetry = {}
            with patch(
                "torch.nn.functional.cross_entropy",
                wraps=torch.nn.functional.cross_entropy,
            ) as evaluations:
                fit(telemetry)
            self.assertGreaterEqual(telemetry["n_iter"], 1)
            self.assertLessEqual(telemetry["n_iter"], 65)
            # func_evals is the optimizer's real objective-evaluation count,
            # not a stub or a copy of n_iter.
            self.assertEqual(telemetry["func_evals"], evaluations.call_count)


if __name__ == "__main__":
    unittest.main()
