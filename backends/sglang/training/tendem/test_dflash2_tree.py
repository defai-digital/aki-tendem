#!/usr/bin/env python3
"""Tests of the tree term: run from this folder with `python -m unittest -v test_dflash2_tree`.

They need torch and numpy on the CPU and skip without them. The selection is checked twice: against
an enumeration of every path of a small lattice, and against `tendem_scorer.tree_accept`, which
replays the served tree from `AX_LATTICE_TRACE` recordings and is itself checked against the upstream
simulator.
"""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))

try:
    import torch  # noqa: E402
    import dflash2_tree as tree  # noqa: E402
    import tendem_scorer as scorer  # noqa: E402
except ModuleNotFoundError as error:
    if error.name not in {"torch", "numpy"}:
        raise
    torch = tree = scorer = None

requires_torch = unittest.skipIf(torch is None, "missing optional training dependency: torch or numpy")


def random_rows(units, positions, k, seed, sharp=3.0):
    generator = torch.Generator().manual_seed(seed)
    lattice = torch.randn(units, positions, k, k, generator=generator, dtype=torch.float64) * sharp
    lattice[:, 0] = lattice[:, 0, :1]                      # every row of position 0 follows the anchor
    tail = torch.randn(units, positions, generator=generator, dtype=torch.float64)
    tidx = torch.randint(-1, k, (units, positions), generator=generator)
    tidx[: units // 2] = tidx[: units // 2].clamp(min=0)   # half of the blocks never leave the candidates
    return tree.served_rows(lattice, tail, 1.55).double(), tidx


def enumerate_kept(rows, tidx, nodes):
    """Drafts of the target's path among the nodes - 1 best paths, by listing every path."""
    positions, k = rows.shape[0], rows.shape[1]
    scored = []
    for depth in range(1, positions + 1):
        for path in itertools.product(range(k), repeat=depth):
            total = sum(float(rows[p, path[p - 1] if p else 0, path[p]]) for p in range(depth))
            scored.append((total, path))
    scored.sort(key=lambda item: -item[0])
    truth = tuple(tidx.tolist())
    return sum(path == truth[:len(path)] for _, path in scored[:nodes - 1])


@requires_torch
class Selection(unittest.TestCase):
    def kept(self, rows, tidx, nodes):
        score, reached = tree.target_path(rows, tidx)
        return tree.kept_drafts(score, reached, tree.rival_thresholds(rows, tidx, nodes))

    def test_matches_an_enumeration_of_every_path(self):
        rows, tidx = random_rows(units=120, positions=4, k=3, seed=1)
        for nodes in (2, 3, 5, 8, 40, 200):
            kept = self.kept(rows, tidx, nodes)
            expected = [enumerate_kept(rows[u], tidx[u], nodes) for u in range(rows.shape[0])]
            self.assertEqual(kept.tolist(), expected, nodes)

    def test_matches_the_offline_replay_of_the_served_tree(self):
        for positions, k, nodes in ((15, 16, 32), (15, 16, 16), (15, 16, 64), (7, 16, 32), (23, 16, 32)):
            rows, tidx = random_rows(units=600, positions=positions, k=k, seed=positions + nodes)
            kept = self.kept(rows, tidx, nodes)
            self.assertEqual(kept.tolist(), scorer.tree_accept(rows, tidx, nodes).tolist(), (positions, nodes))
            self.assertGreater(int((kept > 0).sum()), 50)
            self.assertGreater(int((kept == 0).sum()), 50)

    def test_a_node_is_kept_exactly_when_it_clears_its_threshold(self):
        rows, tidx = random_rows(units=300, positions=15, k=16, seed=7)
        score, reached = tree.target_path(rows, tidx)
        theta = tree.rival_thresholds(rows, tidx, 32)
        clears = reached & (score > theta)
        # thresholds rise with depth and path scores fall, so the kept positions are a prefix
        self.assertTrue(bool((clears.long().cumprod(1).bool() == clears).all()))


@requires_torch
class Rivals(unittest.TestCase):
    def margin_gradient(self, rows, tidx, rivals):
        rows = rows.clone().requires_grad_()
        score, reached = tree.target_path(rows, tidx)
        theta = tree.rival_thresholds(tree.rival_rows(rows, tidx, reached, rivals), tidx, 32)
        live = reached & torch.isfinite(theta)
        (score - theta)[live].sum().backward()
        on_path = torch.zeros_like(rows, dtype=torch.bool)
        on_path[tree.path_entries(tidx)] = reached
        return rows.grad, on_path, int(live.sum())

    def test_shared_is_the_margin_gradient_on_the_rows_the_target_followed(self):
        rows, tidx = random_rows(units=200, positions=15, k=16, seed=9)
        free, on_path, live = self.margin_gradient(rows, tidx, "free")
        shared, _, _ = self.margin_gradient(rows, tidx, "shared")
        fixed, _, _ = self.margin_gradient(rows, tidx, "fixed")
        self.assertGreater(live, 500)
        self.assertTrue(torch.equal(shared, torch.where(on_path, free, torch.zeros_like(free))))
        self.assertEqual(float(fixed[~on_path].abs().sum()), 0.0)
        self.assertLess(float(free[~on_path].sum()), 0.0)            # free lowers rows off the path
        # the rows a rival shares cancel: shared raises the path less than fixed, and never lowers it
        self.assertGreaterEqual(float(shared.min()), 0.0)
        self.assertTrue(bool((shared <= fixed).all()))
        self.assertLess(float(shared.sum()), float(fixed.sum()))

    def test_refuses_an_unknown_mode(self):
        rows, tidx = random_rows(units=4, positions=3, k=3, seed=1)
        with self.assertRaises(ValueError):
            tree.rival_rows(rows, tidx, tidx >= 0, "detached")


class Patch(unittest.TestCase):
    def test_the_patch_carries_this_module(self):
        folder = Path(__file__).resolve().parent
        patch = (folder / "specforge-tree-loss.patch").read_text()
        section = patch.split("diff --git a/specforge/algorithms/objectives/protocols/dflash2_tree.py", 1)[1]
        section = section.split("\ndiff --git ", 1)[0]
        added = [line[1:] for line in section.splitlines() if line.startswith("+") and not line.startswith("+++")]
        self.assertEqual("\n".join(added) + "\n", (folder / "dflash2_tree.py").read_text())


class FakeSelector:
    """`CandidateSelector.build_lattice` with a random transition per (predecessor, candidate) pair."""

    def __init__(self, vocab, seed):
        self.transition = torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(seed),
                                      dtype=torch.float64, requires_grad=True)

    def build_lattice(self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        k = candidate_ids.shape[-1]
        predecessor = torch.cat((anchor_token_ids[:, None, None].expand(-1, 1, k), candidate_ids[:, :-1]), 1)
        gain = hidden_states[..., 0][:, :, None, None]
        return unary_logits[:, :, None] + gain * self.transition[predecessor[:, :, :, None], candidate_ids[:, :, None]]


def batch(units=64, slots=16, k=16, vocab=200, seed=3):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(units, slots, vocab, generator=generator, dtype=torch.float64) * 2.0
    unary, ids = logits.topk(k, -1)
    tokens = torch.randint(0, vocab, (units, slots), generator=generator)
    likely = ids[..., 0]
    labels = torch.where(torch.rand(units, slots, generator=generator) < 0.8, likely, tokens)
    predecessors = torch.cat((tokens[:, :1], labels[:, :-1]), 1)
    supervised = torch.ones(units, slots, dtype=torch.bool)
    supervised[:, 0] = False
    supervised[: units // 4, slots // 2:] = False            # some blocks run out of supervised text
    hidden = torch.rand(units, slots, 4, generator=generator, dtype=torch.float64)
    return dict(candidate_ids=ids, unary_logits=unary.clone().requires_grad_(), hidden_states=hidden,
                labels=labels, predecessors=predecessors, supervised=supervised,
                tail=tree.candidate_tail(logits, ids))


def served_tail(logits, k):
    """The tail as `ax_lattice` writes it: partition and candidate sum of one top-k call."""
    partition = torch.logsumexp(logits.float(), -1)
    inside = torch.logsumexp(logits.float().topk(k, -1).values, -1)
    return partition + torch.log1p(-torch.exp(inside - partition).clamp(max=1.0 - 1e-6))


@requires_torch
class Tail(unittest.TestCase):
    def test_is_the_served_formula_and_stays_finite_when_the_candidates_hold_all_the_mass(self):
        generator = torch.Generator().manual_seed(2)
        logits = torch.randn(40, 15, 300, generator=generator) * 3.0
        logits[:10, :, :16] += 60.0                      # nothing measurable outside the candidates
        ids = logits.topk(16, -1).indices
        tail = tree.candidate_tail(logits, ids)
        self.assertTrue(torch.equal(tail, served_tail(logits, 16)))
        self.assertTrue(bool(torch.isfinite(tail).all()))
        rows = tree.served_rows(logits.gather(-1, ids)[:, :, None].expand(-1, -1, 16, -1), tail, 1.55)
        self.assertTrue(bool((rows.exp().sum(-1) <= 1.0 + 1e-5).all()))


@requires_torch
class Term(unittest.TestCase):
    def test_values_are_zero_off_the_reached_path_and_gradients_are_finite(self):
        inputs, selector = batch(), FakeSelector(200, seed=5)
        for surrogate in tree.SURROGATES:
            with self.subTest(surrogate=surrogate):
                inputs, selector = batch(), FakeSelector(200, seed=5)
                values, ratios = tree.tree_term(selector, **inputs, nodes=32, temperature=1.55,
                                                surrogate=surrogate)
                kept, blocks = ratios["accepted"]
                self.assertEqual(values.shape, inputs["labels"].shape)
                self.assertEqual(float(values[:, 0].abs().sum()), 0.0)
                self.assertEqual(float(values[~inputs["supervised"]].abs().sum()), 0.0)
                self.assertEqual(float(blocks), 64.0)
                self.assertGreater(float(kept), 0.0)
                reached, drafts = ratios["reached"]
                self.assertEqual(float(drafts), float(inputs["supervised"].sum()))
                self.assertEqual(int((values != 0).sum() > reached), 0)
                self.assertLessEqual(float(ratios["contested"][0]), float(reached))
                if surrogate == "count":
                    self.assertLessEqual(float(values.max()), 1.0)
                values.sum().backward()
                for tensor in (inputs["unary_logits"], selector.transition):
                    self.assertTrue(bool(torch.isfinite(tensor.grad).all()))
                    self.assertGreater(float(tensor.grad.abs().sum()), 0.0)

    def test_the_count_surrogate_is_the_kept_count_as_tau_goes_to_zero(self):
        inputs, selector = batch(units=200, seed=41), FakeSelector(200, seed=42)
        values, ratios = tree.tree_term(selector, **inputs, nodes=32, temperature=1.55, tau=1e-4)
        live = int(ratios["reached"][0]) - int(torch.isinf(self.thresholds(inputs, selector)).sum())
        # every live position scores 0 when kept and 1 when dropped; kept positions are a prefix
        dropped = float(values.detach().sum())
        self.assertAlmostEqual(dropped, round(dropped), places=3)
        self.assertEqual(round(dropped) + self.kept_live(inputs, selector), live)

    def thresholds(self, inputs, selector):
        rows, tidx, _, reached = self.rebuilt(inputs, selector)
        return tree.rival_thresholds(rows, tidx, 32)[reached]

    def kept_live(self, inputs, selector):
        rows, tidx, score, reached = self.rebuilt(inputs, selector)
        theta = tree.rival_thresholds(rows, tidx, 32)
        return int((reached & torch.isfinite(theta) & (score > theta)).sum())

    def rebuilt(self, inputs, selector):
        cand = inputs["candidate_ids"][:, 1:]
        lattice = selector.build_lattice(candidate_ids=cand, unary_logits=inputs["unary_logits"][:, 1:],
                                         hidden_states=inputs["hidden_states"][:, 1:],
                                         anchor_token_ids=inputs["predecessors"][:, 1])
        rows = tree.served_rows(lattice.detach(), inputs["tail"][:, 1:], 1.55)
        tidx = tree.target_index(cand, inputs["labels"][:, 1:], inputs["supervised"][:, 1:])
        return (rows, tidx, *tree.target_path(rows, tidx))

    def test_the_count_is_the_offline_replay_on_the_same_lattice(self):
        inputs, selector = batch(units=200, seed=11), FakeSelector(200, seed=12)
        kept = tree.tree_term(selector, **inputs, nodes=32, temperature=1.55)[1]["accepted"][0]
        cand = inputs["candidate_ids"][:, 1:]
        lattice = selector.build_lattice(candidate_ids=cand, unary_logits=inputs["unary_logits"][:, 1:],
                                         hidden_states=inputs["hidden_states"][:, 1:],
                                         anchor_token_ids=inputs["predecessors"][:, 1])
        rows = scorer.plugin_table(lattice.detach().float(), inputs["tail"][:, 1:].float(), 1.55)
        tidx = tree.target_index(cand, inputs["labels"][:, 1:], inputs["supervised"][:, 1:])
        self.assertEqual(float(kept), float(scorer.tree_accept(rows, tidx, 32).sum()))

    def test_descending_the_term_keeps_more_of_the_target_path(self):
        inputs = batch(units=128, seed=21)
        for surrogate in tree.SURROGATES:
            with self.subTest(surrogate=surrogate):
                selector = FakeSelector(200, seed=22)
                optimizer = torch.optim.SGD([selector.transition], lr=0.5)
                history = []
                for _ in range(40):
                    values, ratios = tree.tree_term(selector, **inputs, nodes=32, temperature=1.55,
                                                    surrogate=surrogate)
                    kept, blocks = ratios["accepted"]
                    history.append((float(values.sum().detach()), float(kept / blocks)))
                    optimizer.zero_grad()
                    values.sum().backward()
                    optimizer.step()
                self.assertLess(history[-1][0], history[0][0])
                self.assertGreater(history[-1][1], history[0][1])

    def test_free_rivals_reach_rows_the_target_did_not_follow(self):
        inputs, touched = batch(seed=31), {}
        for rivals in tree.RIVALS:
            selector = FakeSelector(200, seed=32)
            tree.tree_term(selector, **inputs, nodes=32, temperature=1.55, rivals=rivals)[0].sum().backward()
            self.assertTrue(bool(torch.isfinite(selector.transition.grad).all()))
            touched[rivals] = int((selector.transition.grad != 0).sum())
        self.assertGreater(touched["free"], touched["fixed"])
        self.assertLessEqual(touched["shared"], touched["fixed"])
        self.assertGreater(touched["shared"], 0)

    def test_refuses_a_supervised_anchor_slot(self):
        inputs = batch()
        inputs["supervised"][:, 0] = True
        with self.assertRaises(ValueError):
            tree.tree_term(FakeSelector(200, seed=1), **inputs, nodes=32, temperature=1.55)
        with self.assertRaises(ValueError):
            tree.tree_term(FakeSelector(200, seed=1), **batch(), nodes=32, temperature=1.55, surrogate="hinge")


if __name__ == "__main__":
    unittest.main()
