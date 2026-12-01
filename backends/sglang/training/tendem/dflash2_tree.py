"""Tree term for the DFlash2 selector: train the target's path into the tree that is served.

The lattice tree route scores a draft node by the sum of its rows' log-scores, each row a log-softmax
over its 16 candidates and the mass outside them at the launch temperature
(`ax_engine_sglang.ax_lattice.tree_scores`), and verifies the `nodes - 1` best drafts. SpecForge's
selector loss is a cross-entropy over the candidates of the row the target followed, at temperature
one and without the outside mass; rows after a wrong candidate are never trained and still compete
for the nodes.

This module rebuilds that tree from the training batch. The target's node at a draft position is in
the tree when its path score beats the rivals that would take its place: with `d` drafts on the
target's path, the node is kept when fewer than `nodes - d` nodes off that path score higher. The
number of the target's nodes that clear their threshold is the number of drafts the round accepts,
and the term is a smooth count of the ones that do not: `1 - sigmoid(margin / tau)` per position the
target's path reaches. Its gradient goes to the positions near their threshold and vanishes both
where the path is safely in the tree and where it is far out of it, which the cross-entropy still
trains. `surrogate="logistic"` keeps a full gradient on every losing position instead.

The rival at the threshold shares the target's path up to the row where it leaves it, and raising a
shared row moves both scores alike. `rivals` says how the threshold is differentiated. "shared" (the
default) lets its gradient reach the target's own rows only, so the shared rows cancel and the term
raises the target from the row where the rival leaves: the gradient of the margin with respect to the
rows the target followed. "fixed" holds the threshold constant and raises every row of the target's
path, as a cross-entropy would. "free" also lowers the rival's rows after it leaves, the full gradient
of the margin; that rival is one node and changes from step to step.

What the term does not do. A position after the target left the candidates has no value: nothing the
selector does can accept it. Only "free" reaches a row that follows a wrong candidate. The mass
outside the candidates is a constant here, so the unary head gets the exact gradient on its candidate
logits and none on the others.

`specforge-tree-loss.patch` copies this file to `specforge/algorithms/objectives/protocols/` and
calls `tree_term` from the DFlash2 objective. `test_dflash2_tree.py` checks the selection against
`tendem_scorer.tree_accept`, the offline replay of the served tree.
"""
import torch

NEG = float("-inf")


def candidate_tail(logits, candidate_ids):
    """Log mass of the unary head outside the candidates, as `ax_lattice` computes it when serving.

    Both sums are taken from the same logits, so rounding cannot put the candidates above the whole.

    Args:
        logits: [..., vocab] unary logits.
        candidate_ids: [..., K] the candidates.
    """
    logits = logits.float()
    partition = torch.logsumexp(logits, -1)
    inside = torch.logsumexp(logits.gather(-1, candidate_ids), -1)
    return partition + torch.log1p(-torch.exp(inside - partition).clamp(max=1.0 - 1e-6))


def served_rows(lattice, tail, temperature):
    """Child log-scores of the served tree: `ax_lattice.tree_scores` with the tail, no branch penalty.

    Args:
        lattice: [units, positions, K, K]; row `p` of a position scores the candidates that follow
            candidate `p` of the position before (every row of position 0 follows the anchor).
        tail: [units, positions] from `candidate_tail`.
    """
    scaled = lattice.float() / temperature
    outside = (tail.float() / temperature)[..., None, None].expand(*scaled.shape[:-1], 1)
    return scaled - torch.logsumexp(torch.cat((scaled, outside), -1), -1, keepdim=True)


def target_index(candidate_ids, labels, supervised):
    """Index of the target among each position's candidates, -1 when it is not one or unsupervised."""
    hit = candidate_ids == labels[..., None]
    index = torch.where(hit.any(-1), hit.long().argmax(-1), torch.full_like(labels, -1))
    return index.masked_fill(~supervised, -1)


def target_path(rows, tidx):
    """Path score of the target's node at every position, and the positions its path reaches.

    Returns:
        score: [units, positions], the sum of the target's row scores up to the position.
        reached: bool [units, positions], the target is a candidate at this and every earlier position.
    """
    reached = (tidx >= 0).long().cumprod(1).bool()
    step = rows[path_entries(tidx)]
    return step.masked_fill(~reached, 0.0).cumsum(1), reached


def path_entries(tidx):
    """Index of the target's entry in every position's rows: (unit, position, parent, child)."""
    units, positions = tidx.shape
    parent = torch.cat((torch.zeros_like(tidx[:, :1]), tidx[:, :-1]), 1).clamp(min=0)
    unit = torch.arange(units, device=tidx.device)[:, None].expand(-1, positions)
    position = torch.arange(positions, device=tidx.device)[None].expand(units, -1)
    return unit, position, parent, tidx.clamp(min=0)


RIVALS = ("shared", "fixed", "free")


def rival_rows(rows, tidx, reached, rivals):
    """The rows the thresholds are computed from, with the gradient `rivals` allows."""
    if rivals not in RIVALS:
        raise ValueError(f"rivals must be one of {RIVALS}")
    if rivals == "free":
        return rows
    if rivals == "fixed":
        return rows.detach()
    on_path = torch.zeros_like(rows, dtype=torch.bool)
    on_path[path_entries(tidx)] = reached
    return torch.where(on_path, rows, rows.detach())


def rival_thresholds(rows, tidx, nodes):
    """Score the target's node of each position must beat to be one of the tree's `nodes - 1` drafts.

    Position `p` (0-based) puts `p + 1` nodes on the target's path, so its node is kept when fewer
    than `nodes - 1 - p` nodes off the path score higher; the threshold is the score of the
    `(nodes - 1 - p)`-th best such rival, -inf when there are fewer rivals and +inf when the tree
    has no room at that depth. Rivals are searched with a beam of `max(nodes, K)` per position, which
    holds every rival that can rank among the first `nodes - 1`: path scores only fall with depth.
    Gradients follow the rows of the threshold rival; `rival_rows` chooses which of them carry one.
    A node that ties its threshold counts as dropped; the server's order among equal scores is not
    defined.
    """
    units, positions, k, _ = rows.shape
    width = max(nodes, k)
    device = rows.device
    arange = torch.arange(k, device=device)
    pad = width - k
    score = torch.cat((rows[:, 0, 0], rows.new_full((units, pad), NEG)), 1)
    cand = torch.cat((arange.expand(units, k), torch.zeros((units, pad), dtype=torch.long, device=device)), 1)
    true = torch.cat((arange[None] == tidx[:, :1], torch.zeros((units, pad), dtype=torch.bool, device=device)), 1)
    keys, trues = [score], [true]
    for position in range(1, positions):
        child = rows[:, position].gather(1, cand[:, :, None].expand(-1, -1, k))
        # a padded parent has no children: keep -inf out of the sum so no gradient is NaN
        child = torch.where(torch.isinf(score)[:, :, None], rows.new_full((), NEG), score[:, :, None] + child)
        child_true = true[:, :, None] & (arange[None, None] == tidx[:, position, None, None])
        score, index = child.reshape(units, -1).topk(width)
        cand = index % k
        true = child_true.reshape(units, -1).gather(1, index)
        keys.append(score)
        trues.append(true)
    keys, trues = torch.cat(keys, 1), torch.cat(trues, 1)
    drafts = nodes - 1
    best = keys.masked_fill(trues, NEG).topk(min(drafts, keys.shape[1])).values
    if best.shape[1] < drafts:
        best = torch.cat((best, best.new_full((units, drafts - best.shape[1]), NEG)), 1)
    rank = drafts - 1 - torch.arange(positions, device=device)
    theta = best[:, rank.clamp(min=0)]
    return theta.masked_fill((rank < 0)[None], float("inf"))


def kept_drafts(score, reached, theta):
    """Drafts of the target's path the tree keeps: its leading positions that clear their threshold."""
    return (reached & (score > theta)).long().cumprod(1).sum(1)


SURROGATES = ("count", "logistic")


def tree_term(selector, *, candidate_ids, unary_logits, hidden_states, labels, predecessors, supervised,
              tail, nodes, temperature, tau=1.0, margin=0.0, surrogate="count", rivals="shared"):
    """Per-position tree loss and what the rebuilt tree accepts, for a chunk of blocks.

    Every tensor is [units, slots, ...] in the block layout of the DFlash2 objective: slot 0 holds
    the anchor and is not predicted, slots 1.. are the draft positions the server reads.

    Args:
        selector: the draft model's `CandidateSelector`.
        candidate_ids, unary_logits: [units, slots, K] top-k of the unary head.
        hidden_states: [units, slots, hidden] draft states.
        labels, predecessors: [units, slots] target token and the token before it.
        supervised: bool [units, slots].
        tail: [units, slots] from `candidate_tail`, no gradient.
        nodes: nodes of the served tree, its root included.
        temperature: the route's score temperature.
        tau: width of the surrogate, in score units.
        margin: score by which the target's node should clear its threshold.
        surrogate: "count" for `1 - sigmoid`, bounded by one per position; "logistic" for
            `tau * softplus`, which grows with the distance below the threshold.
        rivals: which rows the threshold's gradient reaches, one of `RIVALS` (see the module text).

    Returns:
        values: [units, slots], zero where the target's path does not reach.
        ratios: (numerator, denominator) pairs. `accepted`: drafts the rebuilt tree accepts per block
            whose first draft is supervised. `reached`: supervised draft positions the target's path
            reaches. `contested`: reached positions within `tau` of their threshold.
    """
    if surrogate not in SURROGATES:
        raise ValueError(f"surrogate must be one of {SURROGATES}")
    if supervised[:, 0].any():
        raise ValueError("the tree term expects slot 0 to hold the anchor")
    cand, unary, hidden = candidate_ids[:, 1:], unary_logits[:, 1:], hidden_states[:, 1:]
    lattice = selector.build_lattice(candidate_ids=cand, unary_logits=unary, hidden_states=hidden,
                                     anchor_token_ids=predecessors[:, 1])
    rows = served_rows(lattice, tail[:, 1:].detach(), temperature)
    tidx = target_index(cand, labels[:, 1:], supervised[:, 1:])
    score, reached = target_path(rows, tidx)
    theta = rival_thresholds(rival_rows(rows, tidx, reached, rivals), tidx, nodes)
    # no rival contests the node where theta is -inf, no node fits where it is +inf: neither has a value
    live = reached & torch.isfinite(theta)
    gap = torch.where(live, score - theta - margin, torch.zeros_like(score)) / tau
    loss = torch.sigmoid(-gap) if surrogate == "count" else tau * torch.nn.functional.softplus(-gap)
    loss = torch.where(live, loss, torch.zeros_like(loss))
    with torch.no_grad():
        blocks, drafts = supervised[:, 1], supervised[:, 1:]
        count = lambda mask: mask.sum().float()  # noqa: E731
        ratios = {
            "accepted": (count(kept_drafts(score, reached, theta) * blocks), count(blocks)),
            "reached": (count(reached), count(drafts)),
            "contested": (count(live & (gap.abs() < 1)), count(reached)),
        }
    values = torch.cat((loss.new_zeros(loss.shape[0], 1), loss), 1)
    return values, ratios
