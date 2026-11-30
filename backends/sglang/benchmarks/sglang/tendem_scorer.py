#!/usr/bin/env python3
"""Fit a first-order path scorer for the DFlash2 lattice tree and price it offline.

Input: `AX_LATTICE_TRACE` recordings (see `simulate_lattice_tree.py`). Every recorded round holds the
drafter's lattice (top-k candidates per position and a k x k score table per position) and, through
the request's own greedy output, the target's continuation of that round's anchor.

The plugin builds its verification tree from child scores `logc[s][parent][child]`: a log-softmax of
each lattice row with the mass outside the top-k as one more entry, at one global temperature
(`ax_lattice.tree_scores`). This tool replaces that table with a fitted one of the same shape, so the
tree search and the verify kernels do not change, and reports accepted tokens per round on held-out
traces for the same node counts.

Scorers (all fitted on the `--fit` traces only):

* `base`       the plugin rule at temperature 1.0
* `temp`       the plugin rule at `--shipped-temp` (the launch default) and at the temperature that
               maximizes accepted tokens on the fitting traces (`temp*`)
* `depth`      one temperature and one tail bias per draft position, fitted by cross-entropy
* `mlp`        a small network over one lattice row and its position; `mlp+h` also reads the
               request's recent accept lengths. The last layer starts at zero, so an unfitted
               network scores exactly as `base`.

The fitting target is the row the target model actually followed: for each round, the rows along the
true continuation while it stays inside the candidates, labelled with the true candidate index or
"outside the top-k". Calibrated conditional probabilities make best-first selection by path
probability maximize the expected accepted length for any node budget.

Biases, as in the simulator: rounds are scored at the traced route's anchors, not at each policy's
own; rounds cut by the end of the output are dropped; this prices accepted tokens, not time.

    python benchmarks/sglang/tendem_scorer.py --fit FIT/trace-*/c*-*.jsonl \\
        --holdout HOLD/trace-*/c*-*.jsonl --out report.json --save scorer.pt
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

FAMILIES = ("code", "math", "chat")
NEG = float("-inf")


# --------------------------------------------------------------------------------------- traces

def load(paths):
    """Rounds with a lattice and a full-length continuation, as stacked tensors."""
    cand, lat, tail, truth, meta = [], [], [], [], []
    requests_seen = 0
    shape = None
    for path in paths:
        path = Path(path)
        family = next((f for f in FAMILIES if f in path.stem.split("-")), "all")
        lane = path.parent.name
        requests = {}
        with path.open() as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    requests.setdefault(row["rid"], []).append(row)
        for rows in requests.values():
            request = requests_seen
            requests_seen += 1
            committed, offsets = [], []
            for row in rows:
                offsets.append(len(committed))
                committed.extend(row["tokens"][:int(row["accept"]) + 1])
            history = []
            for index, (row, offset) in enumerate(zip(rows, offsets)):
                accept = int(row["accept"])
                if "cand" in row:
                    p, k = int(row["positions"]), int(row["top_k"])
                    if shape is None:
                        shape = (p, k)
                    if (p, k) != shape:
                        raise SystemExit(f"{path}: lattice {p}x{k} differs from {shape}")
                    target = committed[offset + 1:offset + 1 + p]
                    if len(target) == p:
                        cand.append(np.frombuffer(base64.b64decode(row["cand"]), "<i4").reshape(p, k))
                        lat.append(np.frombuffer(base64.b64decode(row["lat"]), "<f4").reshape(p, k, k))
                        tail.append(np.frombuffer(base64.b64decode(row["tail"]), "<f4"))
                        truth.append(target)
                        recent = history[-4:]
                        meta.append((request, FAMILIES.index(family) if family in FAMILIES else -1,
                                     int(row["bs"]), row["kind"] == "tree", lane,
                                     history[-1] / p if history else 0.0,
                                     sum(recent) / len(recent) / p if recent else 0.0,
                                     0.0 if history else 1.0, accept, int(row.get("width") or 0)))
                history.append(accept)
    if not cand:
        raise SystemExit("no scorable rounds in the traces")
    cand_t = torch.from_numpy(np.stack(cand).astype(np.int64))
    truth_t = torch.tensor(truth, dtype=torch.int64)
    hit = cand_t == truth_t[:, :, None]
    tidx = torch.where(hit.any(-1), hit.float().argmax(-1), torch.full_like(truth_t, -1))
    lanes = sorted({m[4] for m in meta})
    return {
        "lat": torch.from_numpy(np.stack(lat)), "tail": torch.from_numpy(np.stack(tail)), "tidx": tidx,
        "request": torch.tensor([m[0] for m in meta]), "family": torch.tensor([m[1] for m in meta]),
        "bs": torch.tensor([m[2] for m in meta]), "tree_round": torch.tensor([m[3] for m in meta]),
        "lane": torch.tensor([lanes.index(m[4]) for m in meta]), "lanes": lanes,
        "history": torch.tensor([m[5:8] for m in meta], dtype=torch.float32),
        "accept": torch.tensor([m[8] for m in meta]), "width": torch.tensor([m[9] for m in meta]),
    }


def oracle_accept(tidx, nodes):
    """Leading positions whose true token is a candidate, at most nodes - 1."""
    inside = (tidx >= 0).long().cumprod(1).sum(1)
    return inside.clamp(max=nodes - 1)


# ------------------------------------------------------------------------------------ tree search

def tree_accept(table, tidx, nodes):
    """Drafts accepted by the best-first tree of `nodes` rows built from child log-scores.

    `table` is (R, P, K, K): row 0 of position 0 scores the anchor's candidates, row p of position s
    the candidates after candidate p of position s - 1 (`ax_lattice.lattice_logc` before the split).
    The selection is `tree_ops.beam_tree` without its branch limit: the nodes - 1 best path scores,
    searched with a beam of max(nodes - 1, K) per position. Scores are log-probabilities, so every
    selected node's ancestors are selected and the accepted length is the number of selected nodes
    on the true path."""
    rounds, positions, k, _ = table.shape
    width = max(nodes - 1, k)
    device = table.device
    arange = torch.arange(k, device=device)
    pad = width - k
    score = torch.cat((table[:, 0, 0], torch.full((rounds, pad), NEG, device=device)), 1)
    cand = torch.cat((arange.expand(rounds, k), torch.zeros((rounds, pad), dtype=torch.long, device=device)), 1)
    true = torch.cat((arange[None] == tidx[:, :1], torch.zeros((rounds, pad), dtype=torch.bool, device=device)), 1)
    keys, trues = [score], [true]
    for s in range(1, positions):
        child = table[:, s].gather(1, cand[:, :, None].expand(-1, -1, k))
        child = score[:, :, None] + child
        child = torch.where(torch.isnan(child), torch.full_like(child, NEG), child)
        child_true = true[:, :, None] & (arange[None, None] == tidx[:, s, None, None])
        score, index = child.reshape(rounds, -1).topk(width)
        cand = index % k
        true = child_true.reshape(rounds, -1).gather(1, index)
        keys.append(score)
        trues.append(true)
    keys, trues = torch.cat(keys, 1), torch.cat(trues, 1)
    chosen = keys.topk(nodes - 1).indices
    return trues.gather(1, chosen).sum(1)


def chain_accept(table, tidx, width):
    """Drafts accepted by the greedy walk cut to `width` rows."""
    rounds, positions, k, _ = table.shape
    parent = torch.zeros(rounds, dtype=torch.long, device=table.device)
    alive = torch.ones(rounds, dtype=torch.bool, device=table.device)
    accepted = torch.zeros(rounds, dtype=torch.long, device=table.device)
    for s in range(min(positions, width - 1)):
        row = table[:, s].gather(1, parent[:, None, None].expand(-1, 1, k))[:, 0]
        parent = row.argmax(-1)
        alive &= parent == tidx[:, s]
        accepted += alive
    return accepted


# ----------------------------------------------------------------------------------------- scorers

def plugin_table(lat, tail, temp=1.0):
    """`ax_lattice.tree_scores` with the tail and without a branch penalty."""
    full = torch.cat((lat, tail[:, :, None, None].expand(*lat.shape[:3], 1)), -1) / temp
    return (full - full.logsumexp(-1, keepdim=True))[..., :-1]


class DepthScorer(torch.nn.Module):
    """One temperature and one tail bias per draft position."""

    def __init__(self, positions):
        super().__init__()
        self.log_temp = torch.nn.Parameter(torch.zeros(positions))
        self.tail_bias = torch.nn.Parameter(torch.zeros(positions))

    def forward(self, lat, tail, history=None):
        temp = self.log_temp.exp()[None, :, None, None]
        full = torch.cat((lat, (tail + self.tail_bias)[:, :, None, None].expand(*lat.shape[:3], 1)), -1) / temp
        return full.log_softmax(-1)


def row_features(lat, tail, history, use_history):
    """Features of every lattice row, (R, P, K, F). They depend on the round, the position and the
    parent candidate only, so the fitted scores keep the plugin's (position, parent, child) shape."""
    rounds, positions, k, _ = lat.shape
    full = torch.cat((lat, tail[:, :, None, None].expand(rounds, positions, k, 1)), -1)
    base = full.log_softmax(-1)
    prob = base.exp()
    entropy = -(prob * base).sum(-1, keepdim=True)
    top2 = base[..., :k].topk(2, -1).values
    margin = top2[..., :1] - top2[..., 1:]
    # how plausible the parent candidate was before conditioning on its own parent
    prior = torch.zeros(rounds, positions, k, 1, device=lat.device)
    if positions > 1:
        prior[:, 1, :, 0] = base[:, 0, 0, :k]
    if positions > 2:
        prior[:, 2:, :, 0] = base[:, 1:-1, :, :k].logsumexp(2) - math.log(k)
    # position context shared by all parents: mean row entropy and the running mean of the tail mass
    position_entropy = entropy.mean(2, keepdim=True).expand(-1, -1, k, -1)
    tail_mass = prob[..., k:].mean(2, keepdim=True)
    running_tail = (tail_mass.cumsum(1) / torch.arange(1, positions + 1, device=lat.device)[None, :, None, None])
    depth = torch.eye(positions, device=lat.device)[None, :, None, :].expand(rounds, -1, k, -1)
    parent = torch.eye(k, device=lat.device)[None, None].expand(rounds, positions, -1, -1).clone()
    parent[:, 0] = 0.0
    shifted = full - full.max(-1, keepdim=True).values
    parts = [shifted.clamp(min=-30.0) / 10.0, base.clamp(min=-30.0) / 10.0, entropy, margin / 10.0,
             prior.clamp(min=-30.0) / 10.0, position_entropy, running_tail.expand(-1, -1, k, -1), depth, parent]
    if use_history:
        parts.append(history[:, None, None, :].expand(-1, positions, k, -1))
    return torch.cat(parts, -1), base


class RowScorer(torch.nn.Module):
    """Residual on the plugin's row log-probabilities. Zero-initialized: unfitted it equals `base`."""

    def __init__(self, features, hidden=256, classes=17, use_history=False):
        super().__init__()
        self.use_history = use_history
        self.body = torch.nn.Sequential(torch.nn.Linear(features, hidden), torch.nn.SiLU(),
                                        torch.nn.Linear(hidden, hidden), torch.nn.SiLU())
        self.head = torch.nn.Linear(hidden, classes)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, lat, tail, history):
        features, base = row_features(lat, tail, history, self.use_history)
        return (base + self.head(self.body(features))).log_softmax(-1)


def feature_count(positions, k, use_history):
    return 2 * (k + 1) + 5 + positions + k + (3 if use_history else 0)


def truth_rows(data):
    """Index of every labelled row: (round, position, parent) and its class (true candidate or K)."""
    tidx = data["tidx"]
    rounds, positions = tidx.shape
    k = data["lat"].shape[-1]
    inside = (tidx >= 0).long().cumprod(1)
    reached = torch.cat((torch.ones(rounds, 1, dtype=torch.long), inside[:, :-1]), 1).bool()
    parent = torch.cat((torch.zeros(rounds, 1, dtype=torch.long), tidx[:, :-1].clamp(min=0)), 1)
    label = torch.where(tidx >= 0, tidx, torch.full_like(tidx, k))
    r, s = reached.nonzero(as_tuple=True)
    return r, s, parent[r, s], label[r, s]


def fit(model, fit_data, device, epochs, seed, batch=512, lr=2e-3, log=print, name=""):
    """Cross-entropy on the rows the target followed, with a request-level validation split."""
    generator = torch.Generator().manual_seed(seed)
    requests = fit_data["request"].unique()
    held = requests[torch.randperm(len(requests), generator=generator)[:max(1, len(requests) // 10)]]
    validation = torch.isin(fit_data["request"], held)
    rounds = torch.arange(len(validation))
    splits = {"fit": rounds[~validation], "validation": rounds[validation]}
    r, s, parent, label = truth_rows(fit_data)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(splits["fit"]) / batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps)
    # labelled rows grouped by round, so a batch of rounds evaluates the model once per round
    order = torch.argsort(r, stable=True)
    r, s, parent, label = r[order], s[order], parent[order], label[order]
    start = torch.searchsorted(r, torch.arange(len(validation)))
    stop = torch.searchsorted(r, torch.arange(len(validation)), right=True)

    def loss_of(indices):
        lat = fit_data["lat"][indices].to(device)
        tail = fit_data["tail"][indices].to(device)
        history = fit_data["history"][indices].to(device)
        logp = model(lat, tail, history)
        local = torch.cat([torch.full((int(stop[i] - start[i]),), j) for j, i in enumerate(indices.tolist())])
        rows = torch.cat([torch.arange(int(start[i]), int(stop[i])) for i in indices.tolist()])
        picked = logp[local.to(device), s[rows].to(device), parent[rows].to(device)]
        return torch.nn.functional.nll_loss(picked, label[rows].to(device), reduction="sum"), len(rows)

    def evaluate(indices):
        total, count = 0.0, 0
        with torch.no_grad():
            for chunk in indices.split(2048):
                loss, n = loss_of(chunk)
                total, count = total + float(loss), count + n
        return total / count

    best, best_state = math.inf, None
    for epoch in range(epochs):
        model.train()
        shuffled = splits["fit"][torch.randperm(len(splits["fit"]), generator=generator)]
        for chunk in shuffled.split(batch):
            loss, n = loss_of(chunk)
            optimizer.zero_grad(set_to_none=True)
            (loss / n).backward()
            optimizer.step()
            schedule.step()
        model.eval()
        value = evaluate(splits["validation"])
        if value < best:
            best, best_state = value, {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        log(f"{name} epoch {epoch + 1}/{epochs}: validation nll {value:.4f} (best {best:.4f})")
    model.load_state_dict(best_state)
    model.eval()
    return best


# ----------------------------------------------------------------------------------------- pricing

def accepts(data, table_fn, nodes_list, device, chunk=4096):
    """Accepted drafts per round for each node count, (len(nodes_list), R) on the CPU."""
    out = [[] for _ in nodes_list]
    with torch.no_grad():
        for begin in range(0, len(data["tidx"]), chunk):
            piece = slice(begin, begin + chunk)
            table = table_fn(data["lat"][piece].to(device), data["tail"][piece].to(device),
                             data["history"][piece].to(device))
            tidx = data["tidx"][piece].to(device)
            for i, nodes in enumerate(nodes_list):
                out[i].append(tree_accept(table, tidx, nodes).cpu())
    return torch.stack([torch.cat(rows) for rows in out])


def summarize(data, results, nodes_list, reference, resamples, seed):
    """Tokens per round by lane and family, and each scorer's ratio to `reference` with a request-level
    bootstrap interval (rounds of one request stay together)."""
    generator = torch.Generator().manual_seed(seed)
    report = {}
    groups = {}
    for lane_index, lane in enumerate(data["lanes"]):
        in_lane = data["lane"] == lane_index
        for bs in sorted(set(data["bs"][in_lane].tolist())):
            for family_index, family in list(enumerate(FAMILIES)) + [(None, "all")]:
                mask = in_lane & (data["bs"] == bs)
                if family_index is not None:
                    mask &= data["family"] == family_index
                if mask.any():
                    groups[f"{lane}/bs{bs}/{family}"] = mask
    for group, mask in groups.items():
        rounds = int(mask.sum())
        requests = data["request"][mask]
        unique, inverse = requests.unique(return_inverse=True)
        entry = {"rounds": rounds, "requests": len(unique), "scorers": {}}
        draws = torch.randint(len(unique), (resamples, len(unique)), generator=generator)
        weight = torch.zeros(resamples, len(unique)).scatter_add_(1, draws, torch.ones(resamples, len(unique)))
        per_request_rounds = torch.zeros(len(unique)).index_add_(0, inverse, torch.ones(rounds))
        for i, nodes in enumerate(nodes_list):
            base = results[reference][i][mask].float()
            base_request = torch.zeros(len(unique)).index_add_(0, inverse, base + 1.0)
            for name, values in results.items():
                value = values[i][mask].float()
                request_tokens = torch.zeros(len(unique)).index_add_(0, inverse, value + 1.0)
                ratio = (weight @ request_tokens) / (weight @ base_request)
                low, high = torch.quantile(ratio, torch.tensor([0.025, 0.975])).tolist()
                entry["scorers"].setdefault(name, {})[str(nodes)] = {
                    "tokens_per_round": float(request_tokens.sum() / per_request_rounds.sum()),
                    "vs_" + reference: float(request_tokens.sum() / base_request.sum()),
                    "ci95": [low, high]}
        report[group] = entry
    return report


def check_against_simulator(data_paths, data, device, limit=400):
    """The batched search must give the simulator's accept lengths for the plugin rule."""
    import simulate_lattice_tree as simulator
    requests = simulator.load_requests([Path(p) for p in data_paths])
    expected = {nodes: [] for nodes in (8, 16, 32)}
    for rows in requests.values():
        for row in rows:
            lattice = simulator.decode_lattice(row)
            if lattice is None:
                continue
            truth = row["continuation"][:lattice.positions]
            if len(truth) < lattice.positions:
                continue
            if len(expected[8]) >= limit:
                break
            for nodes in expected:
                expected[nodes].append(simulator.tree_accept(lattice, simulator.build_tree(lattice, nodes), truth))
    piece = slice(0, len(expected[8]))
    table = plugin_table(data["lat"][piece].to(device), data["tail"][piece].to(device))
    out = {}
    for nodes, values in expected.items():
        mine = tree_accept(table, data["tidx"][piece].to(device), nodes).cpu()
        theirs = torch.tensor(values)
        out[str(nodes)] = {"rounds": len(values), "different": int((mine != theirs).sum()),
                           "sum_batched": int(mine.sum()), "sum_simulator": int(theirs.sum())}
    return out


def sha256(paths):
    digest = hashlib.sha256()
    for path in sorted(str(p) for p in paths):
        digest.update(Path(path).name.encode())
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", nargs="+", type=Path, required=True)
    parser.add_argument("--holdout", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save", type=Path, help="write the fitted scorers' weights")
    parser.add_argument("--nodes", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--shipped-temp", type=float, default=1.55)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch", type=int, default=512, help="rounds per optimizer step")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--scope", required=True, help="device, target pack and what this does not show")
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    fit_data, holdout = load(args.fit), load(args.holdout)
    positions, k = fit_data["lat"].shape[1], fit_data["lat"].shape[-1]
    print(f"fit rounds {len(fit_data['tidx'])}, holdout rounds {len(holdout['tidx'])}, lattice {positions}x{k}")
    report = {"scope": args.scope, "nodes": args.nodes, "shipped_temp": args.shipped_temp,
              "fit": {"files": [str(p) for p in args.fit], "sha256": sha256(args.fit), "rounds": len(fit_data["tidx"]),
                      "requests": int(fit_data["request"].max()) + 1},
              "holdout": {"files": [str(p) for p in args.holdout], "sha256": sha256(args.holdout),
                          "rounds": len(holdout["tidx"]), "requests": int(holdout["request"].max()) + 1},
              "seed": args.seed, "epochs": args.epochs}
    if not args.skip_check:
        report["simulator_check"] = check_against_simulator(args.holdout, holdout, device)
        print("simulator check", report["simulator_check"])

    # temperature that maximizes accepted tokens on the fitting traces at the middle node count
    middle = args.nodes[len(args.nodes) // 2]
    grid = [1.0 + 0.05 * i for i in range(25)]
    sweep = {t: float(accepts(fit_data, lambda lat, tail, h, t=t: plugin_table(lat, tail, t), [middle], device)[0]
                      .float().mean()) for t in grid}
    best_temp = max(sweep, key=sweep.get)
    report["temperature_sweep"] = {"nodes": middle, "accepted_per_round": {f"{t:.2f}": v for t, v in sweep.items()},
                                   "best": best_temp}
    print(f"best temperature on the fitting traces at {middle} nodes: {best_temp:.2f}")

    models, losses = {}, {}
    models["depth"] = DepthScorer(positions)
    losses["depth"] = fit(models["depth"], fit_data, device, args.epochs, args.seed, args.batch, lr=2e-2, name="depth")
    for name, use_history in (("mlp", False), ("mlp+h", True)):
        models[name] = RowScorer(feature_count(positions, k, use_history), args.hidden, k + 1, use_history)
        losses[name] = fit(models[name], fit_data, device, args.epochs, args.seed, args.batch, name=name)
    report["validation_nll"] = losses
    report["depth_scorer"] = {"temperature": models["depth"].log_temp.exp().tolist(),
                              "tail_bias": models["depth"].tail_bias.tolist()}

    tables = {
        "base": lambda lat, tail, h: plugin_table(lat, tail, 1.0),
        "temp": lambda lat, tail, h: plugin_table(lat, tail, args.shipped_temp),
        "temp*": lambda lat, tail, h: plugin_table(lat, tail, best_temp),
        **{name: (lambda lat, tail, h, m=model: m(lat, tail, h)[..., :k]) for name, model in models.items()},
    }
    results = {name: accepts(holdout, table, args.nodes, device) for name, table in tables.items()}
    results["oracle"] = torch.stack([oracle_accept(holdout["tidx"], nodes) for nodes in args.nodes])
    report["holdout_groups"] = summarize(holdout, results, args.nodes, "temp", args.resamples, args.seed)
    with torch.no_grad():
        base = plugin_table(holdout["lat"][:4096].to(device), holdout["tail"][:4096].to(device))
        report["chain_check"] = {str(w): float(chain_accept(base, holdout["tidx"][:4096].to(device), w).float().mean() + 1)
                                 for w in (8, 16)}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    if args.save:
        torch.save({"positions": positions, "top_k": k, "hidden": args.hidden,
                    "state": {name: model.state_dict() for name, model in models.items()},
                    "fit_sha256": report["fit"]["sha256"]}, args.save)

    for group, entry in report["holdout_groups"].items():
        if not group.endswith("/all") and len(report["holdout_groups"]) > 12 and "/bs1/" not in group:
            continue
        print(f"\n{group}: {entry['rounds']} rounds, {entry['requests']} requests (tokens per round; ratio to temp)")
        print(f"{'scorer':<8}" + "".join(f"{'N=' + str(n):>22}" for n in args.nodes))
        for name, by_nodes in entry["scorers"].items():
            print(f"{name:<8}" + "".join(
                f"{by_nodes[str(n)]['tokens_per_round']:>9.3f} {by_nodes[str(n)]['vs_temp']:>6.3f}"
                f"{'' if name in ('temp', 'oracle') else ' [%.3f]' % by_nodes[str(n)]['ci95'][0]:>6}"
                for n in args.nodes))


if __name__ == "__main__":
    main()
