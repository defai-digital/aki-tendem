#!/usr/bin/env python3
"""Bounds on what candidate coverage is worth, from lattice traces (no drafter is run).

    candidate_bounds.py BENCHMARKS_DIR NAME=TRACE_GLOB [NAME=TRACE_GLOB ...]     (BENCHMARKS_DIR holds tendem_scorer.py)

Per family: tokens per round as served (rebuilt tree), with an oracle selector over the same candidates, and with
the first missing target token put among the candidates: a floor (that token is accepted and the round ends there)
and a ceiling (an oracle selector carries on to the second missing token). The same floor for selection: the first
unselected candidate is accepted and the round ends there. Also the share of rounds per first missing position.
"""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, sys.argv[1])
import tendem_scorer as scorer

nodes, temp = 32, 1.55
out = {}
for spec in sys.argv[2:]:
    name, pattern = spec.split("=", 1)
    paths = sorted(Path(pattern).parent.glob(Path(pattern).name))
    data = scorer.load(paths)
    tidx = data["tidx"]; n, positions = tidx.shape
    accepted = scorer.accepts(data, lambda lat, tail, history: scorer.plugin_table(lat, tail, temp), [nodes], "cpu")[0]
    cap = min(positions, nodes - 1)
    inside = tidx >= 0
    oracle = inside.long().cumprod(1).sum(1).clamp(max=cap)
    misses = (~inside).long().cumsum(1)
    one_inj = (misses <= 1).long().cumprod(1).sum(1).clamp(max=cap)        # oracle selector, one free injection
    full = accepted >= positions
    failed = tidx.gather(1, accepted.clamp(max=positions - 1)[:, None])[:, 0]
    out_cand = ~full & (failed < 0); not_sel = ~full & (failed >= 0)
    fam = {}
    for index, family in enumerate((*scorer.FAMILIES, "all")):
        rows = torch.ones_like(full) if family == "all" else data["family"] == index
        c = int(rows.sum())
        if not c: continue
        m = lambda t: round(float(t[rows].float().mean()), 3)
        base = m(accepted) + 1
        fam[family] = {
            "rounds": c, "tokens_per_round": round(base, 3),
            "oracle_selector": round(m(oracle) + 1, 3),
            "inject_floor": round(m(accepted + out_cand.long()) + 1, 3),
            "select_floor": round(m(accepted + not_sel.long()) + 1, 3),
            "inject_then_oracle": round(m(one_inj) + 1, 3),
            "all_positions": cap + 1,
            "share_outside": m(out_cand), "share_not_selected": m(not_sel), "share_block": m(full),
            # where the round ended, by reason
            "mean_end_position_outside": round(float(accepted[rows & out_cand].float().mean()), 2),
            "mean_end_position_not_selected": round(float(accepted[rows & not_sel].float().mean()), 2),
        }
        print(name, family, fam[family], flush=True)
    out[name] = fam
print(json.dumps(out))
