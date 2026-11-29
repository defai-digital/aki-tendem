"""Measure additional published tokens from a single sibling on matched fixed-chain windows."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def screen(rows):
    totals = defaultdict(lambda: defaultdict(int))
    for sample in rows:
        if sample["arm"] != "profile":
            continue
        for window in sample["draft_position_trace"]:
            chain = window["learned"]
            published = window["published"]
            accept = window["accepted"]
            # History-copy proposals and terminal/cap truncation can alter the
            # normal one-bonus-token rule. Report only comparable full windows.
            if (len(chain) != 4 or window["remaining"] < 6 or accept > 4
                    or len(published) != accept + 1 or window["rechecked"]
                    or set(window["terminal"]).intersection(chain + published)):
                continue
            if chain[:accept] != published[:accept]:
                raise ValueError("accepted prefix disagrees with verifier")
            if accept < len(chain) and chain[accept] == published[accept]:
                continue
            rivals = []
            gaps = []
            for i, token in enumerate(chain):
                ids = window["rival_ids"][8*i:8*i+8]
                scores = window["rival_scores"][8*i:8*i+8]
                if len(set(ids)) != 8 or scores[ids.index(token)] != max(scores):
                    raise ValueError("invalid shortlist or primary winner")
                other = min((j for j in range(8) if ids[j] != token),
                            key=lambda j: (-scores[j], ids[j]))
                rivals.append(ids[other])
                gaps.append(max(scores) - scores[other])
            # Every policy that places a sibling knows only the draft's scores.
            # Oracle placement is a separate upper bound for this rival set.
            for retained in (3, 4):
                fixed = list(range(retained))
                uncertain = min(fixed, key=lambda j: (gaps[j], j))
                policies = {f"fixed_{j+1}": j for j in fixed}
                policies["smallest_margin"] = uncertain
                policies["oracle_upper_bound"] = accept if accept < retained else None
                for policy, pos in policies.items():
                    sibling_hit = (pos is not None and pos == accept
                                   and rivals[pos] not in window["terminal"]
                                   and rivals[pos] == published[pos])
                    # At a verified sibling, the correction was already known.
                    # Only the next prediction, from that sibling's own row,
                    # contributes one additional token.
                    lost = max(0, accept - retained)
                    for domain in ["all", sample["domain"]]:
                        agg = totals[retained, policy, domain]
                        agg["windows"] += 1
                        agg["original_published"] += accept + 1
                        agg["sibling_bonus_tokens"] += int(sibling_hit)
                        agg["lost_primary_tokens"] += lost
                        agg["net_published_delta"] += int(sibling_hit) - lost
    return {f"{depth}+sibling": {
        policy: {d: dict(totals[depth, policy, d]) for n, p, d in sorted(totals) if n == depth and p == policy}
        for policy in sorted({p for n, p, d in totals if n == depth})
    } for depth in (3, 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with gzip.open(args.trace, "rt") as stream:
        print(json.dumps(screen(map(json.loads, stream)), indent=2))
