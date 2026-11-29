"""Measure within-prompt confidence and subsequent draft yield on a fixed-depth trace."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean


def auc(observations):
    # Mann-Whitney statistic, awarding half credit to tied scores.
    observations = sorted(observations)
    negatives = positives = 0
    wins = 0.0
    start = 0
    while start < len(observations):
        end = start + 1
        while end < len(observations) and observations[end][0] == observations[start][0]:
            end += 1
        hits = sum(hit for _, hit in observations[start:end])
        misses = end - start - hits
        wins += hits * (negatives + 0.5 * misses)
        positives += hits
        negatives += misses
        start = end
    return wins / (positives * negatives) if positives and negatives else None


def discriminate(observations):
    by_prompt = defaultdict(list)
    for prompt, margin, hit in observations:
        by_prompt[prompt].append((margin, hit))
    within = [score for rows in by_prompt.values() if (score := auc(rows)) is not None]
    return {
        "labeled": len(observations),
        "hits": sum(hit for _, _, hit in observations),
        "auc": auc([(margin, hit) for _, margin, hit in observations]),
        "within_prompt_auc": mean(within) if within else None,
        "prompts_with_both_classes": len(within),
    }


def analyze(profile, control):
    if len(profile) != len(control) or len({r["id"] for r in profile}) != len(profile):
        raise ValueError("unpaired or duplicate requests")
    counts = defaultdict(int)
    observations = defaultdict(list)
    future_yield = []
    extra_by_margin = []
    for sample, reference in zip(profile, control, strict=True):
        for key in ["id", "tokens", "finish_reason", "step_count", "checkpoint_replayed_inputs"]:
            if sample[key] != reference[key]:
                raise ValueError(f"{sample['id']} changed {key} relative to the uninstrumented control")
        for key in ["draft_tokens", "accepted_tokens", "decode_steps"]:
            if sample["performance"]["mtp"][key] != reference["performance"]["mtp"][key]:
                raise ValueError(f"{sample['id']} changed {key} with instrumentation")
        prev = None
        for r in sample["draft_position_trace"]:
            learned, published = r["learned"], r["published"]
            accepted = r["accepted"]
            if not (len(published) == accepted + 1 and learned and len(r["scores"]) == 2 * len(learned)
                    and r["remaining"] >= len(learned) + 1):
                raise ValueError("invalid verified window")
            if prev and (r["offset"] != prev["offset"] + len(prev["published"])
                         or r["remaining"] != prev["remaining"] - len(prev["published"])):
                raise ValueError("non-contiguous draft trace")
            prev = r
            margins = [abs(a-b) for a, b in zip(r["scores"][::2], r["scores"][1::2], strict=True)]
            if not all(math.isfinite(m) for m in margins):
                raise ValueError("non-finite draft score")
            n = min(accepted, len(learned))
            if learned[:n] != published[:n]:
                raise ValueError("accepted prefix differs from published output")
            for j in range(len(learned)):
                counts[j] += 1
            for j, (token, choice) in enumerate(zip(learned, published)):
                if token in r["terminal"] or choice in r["terminal"]:
                    break
                if j == accepted and token == choice:
                    # The verifier ended its round at a matching correction.
                    # Further target support beyond the published prefix is unknown.
                    counts["matching_correction"] += 1
                    break
                observations[j].append((sample["id"], margins[j], j < accepted))
                if j == accepted:
                    break
            # This prospective decision uses only the *first* score. Include
            # first misses with zero subsequent yield, regardless of deeper labels.
            if len(learned) == 4 and not any(t in r["terminal"] for t in learned + published):
                extra = max(0, n - 1)
                future_yield.append((sample["id"], margins[0], extra >= 2))
                extra_by_margin.append((margins[0], extra))
    quartiles = []
    ordered = sorted(extra_by_margin, key=lambda pair: pair[0])
    for i in range(4):
        rows = ordered[len(ordered)*i//4:len(ordered)*(i+1)//4]
        if rows:
            quartiles.append({"rounds": len(rows), "min_margin": rows[0][0],
                              "max_margin": rows[-1][0], "mean_additional_accepted": mean(v for _, v in rows)})
    return {
        "requests": len(profile),
        "positions": [{"position": j+1, "proposed": counts[j], **discriminate(observations[j])}
                      for j in sorted(k for k in counts if isinstance(k, int))],
        "matching_uncredited_corrections": counts["matching_correction"],
        "first_margin_forecasting_at_least_two_additional_accepts": discriminate(future_yield),
        "realized_additional_accepts_by_first_margin_quartile": quartiles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    def load(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    print(json.dumps(analyze(load(args.profile), load(args.control)), indent=2))
