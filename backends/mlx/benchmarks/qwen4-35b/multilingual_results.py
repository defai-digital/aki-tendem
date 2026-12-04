"""Summarize the multilingual vocabulary comparisons, accounting for translated topics."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from calibrate import digest
from shortlist_results import jsonl, summarize


def topic_sensitivity(observations):
    topics = {}
    languages = {}
    for case in observations:
        _, topic, _ = case["id"].split("-")
        language = case["domain"]
        if topic in languages.setdefault(language, set()):
            raise ValueError("duplicate topic within a language")
        languages[language].add(topic)
        tokens = case["tokens"]
        elapsed = np.array(case["ns_by_pass_then_lane"]).mean(axis=0) / 1e9
        topics.setdefault(topic, []).append([*tokens, *elapsed])
    if (
        len(topics) != 4
        or len(languages) != 12
        or any(observed != topics.keys() for observed in languages.values())
    ):
        raise ValueError("expected four complete topics in each of twelve languages")
    names = sorted(topics)
    totals = np.array([np.sum(topics[k], axis=0) for k in names])

    def change(indices):
        a, b, t_a, t_b = totals[indices].sum(axis=-2).T
        return 100 * ((b / t_b) / (a / t_a) - 1)

    resamples = np.array(list(itertools.product(range(4), repeat=4)))
    return {
        "scope": "Four semantic prompts, each repeated across 12 response languages. Whole-topic resampling keeps all languages and both timing passes together. The interval is descriptive for this small set of topics.",
        "change_pct_per_topic": {
            name: float(change([i])) for i, name in enumerate(names)
        },
        "change_pct_omitting_topic": {
            name: float(change([j for j in range(4) if j != i]))
            for i, name in enumerate(names)
        },
        "topic_bootstrap_95_pct": np.percentile(
            change(resamples), [2.5, 97.5]
        ).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "direct", "paired"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    results = summarize(
        json.loads(args.plan.read_text())["cases"],
        jsonl(args.direct),
        jsonl(args.paired),
    )
    results["topic_sensitivity"] = topic_sensitivity(results["observations"])
    results["raw_sha256"] = {
        key: digest(getattr(args, key)) for key in ("plan", "direct", "paired")
    }
    print(json.dumps(results, indent=2))
