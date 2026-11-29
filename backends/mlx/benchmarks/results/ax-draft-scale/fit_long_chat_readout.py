"""Exchange unobserved shortlist rows for target continuations from longer conversations."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from fit_fitted_candidate_bias import records


def split_topics(prompts):
    by_language = defaultdict(set)
    for name in prompts:
        prefix, language, topic, _ = name.rsplit("-", 3)
        if prefix != "long-fit":
            raise ValueError(f"unexpected long training ID {name}")
        by_language[language].add(topic)
    dev = set()
    for language, topics in by_language.items():
        if len(topics) < 2:
            raise ValueError("need disjoint fit and development topics in each language")
        ordered = sorted(topics, key=lambda t: hashlib.sha256(f"{language}/{t}".encode()).digest())
        dev.add((language, ordered[0]))
    return dev


def fit(parent, protected, prompts, teacher):
    if prompts.keys() != teacher.keys():
        raise ValueError("training prompts and target continuations must cover the same IDs")
    base = dict(zip(parent["tokens"], parent["bias"], strict=True))
    core = set(protected["tokens"])
    if (
        parent["tokens"] != sorted(base)
        or not core <= base.keys()
        or not {248044, 248046} <= core
        or any(base[t] != b for t, b in zip(protected["tokens"], protected["bias"], strict=True))
    ):
        raise ValueError("expected a sorted parent readout retaining the coding head")
    dev_topics = split_topics(prompts)
    observations = {"fit": defaultdict(Counter), "development": defaultdict(Counter)}
    used = set()
    for name, sample in teacher.items():
        _, lang, topic, _ = name.rsplit("-", 3)
        split = "development" if (lang, topic) in dev_topics else "fit"
        tokens = sample["tokens"]
        if not tokens or any(not isinstance(t, int) or not 0 <= t < 248320 for t in tokens):
            raise ValueError(f"invalid target continuation {name}")
        observations[split][lang].update(tokens)
        if split == "fit":
            used.update(prompts[name]["input_ids"])
    freq = sum(observations["fit"].values(), Counter())
    new = sorted(freq.keys() - base.keys(), key=lambda t: (-freq[t], t))
    drop = sorted(
        (t for t in base.keys() - core - freq.keys() - used if base[t] == 0), reverse=True
    )
    # Preserve the full coding vocabulary and never evict an observed fit token.
    limits = sorted({min(n, len(new), len(drop)) for n in (0, 128, 512, len(new))})
    trials = []
    for n in limits:
        vocab = (base.keys() - set(drop[:n])) | set(new[:n])
        dev_hits = {
            lang: sum(v for t, v in counts.items() if t in vocab)
            for lang, counts in observations["development"].items()
        }
        trials.append({"replaced": n, "development_hits": dev_hits})
    best = max(trials, key=lambda r: sum(r["development_hits"].values()))
    n = best["replaced"]
    tokens = sorted((base.keys() - set(drop[:n])) | set(new[:n]))
    head = dict(schema=parent["schema"], tokens=tokens, bias=[base.get(t, 0.0) for t in tokens])
    report = dict(
        selected=n,
        trials=trials,
        development_topics=sorted(dev_topics),
        positions={
            split: {lang: sum(counts.values()) for lang, counts in parts.items()}
            for split, parts in observations.items()
        },
    )
    return head, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "protected", "prompts", "teacher", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    head, report = fit(
        json.loads(args.parent.read_text()),
        json.loads(args.protected.read_text()),
        records(args.prompts),
        records(args.teacher),
    )
    report["sources_sha256"] = {
        name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
        for name in ("parent", "protected", "prompts", "teacher")
    }
    args.output.mkdir(exist_ok=False, parents=True)
    if report["selected"]:
        (args.output / "readout.json").write_text(json.dumps(head, separators=(",", ":")) + "\n")
    (args.output / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
