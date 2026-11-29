"""Fit compact-readout bias corrections from target-verified first-proposal rivals."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

TRACE = re.compile(
    r'prompt="?([0-9a-f]{64})"? offset=(\d+) anchor=(\d+) label=(\d+) '
    r"hit=(true|false) ids=(\[[^\]]*\]) scores=(\[[^\]]*\])"
)


def records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"duplicate IDs in {path}")
    return by_id


def load_examples(args, vocab, group_scores=None):
    prompts = records(args.prompts)
    generated = records(args.generated)
    teacher = records(args.teacher)
    if prompts.keys() != generated.keys() or not prompts.keys() <= teacher.keys():
        raise ValueError("training prompts, native outputs and teacher must cover the same IDs")
    positions = {}
    for name, row in prompts.items():
        ids = row["input_ids"]
        key = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
        target = teacher[name]["tokens"]
        actual = generated[name]["tokens"]
        stop = next(
            (i for i, (x, y) in enumerate(zip(actual, target, strict=False)) if x != y),
            min(len(actual), len(target)),
        )
        if key in positions:
            raise ValueError("duplicate training prompt tokens")
        positions[key] = (name, len(ids), actual, stop, generated[name]["finish_reason"])

    groups = sorted(
        {name.rsplit("-", 1)[0] for name in prompts},
        key=lambda x: hashlib.sha256(x.encode()).digest(),
    )
    if len(groups) < 2:
        raise ValueError("need two or more prompt groups")
    dev = set(groups[::4])
    parts = {"fit": [], "development": []}
    seen = {}
    used = set()
    skipped = 0
    for line in args.log.open():
        if "AX fitted first-proposal candidates" not in line:
            continue
        match = TRACE.search(line)
        if not match:
            raise ValueError("malformed first-proposal capture")
        key, offset, anchor, label, hit, ids, scores = match.groups()
        # Server warmup can also produce traces. Only the explicitly supplied
        # prompt hashes may contribute candidates or verification labels.
        if key not in positions:
            continue
        name, length, actual, stop, finish = positions[key]
        offset = int(offset)
        index = offset - length + 1
        # The harness repeats the first prompt for warmup. Count an identical
        # observation once and reject conflicting evidence for one position.
        identity = (key, offset)
        observation = (anchor, label, hit, ids, scores)
        if identity in seen:
            if seen[identity] != observation:
                raise ValueError(f"conflicting captures for {name} at {offset}")
            continue
        seen[identity] = observation
        # The HTTP generation result omits its EOS. The verifier may have
        # profiled exactly that terminal decision. Exclude it from the fit.
        if index == len(actual) and finish == "stop" and int(label) in (248044, 248046):
            if not actual or int(anchor) != actual[-1]:
                raise ValueError("misaligned terminal capture")
            continue
        if (
            not 0 < index < len(actual)
            or int(anchor) != actual[index - 1]
            or int(label) != actual[index]
        ):
            raise ValueError("trace and native continuation are not aligned")
        used.add(name)
        if index >= stop:
            skipped += 1
            continue
        rivals = json.loads(ids)
        logits = json.loads(scores)
        if (
            len(rivals) != 8
            or len(set(rivals)) != 8
            or len(logits) != 8
            or not np.isfinite(logits).all()
        ):
            raise ValueError("invalid captured candidate scores")
        # The serving argmax breaks ties by vocabulary row, and the compact IDs are sorted.
        order = np.argsort(rivals)
        candidates = [vocab[rivals[i]] for i in order]
        ordered = np.asarray(logits)[order]
        target = vocab.get(int(label), -1)
        base_hit = candidates[int(ordered.argmax())] == target
        # A verifier recheck can emit the correct draft token as a fallback
        # without retaining it in its accepted prefix.
        if hit == "true" and not base_hit:
            raise ValueError("captured scores disagree with the native first proposal")
        part = "development" if name.rsplit("-", 1)[0] in dev else "fit"
        sample = (candidates, ordered, target)
        if group_scores is not None:
            features = group_scores[identity]
            if features.shape[0] != len(rivals):
                raise ValueError("candidate features do not match captured rivals")
            sample += (features[order],)
        parts[part].append(sample)
    expected = {name for name, row in generated.items() if len(row["tokens"]) >= 2}
    if not all(parts.values()) or not expected <= used:
        raise ValueError("missing fit or development captures")
    arrays = {k: tuple(np.asarray(x) for x in zip(*v, strict=True)) for k, v in parts.items()}
    return arrays, sorted(dev), skipped


def fit_bias(samples, size, ridge):
    ids, logits, target = samples
    reachable = (ids == target[:, None]).any(axis=1)
    i, s, y = ids[reachable], logits[reachable], target[reachable]
    delta = np.zeros(size)
    counts = np.bincount(y, minlength=size)
    for _ in range(40):
        scores = s + delta[i]
        prob = np.exp(scores - scores.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        expected = np.bincount(i.ravel(), weights=prob.ravel(), minlength=size)
        curvature = np.bincount(i.ravel(), weights=(prob * (1 - prob)).ravel(), minlength=size)
        delta = np.clip(
            delta + 0.5 * (counts - expected - ridge * delta) / (curvature + ridge), -0.5, 0.5
        )
    return delta


def hits(samples, delta):
    ids, scores, target = samples
    choice = (scores + delta[ids]).argmax(axis=1)
    return int(np.sum(ids[np.arange(len(ids)), choice] == target))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("head", "prompts", "generated", "teacher", "log", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    head = json.loads(args.head.read_text())
    vocab = {k: i for i, k in enumerate(head["tokens"])}
    if len(vocab) != len(head["bias"]) or head["tokens"] != sorted(vocab):
        p.error("expected a sorted compact readout")
    samples, dev, skipped = load_examples(args, vocab)
    base = np.zeros(len(vocab))
    candidates = [(None, base)] + [
        (ridge, fit_bias(samples["fit"], len(vocab), ridge)) for ridge in (64, 16, 4)
    ]
    trials = [
        {k: hits(v, delta) for k, v in samples.items()} | {"ridge": ridge}
        for ridge, delta in candidates
    ]
    best = max(range(len(trials)), key=lambda i: trials[i]["development"])
    ridge, delta = candidates[best]
    head["bias"] = (np.asarray(head["bias"]) + delta).tolist()
    with args.output.open("x") as out:
        out.write(json.dumps(head, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            dict(
                selection=ridge,
                changed=int(np.count_nonzero(delta)),
                trials=trials,
                positions={k: len(v[2]) for k, v in samples.items()},
                excluded_after_divergence=skipped,
                development_groups=dev,
                source_head_sha256=hashlib.sha256(args.head.read_bytes()).hexdigest(),
                capture_sha256=hashlib.sha256(args.log.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
