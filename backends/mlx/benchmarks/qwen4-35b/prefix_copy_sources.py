"""Replay which portion of request history supplies useful target-only copy proposals."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE
from compact_prepacked_study import archived
from direct_features import EOS
from feature_prefix_copy import copy_candidate
from native_pair import write
from target_prefix_copy import schedule


def scoped_candidate(prompt, output, scope):
    if scope == "full":
        return copy_candidate(prompt + output)
    if scope == "generated":
        return copy_candidate(output)
    if scope != "prompt":
        raise ValueError("unknown copy source")
    # Query may straddle the boundary. Both the match and its successor must be in the prompt.
    history = prompt + output
    for width in range(min(4, len(history)), 0, -1):
        suffix = history[-width:]
        successors = [
            prompt[i + width]
            for i in range(len(prompt) - width)
            if prompt[i : i + width] == suffix
        ]
        if successors:
            return successors[-1], 2 * (width - 1) + int(len(set(successors)) == 1)
    return None, None


def run(archive, output):
    published = json.loads((HERE / "feature-prefix-copy-results.json").read_bytes())
    mask = published["policy"]["mask"]
    report = {}
    for folder in ("target-live", "workflows"):
        root = archive / folder
        sha = published[folder]["raw_sha256"]
        cases = archived(root / "plan.json", sha["plan.json"])
        files = [n for n in sha if n.endswith("-copy-only.json")]
        if len(files) != 2:
            raise ValueError("expected two target-only launches")
        batches = [archived(root / n, sha[n]) for n in files]
        for case, row, repeat in zip(cases, *batches, strict=True):
            req = case["request"]
            cap = req["max_new_tokens"]
            ids = row["token_ids"]
            if ids != repeat["token_ids"]:
                raise ValueError("repeated target stream differs")
            tokens = ids + ([EOS[0]] if len(ids) < cap else [])
            bucket = report.setdefault(case["panel"], {})
            for scope in ("full", "prompt", "generated"):
                trace = []
                for i, gold in enumerate(tokens[1:]):
                    token, bin_id = scoped_candidate(
                        req["token_ids"], tokens[: i + 1], scope
                    )
                    trace.append((gold, token, bin_id))
                stats = schedule(trace, mask, cap)
                if scope == "full" and any(
                    stats
                    != tuple(r["stats"][k] for k in ("rounds", "proposed", "accepted"))
                    for r in (row, repeat)
                ):
                    raise ValueError(
                        "unrestricted copy replay differs from live verification"
                    )
                bucket.setdefault(scope, []).append(
                    {
                        "id": case["id"],
                        **dict(
                            zip(("rounds", "proposed", "accepted"), stats, strict=True)
                        ),
                    }
                )
    write(output, {"mask": mask, "panels": report})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(**vars(p.parse_args()))
