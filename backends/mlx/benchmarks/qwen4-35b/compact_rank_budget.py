"""Bound saved verification rounds if a second or fourth draft token were free."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest
from compact_pair import EOS
from compact_prefix_attribution import replay
from compact_prepacked_study import archived
from native_pair import write


def oracle_rounds(anchors, cap, k):
    """A correct proposal advances by two; a rejection advances by one."""
    i = rounds = 0
    while i < len(anchors):
        _, target, _, rank, _ = anchors[i]
        hit = cap - i > 2 and target not in EOS and rank <= k
        rounds += 1
        i += 1 + int(hit)
    return rounds


def run(ranks, workflow, multilingual, output):
    provenance = json.loads((ranks / "summary.json").read_bytes())

    def inputs(folder, checks, name):
        return archived(folder / name, checks[name])

    wh = provenance["workflow_sha256"]
    mh = provenance["multilingual_sha256"]
    cases = inputs(workflow, wh, "plan.json")
    refs = inputs(workflow, wh, "00-direct.json")
    multi = inputs(multilingual, mh, "protocol.json")["plan"]
    multi_refs = inputs(multilingual, mh, "0-direct.json")
    for case, ref in zip(multi, multi_refs, strict=True):
        _, topic, lang = case["id"].split("-")
        if int(topic) == int(lang) % 4:
            cases.append(dict(case, panel="multilingual"))
            refs.append(ref)
    heads = {
        name: inputs(ranks, provenance["raw_sha256"], name + ".json")
        for name in ("packed", "full", "full_bf16")
    }
    by_case = []
    for case, ref, packed, full, bf16 in zip(cases, refs, *heads.values(), strict=True):
        cap = case["request"]["max_new_tokens"]
        budgets = {}
        for name, row in (("packed", packed), ("full", full), ("full_bf16", bf16)):
            expected = replay(row, ref["token_ids"], cap)[0]
            budgets[name] = {
                str(k): oracle_rounds(row["anchors"], cap, k) for k in (1, 2, 4)
            }
            if expected != budgets[name]["1"]:
                raise ValueError("top-one replay differs from native scheduling")
        by_case.append({"panel": case["panel"], "case": case["id"], "rounds": budgets})
    panels = {}
    for panel in sorted({r["panel"] for r in by_case}):
        subset = [r for r in by_case if r["panel"] == panel]
        panels[panel] = {
            name: {
                str(k): sum(r["rounds"][name][str(k)] for r in subset)
                for k in (1, 2, 4)
            }
            for name in heads
        }
    write(
        output,
        {
            "rank_summary_sha256": digest(ranks / "summary.json"),
            "panels": panels,
            "cases": by_case,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ranks", "workflow", "multilingual", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
