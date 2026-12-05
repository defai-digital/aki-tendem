"""Compare the v0.3.9 buffered route to a build with compact-buffered-tail.patch."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest
from compact_pair import validate
from compact_prepacked_study import DISK, DISK_WEIGHT
from native_pair import invoke, write


def cases():
    prompts = json.loads((HERE / "multilingual-holdout.json").read_bytes())["cases"]
    panel = []
    for index in (0, 1, 12, 18, 24, 30, 36, 42):
        tokens = prompts[index]["request"]["token_ids"]
        for cap in (1, 2, 3, 4, 32):
            panel.append((f"short-{cap}", {"token_ids": tokens, "max_new_tokens": cap}))
        # A synthetic long prefill on the same chat template for a two-token request.
        long_prompt = tokens[:14] + (tokens[14:-5] * 32)[:480] + tokens[-5:]
        panel.append(("long-2", {"token_ids": long_prompt, "max_new_tokens": 2}))
    # The Cantonese case stops naturally before cap 96 in the archived panel.
    panel.append(("natural", prompts[1]["request"]))
    return panel


def run(control, candidate, target, bundle, output):
    if digest(bundle / "mtp.safetensors") != DISK_WEIGHT:
        raise ValueError("expected the released prepacked MTP")
    output.mkdir(parents=True, exist_ok=False)
    panel = cases()
    requests = [r for _, r in panel]
    direct = invoke(control, target, ["direct"], requests, False)
    for row, req in zip(direct, requests, strict=True):
        validate(row, "direct", req["max_new_tokens"])
    if len(direct[-1]["token_ids"]) >= requests[-1]["max_new_tokens"]:
        raise ValueError("reference no longer stops naturally")
    # Re-prefill the canonical history so EOS can occur on the second token.
    before_eos = requests[-1]["token_ids"] + direct[-1]["token_ids"][:-1]
    boundary = {"token_ids": before_eos, "max_new_tokens": 2}
    first_eos = {
        "token_ids": before_eos + direct[-1]["token_ids"][-1:],
        "max_new_tokens": 2,
    }
    boundary_direct = invoke(control, target, ["direct"], [boundary, first_eos], False)
    if [r["token_ids"] for r in boundary_direct] != [direct[-1]["token_ids"][-1:], []]:
        raise ValueError("re-prefilled EOS boundary did not replay")
    panel.extend([("tail-eos", boundary), ("prefill-eos", first_eos)])
    direct.extend(boundary_direct)
    write(output / "direct.json", direct)
    write(output / "requests.json", panel)
    totals = {}
    counters = []
    for launch, (name, binary) in enumerate(
        [
            ("control", control),
            ("candidate", candidate),
            ("candidate", candidate),
            ("control", control),
        ]
    ):
        ordered = panel if launch < 2 else panel[::-1]
        warmup = panel[3][1]
        rows = invoke(
            binary, target, [DISK, bundle], [warmup, *[r for _, r in ordered]], True
        )[1:]
        if launch >= 2:
            rows.reverse()
        write(output / f"{launch}-{name}.json", rows)
        observed = []
        timings = {}
        for (group, req), row, ref in zip(panel, rows, direct, strict=True):
            validate(row, DISK, req["max_new_tokens"])
            if row["token_ids"] != ref["token_ids"]:
                raise ValueError(f"canonical token mismatch in {group}")
            stats = row["stats"]
            observed.append([stats[k] for k in ("rounds", "proposed", "accepted")])
            if name == "candidate" and req["max_new_tokens"] <= 2:
                rounds = int(bool(row["token_ids"]) and req["max_new_tokens"] == 2)
                if observed[-1] != [rounds, 0, 0] or stats["draft_us"] != 0:
                    raise ValueError(f"unexpected final-step work in {group}")
            timings[group] = timings.get(group, 0) + row["elapsed_ns"]
        if counters and observed != counters:
            raise ValueError("changed per-request verifier counts")
        counters = observed
        totals.setdefault(name, []).append(timings)
        print(launch, name, flush=True)
    write(
        output / "summary.json",
        {
            "binaries": {
                k: digest(v)
                for k, v in (("control", control), ("candidate", candidate))
            },
            "patch": digest(HERE / "compact-buffered-tail.patch"),
            "weight": DISK_WEIGHT,
            "requests": len(panel),
            "tokens_per_pass": sum(len(r["token_ids"]) for r in direct),
            "request_ns_by_group_and_pass": totals,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate", "target", "bundle", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
