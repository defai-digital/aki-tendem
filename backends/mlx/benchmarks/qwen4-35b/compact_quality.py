"""Score every held-out HumanEval and GSM8K output from the compact readout study."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import HERE, INDEX, digest
from compact_mtp_bench import PANELS
from compact_pair import checked, plan, stream_digest
from native_pair import write


def grade(directory, target, humaneval, gsm8k, image):
    from tokenizers import Tokenizer

    protocol = json.loads((directory / "protocol.json").read_bytes())
    summary = json.loads((directory / "summary.json").read_bytes())
    rows = plan()
    if (
        protocol["plan"] != rows
        or protocol["target_index"] != INDEX
        or digest(directory / "protocol.json") != summary["protocol_sha256"]
    ):
        raise ValueError("quality inputs differ from timing inputs")
    dataset = "ranked-head-holdout"
    indices = [i for i, c in enumerate(rows) if c["panel"] == dataset]
    tokenizer = target / "tokenizer.json"
    if (
        digest(tokenizer)
        != json.loads((HERE / (dataset + ".json")).read_bytes())["tokenizer_sha256"]
    ):
        raise ValueError("unrecognized tokenizer")
    decode = Tokenizer.from_file(str(tokenizer)).decode
    unique = {}
    by_arm = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "panel.json"
        for i, arm in enumerate(protocol["order"]):
            src = directory / f"{i}-{arm}.json"
            if digest(src) != summary["raw_sha256"][src.name]:
                raise ValueError("changed request results")
            batch = json.loads(src.read_bytes())
            checked(batch, arm, rows)
            cases = [
                {
                    "id": rows[j]["id"],
                    "domain": rows[j]["domain"],
                    "token_ids": batch[j]["token_ids"],
                }
                for j in indices
            ]
            key = stream_digest([c["token_ids"] for c in cases])
            if key not in unique:
                write(
                    path,
                    {
                        "target_index_sha256": INDEX,
                        "plan_sha256": PANELS[dataset],
                        "engine_sha256": protocol["engine"],
                        "cases": cases,
                    },
                )
                proc = subprocess.run(
                    [
                        sys.executable,
                        HERE / "projection_quality.py",
                        "--target",
                        target,
                        "--humaneval",
                        humaneval,
                        "--gsm8k",
                        gsm8k,
                        "--image",
                        image,
                        "--direct",
                        path,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                results = json.loads(proc.stdout)["cases"]["direct"]
                # Two descriptive chat checks on prompts with explicit, verifiable requirements.
                text = {
                    c["id"]: decode(c["token_ids"]).strip()
                    for c in cases
                    if c["domain"] == "chat"
                }
                results["chat_checks"] = {
                    "train_description_two_complete_sentences": len(
                        re.findall(r"[.!?]+(?=\s|$)", text["1"])
                    )
                    == 2
                    and text["1"].endswith((".", "!", "?")),
                    "reservation_mentions_table_or_reservation_and_four": bool(
                        re.search(
                            r"\b(?:reservation|table)\b", text["3"], re.IGNORECASE
                        )
                        and re.search(r"\b(?:four|4)\b", text["3"], re.IGNORECASE)
                    ),
                }
                unique[key] = results
            by_arm.setdefault(arm, []).append(key)
    return {
        "panel": dataset,
        "output_cap": 32,
        "protocol_sha256": summary["protocol_sha256"],
        "image": image,
        "humaneval_sha256": digest(humaneval),
        "gsm8k_sha256": digest(gsm8k),
        "stream_by_launch": by_arm,
        "scores_by_stream": unique,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("directory", "target", "humaneval", "gsm8k"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--image", required=True)
    args = vars(p.parse_args())
    write(args["directory"] / "quality.json", grade(**args))
