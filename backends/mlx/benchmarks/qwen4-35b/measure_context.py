"""Select the context rank on validation rounds and time the frozen dense BF16 comparison."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import CONFIG, PARENT, digest
from distill_context import RANKS
from shortlist_results import jsonl, summarize


def run(output, command, requests, *, timed=False):
    with output.open("x") as records:
        subprocess.run(
            command,
            input=json.dumps(requests),
            stdout=records,
            text=True,
            check=True,
            env=dict(os.environ, AX_TENDEM_TIMED="1") if timed else os.environ,
        )
    return jsonl(output)


def rounds(answers, direct):
    if any(
        a["token_ids"] != d["token_ids"] for a, d in zip(answers, direct, strict=True)
    ):
        raise ValueError("validation output differs from direct")
    return sum(a["dflash2"]["rounds"] for a in answers)


def select_rank(groups, ranks=RANKS):
    return next(
        (
            r
            for r in ranks
            if all(g[r] * 100 <= g["stock"] * 102 for g in groups.values())
        ),
        None,
    )


def passes_offline(baseline, candidate):
    for name in ("ordinary", "multilingual"):
        new = candidate[name]["1024"]
        old = baseline[name]["1024"]
        if new["energy_percentiles"][0] < 0.96 or any(
            new[key]["relative_mse"] >= old[key]["relative_mse"]
            for key in ("key", "value")
        ):
            return False
    return True


def measure(
    engine,
    paired,
    target,
    parent,
    fit,
    output,
    pca_diagnostics=None,
    candidate_diagnostics=None,
):
    bench = Path(__file__).parent
    if output.exists():
        raise FileExistsError(output)
    if (
        digest(parent / "model.safetensors") != PARENT
        or digest(parent / "config.json") != CONFIG
    ):
        raise ValueError("unexpected stock drafter")
    meta = json.loads((fit / "fit.json").read_text())
    output_aware = meta.get("basis") == "kv-aware"
    ranks = (1024,) if output_aware else RANKS
    if output_aware:
        if not pca_diagnostics or not candidate_diagnostics:
            raise ValueError(
                "supply both offline diagnostic reports for the output-aware study"
            )
        if not passes_offline(
            json.loads(pca_diagnostics.read_text()),
            json.loads(candidate_diagnostics.read_text()),
        ):
            raise ValueError("output-aware model failed the frozen offline gate")
    plan_path = bench / (
        "context-replication.json" if output_aware else "context-holdout.json"
    )
    plan = json.loads(plan_path.read_text())
    if (
        digest(target / "model.safetensors.index.json") != plan["target_index_sha256"]
        or digest(target / "tokenizer.json") != plan["tokenizer_sha256"]
    ):
        raise ValueError("unexpected target or tokenizer")
    groups = {}
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "panel"
        work.mkdir()
        for group, name in (
            ("ordinary", "mlp-calibration.json"),
            ("multilingual", "mlp-multilingual-calibration.json"),
        ):
            requests = json.loads((bench / name).read_text())["validation"]
            direct = run(work / f"{group}-direct.jsonl", [engine, target], requests)
            stock = run(
                work / f"{group}-stock.jsonl",
                [engine, target, "--dflash2", parent],
                requests,
            )
            groups[group] = {"stock": rounds(stock, direct)}
            for rank in ranks:
                model = fit / str(rank)
                if (
                    digest(model / "model.safetensors")
                    != meta["ranks"][str(rank)]["weights"]
                    or digest(model / "config.json")
                    != meta["ranks"][str(rank)]["config"]
                ):
                    raise ValueError(f"unexpected rank-{rank} artifact")
                answers = run(
                    work / f"{group}-{rank}.jsonl",
                    [engine, target, "--dflash2", model],
                    requests,
                )
                groups[group][rank] = rounds(answers, direct)
        selected = select_rank(groups, ranks)
        report = {
            "groups": groups,
            "selected_rank": selected,
            "plan_sha256": digest(plan_path),
            "paired_engine_sha256": digest(paired),
            "direct_engine_sha256": digest(engine),
        }
        if selected is not None:
            cases = plan["cases"]
            requests = [c["request"] for c in cases]
            payload = [dict(requests[0], max_new_tokens=24), *requests]
            direct = run(work / "direct.jsonl", [engine, target], payload, timed=True)[
                1:
            ]
            paired_rows = run(
                work / "crossed.jsonl",
                [paired, target, parent, fit / str(selected)],
                payload,
            )
            report["timing"] = summarize(cases, direct, paired_rows)
            if report["timing"]["both_passes_match_direct"] != [len(cases)] * 2:
                raise ValueError("timed outputs differ from direct")
            report["direct_tps"] = sum(len(x["token_ids"]) for x in direct) / (
                sum(x["elapsed_ns"] for x in direct) * 1e-9
            )
            quality = {
                "plan_sha256": digest(plan_path),
                "target_index_sha256": plan["target_index_sha256"],
                "engine_sha256": digest(engine),
                "cases": [
                    {"id": c["id"], "domain": c["domain"], "token_ids": r["token_ids"]}
                    for c, r in zip(cases, direct, strict=True)
                ],
            }
            (work / "quality-input.json").write_text(json.dumps(quality))
        (work / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "paired", "target", "parent", "fit", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--pca-diagnostics", type=Path)
    p.add_argument("--candidate-diagnostics", type=Path)
    measure(**vars(p.parse_args()))
