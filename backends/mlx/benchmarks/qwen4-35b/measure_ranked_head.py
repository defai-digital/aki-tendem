"""Run live qualification and paired timing against stock and the untrained rank control."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import digest
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT, check_parent
from measure_context import rounds, run
from shortlist_results import summarize


def time_panel(
    engine, paired, target, student, references, plan, plan_path, work, report
):
    cases = plan["cases"]
    req = [c["request"] for c in cases]
    payload = [dict(req[0], max_new_tokens=24), *req]
    gold = run(work / "direct.jsonl", [engine, target], payload, timed=True)[1:]
    report["direct_tps"] = (
        sum(len(r["token_ids"]) for r in gold)
        * 1e9
        / sum(r["elapsed_ns"] for r in gold)
    )
    for name, ref in references.items():
        rows = run(work / f"{name}.jsonl", [paired, target, ref, student], payload)
        report[name] = summarize(cases, gold, rows)
        if report[name]["both_passes_match_direct"] != [len(cases)] * 2:
            raise ValueError("ranked outputs differ from direct")
    quality = {
        "plan_sha256": digest(plan_path),
        "target_index_sha256": plan["target_index_sha256"],
        "engine_sha256": digest(engine),
        "cases": [
            {"domain": c["domain"], "id": c["id"], "token_ids": r["token_ids"]}
            for c, r in zip(cases, gold, strict=True)
        ],
    }
    (work / "quality-input.json").write_text(json.dumps(quality))
    report["raw_sha256"] = {
        name: digest(work / f"{name}.jsonl") for name in ("direct", *references)
    }


def measure(
    engine, paired, target, parent, fit, output, confirmation=False, affine_student=None
):
    check_parent(parent)
    if output.exists():
        raise FileExistsError(output)
    bench = Path(__file__).parent
    plan_path = bench / (
        "ranked-head-confirmation.json" if confirmation else "ranked-head-holdout.json"
    )
    references = {"stock": parent, "matched": fit / "random"}
    plan = json.loads(plan_path.read_text())
    meta = json.loads((fit / "fit.json").read_text())
    for k, filename in (
        ("tokenizer_sha256", "tokenizer.json"),
        ("target_index_sha256", "model.safetensors.index.json"),
    ):
        if digest(target / filename) != plan[k]:
            raise ValueError("unexpected target")
    if affine_student is not None:
        expected = RELEASE_ARTIFACT
        for folder, cfg in (
            (affine_student, AFFINE_CONFIG),
            (fit / "student", expected["config"]),
        ):
            if (
                digest(folder / "model.safetensors") != expected["weights"]
                or digest(folder / "config.json") != cfg
            ):
                raise ValueError("unexpected affine comparison checkpoint")
        with TemporaryDirectory(dir=output.parent) as temp:
            work = Path(temp) / "panel"
            work.mkdir()
            report = {
                "plan_sha256": digest(plan_path),
                "engines": {"direct": digest(engine), "paired": digest(paired)},
            }
            time_panel(
                engine,
                paired,
                target,
                affine_student,
                {"stock": parent, "bf16": fit / "student"},
                plan,
                plan_path,
                work,
                report,
            )
            (work / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            work.rename(output)
        return
    for name in ("student", "random"):
        for key, filename in (
            ("weights", "model.safetensors"),
            ("config", "config.json"),
        ):
            if digest(fit / name / filename) != meta["artifacts"][name][key]:
                raise ValueError("unexpected ranked model")
    student = fit / "student"
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "panel"
        work.mkdir()
        validation = {}
        for group, filename in (
            ("ordinary", "mlp-calibration.json"),
            ("multilingual", "mlp-multilingual-calibration.json"),
        ):
            req = json.loads((bench / filename).read_text())["validation"]
            gold = run(work / f"{group}-direct.jsonl", [engine, target], req)
            baseline = run(
                work / f"{group}-stock.jsonl",
                [engine, target, "--dflash2", parent],
                req,
            )
            learned = run(
                work / f"{group}-student.jsonl",
                [engine, target, "--dflash2", student],
                req,
            )
            validation[group] = [rounds(baseline, gold), rounds(learned, gold)]
        report = {
            "validation": validation,
            "plan_sha256": digest(plan_path),
            "engines": {"direct": digest(engine), "paired": digest(paired)},
        }
        if all(right * 100 <= left * 102 for left, right in validation.values()):
            time_panel(
                engine,
                paired,
                target,
                student,
                references,
                plan,
                plan_path,
                work,
                report,
            )
        (work / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        work.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "paired", "target", "parent", "fit", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument(
        "--confirmation",
        action="store_true",
        help="use the separate 24-prompt confirmation panel",
    )
    parser.add_argument(
        "--affine-student",
        type=Path,
        help="time the reconstructed affine8 model against stock and its same-basis BF16 readout",
    )
    measure(**vars(parser.parse_args()))
