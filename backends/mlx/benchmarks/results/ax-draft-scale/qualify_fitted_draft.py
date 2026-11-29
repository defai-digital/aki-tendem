"""Compare the AX fitted drafter with DFlash2 on one MLX host and one frozen workload."""

import argparse
import hashlib
import json
import platform
import random
import re
import subprocess
import sys
from pathlib import Path


def chip_generation(chip):
    match = re.fullmatch(r"Apple M([1-9]\d*)(?: (?:Pro|Max|Ultra))?", chip.strip())
    return int(match[1]) if match else None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(samples, reference):
    if [r["id"] for r in samples] != [r["id"] for r in reference]:
        raise ValueError("Missing or reordered comparison requests")
    if not samples:
        raise ValueError("Empty comparison workload")
    mismatches = []
    for row, direct in zip(samples, reference, strict=True):
        actual, expected = row["tokens"], direct["tokens"]
        if actual != expected or row["finish_reason"] != direct["finish_reason"]:
            position = next(
                (
                    i
                    for i, pair in enumerate(zip(actual, expected, strict=False))
                    if pair[0] != pair[1]
                ),
                min(len(actual), len(expected)),
            )
            mismatches.append({"id": row["id"], "first_difference": position})
    times = [r["performance"] for r in samples]
    return {
        "requests": len(samples),
        "exact": len(samples) - len(mismatches),
        "mismatches": mismatches,
        "decode_tok_s": sum(x["generation_token_count"] for x in times)
        * 1e6
        / sum(x["generation_time_us"] for x in times),
        **(
            {
                key: sum(r[key] for r in samples)
                for key in ("history_copy_proposed_tokens", "history_copy_accepted_tokens")
            }
            if "history_copy_proposed_tokens" in samples[0]
            else {}
        ),
        "service_tok_s": sum(len(r["tokens"]) for r in samples)
        * 1e6
        / sum(x["total_time_us"] for x in times),
    }


def paired_decode_interval(arms):
    """Resample prompts, keeping the two same-token ABBA pairs together."""
    if not arms["ax1"] or any(
        len(arms[k]) != len(arms["ax1"]) for k in ("ax2", "dflash1", "dflash2")
    ):
        raise ValueError("Incomplete paired repeats")
    times = []
    for a, b, c, d in zip(*(arms[k] for k in ("ax1", "ax2", "dflash1", "dflash2")), strict=True):
        if any(
            (r["id"], r["tokens"], r["finish_reason"]) != (a["id"], a["tokens"], a["finish_reason"])
            for r in (b, c, d)
        ):
            return None
        durations = [r["performance"]["generation_time_us"] for r in (a, b, c, d)]
        times.append((sum(durations[:2]), sum(durations[2:])))

    # With identical tokens within each paired prompt, token totals cancel.
    def ratio(pairs):
        return sum(t[1] for t in pairs) / sum(t[0] for t in pairs)

    rng = random.Random(541)
    draws = sorted(ratio(rng.choices(times, k=len(times))) for _ in range(2000))
    return {"pooled_ratio": ratio(times), "prompt_bootstrap_95pct": [draws[49], draws[1949]]}


def common_direct_comparison(arms):
    """Compare only prompts whose complete streams and stops match direct in every pass."""
    reference = arms["direct"]
    restricted = {k: [] for k in arms}
    for batch in zip(*arms.values(), strict=True):
        by_arm = dict(zip(arms, batch, strict=True))
        direct = by_arm["direct"]
        if any(r["id"] != direct["id"] for r in batch):
            raise ValueError("Misordered paired requests")
        if all(
            (r["tokens"], r["finish_reason"]) == (direct["tokens"], direct["finish_reason"])
            for r in batch
        ):
            for name, row in by_arm.items():
                restricted[name].append(row)
    return {
        "total_requests": len(reference),
        "ids": [r["id"] for r in restricted["direct"]],
        "paired_decode": paired_decode_interval(restricted) if restricted["direct"] else None,
    }


def run_arm(args, common, lane, arm, opts, prompt_ids, depth):
    cmd = common + [lane, *opts, "--output-dir", str(arm)]
    if lane == "adaptive":
        cmd += ["--drafter", str(args.dflash)]
    elif lane == "ax-draft":
        cmd += [
            "--drafter",
            str(args.ax_pair),
            "--ax-fitted-verifier-depth",
            str(depth),
            "--ax-fitted-mtp-block",
            str(args.student),
            "--ax-fitted-mtp-bits",
            str(args.bits),
            "--mtp-readout",
            str(args.readout),
            "--ax-draft-pipeline",
            "layer",
            "--ax-draft-singleton-submit",
        ]
        if args.indexed_q3:
            cmd.append("--ax-fitted-indexed-q3")
        if args.retrieval_head:
            cmd.extend(["--ax-fitted-retrieval-head", str(args.retrieval_head)])
        if args.history_tail:
            cmd.extend(["--ax-fitted-history-tail", args.history_tail])
        if args.overlap_recovery:
            cmd.append("--ax-fitted-overlap-recovery")
        if args.journal_gdn:
            cmd.append("--ax-fitted-journal-gdn")
        if args.journal_ffn:
            cmd.append("--ax-fitted-journal-ffn")
        if args.low_depth is not None:
            cmd.extend(["--ax-fitted-low-depth", str(args.low_depth)])
        if args.first_margin is not None:
            cmd.extend(["--ax-fitted-first-margin", str(args.first_margin)])
        if args.lead_acceptance:
            cmd.append("--ax-fitted-lead-acceptance")
        if args.native_bonus:
            cmd.extend(["--ax-fitted-native-bonus", args.native_bonus])
        if args.witness_singleton_tail is not None:
            cmd.extend(["--ax-fitted-witness-singleton-tail", str(args.witness_singleton_tail)])
        if args.witness_serial_layers is not None:
            cmd.extend(["--ax-fitted-witness-serial-layers", str(args.witness_serial_layers)])
        if args.bf16_bonus:
            cmd.append("--ax-fitted-bf16-bonus")
        if args.adjacent_margin:
            cmd.append("--ax-fitted-adjacent-margin")
        if args.keep_ties:
            cmd.append("--ax-fitted-keep-ties")
        if args.margin_rows:
            cmd.extend(["--ax-fitted-margin-rows", args.margin_rows])
        if args.margin is not None:
            cmd.extend(["--ax-fitted-margin", str(args.margin)])
        if args.argmax_only:
            cmd.append("--ax-fitted-argmax-only")
        if args.selective_pair:
            cmd.append("--ax-fitted-selective-pair")
        if args.submit:
            cmd.extend(["--ax-fitted-submit", args.submit])
        if args.row_qmv:
            cmd.append("--ax-fitted-row-qmv")
        if args.gdn_inputs:
            cmd.extend(["--ax-fitted-gdn-inputs", args.gdn_inputs])
        if args.serial_core:
            cmd.append("--ax-fitted-serial-core")
        if args.adaptive_width:
            cmd.extend(["--ax-fitted-adaptive-width", args.adaptive_width])
        if args.exact_window:
            cmd.append("--ax-fitted-exact-window")
        if args.replay:
            cmd += ["--ax-fitted-replay", args.replay]
        if args.grouped_replay:
            cmd.append("--ax-fitted-grouped-replay")
        if args.deferred_fold:
            cmd.append("--ax-fitted-deferred-fold")
    subprocess.run(cmd, check=True)
    results = rows(arm / f"{lane}.jsonl")
    if [r["id"] for r in results] != prompt_ids:
        raise ValueError(f"Incomplete {arm} run")
    if lane != "adaptive" and any(r["dflash2_proposed_tokens"] or r["dflash2_accepted_tokens"] for r in results):
        raise ValueError(f"Unexpected DFlash2 proposals on {lane} in {arm}")
    if lane != "direct":
        log = (arm / f"{lane}.log").read_text()
        markers = (
            ["DFlash2 drafter loaded"]
            if lane == "adaptive"
            else [
                "loaded AX fitted draft block",
                "quantized AX fitted draft projections",
                "loaded AX compact greedy MTP readout",
                "AX fitted draft uses causal target verification",
            ]
        )
        if lane == "ax-draft":
            markers.append(
                "arithmetic=Exact"
                if args.exact_window or args.selective_pair
                else "arithmetic=Throughput"
            )
            if args.history_tail:
                markers.extend(
                    ["history_tail=true", f"tail_policy=Some({args.history_tail.title()})"]
                )
            if args.retrieval_head:
                markers.append("loaded fitted compact Q3 retrieval head")
            if args.indexed_q3:
                markers.append("using indexed Q3 retrieval projection")
            if args.overlap_recovery:
                markers.append("overlap_recovery=true")
            if args.journal_ffn:
                markers.append("journal_ffn=true")
            if args.low_depth is not None:
                markers.append(f"low_depth={args.low_depth}")
            if args.first_margin is not None:
                markers.append("first_margin=Some(")
            if args.lead_acceptance:
                markers.append("lead_acceptance=true")
            if args.native_bonus:
                markers.append("native_bonus=true")
                if args.native_bonus == "boundary":
                    markers.append("native_boundary=true")
                if args.native_bonus in ("canonical", "boundary"):
                    markers.append("canonical_bonus=true")
            if args.witness_singleton_tail is not None:
                markers.append(f"witness_singleton_tail={args.witness_singleton_tail} ")
            if args.witness_serial_layers is not None:
                markers.append(f"witness_serial_layers=Some({args.witness_serial_layers}) ")
            if args.bf16_bonus:
                markers.append("bf16_bonus=true")
            if args.adjacent_margin:
                markers.append("adjacent_margin=true")
            if args.keep_ties:
                markers.append("keep_ties=true")
            if args.margin_rows:
                markers.append(f"margin_rows={args.margin_rows.title()}")
            if args.argmax_only:
                markers.append("argmax_only=true")
            if args.selective_pair:
                markers.append("selective_pair=true")
            if args.replay:
                markers.append(
                    {
                        "tail": "replay=UncertainTail",
                        "refresh": "replay=Refresh",
                        "retain": "replay=Retain",
                        "rescore": "replay=Rescore",
                        "guarded-rescore": "replay=GuardedRescore",
                        "checkpoint": "replay=Checkpoint ",
                        "checkpoint-direct": "replay=CheckpointDirect ",
                        "checkpoint-prefill": "replay=CheckpointPrefill ",
                        "checkpoint-recent": "replay=CheckpointRecent ",
                        "checkpoint-ties": "replay=CheckpointTies ",
                        "checkpoint-consensus": "replay=CheckpointConsensus ",
                        "checkpoint-prefill-vote": "replay=CheckpointPrefillVote ",
                        "checkpoint-prefill-witness": "replay=CheckpointPrefillWitness ",
                        "checkpoint-routed-consensus": "replay=CheckpointRoutedConsensus ",
                        "checkpoint-adaptive-depth": "replay=CheckpointAdaptiveDepth ",
                        "checkpoint-adaptive": "replay=CheckpointAdaptive ",
                        "checkpoint-veto": "replay=CheckpointVeto ",
                        "partial": "replay=Partial",
                    }[args.replay]
                )
            if args.submit:
                markers.extend(
                    [
                        f"submit_ids={str(args.submit in ('ids', 'both')).lower()}",
                        f"pair_fence={str(args.submit in ('pair', 'both')).lower()}",
                    ]
                )
            if args.row_qmv:
                markers.append("row_qmv=true")
            if args.gdn_inputs:
                markers.append(f"gdn_inputs=Some({args.gdn_inputs.title()})")
            if args.serial_core:
                markers.append("serial_core=true")
            if args.adaptive_width:
                markers.extend(
                    [
                        "adaptive_width=true",
                        {
                            "0-4": "width_range=Some(ZeroFour)",
                            "2-4": "width_range=Some(TwoFour)",
                            "1-4": "width_range=Some(OneFour)",
                            "3-7": "width_range=Some(ThreeSeven)",
                        }[args.adaptive_width],
                    ]
                )
            if args.grouped_replay:
                markers.append("grouped=true")
            if args.deferred_fold:
                markers.append("deferred_fold=true")
        if any(marker not in log for marker in markers):
            raise ValueError(f"Missing draft activation evidence in {arm}")
        if (
            lane == "ax-draft"
            and args.history_tail
            and any(
                "history_copy_proposed_tokens" not in r or "history_copy_accepted_tokens" not in r
                for r in results
            )
        ):
            raise ValueError(f"Missing fitted history counters in {arm}")
        if (
            lane == "ax-draft"
            and args.history_tail in ("history", "repeat")
            and not any(r.get("history_copy_proposed_tokens", 0) > 0 for r in results)
        ):
            raise ValueError(f"No fitted history candidates proposed in {arm}")
        if lane == "adaptive" and not any(r["dflash2_proposed_tokens"] > 0 for r in results):
            raise ValueError(f"DFlash2 emitted no proposals in {arm}")
        if not any(r["performance"].get("mtp", {}).get("draft_tokens", 0) > 0 for r in results):
            raise ValueError(f"No candidate tokens proposed in {arm}")
    return results


def choose_depth(trials):
    # Rank only depths that reproduce both complete calibration runs.
    eligible = {
        depth: min(r["decode_tok_s"] for r in runs)
        for depth, runs in trials.items()
        if len(runs) == 2 and all(r["exact"] == r["requests"] for r in runs)
    }
    if not eligible:
        raise ValueError("No candidate depth preserved every development stream twice")
    return max(eligible, key=eligible.get)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexed-q3", action="store_true", help="score retrieved Q3 rows with the indexed Metal kernel")
    parser.add_argument("--retrieval-head", type=Path, help="Optional fitted Q3 candidate retrieval sidecar")
    for name in ("server", "target", "dflash", "student", "readout", "ax_pair", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument(
        "--suite",
        nargs=3,
        action="append",
        required=True,
        metavar=("PROMPTS_JSONL", "TOKEN_CAP", "eos|fixed"),
    )
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument(
        "--adaptive-width",
        nargs="?",
        choices=("3-7", "1-4", "0-4", "2-4"),
        const="3-7",
        help="measure a pair of proposal depths using the per-request AX controller",
    )
    choose.add_argument("--depth", type=int, choices=range(1, 8))
    choose.add_argument(
        "--tune-prompts",
        type=Path,
        help="select a depth on disjoint greedy requests, capped at 192 tokens with EOS",
    )

    parser.add_argument(
        "--exact-window",
        action="store_true",
        help="use row-exact target arithmetic for AX verification",
    )
    parser.add_argument(
        "--replay",
        choices=(
            "tail",
            "partial",
            "refresh",
            "retain",
            "rescore",
            "guarded-rescore",
            "checkpoint",
            "checkpoint-direct",
            "checkpoint-prefill",
            "checkpoint-recent",
            "checkpoint-ties",
            "checkpoint-consensus",
            "checkpoint-adaptive",
            "checkpoint-adaptive-depth",
            "checkpoint-routed-consensus",
            "checkpoint-prefill-witness",
            "checkpoint-prefill-vote",
            "checkpoint-veto",
        ),
        help="choose how fitted verification recovers an uncertain output",
    )
    parser.add_argument("--bits", type=int, choices=(3, 4, 6, 8), default=4)
    parser.add_argument(
        "--grouped-replay",
        action="store_true",
        help="submit known singleton recovery inputs together",
    )
    parser.add_argument(
        "--deferred-fold",
        action="store_true",
        help="fold accepted draft KV together with the next anchor",
    )
    parser.add_argument("--gdn-inputs", choices=("wide", "singleton"), help="control the fitted GDN projections on short verification windows")
    parser.add_argument(
        "--serial-core", action="store_true", help="serialize only GDN state updates"
    )
    parser.add_argument(
        "--row-qmv", action="store_true", help="use the fitted wide-window MXFP4 reducer"
    )
    parser.add_argument("--submit", choices=("ids", "pair", "both"))
    parser.add_argument(
        "--selective-pair",
        action="store_true",
        help="use the selective MXFP4 verifier for a fixed depth of one",
    )
    parser.add_argument(
        "--history-tail",
        nargs="?",
        const="history",
        choices=("history", "repeat", "supported", "copy"),
        help="add history proposals in a fixed seven-token window or one supported extra slot",
    )
    parser.add_argument(
        "--argmax-only",
        action="store_true",
        help="use the target's greedy decision without an extra low-margin recheck",
    )
    parser.add_argument("--activation-dtype", choices=("float16", "bfloat16"), help="compare at this target precision and check against default-precision direct")
    parser.add_argument("--witness-singleton-tail", type=int, help="number of recent witness inputs to reconstruct using singleton arithmetic")
    parser.add_argument("--witness-serial-layers", type=int, help="run the first K witness layers with singleton arithmetic in eight-input chunks")
    parser.add_argument("--overlap-recovery", action="store_true", help="submit two journal chunks before waiting for reconstructed target state")
    parser.add_argument("--journal-gdn", action="store_true", help="group GDN input projections in canonical replay")
    parser.add_argument("--journal-ffn", action="store_true", help="batch the dense FFN across four committed journal inputs")
    parser.add_argument("--low-depth", type=int, choices=(1, 2, 3), help="learned positions to retain on low confidence")
    parser.add_argument("--first-margin", type=float, help="choose the learned proposal depth using the first draft score gap")
    parser.add_argument("--lead-acceptance", action="store_true", help="route on first-position learned acceptance across the first 24 nonempty rounds")
    parser.add_argument("--native-bonus", nargs="?", const="adjudicate", choices=("adjudicate", "canonical", "boundary"), help="use boundary for first rejected corrections after a nonempty prefix, or adjudicate adjacent FP16 and BF16 bonus scores")
    parser.add_argument("--bf16-bonus", action="store_true", help="replay reached BF16 bonuses with adjacent scores from the canonical checkpoint")
    parser.add_argument("--adjacent-margin", action="store_true", help="also check adjacent native target scores")
    parser.add_argument("--margin", type=float, help="fitted target top-two recheck threshold")
    parser.add_argument(
        "--cold-repeat",
        action="store_true",
        help=(
            "check direct, AX and DFlash2 again in fresh server processes with reversed request order "
            "and no benchmark warmup"
        ),
    )
    parser.add_argument(
        "--keep-ties", action="store_true", help="preserve the raw argmax on exact finite ties"
    )
    parser.add_argument("--margin-rows", choices=("anchor", "tail", "bonus"))
    parser.add_argument(
        "--tune-margins",
        type=float,
        nargs="+",
        help="jointly select an explicit threshold and depth on disjoint M5 calibration prompts",
    )
    args = parser.parse_args()
    if args.tune_margins is not None and (
        not args.tune_prompts
        or args.margin is not None
        or args.argmax_only
        or len(set(args.tune_margins)) != len(args.tune_margins)
        or any(not 0 <= m < float("inf") for m in args.tune_margins)
    ):
        parser.error(
            "--tune-margins needs distinct finite nonnegative thresholds and --tune-prompts "
            "without a fixed or disabled margin"
        )
    if args.witness_singleton_tail is not None and (args.replay not in ("checkpoint-prefill-witness", "checkpoint-prefill-vote") or not 0 <= args.witness_singleton_tail <= 64):
        parser.error("witness singleton tail requires a prefill witness and 0 to 64 inputs")
    if args.witness_serial_layers is not None and (args.replay not in ("checkpoint-prefill-witness", "checkpoint-prefill-vote") or args.witness_serial_layers < 0):
        parser.error("witness serial layers require a prefill witness and a nonnegative layer count")
    if args.overlap_recovery and not args.journal_ffn:
        parser.error("overlapped recovery requires journal FFN")
    if args.journal_gdn and not args.journal_ffn:
        parser.error("--journal-gdn requires --journal-ffn")
    if args.journal_ffn and (not args.grouped_replay or not (args.replay or "").startswith("checkpoint") or args.replay == "checkpoint-prefill"):
        parser.error("journal FFN requires grouped singleton history replay")
    if args.low_depth is not None and args.first_margin is None:
        parser.error("low depth requires a first proposal margin")
    if args.first_margin is not None and ((args.depth or 4) != 4 or args.adaptive_width or args.deferred_fold
            or args.tune_prompts or args.replay == "checkpoint-adaptive-depth" or not 0 <= args.first_margin < float("inf")):
        parser.error("first proposal margin needs a fixed maximum depth of four and a finite nonnegative threshold")
    if args.lead_acceptance and args.replay not in ("checkpoint-adaptive", "checkpoint-adaptive-depth", "checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote"):
        parser.error("lead acceptance needs an acceptance-routed verifier")
    if args.native_bonus and (args.bf16_bonus or args.replay not in ("checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote")):
        parser.error("native bonus requires one bonus policy and routed consensus or its prefill witness")
    if args.bf16_bonus and args.replay != "checkpoint-routed-consensus":
        parser.error("BF16 bonus verification requires checkpoint-routed-consensus")
    if args.adjacent_margin and args.argmax_only:
        parser.error("adjacent scores require margin verification")
    if args.replay in ("rescore", "guarded-rescore") and (
        args.argmax_only or args.grouped_replay or args.keep_ties
    ):
        parser.error("target tie rescoring needs reached ties and ungrouped margin verification")
    if args.replay in ("checkpoint", "checkpoint-direct", "checkpoint-prefill", "checkpoint-recent", "checkpoint-ties", "checkpoint-consensus", "checkpoint-adaptive", "checkpoint-adaptive-depth", "checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote", "checkpoint-veto") and args.argmax_only:
        parser.error("checkpoint replay requires margin verification")
    if args.replay == "checkpoint-adaptive-depth" and ((args.depth or 4) not in (2, 4) or args.adaptive_width):
        parser.error("acceptance-routed depth requires a maximum of 2 or 4")
    if args.replay == "retain" and (args.argmax_only or args.grouped_replay):
        parser.error("--replay retain requires margin rechecks without grouped prefix replay")
    if args.keep_ties and args.argmax_only:
        parser.error("--keep-ties requires margin rechecks")
    if args.margin_rows and args.argmax_only:
        parser.error("--margin-rows requires margin rechecks")
    if args.margin is not None and (args.argmax_only or not 0 <= args.margin < float("inf")):
        parser.error("--margin requires a finite nonnegative threshold with rechecks enabled")
    if args.history_tail and (args.depth not in range(1, 7) or args.selective_pair):
        parser.error("--history-tail requires a fixed width of one to six learned proposals")
    if args.selective_pair and (args.depth != 1 or args.row_qmv):
        parser.error("--selective-pair requires --depth 1 without --row-qmv")
    if args.exact_window and args.row_qmv:
        parser.error("--row-qmv is incompatible with --exact-window")
    if args.grouped_replay and not args.replay:
        parser.error("--grouped-replay requires --replay")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    gen = chip_generation(chip)
    bench = Path(__file__).with_name("compare_dflash2.py")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "chip": chip,
        "qualifying_hardware": gen is not None and gen >= 5,
        "macos": platform.mac_ver()[0],
        "activation_dtype": args.activation_dtype or "auto",
        "server_sha256": digest(args.server),
        "harness_sha256": digest(bench),
        "qualifier_sha256": digest(Path(__file__)),
        "student_weights_sha256": digest(args.student / "ax-draft.safetensors"),
        "dflash_config_sha256": digest(args.dflash / "config.json"),
        "dflash_weights_sha256": digest(args.dflash / "model.safetensors"),
        "target_manifest_sha256": digest(args.target / "axquant_manifest.json"),
        "readout_sha256": digest(args.readout),
        "indexed_q3": args.indexed_q3,
        "retrieval_sha256": digest(args.retrieval_head / "retrieval.safetensors") if args.retrieval_head else None,
        "student": json.loads((args.student / "ax-draft.json").read_text()),
        "depth": args.depth,
        "bits": args.bits,
        "ax_replay": args.replay,
        "ax_adaptive_width": args.adaptive_width,
        "ax_submit": args.submit,
        "ax_history_tail": args.history_tail,
        "ax_argmax_only": args.argmax_only,
        "ax_margin": args.margin,
        "ax_witness_singleton_tail": args.witness_singleton_tail,
        "ax_witness_serial_layers": args.witness_serial_layers,
        "ax_overlap_recovery": args.overlap_recovery,
        "ax_journal_gdn": args.journal_gdn,
        "ax_journal_ffn": args.journal_ffn,
        "ax_low_depth": args.low_depth,
        "ax_first_margin": args.first_margin,
        "ax_lead_acceptance": args.lead_acceptance,
        "ax_native_bonus": args.native_bonus,
        "ax_bf16_bonus": args.bf16_bonus,
        "ax_adjacent_margin": args.adjacent_margin,
        "ax_margin_rows": args.margin_rows,
        "ax_keep_ties": args.keep_ties,
        "ax_selective_pair": args.selective_pair,
        "ax_gdn_inputs": args.gdn_inputs,
        "ax_serial_core": args.serial_core,
        "ax_row_qmv": args.row_qmv,
        "ax_grouped_replay": args.grouped_replay,
        "ax_deferred_fold": args.deferred_fold,
        "ax_window_arithmetic": "exact"
        if args.exact_window or args.selective_pair
        else "throughput",
        "suites": [],
    }
    common = [
        sys.executable,
        str(bench),
        "--server",
        str(args.server),
        "--target",
        str(args.target),
    ]
    native_common = common
    if args.activation_dtype:
        common = [*common, "--activation-dtype", args.activation_dtype]
    depth = (
        {"3-7": 7, "1-4": 4, "0-4": 4, "2-4": 4}[args.adaptive_width]
        if args.adaptive_width
        else (args.depth or 4)
    )
    if args.tune_prompts:
        if not metadata["qualifying_hardware"]:
            parser.error("M5 or later is required to select a deployment depth")
        tune = rows(args.tune_prompts)
        tune_ids = [r["id"] for r in tune]
        tune_tokens = {tuple(r["input_ids"]) for r in tune}
        if not tune_ids or len(set(tune_ids)) != len(tune_ids) or len(tune_tokens) != len(tune_ids):
            parser.error("expected unique development prompts")
        for suite, _, _ in args.suite:
            for r in rows(Path(suite)):
                if r["id"] in tune_ids or tuple(r["input_ids"]) in tune_tokens:
                    parser.error("tuning and qualification prompts overlap")
        opts = ["--prompts", str(args.tune_prompts), "--output-tokens", "192", "--respect-eos"]
        reference = run_arm(args, common, "direct", out / "tune-direct", opts, tune_ids, depth)
        # One proposal reaches the two-row verifier. Five and seven reach
        # the six/eight-row NAX paths on supporting hardware.
        depths = (2, 4) if args.replay == "checkpoint-adaptive-depth" else range(1, 8)
        margins = args.tune_margins or [args.margin]
        settings = [(d, m) for d in depths for m in margins]
        trials = {setting: [] for setting in settings}
        for i, (d, m) in enumerate((*settings, *reversed(settings))):
            trial_args = argparse.Namespace(**{**vars(args), "margin": m})
            candidate = run_arm(
                trial_args, common, "ax-draft", out / f"tune-{i}-{d}", opts, tune_ids, d
            )
            trials[(d, m)].append(summarize(candidate, reference))
        calibration = {"prompts_sha256": digest(args.tune_prompts)}
        if args.tune_margins:
            calibration["settings"] = [
                {"depth": d, "margin": m, "trials": runs} for (d, m), runs in trials.items()
            ]
        else:
            calibration["trials"] = {d: runs for (d, _), runs in trials.items()}
        metadata["depth_calibration"] = calibration
        (out / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
        depth, args.margin = choose_depth(trials)
        metadata["ax_margin"] = args.margin
    metadata["depth"] = depth
    for i, (file, cap, policy) in enumerate(args.suite):
        prompts = Path(file)
        frozen = rows(prompts)
        prompt_ids = [r["id"] for r in frozen]
        if (
            not prompt_ids
            or len(set(prompt_ids)) != len(prompt_ids)
            or int(cap) <= 0
            or policy not in ("eos", "fixed")
        ):
            parser.error("expected unique request IDs, a positive cap and eos or fixed")
        opts = ["--prompts", str(prompts), "--output-tokens", cap]
        if policy == "eos":
            opts.append("--respect-eos")
        native = None
        if args.activation_dtype:
            native = run_arm(args, native_common, "direct", out / f"{i + 1}-native-direct", opts, prompt_ids, depth)
        stats = {}
        arms = {}
        for name, lane in (
            ("direct", "direct"),
            ("dflash1", "adaptive"),
            ("ax1", "ax-draft"),
            ("ax2", "ax-draft"),
            ("dflash2", "adaptive"),
        ):
            results = run_arm(args, common, lane, out / f"{i + 1}-{name}", opts, prompt_ids, depth)
            if name == "direct":
                reference = results
            arms[name] = results
            stats[name] = summarize(results, reference)
            if name == "ax1":
                log = (out / f"{i + 1}-{name}" / "ax-draft.log").read_text()
                report = re.search(r"AX fitted verification runtime runtime=(\{[^\n]+\})", log)
                if report:
                    runtime = json.loads(report[1])
                    if runtime != metadata.setdefault("fitted_verification_runtime", runtime):
                        raise ValueError("MLX verification runtime changed between suites")

            if lane == "adaptive":
                stats[name]["requests_with_dflash2_proposals"] = sum(
                    r["dflash2_proposed_tokens"] > 0 for r in results
                )
        exact = all(
            stats[a]["exact"] == len(reference) for a in ("ax1", "ax2", "dflash1", "dflash2")
        )
        native_parity = summarize(reference, native) if native is not None else None
        cold = {}
        if args.cold_repeat:
            reversed_path = out / f"{i + 1}-reversed.jsonl"
            reversed_path.write_text("".join(json.dumps(row) + "\n" for row in reversed(frozen)))
            reverse_ids = prompt_ids[::-1]
            cold_opts = ["--prompts", str(reversed_path), "--output-tokens", cap, "--skip-warmup"]
            if policy == "eos":
                cold_opts.append("--respect-eos")
            for lane in ("direct", "ax-draft", "adaptive"):
                result = run_arm(
                    args, common, lane, out / f"{i + 1}-cold-{lane}", cold_opts, reverse_ids, depth
                )
                cold[lane] = summarize(result, reference[::-1])
        ratios = [
            stats[a]["decode_tok_s"] / stats[d]["decode_tok_s"]
            for a, d in (("ax1", "dflash1"), ("ax2", "dflash2"))
        ]
        metadata["suites"].append(
            {
                "prompts_sha256": digest(prompts),
                "output_cap": int(cap),
                "eos_policy": policy,
                "arms": stats,
                "direct_vs_default_precision": native_parity,
                "decode_ratios": ratios,
                "paired_decode": paired_decode_interval(arms) if exact else None,
                "common_direct_streams": common_direct_comparison(arms),
                "cold_reversed": cold,
                "both_ax_runs_exact": all(
                    stats[a]["exact"] == len(reference) for a in ("ax1", "ax2")
                ),
                "ax_speed_and_parity_pass": metadata["qualifying_hardware"]
                and exact
                and (native_parity is None or native_parity["exact"] == len(reference))
                and all(x["exact"] == len(reference) for x in cold.values())
                and min(ratios) >= 1,
            }
        )
        (out / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                "chip": chip,
                "qualifying_hardware": metadata["qualifying_hardware"],
                "all_suites_pass": all(s["ax_speed_and_parity_pass"] for s in metadata["suites"]),
            }
        )
    )


if __name__ == "__main__":
    main()
