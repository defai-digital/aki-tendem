#!/usr/bin/env python3
"""Record native MLX serving timings and exact tokens for native decode routes."""

import argparse
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("lane", choices=("direct", "adaptive", "ax-draft", "target-mtp"))
parser.add_argument("--server", type=Path, required=True)
parser.add_argument("--target", type=Path, required=True)
parser.add_argument("--drafter", type=Path)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--only", nargs="+", metavar="PROMPT_ID")
parser.add_argument("--prompts", type=Path, help="alternate JSONL with id and input_ids")
parser.add_argument("--output-tokens", type=int, help="output budget for the alternate suite")
parser.add_argument("--skip-warmup", action="store_true", help="send the first measured request immediately after server readiness")
parser.add_argument("--activation-dtype", choices=("float16", "bfloat16"), help="override the Qwen target activation dtype for this process")
parser.add_argument("--respect-eos", action="store_true", help="end a request at a target EOS")
parser.add_argument("--dflash2-block", type=int, choices=range(4, 33), metavar="4..32", help="adaptive lane: tokens the drafter drafts a round (the anchor and block - 1 drafts)")
parser.add_argument("--dflash2-window", type=int, help="adaptive lane: pin the verify window to this many rows; a tree is verified only when the window is the block")
parser.add_argument("--dflash2-tree-rows", type=int, choices=(0, *range(4, 17)), metavar="0|4..16", help="adaptive lane: rows of the draft tree, 0 for the chain")
parser.add_argument("--dflash2-candidate-trace", type=Path, help="adaptive lane: write each draft's candidate table to this JSONL (input of scripts/simulate_dflash2_tree.py)")
parser.add_argument("--dflash2-trace-every-position", action="store_true", help="with the candidate trace: accept no draft, so a draft is recorded at every output position; the rates of such a run mean nothing")
parser.add_argument(
    "--direct-default-memory-prefix-budget", action="store_true",
    help="use the runner's default memory prefix-cache budget for a direct-reference control",
)
parser.add_argument(
    "--ax-draft-pipeline",
    help="set layer scheduling for the AX Draft lane (off, layer, or block:N)",
)
parser.add_argument(
    "--ax-draft-singleton-submit", action="store_true",
    help="apply the layer scheduling policy to AX Draft singleton forwards as well",
)
parser.add_argument(
    "--ax-draft-tail-recheck", action="store_true",
    help="retain the confident first row before rechecking an accepted pair's tail",
)
parser.add_argument(
    "--ax-draft-cpu-proposal", action="store_true",
    help="use the experimental Accelerate scorer for the v3 AX Draft lane",
)
parser.add_argument("--ax-draft-suffix-table", type=Path, help="load frozen AX Draft suffix counts")
parser.add_argument("--ax-draft-resident", type=Path, help="use a resident Qwen draft pack")
parser.add_argument("--ax-draft-resident-width", type=int, choices=range(1, 9))
parser.add_argument("--ax-draft-resident-policy", type=Path)
parser.add_argument("--ax-draft-resident-readout-bits", type=int, choices=(4, 6))
parser.add_argument(
    "--ax-draft-resident-copy", action="store_true", help="verify long copies from request history"
)
parser.add_argument(
    "--ax-draft-resident-prefix-recheck", action="store_true",
    help="retain preceding verified proposals when a later row needs a singleton recheck",
)
parser.add_argument(
    "--ax-draft-exact-copy-verify", action="store_true",
    help="use the Qwen exact arithmetic profile when verifying resident history copies",
)
parser.add_argument(
    "--ax-draft-resident-context-gate", type=Path,
    help="score the resident prefill's final hidden row when the prompt gate selects direct decode",
)
parser.add_argument("--ax-draft-resident-mtp-tail", action="store_true")
parser.add_argument("--ax-draft-resident-adapter", type=Path)
parser.add_argument(
    "--ax-draft-resident-gate", type=Path, help="choose resident or direct decode before prefill",
)
parser.add_argument(
    "--ax-draft-resident-shortlist", type=Path, help="token IDs for guesses after the first",
)
parser.add_argument(
    "--mtp-readout", type=Path, help="compact greedy draft vocabulary for target-mtp"
)
parser.add_argument(
    "--mtp-depth", type=int, choices=range(1, 8), help="recurrent proposal depth for target-mtp"
)
parser.add_argument(
    "--mtp-readout-gate", type=Path, help="use the fitted prompt gate with the compact MTP head"
)
parser.add_argument(
    "--resident-vocabulary", type=Path, help="compact candidate rows for the independent resident draft"
)
parser.add_argument(
    "--ax-draft-context-direct-decode", action="store_true",
    help="use the direct arithmetic scope during decode for newly context-admitted requests",
)
parser.add_argument("--ax-fitted-mtp-block", type=Path, help="directory with the fitted draft transformer and its binding manifest")
parser.add_argument("--ax-fitted-mtp-bits", choices=(3, 4, 6, 8), type=int)
parser.add_argument("--ax-fitted-verifier-depth", choices=range(8), type=int, help="zero runs the fitted route with singleton target steps only")
parser.add_argument("--ax-fitted-exact-window", action="store_true",
                    help="verify fitted proposals with the existing row-exact target profile")
parser.add_argument("--ax-fitted-audit", action="store_true",
                    help="compare each verified row against two teacher-forced singleton trajectories")
parser.add_argument("--ax-fitted-replay", choices=("tail", "partial", "refresh", "retain", "rescore", "guarded-rescore", "checkpoint", "checkpoint-direct", "checkpoint-prefill", "checkpoint-recent", "checkpoint-ties", "checkpoint-consensus", "checkpoint-adaptive", "checkpoint-adaptive-depth", "checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote", "checkpoint-veto"),
                    help="choose how fitted verification recovers an uncertain output")
parser.add_argument("--ax-fitted-grouped-replay", action="store_true",
                    help="submit known singleton inputs together when rebuilding an AX block")
parser.add_argument("--ax-fitted-deferred-fold", action="store_true",
                    help="compute accepted draft KV together with the next anchor proposal")
parser.add_argument("--ax-fitted-adaptive-width", nargs="?", choices=("3-7", "1-4", "0-4", "2-4"), const="3-7", help="select between the two fitted widths using observed emitted tokens per second")
parser.add_argument("--ax-fitted-gdn-inputs", choices=("wide", "singleton"), help="compare wide and singleton GDN projections with explicit normalization")
parser.add_argument("--ax-fitted-serial-core", action="store_true", help="isolate sequential GDN state updates while retaining wide target projections")
parser.add_argument("--ax-fitted-row-qmv", action="store_true", help="use singleton-style MXFP4 reductions in eligible wide target projections")
parser.add_argument("--ax-fitted-oracle", action="store_true", help="diagnostic only: generate proposals from an independent singleton target cache")
parser.add_argument("--ax-fitted-margin-rows", choices=("anchor", "tail", "bonus"), help="limit rechecks to the anchor, reached tail rows, or the bonus after full acceptance")
parser.add_argument("--ax-fitted-witness-singleton-tail", type=int, help="replay the last 0 to 64 witness-history inputs with singleton arithmetic")
parser.add_argument("--ax-fitted-witness-serial-layers", type=int, help="run the first K witness layers with singleton arithmetic in eight-input chunks")
parser.add_argument("--ax-fitted-lead-acceptance", action="store_true", help="route using the first learned proposal from each of 24 nonempty rounds")
parser.add_argument("--ax-fitted-native-bonus", nargs="?", const="adjudicate", choices=("adjudicate", "canonical", "boundary", "guarded-anchor"), help="guarded-anchor also checks first-row BF16 near-tie rejections against singleton decode; use boundary for first rejected corrections after a nonempty prefix, or adjudicate reached FP16 or BF16 bonuses whose native target scores are one positive step apart")
parser.add_argument("--ax-fitted-overlap-recovery", action="store_true", help="submit pairs of four-row history chunks on the same stream")
parser.add_argument("--ax-fitted-journal-stream-weights", action="store_true", help="reuse decoded MXFP4 weight quartets across four committed journal inputs")
parser.add_argument("--ax-fitted-journal-gdn", action="store_true", help="group only GDN input projections during four-row canonical replay")
parser.add_argument("--ax-fitted-journal-ffn", action="store_true", help="batch the dense FFN across four committed journal inputs")
parser.add_argument("--ax-fitted-bf16-bonus", action="store_true", help="reconstruct the canonical state for a fully accepted BF16 bonus with adjacent target scores")
parser.add_argument("--ax-fitted-adjacent-margin", action="store_true", help="recheck winners within one representable step of the runner-up in the native target logit dtype")
parser.add_argument("--ax-fitted-margin", type=float, help="recheck target rows whose top two logits differ by at most this value")
parser.add_argument("--ax-fitted-keep-ties", action="store_true", help="keep the verified argmax for an exact finite tie while rechecking small nonzero margins")
parser.add_argument("--ax-fitted-audit-tie-head", action="store_true", help="audit tied target vocabulary rows with float32 head dot products")
parser.add_argument("--ax-fitted-checkpoint-profile", action="store_true", help="record per-request journal replay counts and wall time")
parser.add_argument("--ax-fitted-profile-groups", action="store_true", help="also record candidate logit contributions from each 64-channel hidden group")
parser.add_argument("--ax-fitted-low-depth", type=int, choices=(1, 2, 3), help="learned positions to retain below the first-margin threshold")
parser.add_argument("--ax-fitted-first-margin", type=float, help="choose one or four learned proposals from the first compact score gap")
parser.add_argument("--ax-fitted-suffix-block", type=Path, help="load only the FFN projections for later learned proposals")
parser.add_argument("--ax-fitted-wide-positions", type=int, help="initial proposals using the primary fitted FFN")
parser.add_argument("--ax-fitted-suffix-readout", type=Path, help="use a separate compact vocabulary after the first learned proposal")
parser.add_argument("--ax-fitted-indexed-q3", action="store_true", help="score retrieved Q3 rows directly with an indexed Metal kernel")
parser.add_argument("--ax-fitted-retrieval-head", type=Path, help="retrieve compact Q3 candidates with a fitted PCA head")
parser.add_argument("--ax-fitted-readout-residual", type=Path, help="apply a trained hidden correction to draft readout only")
parser.add_argument("--ax-fitted-state-dir", type=Path, help="write paired draft and verifier hidden rows for offline fitting")
parser.add_argument("--ax-fitted-profile-rivals", action="store_true", help="save the eight real compact-vocabulary competitors alongside each position margin")
parser.add_argument("--ax-fitted-profile-margins", action="store_true", help="collect per-position score pairs from the actual learned proposals for untimed analysis")
parser.add_argument("--ax-fitted-profile-first", action="store_true", help="record first-position compact draft rivals and verified target labels for offline calibration")
parser.add_argument("--ax-fitted-trace-margins", action="store_true", help="log reached target pairs and published tokens per verification round")
parser.add_argument("--ax-fitted-history-tail", nargs="?", const="history", choices=("history", "repeat", "supported", "copy"), help="extend the learned prefix with repeated tokens, n-gram predictions, or a matching committed suffix")
parser.add_argument("--ax-fitted-selective-pair", action="store_true", help="run the depth-one fitted head through the existing selective MXFP4 target pair")
parser.add_argument("--ax-fitted-submit", choices=("ids", "pair", "both"), help="submit learned IDs early, fence both two-row commit outcomes, or combine them")
parser.add_argument("--ax-fitted-argmax-only", action="store_true", help="disable the fitted verifier margin recheck for a matched arithmetic control")
parser.add_argument("--ax-fitted-serial-prefix", "--ax-fitted-serial-gdn", type=int, choices=range(1,65),
                    help="evaluate the leading target layers one token at a time")
parser.add_argument("--ax-fitted-layer-audit-offset", type=int,
                    help="compare every target-layer residual to a singleton trajectory at one block offset")
args = parser.parse_args()
if args.ax_fitted_serial_prefix and not args.ax_fitted_verifier_depth:
    parser.error("--ax-fitted-serial-gdn requires a fitted verifier")
if args.ax_fitted_layer_audit_offset is not None and (not args.ax_fitted_verifier_depth or args.ax_fitted_layer_audit_offset < 0):
    parser.error("--ax-fitted-layer-audit-offset requires a positive fitted depth and nonnegative offset")
if args.ax_fitted_deferred_fold and not args.ax_fitted_verifier_depth:
    parser.error("--ax-fitted-deferred-fold requires a positive fitted depth")
if args.ax_fitted_replay in ("checkpoint", "checkpoint-direct", "checkpoint-prefill", "checkpoint-recent", "checkpoint-ties", "checkpoint-consensus", "checkpoint-adaptive", "checkpoint-adaptive-depth", "checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote", "checkpoint-veto") and args.ax_fitted_argmax_only:
    parser.error("checkpoint replay requires a verifier margin")
if args.ax_fitted_replay == "checkpoint-adaptive-depth" and (
    args.ax_fitted_verifier_depth not in (2, 4) or args.ax_fitted_adaptive_width or args.ax_fitted_oracle
):
    parser.error("acceptance-routed depth requires a learned drafter with maximum depth 2 or 4")
if args.ax_fitted_replay == "retain" and args.ax_fitted_argmax_only:
    parser.error("retaining uncertain winners requires margin rechecks")
if args.ax_fitted_replay in ("rescore", "guarded-rescore") and (args.ax_fitted_keep_ties or args.ax_fitted_argmax_only):
    parser.error("rescoring needs exact ties included in the margin check")
if args.ax_fitted_grouped_replay and args.ax_fitted_replay in (None, "retain", "rescore", "guarded-rescore"):
    parser.error("--ax-fitted-grouped-replay requires tail, partial or refresh prefix reconstruction")
if args.ax_fitted_replay and not args.ax_fitted_verifier_depth:
    parser.error("--ax-fitted-replay requires a positive AX fitted proposal depth")
if args.ax_fitted_audit and not args.ax_fitted_verifier_depth:
    parser.error("--ax-fitted-audit requires a positive AX fitted proposal depth")
if args.ax_fitted_exact_window and not args.ax_fitted_verifier_depth:
    parser.error("--ax-fitted-exact-window requires a positive AX fitted proposal depth")
if args.ax_fitted_verifier_depth is not None and (args.lane!="ax-draft" or not args.ax_fitted_mtp_block or not args.mtp_readout or args.ax_draft_resident or args.ax_draft_suffix_table):
    parser.error("fitted AX verification requires --ax-fitted-mtp-block and --mtp-readout on the AX lane")
if args.ax_fitted_mtp_bits and not args.ax_fitted_mtp_block:
    parser.error("--ax-fitted-mtp-bits requires --ax-fitted-mtp-block")
if args.ax_fitted_mtp_block and ((args.lane != "target-mtp" and args.ax_fitted_verifier_depth is None) or not (args.ax_fitted_mtp_block / "ax-draft.json").is_file()):
    parser.error("--ax-fitted-mtp-block requires target-mtp and a complete fitted block directory")
if args.ax_draft_context_direct_decode and not args.ax_draft_resident_context_gate:
    parser.error("--ax-draft-context-direct-decode requires the resident context gate")
if args.ax_draft_resident_context_gate and not (
    args.lane == "ax-draft" and args.ax_draft_resident
    and args.ax_draft_resident_gate and args.ax_draft_resident_mtp_tail
):
    parser.error("--ax-draft-resident-context-gate requires the AX Draft resident, prompt gate and MTP tail")
if args.ax_draft_exact_copy_verify and not args.ax_draft_resident_copy:
    parser.error("--ax-draft-exact-copy-verify requires --ax-draft-resident-copy")
if args.resident_vocabulary and not (
    args.ax_draft_resident_adapter and args.ax_draft_resident_mtp_tail
):
    parser.error("--resident-vocabulary requires a resident adapter and MTP tail")
if args.mtp_readout_gate and not args.mtp_readout:
    parser.error("--mtp-readout-gate requires --mtp-readout")
if args.lane != "target-mtp" and (args.mtp_depth or (args.mtp_readout and args.ax_fitted_verifier_depth is None)):
    parser.error("--mtp-readout and --mtp-depth require target-mtp")
lane = args.lane
if args.ax_fitted_adaptive_width and (lane != "ax-draft" or args.ax_fitted_verifier_depth != {"3-7": 7, "1-4": 4, "0-4": 4, "2-4": 4}[args.ax_fitted_adaptive_width] or args.ax_fitted_oracle):
    parser.error("adaptive fitted widths require a learned drafter with the selected maximum depth")
if args.ax_fitted_journal_gdn and not args.ax_fitted_journal_ffn:
    parser.error("--ax-fitted-journal-gdn requires --ax-fitted-journal-ffn")
if args.ax_fitted_journal_stream_weights and not args.ax_fitted_journal_ffn:
    parser.error("streamed journal weights require the grouped journal FFN")
if args.ax_fitted_overlap_recovery and not args.ax_fitted_journal_ffn:
    parser.error("overlapped recovery requires journal FFN")
if args.ax_fitted_journal_ffn and (lane != "ax-draft" or not args.ax_fitted_grouped_replay or not (args.ax_fitted_replay or "").startswith("checkpoint") or args.ax_fitted_replay == "checkpoint-prefill"):
    parser.error("journal FFN requires grouped singleton history replay")
if args.ax_fitted_witness_singleton_tail is not None and (lane != "ax-draft" or args.ax_fitted_replay not in ("checkpoint-prefill-witness", "checkpoint-prefill-vote") or not 0 <= args.ax_fitted_witness_singleton_tail <= 64):
    parser.error("witness singleton tail requires a prefill witness and 0 to 64 inputs")
if args.ax_fitted_witness_serial_layers is not None and (lane != "ax-draft" or args.ax_fitted_replay not in ("checkpoint-prefill-witness", "checkpoint-prefill-vote") or args.ax_fitted_witness_serial_layers < 0):
    parser.error("witness serial layers require a prefill witness and a nonnegative layer count")
if args.ax_fitted_lead_acceptance and (lane != "ax-draft" or args.ax_fitted_oracle or args.ax_fitted_replay not in ("checkpoint-adaptive", "checkpoint-adaptive-depth", "checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote")):
    parser.error("lead acceptance needs learned proposals and an acceptance-routed verifier")
if args.ax_fitted_native_bonus and (lane != "ax-draft" or args.ax_fitted_bf16_bonus or args.ax_fitted_replay not in ("checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote")):
    parser.error("native bonus requires a single bonus policy and routed consensus or its prefill witness")
if args.ax_fitted_bf16_bonus and (lane != "ax-draft" or args.ax_fitted_replay != "checkpoint-routed-consensus"):
    parser.error("BF16 bonus verification requires checkpoint-routed-consensus")
if args.ax_fitted_adjacent_margin and (lane != "ax-draft" or not args.ax_fitted_verifier_depth or args.ax_fitted_argmax_only):
    parser.error("adjacent margins require fitted margin verification")
if args.ax_fitted_keep_ties and (lane != "ax-draft" or not args.ax_fitted_verifier_depth or args.ax_fitted_argmax_only):
    parser.error("keeping tied rows requires a fitted verifier with margin rechecks")
if args.ax_fitted_audit_tie_head and (lane != "ax-draft" or not args.ax_fitted_verifier_depth or args.ax_fitted_argmax_only):
    parser.error("target tie-head auditing requires fitted margin verification")
if args.ax_fitted_checkpoint_profile and args.ax_fitted_replay not in ("checkpoint", "checkpoint-direct", "checkpoint-prefill", "checkpoint-recent", "checkpoint-ties", "checkpoint-consensus", "checkpoint-adaptive", "checkpoint-adaptive-depth", "checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote", "checkpoint-veto"):
    parser.error("checkpoint profiling requires checkpoint replay")
if args.ax_fitted_profile_groups and not args.ax_fitted_profile_first:
    parser.error("--ax-fitted-profile-groups requires --ax-fitted-profile-first")
if args.ax_fitted_suffix_block or args.ax_fitted_wide_positions is not None:
    if not (lane == "ax-draft" and args.ax_fitted_suffix_block and args.ax_fitted_mtp_bits
            and args.ax_fitted_wide_positions and 0 < args.ax_fitted_wide_positions < (args.ax_fitted_verifier_depth or 0)
            and not args.ax_fitted_oracle):
        parser.error("suffix FFN requires a quantized fitted draft and a wide position count below the learned depth")
if args.ax_fitted_suffix_readout and (
    args.ax_fitted_verifier_depth is None or args.ax_fitted_verifier_depth < 2 or args.ax_fitted_oracle
):
    parser.error("suffix readout requires at least two learned proposals")
if args.ax_fitted_readout_residual and (not args.ax_fitted_verifier_depth or args.ax_fitted_oracle):
    parser.error("readout residual requires a learned AX draft")
if args.ax_fitted_state_dir and not args.ax_fitted_profile_rivals:
    parser.error("state capture requires the real proposal and rival trace")
if args.ax_fitted_profile_rivals and not args.ax_fitted_profile_margins:
    parser.error("position rivals require position margin tracing")
if args.ax_fitted_low_depth is not None and args.ax_fitted_first_margin is None:
    parser.error("low depth requires a first-proposal margin")
if args.ax_fitted_first_margin is not None and (
        lane != "ax-draft" or args.ax_fitted_verifier_depth != 4 or args.ax_fitted_oracle
        or args.ax_fitted_deferred_fold or args.ax_fitted_adaptive_width or not args.mtp_readout
        or args.ax_fitted_profile_margins or args.ax_fitted_replay == "checkpoint-adaptive-depth"
        or not 0 <= args.ax_fitted_first_margin < float("inf")):
    parser.error("first-proposal margin needs a finite threshold and a learned four-position baseline")
if args.ax_fitted_profile_margins and (args.ax_fitted_profile_first or args.ax_fitted_deferred_fold or args.ax_fitted_adaptive_width):
    parser.error("position profiling needs fixed depth, ordinary draft steps, and its own run")
if (args.ax_fitted_profile_first or args.ax_fitted_profile_margins) and (lane != "ax-draft" or not args.ax_fitted_verifier_depth or args.ax_fitted_oracle or not args.mtp_readout):
    parser.error("first-proposal profiling requires a learned fitted drafter and a compact readout")
if args.ax_fitted_margin_rows and args.ax_fitted_argmax_only:
    parser.error("fitted row selection requires margin rechecks")
if (args.ax_fitted_margin is not None or args.ax_fitted_trace_margins or args.ax_fitted_margin_rows) and (lane != "ax-draft" or not args.ax_fitted_verifier_depth):
    parser.error("fitted margin controls require a nonzero fitted depth")
if args.ax_fitted_margin is not None and (args.ax_fitted_argmax_only or not 0 <= args.ax_fitted_margin < float("inf")):
    parser.error("an explicit fitted margin must be finite, nonnegative and enabled")
if args.ax_fitted_history_tail and (lane != "ax-draft" or args.ax_fitted_verifier_depth not in range(1, 7) or args.ax_fitted_oracle or args.ax_fitted_selective_pair or args.ax_fitted_adaptive_width):
    parser.error("fitted history tails require one to six learned tokens and a wide verifier")
if args.ax_fitted_selective_pair and (lane != "ax-draft" or args.ax_fitted_verifier_depth != 1 or args.ax_fitted_row_qmv):
    parser.error("--ax-fitted-selective-pair requires depth one and selective MXFP4 target arithmetic")
if args.ax_fitted_submit and (lane != "ax-draft" or not args.ax_fitted_verifier_depth or args.ax_fitted_oracle):
    parser.error("--ax-fitted-submit requires a nonzero learned fitted drafter")
if args.ax_fitted_row_qmv and args.ax_fitted_exact_window:
    parser.error("row QMV requires the throughput verify profile")
if args.ax_fitted_serial_core and args.ax_fitted_serial_prefix:
    parser.error("core-only and full-layer serialization are mutually exclusive")
if (args.ax_fitted_gdn_inputs or args.ax_fitted_oracle or args.ax_fitted_argmax_only or args.ax_fitted_row_qmv or args.ax_fitted_serial_core) and (lane != "ax-draft" or not args.ax_fitted_verifier_depth):
    parser.error("fitted verifier controls require a nonzero fitted depth in the ax-draft lane")
if args.direct_default_memory_prefix_budget and lane != "direct":
    parser.error("--direct-default-memory-prefix-budget requires the direct lane")
if args.ax_draft_singleton_submit and lane != "ax-draft":
    parser.error("--ax-draft-singleton-submit requires the ax-draft lane")
if args.ax_draft_tail_recheck and lane != "ax-draft":
    parser.error("--ax-draft-tail-recheck requires the ax-draft lane")
if args.ax_draft_cpu_proposal and lane != "ax-draft":
    parser.error("--ax-draft-cpu-proposal requires the ax-draft lane")
if args.ax_draft_suffix_table is not None and lane != "ax-draft":
    parser.error("--ax-draft-suffix-table requires the ax-draft lane")
if args.ax_draft_resident and (lane != "ax-draft" or args.ax_draft_suffix_table):
    parser.error("--ax-draft-resident requires the ax-draft lane without a suffix table")
if not args.ax_draft_resident and (
    args.ax_draft_resident_width
    or args.ax_draft_resident_policy
    or args.ax_draft_resident_shortlist
    or args.ax_draft_resident_readout_bits
    or args.ax_draft_resident_mtp_tail
    or args.ax_draft_resident_adapter
    or args.ax_draft_resident_gate
    or args.ax_draft_resident_copy
    or args.ax_draft_resident_prefix_recheck
):
    parser.error("resident options require --ax-draft-resident")
if args.ax_draft_resident_readout_bits and args.ax_draft_resident_shortlist:
    parser.error("resident shortlist and readout requantization are mutually exclusive")
if args.ax_draft_resident_policy and (args.ax_draft_resident_width or 3) > 4:
    parser.error("resident policies support at most four proposals")
if args.ax_draft_resident_mtp_tail and (
    (args.ax_draft_resident_width or 3) != 3
    or args.ax_draft_resident_policy
    or args.ax_draft_resident_shortlist
):
    parser.error("resident MTP tail requires fixed width three without the tail-only shortlist")
if args.ax_draft_resident_adapter and (
    (args.ax_draft_resident_width or 3) != 3
    or args.ax_draft_resident_policy
    or args.ax_draft_resident_readout_bits != 6
):
    parser.error("resident adapter requires fixed width three and affine 6-bit readout")
if args.ax_draft_pipeline is not None:
    if lane != "ax-draft":
        parser.error("--ax-draft-pipeline requires the ax-draft lane")
    if not re.fullmatch(r"off|layer|block:[1-9][0-9]*", args.ax_draft_pipeline):
        parser.error("--ax-draft-pipeline must be off, layer, or block:N with N >= 1")
if lane in ("adaptive", "ax-draft") and args.drafter is None:
    parser.error("--drafter is required for speculative lanes")
dflash2_shape = {
    "AX_MLX_DFLASH2_BLOCK": args.dflash2_block,
    "AX_MLX_DFLASH2_WINDOW": args.dflash2_window,
    "AX_MLX_DFLASH2_TREE_ROWS": args.dflash2_tree_rows,
    "AX_MLX_DFLASH2_CANDIDATE_TRACE": args.dflash2_candidate_trace and args.dflash2_candidate_trace.resolve(),
    "AX_MLX_DFLASH2_TRACE_ACCEPT_CAP": 0 if args.dflash2_trace_every_position else None,
}
dflash2_shape = {key: str(value) for key, value in dflash2_shape.items() if value is not None}
if dflash2_shape and lane != "adaptive":
    parser.error("the --dflash2-* options require the adaptive lane")
if args.dflash2_window is not None and args.dflash2_window < 3:
    parser.error("--dflash2-window must be at least 3")
if args.dflash2_trace_every_position and args.dflash2_candidate_trace is None:
    parser.error("--dflash2-trace-every-position requires --dflash2-candidate-trace")
if (args.prompts is None) != (args.output_tokens is None):
    parser.error("--prompts and --output-tokens must be supplied together")
if args.output_tokens is not None and args.output_tokens < 3:
    parser.error("--output-tokens must be at least 3")
folder = args.output_dir
fixtures = Path(__file__).resolve().parent


def read(path, budget):
    return [(row, budget) for row in map(json.loads, (fixtures / path).read_text().splitlines())]


prompts = (
    read(args.prompts.resolve(), args.output_tokens)
    if args.prompts is not None
    else read("mlx-long-code-prompts.jsonl", 256)
    + read("selective-projection-fresh-prompts.jsonl", 256)
    + read("mlx-chat-prompts.jsonl", 128)
)
ids = [row["id"] for row, _ in prompts]
if not ids or len(set(ids)) != len(ids):
    parser.error("expected nonempty prompts with unique IDs")
if args.only:
    selected = set(args.only)
    prompts = [(row, budget) for row, budget in prompts if row["id"] in selected]
    if len(prompts) != len(selected):
        parser.error("unknown prompt ID in --only")
folder.mkdir(parents=True, exist_ok=True)
env = {key: value for key, value in os.environ.items() if not key.startswith("AX_")}
env.update(
    RUST_LOG="info,ax_engine_mlx::checkpoint_replay=debug" if args.ax_fitted_checkpoint_profile else "info",
    AX_ENGINE_PREFIX_REUSE_DISABLED="1",
    AX_MLX_PREFIX_CACHE_DISK_DISABLED="1",
    AX_MLX_PREFIX_CACHE_MAX_BYTES="0",
)
if args.ax_fitted_suffix_block and args.ax_fitted_profile_margins:
    env["RUST_LOG"] += ",ax_engine_mlx::fitted_suffix=trace"
if args.activation_dtype:
    env["AX_MLX_ACTIVATION_DTYPE"] = args.activation_dtype
if args.direct_default_memory_prefix_budget:
    del env["AX_MLX_PREFIX_CACHE_MAX_BYTES"]
if args.ax_fitted_verifier_depth is not None:
    env["AX_DRAFT_EXPERIMENT_FITTED_AX_DEPTH"] = str(args.ax_fitted_verifier_depth)
    env["AX_DRAFT_EXPERIMENT_FITTED_MTP_BLOCK"] = str(args.ax_fitted_mtp_block.resolve())
    env["AX_MLX_EXPERIMENT_MTP_READOUT"] = str(args.mtp_readout.resolve())
    if args.ax_fitted_suffix_block:
        env["AX_DRAFT_EXPERIMENT_FITTED_SUFFIX_BLOCK"] = str(args.ax_fitted_suffix_block.resolve())
        env["AX_DRAFT_EXPERIMENT_FITTED_WIDE_POSITIONS"] = str(args.ax_fitted_wide_positions)
    if args.ax_fitted_suffix_readout:
        env["AX_DRAFT_EXPERIMENT_FITTED_SUFFIX_READOUT"] = str(args.ax_fitted_suffix_readout.resolve())
    env["AX_MLX_MTP_VERIFY_QMM_MXFP4"] = "1"
    if args.ax_fitted_margin_rows:
        env["AX_DRAFT_EXPERIMENT_FITTED_MARGIN_ROWS"] = args.ax_fitted_margin_rows
    if args.ax_fitted_margin is not None:
        env["AX_DRAFT_EXPERIMENT_FITTED_MARGIN"] = str(args.ax_fitted_margin)
    if args.ax_fitted_overlap_recovery:
        env["AX_DRAFT_EXPERIMENT_FITTED_OVERLAP_RECOVERY"] = "1"
    if args.ax_fitted_journal_stream_weights:
        env["AX_DRAFT_EXPERIMENT_FITTED_JOURNAL_STREAM_WEIGHTS"] = "1"
    if args.ax_fitted_journal_gdn:
        env["AX_DRAFT_EXPERIMENT_FITTED_JOURNAL_GDN"] = "1"
    if args.ax_fitted_journal_ffn:
        env["AX_DRAFT_EXPERIMENT_FITTED_JOURNAL_FFN"] = "1"
    if args.ax_fitted_lead_acceptance:
        env["AX_DRAFT_EXPERIMENT_FITTED_LEAD_ACCEPTANCE"] = "1"
    if args.ax_fitted_native_bonus:
        env["AX_DRAFT_EXPERIMENT_FITTED_NATIVE_BONUS"] = "1" if args.ax_fitted_native_bonus == "adjudicate" else args.ax_fitted_native_bonus
    if args.ax_fitted_witness_singleton_tail is not None:
        env["AX_DRAFT_EXPERIMENT_FITTED_WITNESS_SINGLETON_TAIL"] = str(args.ax_fitted_witness_singleton_tail)
    if args.ax_fitted_witness_serial_layers is not None:
        env["AX_DRAFT_EXPERIMENT_FITTED_WITNESS_SERIAL_LAYERS"] = str(args.ax_fitted_witness_serial_layers)
    if args.ax_fitted_bf16_bonus:
        env["AX_DRAFT_EXPERIMENT_FITTED_BF16_BONUS"] = "1"
    if args.ax_fitted_adjacent_margin:
        env["AX_DRAFT_EXPERIMENT_FITTED_ADJACENT_MARGIN"] = "1"
    if args.ax_fitted_keep_ties:
        env["AX_DRAFT_EXPERIMENT_FITTED_KEEP_TIES"] = "1"
    if args.ax_fitted_audit_tie_head:
        env["AX_DRAFT_EXPERIMENT_FITTED_AUDIT_TIE_HEAD"] = "1"
    if args.ax_fitted_profile_groups:
        env["AX_DRAFT_EXPERIMENT_FITTED_PROFILE_GROUPS"] = "1"
    if args.ax_fitted_low_depth is not None:
        env["AX_DRAFT_EXPERIMENT_FITTED_LOW_DEPTH"] = str(args.ax_fitted_low_depth)
    if args.ax_fitted_first_margin is not None:
        env["AX_DRAFT_EXPERIMENT_FITTED_FIRST_MARGIN"] = str(args.ax_fitted_first_margin)
    if args.ax_fitted_indexed_q3:
        if not args.ax_fitted_retrieval_head:
            parser.error("--ax-fitted-indexed-q3 requires --ax-fitted-retrieval-head")
        env["AX_DRAFT_EXPERIMENT_INDEXED_Q3"] = "1"
    if args.ax_fitted_retrieval_head:
        env["AX_DRAFT_EXPERIMENT_RETRIEVAL_HEAD"] = str(args.ax_fitted_retrieval_head.resolve())
    if args.ax_fitted_readout_residual:
        env["AX_DRAFT_EXPERIMENT_FITTED_READOUT_RESIDUAL"] = str(args.ax_fitted_readout_residual.resolve())
    if args.ax_fitted_state_dir:
        args.ax_fitted_state_dir.mkdir(parents=True, exist_ok=True)
        env["AX_DRAFT_EXPERIMENT_FITTED_STATE_DIR"] = str(args.ax_fitted_state_dir.resolve())
    if args.ax_fitted_profile_rivals:
        env["AX_DRAFT_EXPERIMENT_FITTED_PROFILE_RIVALS"] = "1"
    if args.ax_fitted_profile_margins:
        env["AX_DRAFT_EXPERIMENT_FITTED_PROFILE_MARGINS"] = "1"
    if args.ax_fitted_profile_first:
        env["AX_DRAFT_EXPERIMENT_FITTED_PROFILE_FIRST"] = "1"
    if args.ax_fitted_trace_margins:
        env["AX_DRAFT_EXPERIMENT_FITTED_TRACE_MARGINS"] = "1"
    if args.ax_fitted_history_tail:
        env["AX_DRAFT_EXPERIMENT_FITTED_HISTORY_TAIL"] = args.ax_fitted_history_tail
    if args.ax_fitted_selective_pair:
        env["AX_DRAFT_EXPERIMENT_FITTED_SELECTIVE_PAIR"] = "1"
    if args.ax_fitted_submit:
        env["AX_DRAFT_EXPERIMENT_FITTED_SUBMIT"] = args.ax_fitted_submit
    if args.ax_fitted_adaptive_width:
        env["AX_DRAFT_EXPERIMENT_FITTED_ADAPTIVE_WIDTH"] = args.ax_fitted_adaptive_width
    if args.ax_fitted_gdn_inputs:
        env["AX_DRAFT_EXPERIMENT_FITTED_GDN_INPUTS"] = args.ax_fitted_gdn_inputs
    if args.ax_fitted_serial_core:
        env["AX_DRAFT_EXPERIMENT_FITTED_SERIAL_CORE"] = "1"
    if args.ax_fitted_row_qmv:
        env["AX_DRAFT_EXPERIMENT_FITTED_ROW_QMV"] = "1"
    if args.ax_fitted_oracle:
        env["AX_DRAFT_EXPERIMENT_FITTED_ORACLE"] = "1"
    if args.ax_fitted_argmax_only:
        env["AX_DRAFT_EXPERIMENT_FITTED_ARGMAX_ONLY"] = "1"
    if args.ax_fitted_serial_prefix:
        env["AX_DRAFT_EXPERIMENT_FITTED_SERIAL_PREFIX"] = str(args.ax_fitted_serial_prefix)
    if args.ax_fitted_layer_audit_offset is not None:
        env["AX_DRAFT_EXPERIMENT_FITTED_LAYER_AUDIT_OFFSET"] = str(args.ax_fitted_layer_audit_offset)
    if args.ax_fitted_deferred_fold:
        env["AX_DRAFT_EXPERIMENT_FITTED_DEFERRED_FOLD"] = "1"
    if args.ax_fitted_grouped_replay:
        env["AX_DRAFT_EXPERIMENT_FITTED_GROUPED_REPLAY"] = "1"
    if args.ax_fitted_replay:
        env["AX_DRAFT_EXPERIMENT_FITTED_REPLAY"] = args.ax_fitted_replay
    if args.ax_fitted_audit:
        env["AX_DRAFT_EXPERIMENT_FITTED_AUDIT"] = "1"
    if args.ax_fitted_exact_window:
        env["AX_DRAFT_EXPERIMENT_FITTED_EXACT_WINDOW"] = "1"
    if args.ax_fitted_mtp_bits:
        env["AX_DRAFT_EXPERIMENT_FITTED_MTP_BITS"] = str(args.ax_fitted_mtp_bits)
if lane == "ax-draft":
    if args.resident_vocabulary:
        env["AX_DRAFT_EXPERIMENT_RESIDENT_VOCABULARY"] = str(args.resident_vocabulary.resolve())
    env.update(
        AX_MLX_DFLASH2="0",
        AX_MLX_INVARIANT_MXFP4_QMV_FAST="1",
        AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR=str(args.drafter.resolve()),
    )
    if args.ax_draft_pipeline is not None:
        env["AX_MLX_PIPELINE_GRANULARITY"] = args.ax_draft_pipeline
    if args.ax_draft_singleton_submit:
        env["AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT"] = "1"
    if args.ax_draft_tail_recheck:
        env["AX_DRAFT_EXPERIMENT_PAIR_TAIL_RECHECK"] = "1"
    if args.ax_draft_cpu_proposal:
        env["AX_DRAFT_EXPERIMENT_CPU_PROPOSAL"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
    if args.ax_draft_suffix_table is not None:
        env["AX_DRAFT_EXPERIMENT_SUFFIX_TABLE"] = str(args.ax_draft_suffix_table.resolve())
        env["AX_MLX_MTP_VERIFY_QMM_MXFP4"] = "1"
    if args.ax_draft_resident:
        env["AX_DRAFT_EXPERIMENT_RESIDENT_DIR"] = str(args.ax_draft_resident.resolve())
        env["AX_MLX_MTP_VERIFY_QMM_MXFP4"] = "1"
        if args.ax_draft_resident_width:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_WIDTH"] = str(args.ax_draft_resident_width)
        if args.ax_draft_resident_policy:
            policy_path = args.ax_draft_resident_policy.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_POLICY"] = str(policy_path)
        if args.ax_draft_resident_shortlist:
            shortlist_path = args.ax_draft_resident_shortlist.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_SHORTLIST"] = str(shortlist_path)
        if args.ax_draft_resident_readout_bits:
            bits = args.ax_draft_resident_readout_bits
            env["AX_DRAFT_EXPERIMENT_RESIDENT_READOUT_BITS"] = str(bits)
        if args.ax_draft_resident_mtp_tail:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_MTP_TAIL"] = "1"
        if args.ax_draft_resident_prefix_recheck:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_PREFIX_RECHECK"] = "1"
        if args.ax_draft_exact_copy_verify:
            env["AX_DRAFT_EXPERIMENT_EXACT_COPY_VERIFY"] = "1"
        if args.ax_draft_resident_copy:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_COPY"] = "1"
        if args.ax_draft_context_direct_decode:
            env["AX_DRAFT_EXPERIMENT_CONTEXT_DIRECT_DECODE"] = "1"
        if args.ax_draft_resident_context_gate:
            context_gate_path = args.ax_draft_resident_context_gate.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_CONTEXT_GATE"] = str(context_gate_path)
        if args.ax_draft_resident_gate:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_GATE"] = str(args.ax_draft_resident_gate.resolve())
        if args.ax_draft_resident_adapter:
            adapter_path = args.ax_draft_resident_adapter.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_ADAPTER"] = str(adapter_path)
elif lane == "target-mtp":
    if args.ax_fitted_mtp_block:
        env["AX_DRAFT_EXPERIMENT_FITTED_MTP_BLOCK"] = str(args.ax_fitted_mtp_block.resolve())
        if args.ax_fitted_mtp_bits:
            env["AX_DRAFT_EXPERIMENT_FITTED_MTP_BITS"] = str(args.ax_fitted_mtp_bits)
    env.update(AX_MLX_DFLASH2="0", AX_MLX_INVARIANT_MXFP4_QMV_FAST="1")
    if args.mtp_readout:
        env["AX_MLX_EXPERIMENT_MTP_READOUT"] = str(args.mtp_readout.resolve())
    if args.mtp_readout_gate:
        env["AX_MLX_EXPERIMENT_MTP_READOUT_GATE"] = str(args.mtp_readout_gate.resolve())
    if args.mtp_depth:
        env["AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP_DEPTH"] = str(args.mtp_depth)
elif lane == "direct":
    env.update(
        AX_NO_SPEC="1",
        AX_MLX_DFLASH2="0",
        AX_MLX_QWEN_LINEAR_MTP_EXACT="1",
        AX_MLX_INVARIANT_MXFP4_QMV_FAST="1",
    )
else:
    env.update(
        AX_MLX_DFLASH2="1",
        AX_MLX_DFLASH2_DIR=str(args.drafter.resolve()),
        AX_MLX_DFLASH2_HANDOFF="0",
        **dflash2_shape,
    )
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
url = f"http://127.0.0.1:{port}"
server = [
    str(args.server.resolve()),
    "--mlx",
    "--model-id", "qwen3.8-27b:axq",
    "--mlx-model-artifacts-dir", str(args.target.resolve()),
    "--host", "127.0.0.1",
    "--api-key", "",
    "--port", str(port),
    "--max-concurrent-requests", "1",
    "--mlx-mtp-policy", {"target-mtp": "required", "adaptive": "auto"}.get(lane, "disabled"),
]
if lane == "target-mtp" or args.ax_draft_resident_gate:
    server.append("--disable-ngram-acceleration")


def run(prompt, budget):
    body = json.dumps({
        "model": "qwen3.8-27b:axq",
        "input_tokens": prompt["input_ids"],
        "max_output_tokens": budget,
        "sampling": {"temperature": 0, "ignore_eos": not args.respect_eos},
    }).encode()
    req = urllib.request.Request(
        url + "/v1/generate/stream", data=body, headers={"Content-Type": "application/json"}
    )
    route_log = folder / f"{lane}.log"
    gated = args.ax_draft_resident_gate or args.mtp_readout_gate
    log_offset = route_log.stat().st_size if gated or args.ax_fitted_checkpoint_profile or args.ax_fitted_profile_margins else None
    start = time.monotonic()
    first = last = result = None
    seen = []
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            event = None
            for line in response:
                if line.startswith(b"event:"):
                    event = line[6:].strip()
                    continue
                if not line.startswith(b"data:"):
                    continue
                now = time.monotonic()
                payload = json.loads(line[5:].strip())
                if event == b"error":
                    raise RuntimeError(payload)
                if event == b"step" and (delta := payload.get("delta_tokens")):
                    seen.extend(delta)
                    first = now if first is None else first
                    last = now
                if event == b"response":
                    result = payload["response"]
                    break
    except urllib.error.HTTPError as err:
        raise RuntimeError(err.read().decode()) from err
    if result is None or result["prompt_tokens"] != prompt["input_ids"]:
        raise RuntimeError(f"missing or different prompt tokens for {prompt['id']}")
    if result["finish_reason"] == "max_output_tokens":
        expected_length = len(seen) == budget
    else:
        expected_length = (
            args.respect_eos and result["finish_reason"] == "stop" and 1 <= len(seen) <= budget
        )
    if result["output_tokens"] != seen or not expected_length:
        raise RuntimeError(
            f"unexpected output for {prompt['id']}: finish={result['finish_reason']}, "
            f"streamed={len(seen)}, returned={len(result['output_tokens'])}, budget={budget}"
        )
    performance = result["performance"]
    if (
        first is None
        or (len(seen) > 1 and first >= last)
        or performance["generation_token_count"] != len(seen) - 1
    ):
        raise RuntimeError(f"incomplete decode timing for {prompt['id']}")
    route = {}
    expected_active = lane != "direct"
    if log_offset is not None:
        with route_log.open("rb") as stream:
            stream.seek(log_offset)
            messages = stream.read()
    if args.ax_fitted_profile_margins:
        fingerprint = hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in prompt["input_ids"])).hexdigest()
        pattern = (rb'AX fitted draft position scores prompt="([a-f0-9]+)" offset=(\d+) remaining=(\d+) '
                   rb'learned=(\[[^\]]+\]) accepted=(\d+) published=(\[[^\]]+\]) scores=(\[[^\]]+\]) '
                   rb'terminal_ids=(\[[^\]]*\]) rechecked=(true|false)')
        rounds = []
        for key, offset, remaining, learned, accepted, published, scores, terminal, rechecked in re.findall(pattern, messages):
            learned, published, scores, terminal = map(json.loads, (learned, published, scores, terminal))
            if key.decode() != fingerprint or len(scores) != 2 * len(learned):
                raise RuntimeError("misaligned proposal confidence trace")
            rounds.append(dict(offset=int(offset), remaining=int(remaining), learned=learned, accepted=int(accepted),
                               published=published, scores=scores, terminal=terminal, rechecked=rechecked == b"true"))
        if len(rounds) != messages.count(b"AX fitted draft position scores") or (len(seen) > 2 and not rounds):
            raise RuntimeError("incomplete proposal confidence trace")
        if args.ax_fitted_profile_rivals:
            rival_pattern = rb'AX fitted draft position rivals prompt="([a-f0-9]+)" offset=(\d+) ids=(\[[^\]]+\]) values=(\[[^\]]+\])'
            records = re.findall(rival_pattern, messages)
            if len(records) != len(rounds) or len(records) != messages.count(b"AX fitted draft position rivals"):
                raise RuntimeError("missing compact rival window")
            for row, (key, offset, ids, values) in zip(rounds, records, strict=True):
                ids, values = map(json.loads, (ids, values))
                count = len(row["learned"])
                if key.decode() != fingerprint or int(offset) != row["offset"] or len(ids) != len(values) or len(ids) % count:
                    raise RuntimeError("misaligned compact rivals")
                width = len(ids) // count
                if not 2 <= width <= 8:
                    raise RuntimeError("invalid compact rival count")
                for i, actual in enumerate(row["learned"]):
                    start = i * width
                    rivals, logits = ids[start:start+width], values[start:start+width]
                    if (len(set(rivals)) != width or not all(map(math.isfinite, logits)) or actual not in rivals
                            or logits[rivals.index(actual)] != max(logits)
                            or sorted(logits)[-2:] != sorted(row["scores"][2*i:2*i+2])):
                        raise RuntimeError("saved rivals disagree with the actual compact greedy proposal")
                row.update(rival_ids=ids, rival_scores=values)
        if args.ax_fitted_suffix_block:
            expected = sum(max(0, len(window["learned"]) - args.ax_fitted_wide_positions) for window in rounds)
            executed = messages.count(b"AX fitted suffix FFN executed")
            if expected != executed:
                raise RuntimeError(f"expected {expected} fitted suffix FFN calls, observed {executed}")
            route["fitted_suffix_proposals"] = executed
        route["draft_position_trace"] = rounds
    if gated:
        decisions = re.findall(rb"AX Draft prefill route resident=(true|false) score=(\S+)", messages)
        if len(decisions) != 1:
            raise RuntimeError(f"expected one prefill route for {prompt['id']}")
        decision, score = decisions[0]
        expected_active = decision == b"true"
        route_name = "compact_mtp" if args.mtp_readout_gate else "resident"
        route = {f"{route_name}_selected": expected_active, f"{route_name}_score": float(score)}
        if args.ax_draft_context_direct_decode:
            admission = re.findall(rb"AX Draft prefill route [^\n]*context_admitted=(true|false)", messages)
            scopes = re.findall(rb"AX Draft request decode profile direct_scope=(true|false)", messages)
            if len(admission) != 1 or scopes != (admission if expected_active else []):
                raise RuntimeError(f"unexpected context decode scope for {prompt['id']}")
            route["context_admitted"] = admission[0] == b"true"
            route["context_direct_decode"] = scopes == [b"true"]
    if args.ax_fitted_checkpoint_profile:
        replay = re.findall(rb"AX fitted checkpoint replay [^\n]*replayed_inputs=(\d+) replay_us=(\d+)", messages)
        if len(replay) != messages.count(b"AX fitted checkpoint replay"):
            raise RuntimeError("incomplete checkpoint replay telemetry")
        if args.ax_fitted_replay in ("checkpoint-adaptive", "checkpoint-adaptive-depth", "checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote"):
            selections = re.findall(rb"AX fitted checkpoint route selected [^\n]*recent=(true|false)", messages)
            if len(selections) > 1 or len(selections) != messages.count(b"AX fitted checkpoint route selected"):
                raise RuntimeError("ambiguous per-request checkpoint selection")
            route["checkpoint_selected_recent"] = (selections[0] == b"true") if selections else None
            if args.ax_fitted_replay in ("checkpoint-routed-consensus", "checkpoint-prefill-witness", "checkpoint-prefill-vote"):
                high = re.findall(rb"AX fitted checkpoint route selected [^\n]*high_acceptance=(true|false)", messages)
                if len(high) != len(selections):
                    raise RuntimeError("missing routed consensus decision")
                route["checkpoint_high_acceptance"] = (high[0] == b"true") if high else None
        if args.ax_fitted_history_tail == "copy":
            route["committed_copy_windows"] = messages.count(b"AX fitted committed copy window")
        route["checkpoint_rejected_adjudications"] = messages.count(b"AX fitted rejected proposal adjudication")
        route["checkpoint_local_tie_agreements"] = messages.count(b"AX fitted tie consensus")
        if args.ax_fitted_replay in ("checkpoint-prefill-witness", "checkpoint-prefill-vote"):
            probes = re.findall(rb"AX fitted historical prefill witness [^\n]*inputs=(\d+) agreed=(true|false) (?:source=\S+ )?(?:expected=\S+ local=\S+ witness=\S+ )?elapsed_us=(\d+)", messages)
            if len(probes) != messages.count(b"AX fitted historical prefill witness"):
                raise RuntimeError("incomplete historical prefill witness telemetry")
            route["prefill_witness_attempts"] = len(probes)
            route["prefill_witness_agreements"] = sum(ok == b"true" for _, ok, _ in probes)
            route["prefill_witness_selected_prefill"] = messages.count(b"agreed=true source=Some(Prefill)")
            route["prefill_witness_inputs"] = sum(int(n) for n, _, _ in probes)
            route["prefill_witness_us"] = sum(int(us) for _, _, us in probes)
        route["checkpoint_native_correction_adjudications"] = messages.count(b"AX fitted native correction adjudication")
        route["checkpoint_native_bonus_adjudications"] = messages.count(b"AX fitted native bonus adjudication")
        route["checkpoint_bf16_bonus_adjudications"] = messages.count(b"AX fitted BF16 bonus adjudication")
        route["checkpoint_local_margin_recoveries"] = messages.count(b"AX fitted local margin replay")
        route["checkpoint_recovery_count"] = len(replay)
        route["checkpoint_replayed_inputs"] = sum(int(n) for n, _ in replay)
        route["checkpoint_recovery_us"] = sum(int(us) for _, us in replay)
    decisions = result["route"].get("crossover_decisions", {})
    route["dflash2_proposed_tokens"] = decisions.get("ax_mtp_draft_source_dflash2_tokens", 0)
    route["dflash2_accepted_tokens"] = decisions.get("ax_mtp_accepted_source_dflash2_tokens", 0)
    if dflash2_shape:
        route["dflash2_shape"] = {key.removeprefix("AX_MLX_DFLASH2_").lower(): value for key, value in dflash2_shape.items() if "TRACE" not in key}
        route["dflash2_dense_trace"] = args.dflash2_trace_every_position
    if args.ax_draft_resident_copy or args.ax_fitted_history_tail:
        route["history_copy_proposed_tokens"] = decisions.get("ax_mtp_draft_source_ngram_tokens", 0)
        route["history_copy_accepted_tokens"] = decisions.get(
            "ax_mtp_accepted_source_ngram_tokens", 0
        )
    if bool(performance["mtp"]["active"]) != expected_active:
        raise RuntimeError(f"unexpected speculation route for {prompt['id']}")
    return {
        "id": prompt["id"],
        **route,
        **({"diagnostic_only": "singleton_oracle"} if args.ax_fitted_oracle else {}),
        "request_id": result["request_id"],
        "tokens": seen,
        "finish_reason": result["finish_reason"],
        "decode_seconds": last - first,
        "ttft_seconds": first - start,
        "performance": performance,
        "step_count": result["step_count"],
    }


with (folder / f"{lane}.jsonl").open("x") as results, (folder / f"{lane}.log").open("w") as log:
    process = subprocess.Popen(server, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if process.poll() is not None:
                raise RuntimeError(f"server exited {process.returncode}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as response:
                    if json.load(response).get("status") == "ok":
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not become ready")
        if not args.skip_warmup:
            run(prompts[0][0], 32)
        for prompt, budget in prompts:
            row = run(prompt, budget)
            results.write(json.dumps(row, separators=(",", ":")) + "\n")
            results.flush()
            elapsed = row["decode_seconds"]
            speed = round((len(row["tokens"]) - 1) / elapsed, 2) if elapsed else "one streamed token"
            print(lane, row["id"], speed, flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
