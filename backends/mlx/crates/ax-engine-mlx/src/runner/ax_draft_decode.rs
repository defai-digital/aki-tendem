//! Explicit single-request AX Draft serving experiment.

use std::path::Path;

use ax_engine_core::runner::RunnerRequestContext;
use mlx_sys::{MlxArray, try_eval};

use crate::ax_draft::fitted_width::FittedWidth;
use crate::ax_draft::resident::{
    ContextAdmission, MAX_RESIDENT_DEPTH, ResidentDraft, ResidentState,
};
use crate::ax_draft::resident_gate::ResidentGate;
use crate::ax_draft::suffix::{SuffixHistory, SuffixTable};
use crate::ax_draft::{
    AxDraft, AxDraftMxfp4Projection, FittedCheckpoint, FittedReplay, WindowArithmetic,
};
use crate::generate::chunked_prefill_with_final_hidden;
use crate::kv_cache::MlxKVCache;
use crate::model::ModelConfig;
use crate::mtp;
use crate::ngram_accel::NgramTable;
use crate::sampling::{MlxSamplingParams, MlxSamplingRequest};
use crate::weights::ModelWeights;

use super::{MlxRunner, MlxRunnerError, MtpDraftSource, RequestState, apply_decode_result};

const TARGET_MARGIN: f32 = 0.125;

fn continue_after_first_proposal(scores: &[f32], threshold: f32) -> bool {
    let gap = (scores[0] - scores[1]).abs();
    gap.is_finite() && gap >= threshold
}

// A NumPy window has planes [draft, verifier], one row per reached learned
// position. Its file name binds it to the same fingerprint/offset as the token trace.
fn save_fitted_state_pairs(
    directory: &Path,
    prompt: &str,
    offset: usize,
    remaining: usize,
    learned: &[MlxArray],
    round: &crate::ax_draft::AxDraftRound,
) -> Result<(), String> {
    use mlx_sys::{MlxDtype, astype, concatenate, contiguous, slice};
    use std::io::Write;
    let count = learned.len().min(round.tokens.len());
    let hidden = round.next_hidden.shape();
    if count == 0
        || hidden.len() != 3
        || hidden[..2] != [1, 1]
        || round.tokens.len() != round.accepted + 1
        || learned[..count].iter().any(|h| h.shape() != hidden)
    {
        return Err("misaligned fitted training states".into());
    }
    let target = if round.accepted > 0 {
        let history = round
            .committed_predecessors
            .as_ref()
            .ok_or("missing fitted verifier states")?;
        if history.shape() != [1, round.accepted as i32, hidden[2]] {
            return Err("misaligned fitted verifier history".into());
        }
        concatenate(&[history, &round.next_hidden], 1, None)
    } else {
        round.next_hidden.clone()
    };
    let target = slice(
        &target,
        &[0, 0, 0],
        &[1, count as i32, hidden[2]],
        &[1, 1, 1],
        None,
    );
    let draft = concatenate(&learned[..count].iter().collect::<Vec<_>>(), 1, None);
    let states = contiguous(
        &astype(
            &concatenate(&[&draft, &target], 0, None),
            MlxDtype::Float32,
            None,
        ),
        None,
    );
    try_eval(&[&states])?;
    let width = hidden[2] as usize;
    let name = format!("{prompt}-{offset}-{remaining}.npy");
    let path = directory.join(name);
    let temp = path.with_extension(format!("{}.partial", std::process::id()));
    let mut file =
        std::io::BufWriter::new(std::fs::File::create(&temp).map_err(|e| e.to_string())?);
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': (2, {count}, {width}), }}");
    header.extend(std::iter::repeat_n(
        ' ',
        (63 - (10 + header.len()) % 64) % 64,
    ));
    header.push('\n');
    file.write_all(b"\x93NUMPY\x01\x00")
        .and_then(|()| file.write_all(&(header.len() as u16).to_le_bytes()))
        .and_then(|()| file.write_all(header.as_bytes()))
        .map_err(|e| e.to_string())?;
    let data: Vec<u8> = states
        .data_f32()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    file.write_all(&data)
        .and_then(|()| file.flush())
        .map_err(|e| e.to_string())?;
    std::fs::rename(temp, path).map_err(|e| e.to_string())
}

#[test]
fn fitted_training_state_export_aligns_rejection_and_censors_unreached_rows() {
    let row = |v: f32| mlx_sys::reshape(&MlxArray::from_f32_slice(&[v, -v]), &[1, 1, 2], None);
    let directory =
        std::env::temp_dir().join(format!("ax-fitted-hidden-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (accepted, learned_count, expected) in [
        (0, 3, vec![1., -1., 17., -17.]),
        (1, 3, vec![1., -1., 2., -2., 8., -8., 17., -17.]),
        (1, 1, vec![1., -1., 8., -8.]),
    ] {
        let learned: Vec<_> = (1..=learned_count).map(|v| row(v as f32)).collect();
        let round = crate::ax_draft::AxDraftRound {
            committed_predecessors: (accepted > 0).then(|| row(8.)),
            tokens: vec![0; accepted + 1],
            next_hidden: row(17.),
            rows: accepted + 1,
            accepted,
            verify_fallback: true,
            rechecked_tail: false,
            pair_proposal: None,
        };
        save_fitted_state_pairs(
            &directory,
            "test",
            accepted,
            learned_count,
            &learned,
            &round,
        )
        .unwrap();
        let bytes =
            std::fs::read(directory.join(format!("test-{accepted}-{learned_count}.npy"))).unwrap();
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        let end = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        assert_eq!(end % 64, 0);
        let values: Vec<_> = bytes[end..]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values, expected);
        let count = learned_count.min(accepted + 1);
        assert!(
            std::str::from_utf8(&bytes[10..end])
                .unwrap()
                .contains(&format!("(2, {count}, 2)"))
        );
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn fitted_first_margin_includes_threshold_ties_and_narrows_nonfinite_scores() {
    assert!(continue_after_first_proposal(&[1., 1.], 0.));
    assert!(continue_after_first_proposal(&[2., -1.], 3.));
    assert!(continue_after_first_proposal(&[-1., 2.], 3.));
    assert!(!continue_after_first_proposal(&[1., 1.], 0.01));
    assert!(!continue_after_first_proposal(&[f32::INFINITY, 1.], 0.));
    assert!(!continue_after_first_proposal(&[0., f32::NAN], 0.));
}

pub(super) struct AxDraftRequest {
    fitted_cache: Option<MlxKVCache>,
    fitted_reference: Option<MlxKVCache>,
    fitted_checkpoint: Option<FittedCheckpoint>,
    fitted_pending: Option<(MlxArray, Vec<u32>)>,
    fitted_width: Option<FittedWidth>,
    fitted_profile_prompt: Option<String>,
    fitted_profile_margins: bool,
    fitted_profile_rivals: bool,
    fitted_state_dir: Option<std::path::PathBuf>,
    anchor: u32,
    hidden: MlxArray,
    ngram: NgramTable,
    suffix_history: Option<SuffixHistory>,
    resident: Option<ResidentState>,
    context_direct_decode: bool,
}

pub(super) fn load_ax_draft(
    config: &ModelConfig,
    weights: &ModelWeights,
    target_root: &Path,
    speculation_disabled: bool,
) -> Result<Option<AxDraft>, MlxRunnerError> {
    let Some(directory) =
        std::env::var_os("AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR").filter(|_| !speculation_disabled)
    else {
        return Ok(None);
    };
    let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
    let pair_tail_recheck =
        std::env::var_os("AX_DRAFT_EXPERIMENT_PAIR_TAIL_RECHECK").is_some_and(|value| value == "1");
    let mut draft = AxDraft::load(Path::new(&directory), config)
        .and_then(|draft| draft.with_verify_margin(TARGET_MARGIN))
        .and_then(|draft| {
            draft.with_selective_mxfp4_profile(
                (config, weights),
                AxDraftMxfp4Projection::BatchedAttentionOutput,
            )
        })
        .and_then(|draft| {
            if pair_tail_recheck {
                draft.with_pair_tail_recheck()
            } else {
                Ok(draft)
            }
        })
        .map_err(MlxRunnerError::UnsupportedFeature)?;
    if let Some(path) = std::env::var_os("AX_DRAFT_EXPERIMENT_SUFFIX_TABLE") {
        draft.suffix_table = Some(
            SuffixTable::load(Path::new(&path), config.vocab_size)
                .map_err(MlxRunnerError::UnsupportedFeature)?,
        );
    }
    let policy = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_POLICY");
    let shortlist = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_SHORTLIST");
    let readout_bits = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_READOUT_BITS");
    let mtp_tail =
        std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_MTP_TAIL").is_some_and(|value| value == "1");
    let adapter = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_ADAPTER");
    let gate = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_GATE");
    let context_gate = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_CONTEXT_GATE");
    draft.context_direct_decode = std::env::var_os("AX_DRAFT_EXPERIMENT_CONTEXT_DIRECT_DECODE")
        .is_some_and(|value| value == "1");
    if draft.context_direct_decode && context_gate.is_none() {
        return Err(MlxRunnerError::UnsupportedFeature(
            "AX Draft context direct decode requires the resident context gate".into(),
        ));
    }
    if context_gate.is_some() && (gate.is_none() || !mtp_tail) {
        return Err(MlxRunnerError::UnsupportedFeature(
            "resident context gate requires the prompt gate and resident MTP tail".into(),
        ));
    }
    if adapter.is_some() && !draft.features().layers().is_empty() {
        return Err(MlxRunnerError::UnsupportedFeature(
            "resident adapter requires the target's final hidden row without layer taps".into(),
        ));
    }
    let copy = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_COPY").is_some_and(|v| v == "1");
    let exact_copy =
        std::env::var_os("AX_DRAFT_EXPERIMENT_EXACT_COPY_VERIFY").is_some_and(|v| v == "1");
    if exact_copy && !copy {
        return Err(MlxRunnerError::UnsupportedFeature(
            "AX Draft exact copy verification requires resident history copies".into(),
        ));
    }
    draft.resident_copy = copy.then_some(if exact_copy {
        WindowArithmetic::Exact
    } else {
        WindowArithmetic::Throughput
    });
    draft.resident_prefix_recheck = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_PREFIX_RECHECK")
        .is_some_and(|value| value == "1");
    if let Some(path) = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_DIR") {
        if draft.suffix_table.is_some() {
            return Err(MlxRunnerError::UnsupportedFeature(
                "AX Draft resident and suffix-table routes require separate runs".into(),
            ));
        }
        let width = std::env::var("AX_DRAFT_EXPERIMENT_RESIDENT_WIDTH")
            .map_or(Ok(3), |value| value.parse::<usize>())
            .map_err(|_| {
                MlxRunnerError::UnsupportedFeature("invalid resident AX Draft width".into())
            })?;
        draft.resident_gate = gate
            .as_deref()
            .map(|path| ResidentGate::load(Path::new(path)))
            .transpose()
            .map_err(MlxRunnerError::UnsupportedFeature)?;
        draft.resident = Some(
            ResidentDraft::load(
                (target_root, config),
                Path::new(&path),
                width,
                policy.as_deref().map(Path::new),
                shortlist.as_deref().map(Path::new),
                readout_bits
                    .as_ref()
                    .map(|v| {
                        v.to_str()
                            .and_then(|s| s.parse::<i32>().ok())
                            .ok_or_else(|| {
                                MlxRunnerError::UnsupportedFeature(
                                    "invalid resident readout bit width".into(),
                                )
                            })
                    })
                    .transpose()?,
                mtp_tail,
                adapter.as_deref().map(Path::new),
            )
            .map_err(|err| MlxRunnerError::UnsupportedFeature(err.to_string()))?
            .with_context_gate(context_gate.as_deref().map(Path::new))
            .map_err(MlxRunnerError::UnsupportedFeature)?,
        );
    } else if policy.is_some()
        || shortlist.is_some()
        || readout_bits.is_some()
        || mtp_tail
        || adapter.is_some()
        || gate.is_some()
        || draft.resident_copy.is_some()
        || draft.resident_prefix_recheck
    {
        return Err(MlxRunnerError::UnsupportedFeature(
            "AX Draft resident policy, readout, MTP tail, adapter, gate, copy and prefix recheck options require a resident model"
                .into(),
        ));
    }
    tracing::info!(target: "ax_engine_mlx::runner", pair_tail_recheck,
                   resident_mtp_tail = mtp_tail,
                   resident_adapter = adapter.is_some(),
                   resident = draft.resident.is_some(),
                   suffix_table = draft.suffix_table.is_some(), "Experimental AX Draft loaded");
    let suffix_readout = std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_SUFFIX_READOUT");
    if suffix_readout.is_some() && std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_AX_DEPTH").is_none()
    {
        return Err(MlxRunnerError::UnsupportedFeature(
            "suffix readout requires a fitted draft".into(),
        ));
    }
    if let Ok(depth) = std::env::var("AX_DRAFT_EXPERIMENT_FITTED_AX_DEPTH") {
        let depth: usize = depth
            .parse()
            .map_err(|_| MlxRunnerError::UnsupportedFeature("invalid fitted draft depth".into()))?;
        if depth > 7
            || std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_MTP_BLOCK").is_none()
            || weights
                .mtp
                .as_ref()
                .is_none_or(|h| h.compact_readout.is_none())
            || draft.resident.is_some()
            || !draft.features().layers().is_empty()
            || draft.suffix_table.is_some()
        {
            return Err(MlxRunnerError::UnsupportedFeature("fitted AX verification requires a bound student, compact readout and final hidden rows".into()));
        }
        if std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_EXACT_WINDOW").is_some_and(|v| v == "1") {
            draft.fitted_window = WindowArithmetic::Exact;
        }
        draft.fitted_selective_pair =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_SELECTIVE_PAIR").is_some_and(|v| v == "1");
        if draft.fitted_selective_pair {
            if depth != 1 || draft.selective_mxfp4_profile().is_none() {
                return Err(MlxRunnerError::UnsupportedFeature(
                    "fitted selective pair requires a configured MXFP4 target and depth one".into(),
                ));
            }
            draft.fitted_window = WindowArithmetic::Exact;
        }
        if let Ok(mode) = std::env::var("AX_DRAFT_EXPERIMENT_FITTED_GDN_INPUTS") {
            use crate::kv_cache::FittedGdnInputs;
            draft.fitted_gdn_inputs = Some(match (config.model_family.as_str(), mode.as_str()) {
                ("qwen3_5", "wide") => FittedGdnInputs::Wide,
                ("qwen3_5", "singleton") => FittedGdnInputs::Singleton,
                _ => {
                    return Err(MlxRunnerError::UnsupportedFeature(
                        "fitted GDN inputs require Qwen 3.5 and wide or singleton projections"
                            .into(),
                    ));
                }
            });
        }
        draft.fitted_serial_core =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_SERIAL_CORE").is_some_and(|v| v == "1");
        draft.fitted_row_qmv =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_ROW_QMV").is_some_and(|v| v == "1");
        if draft.fitted_row_qmv && draft.fitted_window == WindowArithmetic::Exact {
            return Err(MlxRunnerError::UnsupportedFeature(
                "fitted row QMV requires the throughput verify profile".into(),
            ));
        }
        draft.fitted_oracle =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_ORACLE").is_some_and(|v| v == "1");
        if let Some(path) = suffix_readout {
            if depth < 2 || draft.fitted_oracle {
                return Err(MlxRunnerError::UnsupportedFeature(
                    "suffix readout requires at least two learned proposals".into(),
                ));
            }
            let head = weights.mtp.as_ref().expect("validated fitted draft");
            draft.fitted_suffix_readout = Some(
                crate::mtp::compact_readout::CompactReadout::load(
                    Path::new(&path),
                    target_root,
                    head.draft_lm_head.as_ref().unwrap_or(&weights.lm_head),
                    config,
                )
                .map_err(MlxRunnerError::UnsupportedFeature)?,
            );
        }
        draft.fitted_argmax_only =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_ARGMAX_ONLY").is_some_and(|v| v == "1");
        if let Some(value) = std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_MARGIN") {
            let margin = value
                .to_str()
                .and_then(|value| value.parse::<f32>().ok())
                .filter(|_| !draft.fitted_argmax_only)
                .ok_or_else(|| {
                    MlxRunnerError::UnsupportedFeature("invalid or disabled fitted margin".into())
                })?;
            draft = draft
                .with_verify_margin(margin)
                .map_err(MlxRunnerError::UnsupportedFeature)?;
        }
        use crate::ax_draft::MarginRows;
        draft.fitted_margin_rows =
            match std::env::var("AX_DRAFT_EXPERIMENT_FITTED_MARGIN_ROWS").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("all") => MarginRows::All,
                Ok("anchor") if !draft.fitted_argmax_only => MarginRows::Anchor,
                Ok("tail") if !draft.fitted_argmax_only => MarginRows::Tail,
                Ok("bonus") if !draft.fitted_argmax_only => MarginRows::Bonus,
                _ => {
                    return Err(MlxRunnerError::UnsupportedFeature(
                        "invalid or disabled fitted margin row selection".into(),
                    ));
                }
            };
        draft.fitted_keep_ties =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_KEEP_TIES").is_some_and(|v| v == "1");
        draft.fitted_adjacent_margin =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_ADJACENT_MARGIN")
                .is_some_and(|v| v == "1");
        if draft.fitted_adjacent_margin && (draft.fitted_argmax_only || depth == 0) {
            return Err(MlxRunnerError::UnsupportedFeature(
                "adjacent margin requires fitted margin verification".into(),
            ));
        }
        draft.fitted_audit_tie_head =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_AUDIT_TIE_HEAD").is_some_and(|v| v == "1");
        draft.fitted_trace_margins =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_TRACE_MARGINS").is_some_and(|v| v == "1");
        use crate::ax_draft::fitted_width::WidthRange;
        draft.fitted_adaptive_width =
            match std::env::var("AX_DRAFT_EXPERIMENT_FITTED_ADAPTIVE_WIDTH").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("0") => None,
                Ok("1" | "3-7") => Some(WidthRange::ThreeSeven),
                Ok("1-4") => Some(WidthRange::OneFour),
                Ok("0-4") => Some(WidthRange::ZeroFour),
                Ok("2-4") => Some(WidthRange::TwoFour),
                _ => {
                    return Err(MlxRunnerError::UnsupportedFeature(
                        "unknown fitted width range".into(),
                    ));
                }
            };
        match std::env::var("AX_DRAFT_EXPERIMENT_FITTED_SUBMIT").as_deref() {
            Err(std::env::VarError::NotPresent) => {}
            Ok(mode @ ("ids" | "pair" | "both")) if depth > 0 && !draft.fitted_oracle => {
                draft.fitted_submit_ids = mode != "pair";
                draft.fitted_pair_fence = mode != "ids";
            }
            _ => {
                return Err(MlxRunnerError::UnsupportedFeature(
                    "fitted submission requires a learned drafter and ids, pair or both".into(),
                ));
            }
        }
        use crate::ax_draft::FittedTail;
        draft.fitted_history_tail =
            match std::env::var("AX_DRAFT_EXPERIMENT_FITTED_HISTORY_TAIL").as_deref() {
                Err(std::env::VarError::NotPresent) => None,
                Ok("1" | "history") => Some(FittedTail::History),
                Ok("repeat") => Some(FittedTail::Repeat),
                Ok("copy") => Some(FittedTail::Copy),
                Ok("supported") => Some(FittedTail::Supported),
                _ => {
                    return Err(MlxRunnerError::UnsupportedFeature(
                        "invalid fitted history tail policy".into(),
                    ));
                }
            };
        if draft.fitted_history_tail.is_some()
            && (!(1..7).contains(&depth)
                || draft.fitted_oracle
                || draft.fitted_selective_pair
                || draft.fitted_adaptive_width.is_some())
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "fitted history tails require one to six learned tokens and a wide verifier".into(),
            ));
        }
        if let Some(range) = draft.fitted_adaptive_width
            && (depth != range.depths()[1] || draft.fitted_oracle)
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "adaptive fitted widths require a learned drafter with the selected maximum depth"
                    .into(),
            ));
        }
        draft.fitted_replay = match std::env::var("AX_DRAFT_EXPERIMENT_FITTED_REPLAY").as_deref() {
            Err(std::env::VarError::NotPresent) => FittedReplay::Off,
            Ok("tail") => FittedReplay::UncertainTail,
            Ok("refresh") => FittedReplay::Refresh,
            Ok("retain") => FittedReplay::Retain,
            Ok("checkpoint-prefill-vote")
                if !draft.fitted_argmax_only && depth > 0 && config.model_family == "qwen3_5" =>
            {
                FittedReplay::CheckpointPrefillVote
            }
            Ok("checkpoint-prefill-witness")
                if !draft.fitted_argmax_only && depth > 0 && config.model_family == "qwen3_5" =>
            {
                FittedReplay::CheckpointPrefillWitness
            }
            Ok("checkpoint-routed-consensus") if !draft.fitted_argmax_only && depth > 0 => {
                FittedReplay::CheckpointRoutedConsensus
            }
            Ok("checkpoint-veto") if !draft.fitted_argmax_only && depth > 0 => {
                FittedReplay::CheckpointVeto
            }
            Ok("checkpoint-adaptive-depth")
                if matches!(depth, 2 | 4)
                    && !draft.fitted_argmax_only
                    && !draft.fitted_oracle
                    && draft.fitted_adaptive_width.is_none() =>
            {
                FittedReplay::CheckpointAdaptiveDepth
            }
            Ok("checkpoint-adaptive") if !draft.fitted_argmax_only && depth > 0 => {
                FittedReplay::CheckpointAdaptive
            }
            Ok("checkpoint-consensus") if !draft.fitted_argmax_only && depth > 0 => {
                FittedReplay::CheckpointConsensus
            }
            Ok("checkpoint-ties") if !draft.fitted_argmax_only && depth > 0 => {
                FittedReplay::CheckpointTies
            }
            Ok("checkpoint-recent") if !draft.fitted_argmax_only && depth > 0 => {
                FittedReplay::CheckpointRecent
            }
            Ok("checkpoint-prefill")
                if !draft.fitted_argmax_only && depth > 0 && config.model_family == "qwen3_5" =>
            {
                FittedReplay::CheckpointPrefill
            }
            Ok("checkpoint-direct") if !draft.fitted_argmax_only && depth > 0 => {
                FittedReplay::CheckpointDirect
            }
            Ok("checkpoint") if !draft.fitted_argmax_only && depth > 0 => FittedReplay::Checkpoint,
            Ok("guarded-rescore") if !draft.fitted_keep_ties && !draft.fitted_argmax_only => {
                FittedReplay::GuardedRescore
            }
            Ok("rescore") if !draft.fitted_keep_ties && !draft.fitted_argmax_only => {
                FittedReplay::Rescore
            }
            Ok("partial") => FittedReplay::Partial,
            _ => {
                return Err(MlxRunnerError::UnsupportedFeature(
                    "invalid fitted replay policy".into(),
                ));
            }
        };
        draft.fitted_lead_acceptance =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_LEAD_ACCEPTANCE")
                .is_some_and(|v| v == "1");
        if draft.fitted_lead_acceptance
            && (!draft.fitted_replay.routes_on_acceptance() || draft.fitted_oracle)
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "lead acceptance needs learned proposals and an acceptance-routed verifier".into(),
            ));
        }
        draft.fitted_bf16_bonus =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_BF16_BONUS").is_some_and(|v| v == "1");
        if draft.fitted_bf16_bonus && draft.fitted_replay != FittedReplay::CheckpointRoutedConsensus
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "BF16 bonus verification requires checkpoint-routed-consensus".into(),
            ));
        }
        match std::env::var("AX_DRAFT_EXPERIMENT_FITTED_NATIVE_BONUS").as_deref() {
            Ok("1") => draft.fitted_native_bonus = true,
            Ok(value @ ("canonical" | "boundary" | "guarded-anchor")) => {
                draft.fitted_anchor_recheck = value == "guarded-anchor";
                draft.fitted_native_boundary = value != "canonical";
                draft.fitted_native_bonus = true;
                draft.fitted_canonical_bonus = true;
            }
            Ok("0") | Err(std::env::VarError::NotPresent) => {}
            _ => {
                return Err(MlxRunnerError::UnsupportedFeature(
                    "invalid native bonus verification policy".into(),
                ));
            }
        }
        if let Ok(value) = std::env::var("AX_DRAFT_EXPERIMENT_FITTED_WITNESS_SERIAL_LAYERS") {
            let layers = value.parse::<usize>().ok().filter(|&n| {
                n <= config.layer_count
                    && config.model_family == "qwen3_5"
                    && config.hidden_size_per_layer_input == 0
                    && config.global_sliding_window.is_none()
                    && config.layer_configs.iter().all(|l| l.kv_source_layer.is_none() && l.sliding_window.is_none())
                    && matches!(draft.fitted_replay, FittedReplay::CheckpointPrefillWitness | FittedReplay::CheckpointPrefillVote)
            }).ok_or_else(|| MlxRunnerError::UnsupportedFeature("witness serial layers require a valid prefix of the unshared Qwen 3.5 target and a prefill witness".into()))?;
            draft.fitted_witness_serial_layers = Some(layers);
        }
        if let Ok(value) = std::env::var("AX_DRAFT_EXPERIMENT_FITTED_WITNESS_SINGLETON_TAIL") {
            draft.fitted_witness_singleton_tail = value
                .parse::<usize>()
                .ok()
                .filter(|&n| {
                    n <= 64
                        && matches!(
                            draft.fitted_replay,
                            FittedReplay::CheckpointPrefillWitness
                                | FittedReplay::CheckpointPrefillVote
                        )
                })
                .ok_or_else(|| {
                    MlxRunnerError::UnsupportedFeature(
                        "witness singleton tail requires a prefill witness and 0 to 64 inputs"
                            .into(),
                    )
                })?;
        }
        if draft.fitted_native_bonus
            && (draft.fitted_bf16_bonus
                || !matches!(
                    draft.fitted_replay,
                    FittedReplay::CheckpointRoutedConsensus
                        | FittedReplay::CheckpointPrefillWitness
                        | FittedReplay::CheckpointPrefillVote
                ))
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "native bonus requires routed consensus or its prefill witness and a single bonus policy".into(),
            ));
        }
        draft.fitted_grouped_replay =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_GROUPED_REPLAY").is_some_and(|v| v == "1");
        draft.fitted_journal_ffn =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_JOURNAL_FFN").is_some_and(|v| v == "1");
        draft.fitted_overlap_recovery =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_OVERLAP_RECOVERY")
                .is_some_and(|v| v == "1");
        if draft.fitted_overlap_recovery && !draft.fitted_journal_ffn {
            return Err(MlxRunnerError::UnsupportedFeature(
                "overlapped recovery requires journal FFN".into(),
            ));
        }
        if draft.fitted_journal_ffn
            && (config.model_family != "qwen3_5"
                || !draft.fitted_grouped_replay
                || !draft.fitted_replay.uses_checkpoint()
                || draft.fitted_replay == FittedReplay::CheckpointPrefill)
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "journal FFN requires grouped singleton history for Qwen 3.5".into(),
            ));
        }
        if draft.fitted_grouped_replay
            && matches!(
                draft.fitted_replay,
                FittedReplay::Off
                    | FittedReplay::Retain
                    | FittedReplay::Rescore
                    | FittedReplay::GuardedRescore
            )
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "grouped fitted replay requires prefix reconstruction".into(),
            ));
        }
        draft.fitted_deferred_fold =
            std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_DEFERRED_FOLD").is_some_and(|v| v == "1");
        if let Ok(value) = std::env::var("AX_DRAFT_EXPERIMENT_FITTED_SERIAL_PREFIX")
            .or_else(|_| std::env::var("AX_DRAFT_EXPERIMENT_FITTED_SERIAL_GDN"))
        {
            draft.fitted_serial_prefix = value
                .parse::<usize>()
                .ok()
                .filter(|&n| {
                    (1..=config.layer_count).contains(&n)
                        && config.model_family == "qwen3_5"
                        && config.hidden_size_per_layer_input == 0
                        && config.global_sliding_window.is_none()
                        && config
                            .layer_configs
                            .iter()
                            .all(|l| l.kv_source_layer.is_none() && l.sliding_window.is_none())
                })
                .ok_or_else(|| {
                    MlxRunnerError::UnsupportedFeature(
                        "serial prefix requires unshared dense Qwen target layers".into(),
                    )
                })?;
        }
        if draft.fitted_serial_core
            && (draft.fitted_serial_prefix != 0 || config.model_family != "qwen3_5")
        {
            return Err(MlxRunnerError::UnsupportedFeature(
                "serial GDN core requires a Qwen 3.5-family target without full-layer serialization".into(),
            ));
        }
        if let Ok(offset) = std::env::var("AX_DRAFT_EXPERIMENT_FITTED_LAYER_AUDIT_OFFSET") {
            draft.fitted_audit_offset = Some(offset.parse().map_err(|_| {
                MlxRunnerError::UnsupportedFeature("invalid fitted layer audit offset".into())
            })?);
        }
        if let Some(value) = std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_FIRST_MARGIN") {
            draft.fitted_first_margin = value
                .to_str()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0);
            if draft.fitted_first_margin.is_none()
                || depth != 4
                || draft.fitted_oracle
                || draft.fitted_deferred_fold
                || draft.fitted_adaptive_width.is_some()
                || draft.fitted_replay == FittedReplay::CheckpointAdaptiveDepth
            {
                return Err(MlxRunnerError::UnsupportedFeature(
                    "first-proposal margin needs a finite nonnegative threshold and a fixed maximum depth of four".into(),
                ));
            }
        }
        if let Some(value) = std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_LOW_DEPTH") {
            draft.fitted_low_depth = value
                .to_str()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|d| (1..=3).contains(d) && draft.fitted_first_margin.is_some())
                .ok_or_else(|| {
                    MlxRunnerError::UnsupportedFeature(
                        "low-confidence depth must be 1 through 3 with a first-proposal margin"
                            .into(),
                    )
                })?;
        }
        let mut runtime = crate::hardware::nax_verify_kernel_status_with_port();
        if runtime.mlx_version.is_none() {
            runtime.mlx_version = mlx_sys::runtime_version().ok();
        }
        tracing::info!(runtime = %serde_json::json!(runtime), "AX fitted verification runtime");
        tracing::info!(depth, keep_ties = draft.fitted_keep_ties, adjacent_margin = draft.fitted_adjacent_margin, bf16_bonus = draft.fitted_bf16_bonus, native_bonus = draft.fitted_native_bonus, native_boundary = draft.fitted_native_boundary, journal_ffn = draft.fitted_journal_ffn, overlap_recovery = draft.fitted_overlap_recovery, canonical_bonus = draft.fitted_canonical_bonus, witness_singleton_tail = draft.fitted_witness_singleton_tail, witness_serial_layers = ?draft.fitted_witness_serial_layers, margin_rows = ?draft.fitted_margin_rows, lead_acceptance = draft.fitted_lead_acceptance, first_margin = ?draft.fitted_first_margin, low_depth = draft.fitted_low_depth, history_tail = draft.fitted_history_tail.is_some(), tail_policy = ?draft.fitted_history_tail, selective_pair = draft.fitted_selective_pair, submit_ids = draft.fitted_submit_ids, pair_fence = draft.fitted_pair_fence, arithmetic = ?draft.fitted_window, replay = ?draft.fitted_replay, grouped = draft.fitted_grouped_replay, deferred_fold = draft.fitted_deferred_fold, serial_prefix = draft.fitted_serial_prefix, serial_core = draft.fitted_serial_core, gdn_inputs = ?draft.fitted_gdn_inputs, row_qmv = draft.fitted_row_qmv, adaptive_width = draft.fitted_adaptive_width.is_some(), width_range = ?draft.fitted_adaptive_width, oracle = draft.fitted_oracle, argmax_only = draft.fitted_argmax_only, "AX fitted draft uses causal target verification");
        draft.fitted_mtp_depth = Some(depth);
        draft.resident_prefix_recheck = true;
    }
    Ok(Some(draft))
}

pub(super) fn eligible(
    context: Option<&RunnerRequestContext>,
    sampling: MlxSamplingParams,
    is_greedy: bool,
) -> bool {
    is_greedy
        && !sampling.uses_logits_processors()
        && context.is_some_and(|ctx| {
            !ctx.tool_call_mode
                && !ctx.structured_output_mode
                && ctx.max_think_tokens.is_none()
                && ctx.answer_reserve_tokens.is_none()
        })
}

impl MlxRunner {
    pub(super) fn prefill_ax_draft(
        &self,
        draft: &AxDraft,
        state: &mut RequestState,
        prompt: &[u32],
        chunk_size: usize,
        prepared: Option<ContextAdmission>,
    ) -> Result<u32, String> {
        let fitted = draft.fitted_mtp_depth.is_some();
        let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(!fitted);
        let mut fitted_cache = None;
        let (anchor, hidden) = if fitted {
            let history_cap = crate::fastpath::mtp_warmup_cap();
            let retained = if history_cap == 0 {
                prompt.len()
            } else {
                prompt.len().min(history_cap)
            };
            if retained == 0 {
                return Err("empty fitted draft prompt".into());
            }
            let start = prompt.len() - retained;
            let absolute_start = state.cache.seq_len() + start;
            let last_layer = self
                .weights
                .layers
                .len()
                .checked_sub(1)
                .ok_or("missing target layers")?;
            let scope = crate::model::layer_capture::capture_fitted_prompt(
                last_layer,
                i32::try_from(retained).map_err(|_| "fitted prompt too long")?,
                absolute_start,
            );
            let anchor = crate::generate::chunked_prefill(
                &self.cfg,
                &self.weights,
                prompt,
                &mut state.cache,
                chunk_size,
                MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt),
                &mut state.rng,
            );
            let (mut layers, _) = crate::model::layer_capture::take_accumulated()
                .ok_or("missing fitted draft prompt history")?;
            drop(scope);
            let rows = layers.pop().ok_or("missing fitted draft final layer")?;
            if rows.shape()[1] as usize != retained {
                return Err("invalid fitted draft prompt alignment".into());
            }
            let hist = mlx_sys::rms_norm(
                &rows,
                Some(self.weights.final_norm()),
                self.cfg.rms_norm_eps,
                None,
            );
            let prior = retained - 1;
            let mut cache = MlxKVCache::new(1);
            cache.rope_offset = absolute_start;
            if prior > 0 {
                let h = mlx_sys::slice(
                    &hist,
                    &[0, 0, 0],
                    &[1, prior as i32, hist.shape()[2]],
                    &[1, 1, 1],
                    None,
                );
                let cache_offset = cache.rope_offset;
                mtp::mtp_warmup_cache_kv_batched(
                    self.weights.mtp.as_ref().ok_or("missing fitted draft")?,
                    &h,
                    &prompt[start + 1..],
                    &self.weights,
                    &mut cache,
                    &self.cfg,
                    cache_offset,
                );
            }
            fitted_cache = Some(cache);
            (
                anchor,
                mlx_sys::slice(
                    &hist,
                    &[0, prior as i32, 0],
                    &hist.shape(),
                    &[1, 1, 1],
                    None,
                ),
            )
        } else {
            draft.features().capture_last(prompt.len(), || {
                Ok(chunked_prefill_with_final_hidden(
                    &self.cfg,
                    &self.weights,
                    prompt,
                    &mut state.cache,
                    chunk_size,
                    MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt),
                    &mut state.rng,
                ))
            })?
        };
        try_eval(&[&hidden])?;
        let mut ngram = NgramTable::new();
        ngram.feed(prompt);
        ngram.feed(&[anchor]);
        let suffix_history = (draft.suffix_table.is_some()
            || draft.resident_copy.is_some()
            || draft.fitted_history_tail == Some(crate::ax_draft::FittedTail::Copy))
        .then(|| {
            let mut history = SuffixHistory::default();
            history.feed(prompt);
            history.feed(&[anchor]);
            history
        });
        let context_direct_decode = draft.context_direct_decode && prepared.is_some();
        let resident = match prepared {
            Some(admission) => Some(admission.into_state()),
            None => draft
                .resident
                .as_ref()
                .map(|small| small.prefill(prompt, chunk_size))
                .transpose()?,
        };
        if draft.context_direct_decode {
            tracing::info!(target: "ax_engine_mlx::runner", direct_scope = context_direct_decode,
                           "AX Draft request decode profile");
        }
        let audit = fitted
            && (draft.fitted_oracle
                || std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_AUDIT").is_some_and(|v| v == "1"));
        let fitted_profile_rivals = fitted
            && std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_PROFILE_RIVALS")
                .is_some_and(|v| v == "1");
        let fitted_profile_margins = fitted
            && std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_PROFILE_MARGINS")
                .is_some_and(|v| v == "1");
        let fitted_profile_first = fitted
            && std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_PROFILE_FIRST")
                .is_some_and(|v| v == "1");
        let fitted_profile_prompt = (fitted_profile_first || fitted_profile_margins).then(|| {
            use sha2::{Digest, Sha256};
            let mut hash = Sha256::new();
            for &id in prompt {
                hash.update(id.to_le_bytes());
            }
            format!("{:x}", hash.finalize())
        });
        state.ax_draft = Some(AxDraftRequest {
            fitted_profile_prompt,
            fitted_profile_margins,
            fitted_profile_rivals,
            fitted_state_dir: fitted_profile_rivals
                .then(|| std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_STATE_DIR"))
                .flatten()
                .map(Into::into),
            fitted_checkpoint: draft
                .fitted_replay
                .uses_checkpoint()
                .then(|| FittedCheckpoint::new(&state.cache)),
            fitted_reference: audit.then(|| state.cache.clone()),
            fitted_cache,
            fitted_pending: None,
            fitted_width: draft.fitted_adaptive_width.map(FittedWidth::new),
            anchor,
            hidden,
            ngram,
            suffix_history,
            resident,
            context_direct_decode,
        });
        Ok(anchor)
    }

    pub(super) fn decode_ax_draft(
        &self,
        state: &mut RequestState,
        input_tokens: &[u32],
        expected_offset: usize,
        remaining: usize,
        terminal_ids: &[u32],
    ) -> Result<Vec<u32>, String> {
        let draft = self.ax_draft.as_ref().ok_or("missing AX Draft model")?;
        let request = state.ax_draft.as_mut().ok_or("missing AX Draft state")?;
        let scheduled_anchor = state
            .next_model_last_token
            .or_else(|| input_tokens.last().copied())
            .ok_or("missing AX Draft anchor token")?;
        let anchor = request.anchor;
        if scheduled_anchor != anchor || state.cache.seq_len() != expected_offset {
            return Err("AX Draft cache or anchor is out of sync with the request".into());
        }
        let target = (&self.cfg, self.weights.as_ref());
        // Resident proposals, singletons and partial-block rechecks inherit this
        // scope. Multi-row resident verification selects its arithmetic explicitly.
        let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(
            draft.fitted_mtp_depth.is_none()
                && !(request.context_direct_decode && request.resident.is_some()),
        );
        let final_step = remaining <= 1;
        let ngram = (!final_step && request.resident.is_none() && draft.fitted_mtp_depth.is_none())
            .then(|| request.ngram.predict(1).into_iter().next())
            .flatten();
        let suffix = (|| {
            let table = draft.suffix_table.as_ref()?;
            let history = request.suffix_history.as_mut()?;
            let mut proposals =
                table.propose(history.tokens(), ngram, remaining.saturating_sub(1))?;
            if let Some(stop) = proposals
                .iter()
                .position(|token| terminal_ids.contains(token))
            {
                proposals.truncate(stop);
            }
            (proposals.len() >= 2).then_some(proposals)
        })();
        let wide = suffix.and_then(|proposals| {
            // Publish the wide route only after verification and any exact
            // recheck succeed. The pair fallback still owns the original KV.
            let mut staged = state.cache.clone();
            match draft.verify_relaxed_suffix(target, &mut staged, anchor, &proposals) {
                Ok(round) => {
                    state.cache = staged;
                    Some((round, proposals.len()))
                }
                Err(error) => {
                    tracing::debug!(%error, "AX Draft suffix verification declined");
                    None
                }
            }
        });
        let mut proposed_block = 0;
        let mut history_tail_count = 0;
        let mut copied = false;
        let audit_boundary = request
            .fitted_reference
            .as_ref()
            .map(|_| state.cache.clone());
        let width_started = request
            .fitted_width
            .as_ref()
            .map(|_| std::time::Instant::now());
        // A released journal under this policy denotes a canonical target
        // cache. Later singletons consume the unconsumed anchor exactly once.
        let direct_tail = draft.fitted_replay == FittedReplay::CheckpointDirect
            && request.fitted_checkpoint.is_none();
        let round = if direct_tail {
            draft.singleton(target, &mut state.cache, anchor, false)?
        } else if let (Some(cache), Some(depth)) =
            (&mut request.fitted_cache, draft.fitted_mtp_depth)
        {
            let depth = request
                .fitted_width
                .as_ref()
                .map_or(depth, FittedWidth::depth);
            let depth = draft
                .fitted_replay
                .learned_depth(depth, request.fitted_checkpoint.as_ref());
            if depth == 0 || final_step {
                let direct = draft.singleton(target, &mut state.cache, anchor, false)?;
                if depth == 0 && !final_step && request.fitted_width.is_some() {
                    // The target consumed this anchor. Save its predecessor so
                    // the next learned round can catch up its private KV once.
                    mtp::append_committed_mtp_row(
                        &mut request.fitted_pending,
                        &request.hidden,
                        anchor,
                    );
                }
                direct
            } else if draft.fitted_oracle {
                let reference = request
                    .fitted_reference
                    .as_ref()
                    .ok_or("missing oracle reference")?;
                proposed_block = depth.min(remaining - 1);
                let proposals =
                    draft.fitted_oracle_proposals(target, reference, anchor, proposed_block)?;
                draft.verify_fitted_tokens(
                    target,
                    &mut state.cache,
                    anchor,
                    &proposals,
                    terminal_ids,
                    request.fitted_checkpoint.as_mut(),
                )?
            } else {
                let head = self.weights.mtp.as_ref().ok_or("missing fitted proposer")?;
                let mut proposed = Vec::with_capacity(depth.min(remaining - 1));
                let (mut h, mut token, boundary) =
                    if let Some((history, mut tokens)) = request.fitted_pending.take() {
                        // KV already ends just after the previous input anchor.
                        // Append each accepted token and this round’s anchor once;
                        // only the anchor needs an attention output and a proposal.
                        tokens.push(anchor);
                        let rows = mlx_sys::concatenate(&[&history, &request.hidden], 1, None);
                        let position = cache.rope_offset + cache.seq_len();
                        let (h, first) = mtp::mtp_fold_committed_last_row(
                            head,
                            &rows,
                            &tokens,
                            &self.weights,
                            cache,
                            &self.cfg,
                            position,
                        )
                        .ok_or("invalid fitted draft committed fold")?;
                        proposed.push(first.clone());
                        (h, first, cache.seq_len())
                    } else {
                        let token = MlxArray::from_raw_data(
                            (&anchor as *const u32).cast(),
                            4,
                            &[1],
                            mlx_sys::MlxDtype::Uint32,
                        );
                        (request.hidden.clone(), token, cache.seq_len() + 1)
                    };
                let prompt_id = request.fitted_profile_prompt.as_deref();
                let profile = prompt_id.filter(|_| !request.fitted_profile_margins);
                let mut score_pairs = Vec::new();
                let mut rival_ids = Vec::new();
                let mut rival_values = Vec::new();
                let mut draft_states = Vec::new();
                if request.fitted_profile_margins && !proposed.is_empty() {
                    return Err(
                        "draft confidence profiling requires an unfused first proposal".into(),
                    );
                }
                let mut first_hidden =
                    (profile.is_some() && !proposed.is_empty()).then(|| h.clone());
                let max_learned = depth.min(remaining - 1);
                let mut learned_limit = max_learned;
                while proposed.len() < learned_limit {
                    let new = mtp::fitted_proposal_forward(
                        head,
                        &h,
                        &token,
                        &self.weights,
                        cache,
                        &self.cfg,
                        proposed.len(),
                    );
                    h = mtp::mtp_hidden_post_norm(&new, head, &self.cfg);
                    if request.fitted_state_dir.is_some() {
                        draft_states.push(h.clone());
                    }
                    let width_threshold = draft
                        .fitted_first_margin
                        .filter(|_| proposed.is_empty() && max_learned > draft.fitted_low_depth);
                    // The folded path has already appended position one. Its next
                    // proposal must use the same suffix readout as an ordinary chain.
                    let readout = if proposed.is_empty() {
                        head.compact_readout.as_ref()
                    } else {
                        draft
                            .fitted_suffix_readout
                            .as_ref()
                            .or(head.compact_readout.as_ref())
                    }
                    .ok_or("fitted draft needs a compact readout")?;
                    token = if request.fitted_profile_margins || width_threshold.is_some() {
                        let (token, pair) = if request.fitted_profile_rivals {
                            let (winner, ids, values) = readout.profiled_rivals(&h, &self.cfg);
                            let pair = mlx_sys::topk(&values, 2, None);
                            rival_ids.push(ids);
                            rival_values.push(values);
                            (winner, pair)
                        } else {
                            readout.profiled_token(&h, &self.cfg)
                        };
                        if let Some(threshold) = width_threshold {
                            try_eval(&[&pair, &token])?;
                            if !continue_after_first_proposal(pair.data_f32(), threshold) {
                                learned_limit = draft.fitted_low_depth;
                            }
                        }
                        if request.fitted_profile_margins {
                            score_pairs.push(pair);
                        }
                        token
                    } else {
                        readout.greedy_token(&h, &self.cfg)
                    };
                    if profile.is_some() && proposed.is_empty() {
                        first_hidden = Some(h.clone());
                    }
                    proposed.push(token.clone());
                }
                proposed_block = proposed.len();
                let refs = proposed.iter().collect::<Vec<_>>();
                let proposals = mlx_sys::concatenate(&refs, 0, None);
                let proposals = if let Some(tail) = draft.fitted_history_tail {
                    let (width, forecast) = tail.plan(
                        &request.ngram,
                        request.suffix_history.as_mut(),
                        terminal_ids,
                        proposed_block,
                        remaining - 1,
                    );
                    history_tail_count = width - proposed_block;
                    proposed_block = width;
                    crate::ax_draft::fitted_history_proposals(&proposals, &forecast, width)
                } else {
                    proposals
                };
                let verified = draft.verify_fitted_tokens(
                    target,
                    &mut state.cache,
                    anchor,
                    &proposals,
                    terminal_ids,
                    request.fitted_checkpoint.as_mut(),
                )?;
                if request.fitted_profile_margins {
                    // This is an untimed diagnostic. Do not read individual logits
                    // while the autoregressive proposal graph is being constructed.
                    let pairs =
                        mlx_sys::concatenate(&score_pairs.iter().collect::<Vec<_>>(), 0, None);
                    let combine = |xs: &[MlxArray]| {
                        mlx_sys::concatenate(&xs.iter().collect::<Vec<_>>(), 0, None)
                    };
                    let rivals = request
                        .fitted_profile_rivals
                        .then(|| (combine(&rival_ids), combine(&rival_values)));
                    if let Some((ids, values)) = &rivals {
                        try_eval(&[&pairs, &proposals, ids, values])?;
                        tracing::info!(prompt = prompt_id.expect("rival trace has prompt id"), offset=expected_offset,
                            ids=?ids.data_u32(), values=?values.data_f32(), "AX fitted draft position rivals");
                    } else {
                        try_eval(&[&pairs, &proposals])?;
                    }
                    let learned = &proposals.data_u32()[..score_pairs.len()];
                    tracing::info!(
                        prompt = prompt_id.expect("confidence trace has prompt id"), offset = expected_offset,
                        remaining, ?learned, accepted = verified.accepted, published = ?verified.tokens,
                        scores = ?pairs.data_f32(), ?terminal_ids, rechecked = verified.rechecked_tail,
                        "AX fitted draft position scores"
                    );
                }
                if let Some(directory) = &request.fitted_state_dir {
                    save_fitted_state_pairs(
                        directory,
                        prompt_id.ok_or("fitted states require position scores")?,
                        expected_offset,
                        remaining,
                        &draft_states,
                        &verified,
                    )?;
                }
                if let (Some(prompt), Some(hidden)) = (profile, first_hidden) {
                    let readout = head
                        .compact_readout
                        .as_ref()
                        .ok_or("first-proposal profiling needs a compact readout")?;
                    let groups = std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_PROFILE_GROUPS")
                        .is_some_and(|v| v == "1");
                    let profile = readout.profile_first(&hidden, &self.cfg, groups)?;
                    let label = verified.tokens[0];
                    let hit = verified.accepted > 0;
                    tracing::info!(prompt, offset=expected_offset, anchor, label, hit, ids=?profile.ids, scores=?profile.scores, "AX fitted first-proposal candidates");
                    if let Some(groups) = profile.group_scores {
                        tracing::info!(
                            prompt,
                            offset = expected_offset,
                            ?groups,
                            "AX fitted first-proposal group scores"
                        );
                    }
                }
                let rows = if verified.accepted == 0 {
                    &request.hidden
                } else {
                    verified
                        .committed_predecessors
                        .as_ref()
                        .filter(|h| {
                            h.shape() == [1, verified.accepted as i32, self.cfg.hidden_size as i32]
                        })
                        .ok_or("missing or misaligned fitted draft accepted history")?
                };
                if draft.fitted_deferred_fold && verified.accepted > 0 {
                    if !cache.trim_to(boundary) {
                        return Err("invalid fitted draft accepted boundary".into());
                    }
                    request.fitted_pending =
                        Some((rows.clone(), verified.tokens[..verified.accepted].to_vec()));
                } else if !mtp::mtp_refold_accepted_cache_kv_batched(
                    head,
                    rows,
                    &verified.tokens[..verified.accepted],
                    &self.weights,
                    cache,
                    &self.cfg,
                    boundary,
                ) {
                    return Err("failed to retain fitted draft KV boundary".into());
                }
                verified
            }
        } else if let (Some(small), Some(small_state)) = (&draft.resident, &mut request.resident) {
            let mut staged = state.cache.clone();
            let copy = draft
                .resident_copy
                .filter(|_| small_state.can_defer(expected_offset))
                .and_then(|mode| {
                    request
                        .suffix_history
                        .as_mut()?
                        .copied_continuation(remaining, terminal_ids)
                        .map(|proposals| (mode, proposals))
                });
            let round = if let Some((mode, proposals)) = copy {
                let verified =
                    draft.verify_resident_window(target, &mut staged, anchor, proposals, mode)?;
                small_state.defer_verified(anchor, &proposals[..verified.accepted]);
                proposed_block = proposals.len();
                copied = true;
                verified
            } else {
                let candidate = small.propose(
                    small_state,
                    anchor,
                    expected_offset,
                    remaining,
                    terminal_ids,
                    &request.hidden,
                )?;
                proposed_block = candidate.proposals.len();
                let round = match candidate.proposals.as_slice() {
                    [] => draft.singleton(target, &mut staged, anchor, false),
                    [proposal] => {
                        // The selective two-row MXFP4 verifier requires the exact profile.
                        // EOS can truncate even a width-three resident to one proposal.
                        let _pair_scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
                        draft.verify_proposed_pair(target, &mut staged, anchor, *proposal, None)
                    }
                    block => draft.verify_resident_window(
                        target,
                        &mut staged,
                        anchor,
                        block,
                        WindowArithmetic::Throughput,
                    ),
                }?;
                candidate.commit(small_state, round.accepted)?;
                round
            };
            state.cache = staged;
            round
        } else if let Some((round, width)) = wide {
            proposed_block = width;
            round
        } else if final_step {
            draft.singleton(target, &mut state.cache, anchor, false)?
        } else if let Some(proposal) = ngram {
            draft.verify_proposed_pair(target, &mut state.cache, anchor, proposal, None)?
        } else {
            draft.decode_round(
                target,
                &mut state.cache,
                &request.hidden,
                anchor,
                2,
                2,
                Some(draft.proposal_margin()),
                None,
            )?
        };
        if let Some(checkpoint) = &mut request.fitted_checkpoint {
            checkpoint.record(expected_offset, anchor, &round.tokens)?;
            if draft.fitted_replay.routes_on_acceptance() {
                let learned = proposed_block - history_tail_count;
                checkpoint.observe_learned(
                    learned,
                    round.accepted.min(learned),
                    draft.fitted_replay,
                    draft.fitted_lead_acceptance,
                );
            }
            if draft
                .fitted_replay
                .uses_recent_history(checkpoint.high_acceptance())
            {
                checkpoint.retain_recent_boundary(&state.cache)?;
            }
        }
        if draft.fitted_replay == FittedReplay::CheckpointDirect && round.verify_fallback {
            // The recovery has already committed the canonical target prefix.
            request.fitted_checkpoint = None;
            request.fitted_cache = None;
            request.fitted_width = None;
            request.fitted_pending = None;
        }
        if let (Some(mut boundary), Some(reference)) =
            (audit_boundary, &mut request.fitted_reference)
        {
            // Both singlestep trajectories consume the *published* prefix. The
            // first starts from this block's actual KV; the second has advanced
            // one row at a time all the way from the target prefill.
            let mut input = anchor;
            for (row, &chosen) in round.tokens.iter().enumerate() {
                let local = draft.singleton(target, &mut boundary, input, false)?.tokens[0];
                let sequential = draft.singleton(target, reference, input, false)?.tokens[0];
                if chosen != local || local != sequential {
                    tracing::info!(
                        offset = expected_offset,
                        row,
                        chosen,
                        local,
                        sequential,
                        proposed = proposed_block,
                        accepted = round.accepted,
                        fallback = round.verify_fallback,
                        tail_recheck = round.rechecked_tail,
                        "AX fitted verifier divergence"
                    );
                }
                input = chosen;
            }
        }
        if draft.fitted_trace_margins {
            tracing::info!(offset = expected_offset, emitted = ?round.tokens, fallback = round.verify_fallback, tail = round.rechecked_tail, "AX fitted post-recheck decision");
        }
        request.hidden = round.next_hidden;
        let output = apply_decode_result(state, &round.tokens, terminal_ids);
        let accepted = round.accepted.min(output.len());
        let proposed = proposed_block.max(usize::from(round.rows > 1));
        let source = if draft.fitted_mtp_depth.is_none()
            && (copied || ngram.is_some() || (proposed_block > 0 && draft.resident.is_none()))
        {
            MtpDraftSource::Ngram
        } else {
            MtpDraftSource::Mtp
        };
        let mut sources = [source; MAX_RESIDENT_DEPTH];
        let learned = proposed - history_tail_count;
        sources[learned..proposed].fill(MtpDraftSource::Ngram);
        state.mtp_telemetry.record_step(
            proposed,
            accepted,
            &sources[..proposed],
            None,
            accepted.min(learned),
        );
        if proposed == 0 && !final_step {
            state.mtp_telemetry.record_direct_fallback();
        }
        if let Some(request) = &mut state.ax_draft {
            if let (Some(controller), Some(started)) = (&mut request.fitted_width, width_started)
                && output.len() < remaining
                && !output.last().is_some_and(|id| terminal_ids.contains(id))
            {
                controller.observe(
                    proposed_block,
                    output.len(),
                    started.elapsed().as_secs_f64(),
                );
            }
            if let Some(&anchor) = output.last() {
                request.anchor = anchor;
            }
            if !direct_tail {
                request.ngram.feed(&output);
            }
            if let Some(history) = request.suffix_history.as_mut() {
                history.feed(&output);
            }
        }
        Ok(output)
    }
}
