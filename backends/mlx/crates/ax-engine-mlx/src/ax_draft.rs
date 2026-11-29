//! Experimental AX drafter and its native MLX verification round.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use mlx_sys::ops::silu;
use mlx_sys::{
    MlxArray, MlxDtype, add, argmax, argpartition_axis, astype, concatenate, contiguous, equal,
    expand_dims, load_safetensors, matmul, max_axis, multiply, put_along_axis, reshape, rms_norm,
    slice, slice_last_dim, take, take_along_axis, topk_axis, transpose, try_eval, where_cond,
    zeros,
};
use serde::{Deserialize, Serialize};

use crate::dflash2_tree::{TreeLayout, accepted_path, build_tree_layout};
use crate::kv_cache::MlxKVCache;
use crate::model::draft_tree::{commit_tree_path, forward_tree_verify, model_takes_tree};
use crate::model::layer_capture;
use crate::model::{
    ModelConfig, forward_all_positions_with_post_norm_ids, forward_greedy_with_hidden_and_schedule,
    replay_linear_attention_mtp_prefix,
};
use crate::weights::ModelWeights;

pub use crate::model::shared::AxDraftMxfp4Projection;

#[cfg(target_os = "macos")]
mod cpu_proposal;

pub(crate) mod fitted_width;
pub(crate) mod resident;
mod resident_adapter;
pub(crate) mod resident_gate;
mod resident_width;
pub(crate) mod suffix;

const TOP_K: i32 = 8;
pub const AX_DRAFT_MAX_NGRAM_DEPTH: usize = 4;

#[derive(Deserialize)]
struct Config {
    version: u32,
    hidden_size: i32,
    target_vocab_size: usize,
    width: i32,
    depth: i32,
    rank: i32,
    vocabulary: Vec<u32>,
    #[serde(default)]
    tap_layers: Vec<usize>,
    #[serde(default = "default_proposal_margin")]
    proposal_margin: f32,
}

fn default_proposal_margin() -> f32 {
    1.0
}

/// Intermediate post-layer rows followed by the final post-norm row.
#[derive(Clone, Default)]
pub struct AxDraftFeatures(Vec<usize>);

impl AxDraftFeatures {
    pub fn new(layers: Vec<usize>, target: &ModelConfig) -> Result<Self, String> {
        if layers.windows(2).any(|pair| pair[0] >= pair[1])
            || layers.iter().any(|&layer| layer >= target.layer_count)
        {
            return Err("AX Draft taps must be unique, increasing target layer indices".into());
        }
        Ok(Self(layers))
    }

    pub fn layers(&self) -> &[usize] {
        &self.0
    }

    pub fn capture<T>(
        &self,
        forward: impl FnOnce() -> Result<(T, MlxArray), String>,
    ) -> Result<(T, MlxArray), String> {
        if self.0.is_empty() {
            return forward();
        }
        let _guard = layer_capture::capture_layers(&self.0);
        let (value, final_hidden) = forward()?;
        let features = layer_capture::take().ok_or("AX Draft target omitted a required tap")?;
        Ok((value, self.pack(features, final_hidden)?))
    }

    /// Return an uncombined tap so a benchmark can synchronize it independently.
    #[doc(hidden)]
    pub fn capture_single<T>(&self, forward: impl FnOnce() -> T) -> Result<(T, MlxArray), String> {
        if self.0.len() != 1 {
            return Err("independent tap capture requires exactly one target layer".into());
        }
        let _guard = layer_capture::capture_layers(&self.0);
        let value = forward();
        let tap = layer_capture::take()
            .and_then(|mut taps| taps.pop())
            .ok_or("AX Draft target omitted the timed tap")?;
        Ok((value, tap))
    }

    pub fn capture_last<T>(
        &self,
        expected_rows: usize,
        forward: impl FnOnce() -> Result<(T, MlxArray), String>,
    ) -> Result<(T, MlxArray), String> {
        let last = |array: &MlxArray| {
            let shape = array.shape();
            slice(array, &[0, shape[1] - 1, 0], &shape, &[1, 1, 1], None)
        };
        if self.0.is_empty() {
            let (value, hidden) = forward()?;
            return Ok((value, last(&hidden)));
        }
        // Count every layer's rows to reject stale taps from earlier chunks.
        let _guard = layer_capture::capture_layers_accumulating(&self.0, 1);
        let (value, final_hidden) = forward()?;
        let (features, rows) =
            layer_capture::take_accumulated().ok_or("AX Draft target omitted prefill tap rows")?;
        if usize::try_from(rows).ok() != Some(expected_rows) {
            return Err("AX Draft tap rows do not cover the complete prefill".into());
        }
        Ok((value, self.pack(features, last(&final_hidden))?))
    }

    fn pack(
        &self,
        mut features: Vec<MlxArray>,
        final_hidden: MlxArray,
    ) -> Result<MlxArray, String> {
        if features.len() != self.0.len()
            || features
                .iter()
                .any(|feature| feature.shape() != final_hidden.shape())
        {
            return Err("AX Draft tap and final hidden rows have different dimensions".into());
        }
        features.push(final_hidden);
        let arrays: Vec<_> = features.iter().collect();
        Ok(concatenate(&arrays, 2, None))
    }
}

#[cfg(test)]
mod feature_tests {
    use super::*;

    fn rows(values: &[f32]) -> MlxArray {
        MlxArray::from_raw_data(
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            &[1, values.len() as i32, 1],
            MlxDtype::Float32,
        )
    }

    #[test]
    fn last_prefill_row_keeps_tap_order_across_chunks() -> Result<(), String> {
        let features = AxDraftFeatures(vec![2, 5]);
        let (_, hidden) = features.capture_last(3, || {
            layer_capture::observe(2, &rows(&[1., 2.]));
            layer_capture::observe(5, &rows(&[3., 4.]));
            layer_capture::observe(2, &rows(&[5.]));
            layer_capture::observe(5, &rows(&[6.]));
            Ok(((), rows(&[7., 8., 9.])))
        })?;
        try_eval(&[&hidden])?;
        assert_eq!(hidden.shape(), vec![1, 1, 3]);
        assert_eq!(hidden.data_f32(), &[5., 6., 9.]);
        Ok(())
    }

    #[test]
    fn missing_tap_does_not_fall_back_to_unrelated_features() {
        let features = AxDraftFeatures(vec![2, 5]);
        let result = features.capture(|| {
            layer_capture::observe(2, &rows(&[1.]));
            Ok(((), rows(&[2.])))
        });
        assert!(result.is_err());
    }

    #[test]
    fn verify_rows_keep_their_features_on_the_same_paths() -> Result<(), String> {
        let features = AxDraftFeatures(vec![2, 5]);
        let (_, hidden) = features.capture(|| {
            layer_capture::observe(2, &rows(&[1., 2.]));
            layer_capture::observe(5, &rows(&[3., 4.]));
            Ok(((), rows(&[5., 6.])))
        })?;
        let accepted = take(&hidden, &ids(&[1]), 1, None);
        try_eval(&[&accepted])?;
        assert_eq!(accepted.shape(), vec![1, 1, 3]);
        assert_eq!(accepted.data_f32(), &[2., 4., 6.]);
        Ok(())
    }

    #[test]
    fn rejects_prefill_taps_left_by_an_earlier_chunk() {
        let features = AxDraftFeatures(vec![2]);
        let result = features.capture_last(3, || {
            layer_capture::observe(2, &rows(&[1., 2.]));
            Ok(((), rows(&[3., 4., 5.])))
        });
        assert!(result.is_err());
    }
}

pub struct AxDraft {
    config: Config,
    features: AxDraftFeatures,
    class_ids: HashMap<u32, u32>,
    verify_margin: Option<f32>,
    recheck_pair_tail: bool,
    pub(crate) suffix_table: Option<suffix::SuffixTable>,
    pub(crate) resident: Option<resident::ResidentDraft>,
    pub(crate) resident_copy: Option<WindowArithmetic>,
    pub(crate) resident_prefix_recheck: bool,
    pub(crate) fitted_mtp_depth: Option<usize>,
    pub(crate) fitted_suffix_readout: Option<crate::mtp::compact_readout::CompactReadout>,
    pub(crate) fitted_first_margin: Option<f32>,
    pub(crate) fitted_low_depth: usize,
    pub(crate) fitted_window: WindowArithmetic,
    pub(crate) fitted_replay: FittedReplay,
    pub(crate) fitted_grouped_replay: bool,
    pub(crate) fitted_deferred_fold: bool,
    pub(crate) fitted_serial_prefix: usize,
    pub(crate) fitted_oracle: bool,
    pub(crate) fitted_adaptive_width: Option<fitted_width::WidthRange>,
    pub(crate) fitted_argmax_only: bool,
    pub(crate) fitted_trace_margins: bool,
    pub(crate) fitted_margin_rows: MarginRows,
    pub(crate) fitted_keep_ties: bool,
    pub(crate) fitted_adjacent_margin: bool,
    pub(crate) fitted_bf16_bonus: bool,
    pub(crate) fitted_native_bonus: bool,
    pub(crate) fitted_native_boundary: bool,
    pub(crate) fitted_anchor_recheck: bool,
    pub(crate) fitted_journal_ffn: bool,
    pub(crate) fitted_overlap_recovery: bool,
    pub(crate) fitted_canonical_bonus: bool,
    pub(crate) fitted_witness_singleton_tail: usize,
    pub(crate) fitted_witness_serial_layers: Option<usize>,
    pub(crate) fitted_audit_tie_head: bool,
    pub(crate) fitted_row_qmv: bool,
    pub(crate) fitted_serial_core: bool,
    pub(crate) fitted_gdn_inputs: Option<crate::kv_cache::FittedGdnInputs>,
    pub(crate) fitted_submit_ids: bool,
    pub(crate) fitted_pair_fence: bool,
    pub(crate) fitted_selective_pair: bool,
    pub(crate) fitted_history_tail: Option<FittedTail>,
    pub(crate) fitted_lead_acceptance: bool,
    pub(crate) fitted_audit_offset: Option<usize>,
    pub(crate) context_direct_decode: bool,
    pub(crate) resident_gate: Option<resident_gate::ResidentGate>,
    selective_pair_config: Option<(u64, ModelConfig, AxDraftMxfp4Projection)>,
    vocabulary: MlxArray,
    context: MlxArray,
    anchor: MlxArray,
    mix: MlxArray,
    mix_bias: MlxArray,
    depth: MlxArray,
    output: MlxArray,
    output_bias: MlxArray,
    parent: MlxArray,
    child: MlxArray,
    depth_adapter: Option<DepthAdapter>,
    #[cfg(target_os = "macos")]
    cpu_proposal: Option<cpu_proposal::CpuProposal>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FittedReplay {
    Off,
    UncertainTail,
    Refresh,
    Retain,
    Rescore,
    GuardedRescore,
    Checkpoint,
    CheckpointDirect,
    CheckpointPrefill,
    CheckpointRecent,
    CheckpointTies,
    CheckpointConsensus,
    CheckpointAdaptive,
    CheckpointAdaptiveDepth,
    CheckpointRoutedConsensus,
    CheckpointPrefillWitness,
    CheckpointPrefillVote,
    CheckpointVeto,
    Partial,
}

impl FittedReplay {
    pub(crate) fn routes_on_acceptance(self) -> bool {
        matches!(
            self,
            Self::CheckpointAdaptive
                | Self::CheckpointAdaptiveDepth
                | Self::CheckpointRoutedConsensus
                | Self::CheckpointPrefillWitness
                | Self::CheckpointPrefillVote
        )
    }

    pub(crate) fn uses_recent_history(self, high: bool) -> bool {
        self == Self::CheckpointRecent
            || (high
                && matches!(
                    self,
                    Self::CheckpointAdaptive | Self::CheckpointAdaptiveDepth
                ))
    }

    pub(crate) fn learned_depth(
        self,
        configured: usize,
        checkpoint: Option<&FittedCheckpoint>,
    ) -> usize {
        if self == Self::CheckpointAdaptiveDepth
            && !checkpoint.is_some_and(FittedCheckpoint::high_acceptance)
        {
            return 1;
        }
        configured
    }

    pub(crate) fn uses_checkpoint(self) -> bool {
        matches!(
            self,
            Self::Checkpoint
                | Self::CheckpointDirect
                | Self::CheckpointPrefill
                | Self::CheckpointRecent
                | Self::CheckpointTies
                | Self::CheckpointConsensus
                | Self::CheckpointAdaptive
                | Self::CheckpointAdaptiveDepth
                | Self::CheckpointRoutedConsensus
                | Self::CheckpointPrefillWitness
                | Self::CheckpointPrefillVote
                | Self::CheckpointVeto
        )
    }

    fn prefix(self, accepted: usize, proposed: usize, uncertain: Option<usize>) -> Option<usize> {
        match self {
            Self::Off
            | Self::Retain
            | Self::Rescore
            | Self::GuardedRescore
            | Self::Checkpoint
            | Self::CheckpointDirect
            | Self::CheckpointPrefill
            | Self::CheckpointRecent
            | Self::CheckpointTies
            | Self::CheckpointConsensus
            | Self::CheckpointAdaptive
            | Self::CheckpointAdaptiveDepth
            | Self::CheckpointRoutedConsensus
            | Self::CheckpointPrefillWitness
            | Self::CheckpointPrefillVote
            | Self::CheckpointVeto => None,
            Self::UncertainTail | Self::Refresh => uncertain,
            Self::Partial => uncertain.or_else(|| (accepted < proposed).then_some(accepted)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WitnessState {
    Live,
    Prefill,
}

// Both singleton paths must have consumed exactly the same anchor and
// preceding accepted IDs. Only the unconsumed last token may differ.
fn prefill_vote(wide: &[u32], live: &[u32], witness: &[u32]) -> Option<WitnessState> {
    let (&wide_id, prefix) = wide.split_last()?;
    let (&live_id, live_prefix) = live.split_last()?;
    let (&prefill_id, prefill_prefix) = witness.split_last()?;
    if live_prefix != prefix || prefill_prefix != prefix {
        return None;
    }
    if prefill_id == live_id {
        Some(WitnessState::Live)
    } else if prefill_id == wide_id {
        Some(WitnessState::Prefill)
    } else {
        None
    }
}

#[test]
fn prefill_vote_requires_matching_complete_prefix_and_an_independent_final_vote() {
    use WitnessState::{Live, Prefill};
    assert_eq!(prefill_vote(&[3, 8], &[3, 9], &[3, 8]), Some(Prefill));
    assert_eq!(prefill_vote(&[3, 8], &[3, 9], &[3, 9]), Some(Live));
    assert_eq!(prefill_vote(&[3, 8], &[3, 8], &[3, 7]), None);
    assert_eq!(prefill_vote(&[8], &[9], &[8]), Some(Prefill));
    assert_eq!(prefill_vote(&[8], &[8], &[8]), Some(Live));
    assert_eq!(prefill_vote(&[3, 8], &[4, 8], &[3, 8]), None);
    assert_eq!(prefill_vote(&[3, 8], &[3, 8], &[4, 8]), None);
    assert_eq!(prefill_vote(&[3, 8], &[3], &[3]), None);
    assert_eq!(prefill_vote(&[], &[], &[]), None);
}

/// A bonus row has no draft token. A shortened singleton result may stop
/// before the disputed row; neither case can reinstate a rejected proposal.
fn reinstates_rejected_draft(proposals: &[u32], raw: &[u32], local: &[u32], row: usize) -> bool {
    matches!((proposals.get(row), raw.get(row), local.get(row)),
        (Some(draft), Some(wide), Some(single)) if draft != wide && draft == single)
}

#[test]
fn disputed_margin_cannot_reinstate_a_rejected_terminal_without_adjudication() {
    assert!(reinstates_rejected_draft(&[4, 9], &[4, 7], &[4, 9], 1));
    assert!(!reinstates_rejected_draft(&[4, 9], &[4, 7], &[8], 1));
    assert!(!reinstates_rejected_draft(&[4], &[4, 7], &[4, 9], 1));
    assert!(!reinstates_rejected_draft(&[4, 9], &[4, 9], &[4, 7], 1));
}

pub(crate) fn keep_rebuilt_anchor(tokens: &mut [u32], accepted: usize, row: usize, raw: u32) {
    if accepted == row {
        debug_assert_eq!(tokens.len(), row + 1);
        tokens[row] = raw;
    }
}

#[test]
fn fitted_refresh_changes_only_the_unconsumed_anchor_after_a_matching_prefix() {
    let mut first = [9];
    keep_rebuilt_anchor(&mut first, 0, 0, 7);
    assert_eq!(first, [7]);
    let mut all = [10, 11, 12];
    keep_rebuilt_anchor(&mut all, 2, 2, 25);
    assert_eq!(all, [10, 11, 25]);
    let mut earlier = [10, 14];
    keep_rebuilt_anchor(&mut earlier, 1, 2, 25);
    assert_eq!(earlier, [10, 14]);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowArithmetic {
    Throughput,
    Exact,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FittedTail {
    History,
    Repeat,
    Supported,
    Copy,
}

impl FittedTail {
    pub(crate) fn plan(
        self,
        history: &crate::ngram_accel::NgramTable,
        suffix: Option<&mut suffix::SuffixHistory>,
        terminal_ids: &[u32],
        learned: usize,
        limit: usize,
    ) -> (usize, Vec<u32>) {
        let limit = limit.min(7);
        debug_assert!(learned > 0 && learned <= limit);
        match self {
            Self::Repeat => (limit, Vec::new()),
            Self::History => (limit, history.predict(limit)),
            Self::Supported | Self::Copy => {
                if self == Self::Copy
                    && let Some(copied) =
                        suffix.and_then(|s| s.copied_continuation(limit + 1, terminal_ids))
                    && copied.len() > learned
                {
                    tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", learned, width = copied.len(), "AX fitted committed copy window");
                    return (copied.len(), copied.to_vec());
                }
                let cap = (learned + 1).min(limit);
                // Only widen when the request has enough history to forecast
                // a token beyond every learned proposal. A raw GPU prediction
                // stays resident until the target verifies the whole window.
                let forecast = history.predict_with_confidence(
                    cap,
                    crate::ngram_accel::LINEAR_MIN_NGRAM_SUPPORT,
                    0.75,
                );
                (learned.max(forecast.len()), forecast)
            }
        }
    }
}

#[test]
fn fitted_supported_tail_widens_only_with_observed_continuations_and_room() {
    let mut table = crate::ngram_accel::NgramTable::new();
    assert_eq!(FittedTail::Supported.plan(&table, None, &[], 1, 7).0, 1);
    table.feed(&[10, 20, 30, 40, 10, 20, 30, 40, 10, 20]);
    assert_eq!(
        FittedTail::Supported.plan(&table, None, &[], 1, 7),
        (2, vec![30, 40])
    );
    assert_eq!(
        FittedTail::Supported.plan(&table, None, &[], 1, 1),
        (1, vec![30])
    );
    assert_eq!(FittedTail::Supported.plan(&table, None, &[], 2, 2).0, 2);
}

#[test]
fn fitted_copy_tail_preserves_budget_terminal_and_learned_prefix_length() {
    let ngram = crate::ngram_accel::NgramTable::new();
    let mut suffix = suffix::SuffixHistory::default();
    suffix.feed(&[1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17]);
    suffix.feed(&[1, 2, 3, 4, 5, 6]);
    let mut plan = |learned, limit, terminal: &[u32]| {
        FittedTail::Copy.plan(&ngram, Some(&mut suffix), terminal, learned, limit)
    };
    assert_eq!(plan(1, 4, &[]), (4, vec![10, 11, 12, 13]));
    assert_eq!(plan(1, 7, &[14]), (4, vec![10, 11, 12, 13]));
    assert_eq!(plan(1, 7, &[12]), (1, Vec::new()));
    assert_eq!(plan(5, 7, &[14]), (5, Vec::new()));
    assert_eq!(plan(1, 1, &[]), (1, Vec::new()));
    assert_eq!(plan(1, 7, &[]), (7, vec![10, 11, 12, 13, 14, 15, 16]));
}

/// Target state from prefill or the most recent uncertainty replay. Only
/// consumed inputs after that checkpoint are needed to reconstruct its state.
pub(crate) struct FittedCheckpoint {
    cache: MlxKVCache,
    inputs: Vec<u32>,
    recent: Option<Box<MlxKVCache>>,
    observed_learned: usize,
    accepted_learned: usize,
}

impl FittedCheckpoint {
    pub(crate) fn new(cache: &MlxKVCache) -> Self {
        Self {
            cache: cache.clone(),
            inputs: Vec::new(),
            recent: None,
            observed_learned: 0,
            accepted_learned: 0,
        }
    }

    pub(crate) fn record(
        &mut self,
        offset: usize,
        anchor: u32,
        emitted: &[u32],
    ) -> Result<(), String> {
        let (_, consumed) = emitted
            .split_last()
            .ok_or("empty fitted checkpoint round")?;
        if self.cache.seq_len() == offset + emitted.len() && self.inputs.is_empty() {
            // This round just published a fresh checkpoint.
            return Ok(());
        }
        if self.cache.seq_len() + self.inputs.len() != offset {
            return Err("misaligned fitted checkpoint history".into());
        }
        self.inputs.push(anchor);
        self.inputs.extend_from_slice(consumed);
        Ok(())
    }

    const SAMPLE_PROPOSALS: usize = 24;

    pub(crate) fn high_acceptance(&self) -> bool {
        self.observed_learned >= Self::SAMPLE_PROPOSALS
            && self.accepted_learned * 4 >= self.observed_learned * 3
    }

    pub(crate) fn observe_learned(
        &mut self,
        proposed: usize,
        accepted: usize,
        policy: FittedReplay,
        lead_only: bool,
    ) {
        if self.observed_learned < Self::SAMPLE_PROPOSALS {
            // A wider autoregressive draft cannot earn credit for tokens
            // beyond its first miss. Use one trial per nonempty learned block
            // when comparing the first-position acceptance across depths.
            let proposed = if lead_only { proposed.min(1) } else { proposed };
            self.observed_learned += proposed;
            self.accepted_learned += accepted.min(proposed);
            if self.observed_learned >= Self::SAMPLE_PROPOSALS {
                tracing::debug!(target: "ax_engine_mlx::checkpoint_replay",
                    learned = self.observed_learned, accepted = self.accepted_learned,
                    recent = policy.uses_recent_history(self.high_acceptance()), high_acceptance = self.high_acceptance(), "AX fitted checkpoint route selected");
            }
        }
    }

    /// Keep one full interval behind the newest live snapshot. Earlier
    /// speculative cache drift is deliberately retained by this policy.
    pub(crate) fn retain_recent_boundary(&mut self, live: &MlxKVCache) -> Result<(), String> {
        const INTERVAL: usize = 8;
        let base = self.cache.seq_len();
        let end = live.seq_len();
        if base.checked_add(self.inputs.len()) != Some(end) {
            return Err("fitted snapshot disagrees with committed input count".into());
        }
        let last = self.recent.as_ref().map_or(base, |cache| cache.seq_len());
        if end.saturating_sub(last) < INTERVAL {
            return Ok(());
        }
        if let Some(previous) = self.recent.replace(Box::new(live.clone())) {
            let consumed = previous
                .seq_len()
                .checked_sub(base)
                .filter(|&n| n <= self.inputs.len())
                .ok_or("fitted snapshot lies outside recorded history")?;
            self.inputs.drain(..consumed);
            self.cache = *previous;
        }
        Ok(())
    }
}

#[test]
fn fitted_checkpoint_records_each_consumed_input_once_and_excludes_the_next_anchor() {
    let mut cache = MlxKVCache::new(1);
    cache.advance(4);
    let mut history = FittedCheckpoint::new(&cache);
    history.record(4, 8, &[6, 2]).unwrap();
    history.record(6, 2, &[5]).unwrap();
    assert_eq!(history.inputs, [8, 6, 2]);
    assert!(history.record(6, 2, &[5]).is_err());
    cache.advance(3);
    let mut fresh = FittedCheckpoint::new(&cache);
    fresh.record(6, 2, &[5]).unwrap();
    assert!(fresh.inputs.is_empty());
    fresh.record(7, 5, &[9]).unwrap();
    assert_eq!(fresh.inputs, [5]);
}

#[test]
fn recent_checkpoints_retain_the_suffix_from_the_previous_verified_boundary() {
    let mut live = MlxKVCache::new(1);
    live.advance(5);
    let mut checkpoint = FittedCheckpoint::new(&live);
    let mut token = 10u32;
    for width in [3, 3, 3, 2, 3, 3, 2] {
        let start = live.seq_len();
        let emitted: Vec<_> = (token + 1..=token + width).collect();
        checkpoint.record(start, token, &emitted).unwrap();
        live.advance(emitted.len());
        checkpoint.retain_recent_boundary(&live).unwrap();
        token += width;
        assert_eq!(
            checkpoint.cache.seq_len() + checkpoint.inputs.len(),
            live.seq_len()
        );
        assert_ne!(checkpoint.inputs.last(), Some(&token));
    }
    assert_eq!(checkpoint.cache.seq_len(), 14);
    assert_eq!(checkpoint.inputs, (19..29).collect::<Vec<_>>());
    assert_eq!(checkpoint.recent.as_ref().unwrap().seq_len(), 22);
    live.advance(1);
    assert!(checkpoint.retain_recent_boundary(&live).is_err());
}

#[test]
fn routed_consensus_preserves_the_canonical_journal_on_both_routes() {
    for replay in [
        FittedReplay::CheckpointRoutedConsensus,
        FittedReplay::CheckpointPrefillWitness,
        FittedReplay::CheckpointPrefillVote,
    ] {
        assert!(replay.routes_on_acceptance());
        assert!(replay.uses_checkpoint());
        assert!(!replay.uses_recent_history(false));
        assert!(!replay.uses_recent_history(true));
    }
    for high in [false, true] {
        assert_eq!(
            FittedReplay::CheckpointAdaptive.uses_recent_history(high),
            high
        );
    }
}

#[test]
fn adaptive_checkpoint_freezes_only_after_enough_learned_proposals() {
    let cache = MlxKVCache::new(1);
    for accepted in [17usize, 18] {
        let mut state = FittedCheckpoint::new(&cache);
        state.observe_learned(0, 0, FittedReplay::CheckpointAdaptive, false);
        for i in 0..23 {
            state.observe_learned(
                1,
                usize::from(i < accepted),
                FittedReplay::CheckpointAdaptive,
                false,
            );
        }
        assert!(!state.high_acceptance());
        let routed = FittedReplay::CheckpointAdaptiveDepth;
        assert_eq!(routed.learned_depth(4, Some(&state)), 1);
        assert_eq!(
            FittedReplay::CheckpointAdaptive.learned_depth(4, Some(&state)),
            4
        );
        state.observe_learned(1, 0, FittedReplay::CheckpointAdaptive, false);
        assert_eq!(
            routed.learned_depth(4, Some(&state)),
            if accepted == 18 { 4 } else { 1 }
        );
        assert_eq!(state.high_acceptance(), accepted == 18);
        for _ in 0..64 {
            state.observe_learned(
                1,
                usize::from(accepted == 17),
                FittedReplay::CheckpointAdaptive,
                false,
            );
        }
        assert_eq!(
            (state.observed_learned, state.accepted_learned),
            (24, accepted)
        );
        assert_eq!(state.high_acceptance(), accepted == 18);
    }
}

#[test]
fn fitted_lead_acceptance_counts_one_trial_per_learned_round() {
    let policy = FittedReplay::CheckpointRoutedConsensus;
    for hits in [17, 18] {
        let cache = MlxKVCache::new(1);
        let mut narrow = FittedCheckpoint::new(&cache);
        let mut wide = FittedCheckpoint::new(&cache);
        for i in 0..24 {
            wide.observe_learned(0, 0, policy, true);
            narrow.observe_learned(1, usize::from(i < hits), policy, false);
            wide.observe_learned(4, if i < hits { 3 } else { 0 }, policy, true);
        }
        assert_eq!(wide.observed_learned, 24);
        assert_eq!(wide.accepted_learned, hits);
        assert_eq!(wide.high_acceptance(), hits == 18);
        assert_eq!(wide.high_acceptance(), narrow.high_acceptance());
        wide.observe_learned(4, 4, policy, true);
        assert_eq!(wide.accepted_learned, hits);
    }
}

/// Submit at most one chunk ahead on the current stream. The last chunk
/// always materializes the complete cache before its owner publishes it.
pub(crate) fn eval_fitted_history_chunk(
    cache: &MlxKVCache,
    overlap: bool,
    index: usize,
    count: usize,
) -> Result<(), String> {
    let refs = cache.collect_eval_refs();
    if overlap && index % 2 == 0 && index + 1 < count {
        mlx_sys::try_async_eval(&refs)
    } else {
        try_eval(&refs)
    }
}

/// Replay already published tokens one layer at a time. Inside each layer,
/// the selected prefix uses singleton arithmetic and causal offsets. A mixed
/// prefix is for the disposable witness only. Canonical replay selects all layers.
pub(crate) fn replay_fitted_layer_chunk(
    cfg: &ModelConfig,
    weights: &ModelWeights,
    cache: &mut MlxKVCache,
    inputs: &[u32],
    serial_layers: usize,
    grouped_ffn: bool,
) -> Result<(), String> {
    let start = cache.seq_len();
    cache.enable_serial_target_prefix(serial_layers);
    let tokens = ids(inputs);
    if cfg.model_family == "qwen3_5" {
        crate::model::forward_qwen35_journal_cache(
            cfg,
            weights,
            &tokens,
            inputs.len(),
            cache,
            start,
            grouped_ffn,
        );
    } else {
        forward_all_positions_with_post_norm_ids(
            cfg,
            weights,
            &tokens,
            inputs.len(),
            cache,
            start,
            true,
        );
    }
    cache.advance(inputs.len());
    cache.clear_linear_prefix_checkpoint();
    if cache.hard_cap_exhausted() {
        return Err("grouped checkpoint replay exceeded the KV capacity".into());
    }
    Ok(())
}

struct CausalVerifyOptions<'a> {
    checkpoint: Option<&'a mut FittedCheckpoint>,
    terminal_ids: &'a [u32],
    minimum_margin: Option<f32>,
    started: Option<Instant>,
    timing: Option<&'a mut AxDraftTiming>,
    window: Option<WindowArithmetic>,
}

struct DepthAdapter {
    down: MlxArray,
    gate: MlxArray,
    up: MlxArray,
}

/// A terminal candidate can be published as the target choice at its row.
/// Retain only the inputs preceding that choice, even if the GPU evaluated
/// a longer window. The next anchor and the draft/target caches then agree.
fn greedy_window_until_terminal(
    proposals: &[u32],
    predicted: &[u32],
    terminal: &[u32],
) -> Result<(usize, Vec<u32>, usize), ax_engine_core::speculation::CommitError> {
    use ax_engine_core::speculation::{CommitError, greedy_verify};
    if proposals.len().checked_add(1) != Some(predicted.len()) {
        return Err(CommitError::PredictionCount);
    }
    let eligible = proposals
        .iter()
        .position(|id| terminal.contains(id))
        .unwrap_or(proposals.len());
    let (accepted, tokens) = greedy_verify(&proposals[..eligible], &predicted[..=eligible])?;
    Ok((accepted, tokens, eligible))
}

#[test]
fn fitted_window_keeps_terminal_as_last_anchor_without_committing_its_suffix() {
    for (predicted, accepted, emitted) in [
        ([3, 9, 7, 1], 1, vec![3, 9]),
        ([3, 8, 7, 1], 1, vec![3, 8]),
        ([9, 9, 7, 1], 0, vec![9]),
    ] {
        let result = greedy_window_until_terminal(&[3, 9, 7], &predicted, &[9]).unwrap();
        assert_eq!(result, (accepted, emitted, 1));
    }
    assert_eq!(
        greedy_window_until_terminal(&[9], &[9, 4], &[9]).unwrap(),
        (0, vec![9], 0)
    );
    assert_eq!(
        greedy_window_until_terminal(&[3, 6], &[3, 6, 9], &[9]).unwrap(),
        (2, vec![3, 6, 9], 2)
    );
    assert!(greedy_window_until_terminal(&[9, 7], &[9], &[9]).is_err());
}

/// Reproject only the tied vocabulary rows, retaining the stored head quantization
/// and evaluating the dot products before output activation rounding.
fn rescore_tied_head(
    head: &crate::weights::QuantizedWeight,
    hidden: &MlxArray,
    token_ids: &[u32],
) -> (MlxArray, MlxArray) {
    let tokens = ids(token_ids);
    let gather = |a: &MlxArray| contiguous(&take(a, &tokens, 0, None), None);
    let packed = gather(&head.weight);
    let dense = if let Some(scales) = &head.scales {
        let mode = head.mlx_quantization_mode();
        let biases = match mode {
            mlx_sys::MlxQuantizationMode::Affine => head.biases.as_ref().map(gather),
            _ => None,
        };
        mlx_sys::dequantize_with_mode(
            &packed,
            &gather(scales),
            biases.as_ref(),
            Some(head.group_size),
            Some(head.bits),
            mode,
            None,
            Some(MlxDtype::Float32),
            None,
        )
    } else {
        astype(&packed, MlxDtype::Float32, None)
    };
    let x = astype(&reshape(hidden, &[-1], None), MlxDtype::Float32, None);
    let products = multiply(&dense, &x, None);
    let dot = mlx_sys::sum_axis(&products, -1, false, None);
    let scores = match &head.linear_bias {
        Some(bias) => add(&dot, &astype(&gather(bias), MlxDtype::Float32, None), None),
        None => dot,
    };
    (scores, products)
}

enum TieDecision {
    Audit(u32),
    Rescore,
    Guarded(u32),
}

fn fitted_tie_head(
    head: &crate::weights::QuantizedWeight,
    logits: &MlxArray,
    hidden: &MlxArray,
    offset: usize,
    row: usize,
    maximum: f32,
    decision: TieDecision,
) -> Result<Option<u32>, String> {
    let pos = ids(&[row as u32]);
    let scores = contiguous(
        &astype(&take(logits, &pos, 0, None), MlxDtype::Float32, None),
        None,
    );
    try_eval(&[&scores])?;
    let tied: Vec<_> = scores
        .data_f32()
        .iter()
        .enumerate()
        .filter_map(|(i, &score)| (score == maximum).then_some(i as u32))
        .collect();
    if !(2..=32).contains(&tied.len()) {
        if let TieDecision::Audit(raw) = decision {
            tracing::info!(
                offset,
                row,
                raw,
                count = tied.len(),
                "AX fitted tie-head audit skipped"
            );
        }
        return Ok(None);
    }
    let (scores, products) = rescore_tied_head(head, &take(hidden, &pos, 1, None), &tied);
    let sensitivity = if let TieDecision::Guarded(raw) = decision {
        let idx = tied
            .binary_search(&raw)
            .map_err(|_| "missing raw tie winner")?;
        // Approximate independent final-hidden rounding noise. epsilon*abs(x)
        // upper-bounds one normal ULP. Uniform rounding has stddev ULP/sqrt(12).
        // Only the differences of the two rows' channel contributions matter.
        let epsilon = match hidden.dtype() {
            MlxDtype::Float16 => 1.0 / 1024.0,
            MlxDtype::Bfloat16 => 1.0 / 128.0,
            MlxDtype::Float32 => f32::EPSILON,
            _ => return Ok(None),
        };
        let baseline = take(&products, &ids(&[idx as u32]), 0, None);
        let differences = mlx_sys::subtract(&products, &baseline, None);
        let sum_squares =
            mlx_sys::sum_axis(&multiply(&differences, &differences, None), -1, false, None);
        Some((idx, sum_squares, epsilon / 12.0_f32.sqrt()))
    } else {
        None
    };
    if let Some((_, sum_squares, _)) = &sensitivity {
        try_eval(&[&scores, sum_squares])?;
    } else {
        try_eval(&[&scores])?;
    }
    let values = scores.data_f32();
    if let TieDecision::Audit(raw) = decision {
        tracing::info!(offset,row,raw,?tied,scores=?values,"AX fitted tie-head audit");
    }
    if values.iter().any(|x| !x.is_finite()) {
        return Ok(None);
    }
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    if let Some((raw, sum_squares, scale)) = sensitivity {
        let sigma = sum_squares.data_f32()[best].sqrt() * scale;
        if !sigma.is_finite() {
            return Ok(None);
        }
        if values[best] - values[raw] <= sigma {
            best = raw;
        }
    }
    Ok(Some(tied[best]))
}

fn verifier_top_two(logits: &MlxArray, predicted: &MlxArray) -> MlxArray {
    // Remove just the winning column. Other equal scores must remain visible
    // so ties still trigger the singleton fallback.
    let best = expand_dims(predicted, -1, None);
    let negative_infinity = astype(&MlxArray::from_f32(f32::NEG_INFINITY), logits.dtype(), None);
    let rest = put_along_axis(logits, &best, &negative_infinity, -1, None);
    contiguous(
        &astype(
            &concatenate(
                &[
                    &take_along_axis(logits, &best, -1, None),
                    &max_axis(&rest, -1, true, None),
                ],
                -1,
                None,
            ),
            MlxDtype::Float32,
            None,
        ),
        None,
    )
}

/// Compute top-two scores only for rows the verifier can recheck. Argmax IDs
/// for the whole window are already needed for accepting draft proposals.
fn verifier_margin_scores(
    logits: &MlxArray,
    predicted: &MlxArray,
    rows: std::ops::Range<usize>,
) -> MlxArray {
    if rows.len() == logits.shape()[0] as usize {
        return verifier_top_two(logits, predicted);
    }
    let (start, end) = (rows.start as i32, rows.end as i32);
    let selected = slice(
        logits,
        &[start, 0],
        &[end, logits.shape()[1]],
        &[1, 1],
        None,
    );
    let winners = slice(predicted, &[start], &[end], &[1], None);
    verifier_top_two(&selected, &winners)
}

#[cfg(test)]
fn needs_singleton(scores: &[f32], accepted: usize, minimum: f32) -> bool {
    first_uncertain_row(scores, accepted, minimum).is_some()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MarginRows {
    All,
    Anchor,
    Tail,
    Bonus,
}

impl MarginRows {
    fn bounds(self, rows: usize) -> std::ops::Range<usize> {
        match self {
            Self::All => 0..rows,
            Self::Anchor => 0..rows.min(1),
            Self::Tail => 1.min(rows)..rows,
            Self::Bonus if rows < 2 => rows..rows,
            Self::Bonus => rows - 1..rows,
        }
    }

    #[cfg(test)]
    fn first_uncertain(
        self,
        scores: &[f32],
        accepted: usize,
        minimum: f32,
        keep_ties: bool,
    ) -> Option<usize> {
        let range = self.bounds(scores.len() / 2);
        first_uncertain_margin(
            &scores[2 * range.start..2 * range.end],
            range.start,
            accepted,
            minimum,
            keep_ties,
            None,
        )
    }
}

fn first_uncertain_margin(
    scores: &[f32],
    first_row: usize,
    accepted: usize,
    minimum: f32,
    keep_ties: bool,
    adjacent_dtype: Option<MlxDtype>,
) -> Option<usize> {
    scores
        .chunks_exact(2)
        .take((accepted + 1).saturating_sub(first_row))
        .enumerate()
        .find_map(|(index, pair)| {
            let margin = (pair[0] - pair[1]).abs();
            let close = margin <= minimum
                || adjacent_dtype
                    .is_some_and(|dtype| within_one_logit_step(pair[0], pair[1], dtype));
            (!margin.is_finite() || (close && (!keep_ties || margin != 0.0)))
                .then_some(first_row + index)
        })
}

// A true bonus follows the full proposal block. The optional correction follows
// a nonempty accepted prefix ending strictly before the first terminal proposal.
fn native_boundary_reached(
    accepted: usize,
    eligible: usize,
    proposed: usize,
    include_correction: bool,
) -> bool {
    accepted > 0
        && eligible <= proposed
        && (accepted == proposed && eligible == proposed
            || include_correction && accepted < eligible)
}

#[test]
fn native_boundary_corrections_require_a_reached_nonempty_prefix() {
    assert!(native_boundary_reached(1, 4, 4, true));
    assert!(!native_boundary_reached(1, 4, 4, false));
    assert!(native_boundary_reached(1, 1, 1, false));
    assert!(!native_boundary_reached(0, 4, 4, true));
    assert!(!native_boundary_reached(0, 0, 0, false));
    assert!(!native_boundary_reached(0, 0, 0, true));
    assert!(!native_boundary_reached(2, 2, 4, true));
    assert!(native_boundary_reached(1, 2, 4, true));
    assert!(!native_boundary_reached(3, 2, 4, true));
}

fn adjacent_native_row(
    scores: &[f32],
    first_row: usize,
    accepted: usize,
    dtype: MlxDtype,
) -> Option<usize> {
    if !matches!(dtype, MlxDtype::Float16 | MlxDtype::Bfloat16) {
        return None;
    }
    let at = 2 * accepted.checked_sub(first_row)?;
    let pair = scores.get(at..at + 2)?;
    let gap = (pair[0] - pair[1]).abs();
    (gap.is_finite() && gap > 0.0 && within_one_logit_step(pair[0], pair[1], dtype))
        .then_some(accepted)
}

#[test]
fn adjacent_native_row_needs_a_scored_row_and_one_positive_step() {
    use MlxDtype::{Bfloat16, Float16};
    let scores = [26.375, 24.625, 28.625, 28.5];
    assert_eq!(adjacent_native_row(&scores, 0, 1, Bfloat16), Some(1));
    assert_eq!(adjacent_native_row(&scores[2..], 1, 1, Bfloat16), Some(1));
    assert_eq!(adjacent_native_row(&scores[..2], 0, 1, Bfloat16), None);
    assert_eq!(adjacent_native_row(&scores, 0, 0, Bfloat16), None);
    // The first rejected M4 long-chat row. A tail-only score slice must not cover it.
    assert_eq!(adjacent_native_row(&[18., 17.875], 0, 0, Bfloat16), Some(0));
    assert_eq!(adjacent_native_row(&[18., 17.875], 1, 0, Bfloat16), None);
    assert_eq!(adjacent_native_row(&[18., 17.75], 0, 0, Bfloat16), None);
    assert_eq!(adjacent_native_row(&scores, 0, 1, Float16), None);
    // The first divergent M2 Rust bonus, followed by a two-step control.
    assert_eq!(
        adjacent_native_row(&[27.59375, 27.578125], 1, 1, Float16),
        Some(1)
    );
    assert_eq!(
        adjacent_native_row(&[27.59375, 27.5625], 1, 1, Float16),
        None
    );
    assert_eq!(
        adjacent_native_row(&[27.59375, 27.578125], 1, 1, MlxDtype::Float32),
        None
    );
    for pair in [[28.625, 28.625], [28.625, 28.375], [f32::INFINITY, 28.5]] {
        assert_eq!(adjacent_native_row(&pair, 1, 1, Bfloat16), None);
    }
}

/// The two native logits have already been widened to f32 without rounding.
fn within_one_logit_step(a: f32, b: f32, dtype: MlxDtype) -> bool {
    let small = a.abs().min(b.abs());
    // Use the smaller magnitude so the spacing below a power of two is
    // measured in the preceding binade. FP16 subnormals have constant spacing.
    let step = match dtype {
        MlxDtype::Float16 if small < 1.0 / 16384.0 => 1.0 / 16777216.0,
        MlxDtype::Float16 => f32::from_bits(small.to_bits() + (1 << 13)) - small,
        MlxDtype::Bfloat16 => f32::from_bits(small.to_bits() + (1 << 16)) - small,
        MlxDtype::Float32 => small.next_up() - small,
        _ => return false,
    };
    (a - b).abs() <= step
}

#[test]
fn adjacent_verifier_margin_uses_actual_logit_precision_on_reached_rows() {
    use MlxDtype::{Bfloat16, Float16, Float32};
    for (a, b, dtype, close) in [
        (32.0, 31.984375, Float16, true),
        (32.0, 31.96875, Float16, false),
        (-32.0, -31.875, Bfloat16, true),
        (-32.0, -31.75, Bfloat16, false),
        (24.0, 23.875, Bfloat16, true),
        (24.0, 23.875, Float16, false),
        (0.0, -2.0_f32.powi(-24), Float16, true),
        (2.0_f32.powi(-24), -2.0_f32.powi(-24), Float16, false),
        (1.0, 1.0_f32.next_up(), Float32, true),
    ] {
        assert_eq!(within_one_logit_step(a, b, dtype), close);
    }
    let rows = [24., 21., 24., 23.875];
    assert_eq!(
        first_uncertain_margin(&rows, 0, 0, 0., false, Some(Bfloat16)),
        None
    );
    assert_eq!(
        first_uncertain_margin(&rows, 0, 1, 0., false, Some(Bfloat16)),
        Some(1)
    );
    assert_eq!(first_uncertain_margin(&rows, 0, 1, 0., false, None), None);
}

#[cfg(test)]
fn first_uncertain_row(scores: &[f32], accepted: usize, minimum: f32) -> Option<usize> {
    MarginRows::All.first_uncertain(scores, accepted, minimum, false)
}

#[test]
fn fitted_tie_head_uses_requested_rows_fp32_and_linear_bias() {
    use crate::weights::QuantizedWeight;
    let mut data = vec![0.0; 3 * 64];
    for row in 0..3 {
        data[row * 64] = 2.;
        data[row * 64 + 1] = row as f32 / 128.;
    }
    let dense = reshape(&MlxArray::from_f32_slice(&data), &[3, 64], None);
    let mut w = QuantizedWeight::new(dense.clone(), None, None);
    let bias = MlxArray::from_f32_slice(&[0., -1., 0.25]);
    w.linear_bias = Some(bias.clone());
    let mut input = vec![0.; 64];
    input[0] = 512.;
    input[1] = 1.;
    let x = MlxArray::from_f32_slice(&input);
    let (score, _) = rescore_tied_head(&w, &x, &[2, 0]);
    try_eval(&[&score]).unwrap();
    assert_eq!(score.data_f32(), &[1024.265625, 1024.]);
    let mode = mlx_sys::MlxQuantizationMode::Affine;
    let packed = mlx_sys::quantize(&dense, Some(64), Some(4), mode, None, None);
    let mut q = QuantizedWeight::new(
        packed[0].clone(),
        Some(packed[1].clone()),
        Some(packed[2].clone()),
    );
    q.bits = 4;
    q.group_size = 64;
    q.linear_bias = Some(bias);
    let full = mlx_sys::dequantize_with_mode(
        &packed[0],
        &packed[1],
        Some(&packed[2]),
        Some(64),
        Some(4),
        mode,
        None,
        Some(MlxDtype::Float32),
        None,
    );
    let reference = add(
        &mlx_sys::sum_axis(&multiply(&full, &x, None), -1, false, None),
        q.linear_bias.as_ref().unwrap(),
        None,
    );
    let (compact, _) = rescore_tied_head(&q, &x, &[2, 0]);
    try_eval(&[&reference, &compact]).unwrap();
    assert_eq!(
        compact.data_f32(),
        &[reference.data_f32()[2], reference.data_f32()[0]]
    );
}

#[test]
fn fitted_tie_refinement_uses_only_tied_rows_and_bounds_invalid_rechecks() {
    use crate::weights::QuantizedWeight;
    // At row one, token 2 (a synthetic EOS) wins in FP32. Token 1 has the
    // largest dense-head dot product but did not tie for the batch maximum.
    let weight = QuantizedWeight::new(
        reshape(
            &MlxArray::from_f32_slice(&[1., 0., 0., 9., 0., 2.]),
            &[3, 2],
            None,
        ),
        None,
        None,
    );
    let hidden = reshape(
        &MlxArray::from_f32_slice(&[1., 0., 0., 1.]),
        &[1, 2, 2],
        None,
    );
    let logits = reshape(
        &MlxArray::from_f32_slice(&[3., 0., 3., 4., 3., 4.]),
        &[2, 3],
        None,
    );
    assert_eq!(
        fitted_tie_head(&weight, &logits, &hidden, 0, 0, 3., TieDecision::Rescore).unwrap(),
        Some(0)
    );
    assert_eq!(
        fitted_tie_head(&weight, &logits, &hidden, 0, 1, 4., TieDecision::Rescore).unwrap(),
        Some(2)
    );
    let invalid = reshape(&MlxArray::from_f32_slice(&[f32::NAN, 1.]), &[1, 1, 2], None);
    assert_eq!(
        fitted_tie_head(&weight, &logits, &invalid, 0, 0, 3., TieDecision::Rescore).unwrap(),
        None
    );
    let many = reshape(&MlxArray::from_f32_slice(&[1.; 33]), &[1, 33], None);
    assert_eq!(
        fitted_tie_head(&weight, &many, &hidden, 0, 0, 1., TieDecision::Rescore).unwrap(),
        None
    );
}

#[test]
fn fitted_guard_keeps_raw_when_channel_rounding_exceeds_a_switch_margin() {
    use crate::weights::QuantizedWeight;
    let weight = QuantizedWeight::new(
        reshape(
            &MlxArray::from_f32_slice(&[1., -1., -1., 1.0001]),
            &[2, 2],
            None,
        ),
        None,
        None,
    );
    let logits = reshape(&MlxArray::from_f32_slice(&[1., 1.]), &[1, 2], None);
    let hidden = astype(
        &reshape(&MlxArray::from_f32_slice(&[1., 1.]), &[1, 1, 2], None),
        MlxDtype::Float16,
        None,
    );
    assert_eq!(
        fitted_tie_head(&weight, &logits, &hidden, 0, 0, 1., TieDecision::Rescore).unwrap(),
        Some(1)
    );
    assert_eq!(
        fitted_tie_head(&weight, &logits, &hidden, 0, 0, 1., TieDecision::Guarded(0)).unwrap(),
        Some(0)
    );
    let precise = astype(&hidden, MlxDtype::Float32, None);
    assert_eq!(
        fitted_tie_head(
            &weight,
            &logits,
            &precise,
            0,
            0,
            1.,
            TieDecision::Guarded(0)
        )
        .unwrap(),
        Some(1)
    );
}

#[test]
fn fitted_bonus_margin_only_checks_beyond_a_fully_accepted_window() {
    for policy in [MarginRows::Tail, MarginRows::Bonus] {
        assert!(policy.bounds(1).is_empty());
        assert_eq!(policy.first_uncertain(&[7., 7.], 0, 0., false), None);
    }
    let scores = [9., 9., 8., 8., 7., 7.];
    assert_eq!(
        MarginRows::Bonus.first_uncertain(&scores, 0, 0., false),
        None
    );
    assert_eq!(
        MarginRows::Bonus.first_uncertain(&scores, 1, 0., false),
        None
    );
    assert_eq!(
        MarginRows::Bonus.first_uncertain(&scores, 2, 0., false),
        Some(2)
    );
    assert_eq!(
        MarginRows::Bonus.first_uncertain(&scores, 2, 0., true),
        None
    );
    assert_eq!(
        MarginRows::Bonus.first_uncertain(&scores[..4], 1, 0., false),
        Some(1)
    );
}

#[test]
fn fitted_margin_rows_separate_anchor_from_reached_tail() {
    let mixed = [9., 9., 8., 7.984375, f32::NAN, 5.];
    assert_eq!(
        MarginRows::All.first_uncertain(&mixed, 2, 0.03125, true),
        Some(1)
    );
    assert_eq!(
        MarginRows::All.first_uncertain(&mixed, 2, 0., true),
        Some(2)
    );
    assert_eq!(
        MarginRows::All.first_uncertain(&mixed, 0, 0.03125, true),
        None
    );
    let scores = [9., 9., 8., 8., 7., 7.];
    assert_eq!(
        MarginRows::Anchor.first_uncertain(&scores, 2, 0., false),
        Some(0)
    );
    assert_eq!(
        MarginRows::Tail.first_uncertain(&scores, 2, 0., false),
        Some(1)
    );
    assert_eq!(
        MarginRows::Tail.first_uncertain(&scores, 0, 0., false),
        None
    );
    assert_eq!(
        MarginRows::Anchor.first_uncertain(&[9., 7., 8., 8.], 1, 0., false),
        None
    );
}

fn hidden_prefix(hidden: &MlxArray, len: usize) -> MlxArray {
    slice(
        hidden,
        &[0, 0, 0],
        &[1, len as i32, hidden.shape()[2]],
        &[1, 1, 1],
        None,
    )
}

pub struct AxDraftRound {
    pub(crate) committed_predecessors: Option<MlxArray>,
    pub tokens: Vec<u32>,
    pub next_hidden: MlxArray,
    pub rows: usize,
    pub accepted: usize,
    pub verify_fallback: bool,
    pub rechecked_tail: bool,
    pub pair_proposal: Option<u32>,
}

#[derive(Default)]
pub struct AxDraftTiming {
    pub proposal: Duration,
    pub verify: Duration,
    pub commit: Duration,
    pub direct: Duration,
}

#[derive(Serialize)]
pub struct AxDraftCacheDelta {
    layer: usize,
    state: &'static str,
    values: usize,
    changed: usize,
    nonfinite: usize,
    max_abs: f32,
    rms_error: f64,
}

#[derive(Clone, Copy)]
pub enum AxDraftCacheComponent {
    Attention,
    Convolution,
    Recurrent,
    Gdn,
    All,
}

/// Build a disposable cache for an intervention at an aligned text prefix.
/// The caller must ensure both caches describe the same committed token IDs.
pub fn audit_mix_cache(
    config: &ModelConfig,
    base: &MlxKVCache,
    donor: &MlxKVCache,
    layers: std::ops::Range<usize>,
    component: AxDraftCacheComponent,
) -> Result<MlxKVCache, String> {
    use AxDraftCacheComponent::{All, Attention, Convolution, Gdn, Recurrent};

    if base.seq_len() != donor.seq_len()
        || base.rope_offset != donor.rope_offset
        || base.mrope_position_delta() != donor.mrope_position_delta()
        || base.has_fa_pool()
        || donor.has_fa_pool()
        || base.audit_cache_layer_count() != config.layer_count
        || donor.audit_cache_layer_count() != config.layer_count
        || layers.start > layers.end
        || layers.end > config.layer_count
    {
        return Err(
            "AX Draft audit cache intervention requires aligned prefixes and layers".into(),
        );
    }
    let mut mixed = base.clone();
    for layer in layers {
        if config.is_linear_attention_layer(layer) {
            if matches!(component, Attention) {
                continue;
            }
            let (base_conv, base_recurrent) = base.linear_state(layer);
            let (donor_conv, donor_recurrent) = donor.linear_state(layer);
            let (Some(base_conv), Some(base_recurrent), Some(donor_conv), Some(donor_recurrent)) =
                (base_conv, base_recurrent, donor_conv, donor_recurrent)
            else {
                return Err(format!(
                    "AX Draft audit is missing GDN state at layer {layer}"
                ));
            };
            if base_conv.shape() != donor_conv.shape()
                || base_conv.dtype() != donor_conv.dtype()
                || base_recurrent.shape() != donor_recurrent.shape()
                || base_recurrent.dtype() != donor_recurrent.dtype()
            {
                return Err(format!(
                    "AX Draft audit has incompatible GDN state at layer {layer}"
                ));
            }
            let conv = if matches!(component, Convolution | Gdn | All) {
                donor_conv
            } else {
                base_conv
            };
            let recurrent = if matches!(component, Recurrent | Gdn | All) {
                donor_recurrent
            } else {
                base_recurrent
            };
            mixed.set_linear_state(layer, conv.clone(), recurrent.clone());
        } else if matches!(component, Attention | All) {
            mixed.audit_copy_contiguous_attention_layer(donor, layer)?;
        }
    }
    Ok(mixed)
}

/// Compare aligned logical cache contents in a diagnostic shadow decode.
pub fn audit_cache_delta(
    config: &ModelConfig,
    canonical: &MlxKVCache,
    speculative: &MlxKVCache,
) -> Result<Vec<AxDraftCacheDelta>, String> {
    if canonical.seq_len() != speculative.seq_len() {
        return Err("AX Draft audit caches have different prefix lengths".into());
    }
    let mut deltas = Vec::new();
    let mut compare = |layer, state, left: Option<&MlxArray>, right: Option<&MlxArray>| {
        let (left, right) = match (left, right) {
            (None, None) => return Ok(()),
            (Some(left), Some(right)) if left.shape() == right.shape() => (left, right),
            _ => {
                return Err(format!(
                    "AX Draft audit {state} differs in shape for layer {layer}"
                ));
            }
        };
        let left = contiguous(&astype(left, MlxDtype::Float32, None), None);
        let right = contiguous(&astype(right, MlxDtype::Float32, None), None);
        try_eval(&[&left, &right])?;
        let values = left.data_f32();
        let (mut changed, mut nonfinite, mut max_abs, mut square_sum) = (0, 0, 0_f32, 0_f64);
        for (&a, &b) in values.iter().zip(right.data_f32()) {
            if !a.is_finite() || !b.is_finite() {
                nonfinite += 1;
            } else if a != b {
                changed += 1;
                let delta = f64::from(a) - f64::from(b);
                max_abs = max_abs.max(delta.abs().min(f64::from(f32::MAX)) as f32);
                square_sum += delta * delta;
            }
        }
        deltas.push(AxDraftCacheDelta {
            layer,
            state,
            values: values.len(),
            changed,
            nonfinite,
            max_abs,
            rms_error: (square_sum / values.len().saturating_sub(nonfinite).max(1) as f64).sqrt(),
        });
        Ok(())
    };
    for layer in 0..config.layer_count {
        let (left_conv, left_recurrent) = canonical.linear_state(layer);
        let (right_conv, right_recurrent) = speculative.linear_state(layer);
        if config.is_linear_attention_layer(layer)
            && (left_conv.is_none() || left_recurrent.is_none())
        {
            return Err(format!(
                "AX Draft audit is missing canonical GDN state for layer {layer}"
            ));
        }
        compare(layer, "gdn_conv", left_conv, right_conv)?;
        compare(layer, "gdn_recurrent", left_recurrent, right_recurrent)?;
        let left_kv = canonical.peek_layer_full_kv(layer);
        let right_kv = speculative.peek_layer_full_kv(layer);
        if !config.is_linear_attention_layer(layer) && left_kv.is_none() {
            return Err(format!(
                "AX Draft audit is missing canonical KV state for layer {layer}"
            ));
        }
        compare(
            layer,
            "key",
            left_kv.as_ref().map(|pair| &pair.0),
            right_kv.as_ref().map(|pair| &pair.0),
        )?;
        compare(
            layer,
            "value",
            left_kv.as_ref().map(|pair| &pair.1),
            right_kv.as_ref().map(|pair| &pair.1),
        )?;
    }
    Ok(deltas)
}

fn ids(values: &[u32]) -> MlxArray {
    MlxArray::from_raw_data(
        values.as_ptr().cast(),
        std::mem::size_of_val(values),
        &[values.len() as i32],
        MlxDtype::Uint32,
    )
}

/// Extend the learned prefix to a wider target window without another head
/// forward or a host read. Copy a predicted history continuation only when
/// its entire prefix agrees with the learned IDs. Otherwise propose repeated
/// copies of the final learned ID. The causal verifier checks every tail ID.
pub(crate) fn fitted_history_proposals(
    learned: &MlxArray,
    forecast: &[u32],
    width: usize,
) -> MlxArray {
    let count = learned.shape()[0] as usize;
    debug_assert!(count > 0 && count <= width && width <= 7);
    if count == width {
        return learned.clone();
    }
    let tail_len = width - count;
    let last = take(learned, &ids(&[(count - 1) as u32]), 0, None);
    let copies = mlx_sys::broadcast_to(&last, &[tail_len as i32], None);
    let tail = if forecast.len() > count {
        let available = forecast.len().min(width);
        let mut suffix = forecast[count..available].to_vec();
        suffix.resize(tail_len, forecast[available - 1]);
        let matches = equal(learned, &ids(&forecast[..count]), None);
        let matched = mlx_sys::sum_axis(&astype(&matches, MlxDtype::Uint32, None), 0, false, None);
        let aligned = equal(&matched, &ids(&[count as u32]), None);
        where_cond(&aligned, &ids(&suffix), &copies, None)
    } else {
        copies
    };
    concatenate(&[learned, &tail], 0, None)
}

#[cfg(test)]
#[test]
fn fitted_history_continuation_requires_full_learned_prefix_agreement() {
    for (forecast, width, expected) in [
        (vec![5, 8, 9, 4, 3], 5, vec![5, 8, 9, 4, 3]),
        (vec![5, 8, 9], 5, vec![5, 8, 9, 9, 9]),
        (vec![7, 8, 9], 5, vec![5, 8, 8, 8, 8]),
        (vec![], 3, vec![5, 8, 8]),
        (vec![5, 8, 9], 2, vec![5, 8]),
    ] {
        let block = fitted_history_proposals(&ids(&[5, 8]), &forecast, width);
        try_eval(&[&block]).unwrap();
        assert_eq!(block.data_u32(), expected);
    }
}

impl AxDraft {
    pub fn load(directory: &Path, target: &ModelConfig) -> Result<Self, String> {
        let raw = std::fs::read(directory.join("config.json")).map_err(|e| e.to_string())?;
        let config: Config = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if !config.proposal_margin.is_finite() || config.proposal_margin < 0.0 {
            return Err("AX Draft proposal_margin must be finite and nonnegative".into());
        }
        let features = AxDraftFeatures::new(config.tap_layers.clone(), target)?;
        let classes = i32::try_from(config.vocabulary.len()).map_err(|e| e.to_string())?;
        let class_ids: HashMap<_, _> = config
            .vocabulary
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, index as u32))
            .collect();
        if !matches!(
            (config.version, features.layers().is_empty()),
            (1, true) | (2, false) | (3, _)
        ) || target.hidden_size.checked_mul(features.layers().len() + 1)
            != usize::try_from(config.hidden_size).ok()
            || config.target_vocab_size != target.vocab_size
            || !(2..=7).contains(&config.depth)
            || config.width <= 0
            || config.rank <= 0
            || classes < 4
            || class_ids.len() != classes as usize
            || class_ids.keys().any(|&id| id as usize >= target.vocab_size)
        {
            return Err("invalid AX Draft config or incompatible verifier dimensions".into());
        }
        let mut tensors = load_safetensors(&directory.join("model.safetensors"), None)?;
        let mut tensor = |name: &str, shape: &[i32]| {
            tensors
                .remove(name)
                .filter(|value| value.shape() == shape && value.dtype() == MlxDtype::Float32)
                .ok_or_else(|| format!("missing or incompatible AX Draft tensor {name}"))
        };
        let width = config.width;
        let context = transpose(
            &tensor("context.weight", &[width, config.hidden_size])?,
            &[1, 0],
            None,
        );
        let mix = transpose(&tensor("mix.weight", &[width, width])?, &[1, 0], None);
        let output = transpose(&tensor("output.weight", &[classes, width])?, &[1, 0], None);
        let depth_adapter = if config.version == 3 {
            let down = transpose(&tensor("depth_down.weight", &[64, width])?, &[1, 0], None);
            let gate = tensor("depth_gate", &[config.depth, 64])?;
            let up = transpose(&tensor("depth_up.weight", &[width, 64])?, &[1, 0], None);
            try_eval(&[&down, &gate, &up])?;
            Some(DepthAdapter { down, gate, up })
        } else {
            None
        };
        #[allow(unused_mut)]
        let mut model = Self {
            context,
            anchor: tensor("anchor.weight", &[classes + 1, width])?,
            mix,
            mix_bias: tensor("mix.bias", &[width])?,
            depth: tensor("depth", &[config.depth, width])?,
            output,
            output_bias: tensor("output.bias", &[classes])?,
            parent: tensor("parent.weight", &[classes, config.rank])?,
            child: tensor("child", &[classes, config.rank])?,
            depth_adapter,
            #[cfg(target_os = "macos")]
            cpu_proposal: None,
            vocabulary: ids(&config.vocabulary),
            config,
            features,
            class_ids,
            verify_margin: None,
            recheck_pair_tail: false,
            suffix_table: None,
            resident: None,
            resident_copy: None,
            resident_prefix_recheck: false,
            fitted_mtp_depth: None,
            fitted_first_margin: None,
            fitted_low_depth: 1,
            fitted_suffix_readout: None,
            fitted_window: WindowArithmetic::Throughput,
            fitted_replay: FittedReplay::Off,
            fitted_grouped_replay: false,
            fitted_deferred_fold: false,
            fitted_serial_prefix: 0,
            fitted_oracle: false,
            fitted_adaptive_width: None,
            fitted_argmax_only: false,
            fitted_trace_margins: false,
            fitted_margin_rows: MarginRows::All,
            fitted_keep_ties: false,
            fitted_adjacent_margin: false,
            fitted_bf16_bonus: false,
            fitted_native_bonus: false,
            fitted_native_boundary: false,
            fitted_anchor_recheck: false,
            fitted_journal_ffn: false,
            fitted_overlap_recovery: false,
            fitted_canonical_bonus: false,
            fitted_witness_singleton_tail: 0,
            fitted_witness_serial_layers: None,
            fitted_audit_tie_head: false,
            fitted_row_qmv: false,
            fitted_serial_core: false,
            fitted_gdn_inputs: None,
            fitted_submit_ids: false,
            fitted_pair_fence: false,
            fitted_selective_pair: false,
            fitted_history_tail: None,
            fitted_lead_acceptance: false,
            fitted_audit_offset: None,
            context_direct_decode: false,
            resident_gate: None,
            selective_pair_config: None,
        };
        try_eval(&[
            &model.context,
            &model.anchor,
            &model.mix,
            &model.mix_bias,
            &model.depth,
            &model.output,
            &model.output_bias,
            &model.parent,
            &model.child,
            &model.vocabulary,
        ])?;
        #[cfg(target_os = "macos")]
        if model.depth_adapter.is_some()
            && std::env::var_os("AX_DRAFT_EXPERIMENT_CPU_PROPOSAL")
                .is_some_and(|value| value == "1")
        {
            model.cpu_proposal = Some(cpu_proposal::CpuProposal::new(&model)?);
        }
        Ok(model)
    }

    pub fn features(&self) -> &AxDraftFeatures {
        &self.features
    }

    fn scores(&self, hidden: &MlxArray, anchor: u32, rows: i32) -> MlxArray {
        let prefix;
        let depth = if rows == self.config.depth {
            &self.depth
        } else {
            prefix = slice(
                &self.depth,
                &[0, 0],
                &[rows, self.config.width],
                &[1, 1],
                None,
            );
            &prefix
        };
        let classes = self.config.vocabulary.len() as u32;
        let anchor_class = self.class_ids.get(&anchor).copied().unwrap_or(classes);
        let blocks = (self.features.layers().len() + 1) as i32;
        let hidden = reshape(
            &astype(hidden, MlxDtype::Float32, None),
            &[blocks, self.config.hidden_size / blocks],
            None,
        );
        let normalized = reshape(
            &rms_norm(&hidden, None, 1e-5, None),
            &[1, self.config.hidden_size],
            None,
        );
        let context = add(
            &matmul(&normalized, &self.context, None),
            &take(&self.anchor, &ids(&[anchor_class]), 0, None),
            None,
        );
        let residual = silu(
            &add(&matmul(&context, &self.mix, None), &self.mix_bias, None),
            None,
        );
        let shared = add(&context, &residual, None);
        let mut queries = add(&shared, depth, None);
        if let Some(adapter) = &self.depth_adapter {
            let gate = slice(&adapter.gate, &[0, 0], &[rows, 64], &[1, 1], None);
            let bottleneck = silu(&matmul(&shared, &adapter.down, None), None);
            let residual = matmul(&multiply(&bottleneck, &gate, None), &adapter.up, None);
            queries = add(&queries, &residual, None);
        }
        let queries = silu(&queries, None);
        add(
            &matmul(&queries, &self.output, None),
            &self.output_bias,
            None,
        )
    }

    fn proposal(&self, hidden: &MlxArray, anchor: u32, rows: i32) -> Option<TreeLayout> {
        let classes = self.config.vocabulary.len() as i32;
        let base = self.scores(hidden, anchor, self.config.depth);
        let top_k = TOP_K.min(classes);
        let partition = argpartition_axis(&base, classes - top_k, 1, None);
        let shortlisted = slice_last_dim(&partition, classes - top_k, classes, None);
        let logits = take_along_axis(&base, &shortlisted, 1, None);
        let previous = slice(
            &shortlisted,
            &[0, 0],
            &[self.config.depth - 1, top_k],
            &[1, 1],
            None,
        );
        let following = slice(
            &shortlisted,
            &[1, 0],
            &[self.config.depth, top_k],
            &[1, 1],
            None,
        );
        let transition = matmul(
            &take(&self.parent, &previous, 0, None),
            &transpose(&take(&self.child, &following, 0, None), &[0, 2, 1], None),
            None,
        );
        let scale = MlxArray::from_f32((self.config.rank as f32).sqrt().recip());
        build_tree_layout(
            &expand_dims(&take(&self.vocabulary, &shortlisted, 0, None), 0, None),
            &expand_dims(&logits, 0, None),
            &zeros(&[1, top_k], MlxDtype::Float32, None),
            &expand_dims(&multiply(&transition, &scale, None), 0, None),
            &ids(&[anchor]),
            rows,
        )
    }

    /// Re-run a singleton target forward when the pair verifier has a close result.
    pub fn with_verify_margin(mut self, minimum: f32) -> Result<Self, String> {
        if !minimum.is_finite() || minimum < 0.0 {
            return Err("AX Draft verifier margin must be finite and nonnegative".into());
        }
        self.verify_margin = Some(minimum);
        Ok(self)
    }

    /// Use the measured selective projection route in the Qwen 3.8 27B pair probe.
    pub fn with_selective_mxfp4(
        self,
        target: (&ModelConfig, &ModelWeights),
    ) -> Result<Self, String> {
        self.with_selective_mxfp4_profile(target, AxDraftMxfp4Projection::Selective)
    }

    pub fn with_selective_mxfp4_profile(
        mut self,
        (target, weights): (&ModelConfig, &ModelWeights),
        profile: AxDraftMxfp4Projection,
    ) -> Result<Self, String> {
        if let AxDraftMxfp4Projection::InvariantGdnInput { first_layer } = profile
            && first_layer >= target.layer_count
        {
            return Err("invariant GDN input first layer must be within the target".into());
        }
        if target.model_family != "qwen3_5"
            || target.hidden_size != 5120
            || target.layer_count != 64
            || target.intermediate_size != 17408
        {
            return Err("selective MXFP4 is scoped to Qwen 3.8 27B projection dimensions".into());
        }
        if weights.layers.len() != target.layer_count
            || !weights.layers.iter().all(|layer| {
                let output = layer
                    .linear_attn
                    .as_ref()
                    .map(|linear| &linear.out_proj)
                    .or(layer.o_proj.as_ref());
                output.is_some_and(|weight| weight.is_mxfp4_quantized())
            })
        {
            return Err("selective MXFP4 requires MXFP4 attention output projections".into());
        }
        if !crate::fastpath::qwen_linear_mtp_exact_enabled()
            || !crate::fastpath::invariant_mxfp4_qmv_fast_enabled()
        {
            return Err("selective MXFP4 requires the exact and invariant MXFP4 profiles".into());
        }
        if let AxDraftMxfp4Projection::InvariantGdnInput { first_layer } = profile
            && !weights.layers[first_layer..]
                .iter()
                .filter_map(|layer| layer.linear_attn.as_ref())
                .filter_map(|linear| linear.in_proj_qkvz.as_ref())
                .any(|input| input.is_mxfp4_quantized() && input.weight.shape() == [16384, 640])
        {
            return Err(
                "invariant GDN input requires a packed MXFP4 QKVZ layer in the selected range"
                    .into(),
            );
        }
        self.selective_pair_config = Some((
            target.compile_cache_identity,
            target.fork_compile_identity(),
            profile,
        ));
        Ok(self)
    }

    pub fn verify_margin(&self) -> Option<f32> {
        self.verify_margin
    }

    /// Recheck only the tail of an accepted exact pair when its first row
    /// passed the margin guard. Restricted to the selective two-row verifier.
    pub fn with_pair_tail_recheck(mut self) -> Result<Self, String> {
        if self.verify_margin.is_none() || self.selective_pair_config.is_none() {
            return Err("pair tail recheck requires a selective verifier and target margin".into());
        }
        self.recheck_pair_tail = true;
        Ok(self)
    }

    /// Constructed Metal graph nodes on this thread, in QKVZ and QKVZ+BA order.
    /// Replays of a compiled graph are counted only when the graph is created.
    pub fn invariant_gdn_input_graphs(&self) -> [u64; 2] {
        crate::model::shared::ax_draft_gdn_input_graphs()
    }

    pub(crate) fn proposal_margin(&self) -> f32 {
        self.config.proposal_margin
    }

    pub fn selective_mxfp4_profile(&self) -> Option<AxDraftMxfp4Projection> {
        self.selective_pair_config
            .as_ref()
            .map(|(_, _, profile)| *profile)
    }

    pub fn selective_mxfp4_enabled(&self) -> bool {
        self.selective_mxfp4_profile().is_some()
    }

    fn prepare_proposal_hidden(&self, hidden: MlxArray) -> MlxArray {
        #[cfg(target_os = "macos")]
        if self.cpu_proposal.is_some() {
            return contiguous(&astype(&hidden, MlxDtype::Float32, None), None);
        }
        hidden
    }

    pub(crate) fn singleton(
        &self,
        (cfg, weights): (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        verify_fallback: bool,
    ) -> Result<AxDraftRound, String> {
        let mut direct = cache.clone();
        let (predicted, next_hidden) = self.singleton_graph((cfg, weights), &mut direct, anchor)?;
        try_eval(&[&predicted, &next_hidden])?;
        *cache = direct;
        Ok(AxDraftRound {
            committed_predecessors: None,
            tokens: vec![predicted.data_u32()[0]],
            next_hidden,
            rows: 1 + 2 * usize::from(verify_fallback),
            accepted: 0,
            verify_fallback,
            rechecked_tail: false,
            pair_proposal: None,
        })
    }

    fn singleton_graph(
        &self,
        (cfg, weights): (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
    ) -> Result<(MlxArray, MlxArray), String> {
        let _verify = crate::fastpath::scoped_qwen_linear_mtp_target_verify(false);
        let _qmm = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(false);
        let offset = cache.seq_len();
        let (logits, next_hidden) = self.features.capture(|| {
            Ok(forward_greedy_with_hidden_and_schedule(
                cfg,
                weights,
                &[anchor],
                cache,
                offset,
                std::env::var_os("AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT").is_some(),
            ))
        })?;
        let next_hidden = self.prepare_proposal_hidden(next_hidden);
        let predicted = argmax(&logits, None);
        cache.advance(1);
        if cache.hard_cap_exhausted() {
            return Err("AX Draft fallback exceeded the KV capacity".into());
        }
        Ok((predicted, next_hidden))
    }

    fn decode_two_rows(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        hidden: &MlxArray,
        anchor: u32,
        minimum_margin: Option<f32>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let (cfg, weights) = target;
        if !model_takes_tree(cfg, weights) {
            return Err("AX Draft requires a supported dense Qwen target".into());
        }
        let started = timing.as_ref().map(|_| Instant::now());
        #[cfg(target_os = "macos")]
        if let (Some(cpu), Some(minimum)) = (&self.cpu_proposal, minimum_margin)
            && let Some(decision) = cpu.decide(
                hidden,
                self.class_ids
                    .get(&anchor)
                    .copied()
                    .map_or(self.config.vocabulary.len(), |id| id as usize),
                self.features.layers().len() + 1,
                minimum,
            )?
        {
            if let Some(class) = decision {
                return self.verify_causal_block(
                    target,
                    cache,
                    anchor,
                    &ids(&[self.config.vocabulary[class]]),
                    CausalVerifyOptions {
                        checkpoint: None,
                        terminal_ids: &[],
                        minimum_margin: self.verify_margin,
                        started,
                        timing,
                        window: None,
                    },
                );
            }
            return self.proposal_abstention(target, cache, anchor, started, timing);
        }
        let scores = self.scores(hidden, anchor, 1);
        let proposal_token = || take(&self.vocabulary, &argmax(&scores, None), 0, None);
        let mut token = None;
        if let Some(minimum) = minimum_margin {
            let top = topk_axis(&scores, 2, -1, None);
            if self.selective_pair_config.is_some() {
                // Reuse the draft score eval to materialize the proposed ID.
                let proposal = proposal_token();
                try_eval(&[&top, &proposal])?;
                token = Some(proposal);
            } else {
                try_eval(&[&top])?;
            }
            let values = top.data_f32();
            let margin = (values[0] - values[1]).abs();
            if !margin.is_finite() || margin < minimum {
                return self.proposal_abstention(target, cache, anchor, started, timing);
            }
        }
        let token = token.unwrap_or_else(proposal_token);
        self.verify_causal_block(
            target,
            cache,
            anchor,
            &token,
            CausalVerifyOptions {
                checkpoint: None,
                terminal_ids: &[],
                minimum_margin: self.verify_margin,
                started,
                timing,
                window: None,
            },
        )
    }

    fn proposal_abstention(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        started: Option<Instant>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let direct_start = started.map(|_| Instant::now());
        let round = self.singleton(target, cache, anchor, false)?;
        if let (Some(timing), Some(started), Some(direct_start)) = (timing, started, direct_start) {
            timing.proposal += direct_start.duration_since(started);
            timing.direct += direct_start.elapsed();
        }
        Ok(round)
    }

    /// Verify a causal pair with a single proposal from a request-local source.
    pub fn verify_proposed_pair(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposal: u32,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        self.verify_ngram(target, cache, anchor, &[proposal], timing)
    }

    /// Verify an n-gram continuation with the target, retaining its accepted prefix.
    pub fn verify_ngram(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        self.verify_ngram_with_margin(target, cache, anchor, proposals, self.verify_margin, timing)
    }

    /// Run the pair verifier without the margin fallback for a cache audit.
    pub fn audit_proposed_pair(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposal: u32,
    ) -> Result<AxDraftRound, String> {
        self.verify_ngram_with_margin(target, cache, anchor, &[proposal], None, None)
    }

    fn verify_ngram_with_margin(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
        minimum_margin: Option<f32>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let (cfg, weights) = target;
        if !model_takes_tree(cfg, weights) {
            return Err("AX Draft requires a supported dense Qwen target".into());
        }
        if !(1..=AX_DRAFT_MAX_NGRAM_DEPTH).contains(&proposals.len()) {
            return Err("AX Draft received an unsupported n-gram length".into());
        }
        if std::iter::once(anchor)
            .chain(proposals.iter().copied())
            .any(|token| token as usize >= cfg.vocab_size)
        {
            return Err("AX Draft n-gram contains an out-of-range token".into());
        }
        let started = timing.as_ref().map(|_| Instant::now());
        self.verify_causal_block(
            target,
            cache,
            anchor,
            &ids(proposals),
            CausalVerifyOptions {
                checkpoint: None,
                terminal_ids: &[],
                minimum_margin,
                started,
                timing,
                window: None,
            },
        )
    }

    pub(crate) fn verify_relaxed_suffix(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
    ) -> Result<AxDraftRound, String> {
        if !(2..=suffix::MAX_SUFFIX_DEPTH).contains(&proposals.len()) {
            return Err("AX Draft received an unsupported suffix width".into());
        }
        self.verify_resident_window(
            target,
            cache,
            anchor,
            proposals,
            WindowArithmetic::Throughput,
        )
    }

    pub(crate) fn verify_resident_window(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
        arithmetic: WindowArithmetic,
    ) -> Result<AxDraftRound, String> {
        if !(2..=resident::MAX_RESIDENT_DEPTH).contains(&proposals.len()) {
            return Err("AX Draft received an unsupported resident width".into());
        }
        self.verify_causal_block(
            target,
            cache,
            anchor,
            &ids(proposals),
            CausalVerifyOptions {
                checkpoint: None,
                terminal_ids: &[],
                minimum_margin: self.verify_margin,
                started: None,
                timing: None,
                window: Some(arithmetic),
            },
        )
    }

    /// Diagnostic proposals from the single-row target after the published history.
    /// The caller keeps its reference boundary for the separate post-commit audit.
    pub(crate) fn fitted_oracle_proposals(
        &self,
        target: (&ModelConfig, &ModelWeights),
        reference: &MlxKVCache,
        anchor: u32,
        width: usize,
    ) -> Result<MlxArray, String> {
        let mut reference = reference.clone();
        let mut token = anchor;
        let mut proposals = Vec::with_capacity(width);
        for _ in 0..width {
            token = self.singleton(target, &mut reference, token, false)?.tokens[0];
            proposals.push(token);
        }
        Ok(ids(&proposals))
    }

    pub(crate) fn verify_fitted_tokens(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &MlxArray,
        terminal_ids: &[u32],
        checkpoint: Option<&mut FittedCheckpoint>,
    ) -> Result<AxDraftRound, String> {
        if self.fitted_submit_ids {
            // The target graph depends on these IDs. Start the learned head
            // while the host constructs that graph, without reading IDs on CPU.
            mlx_sys::try_async_eval(&[proposals])?;
        }
        self.verify_causal_block(
            target,
            cache,
            anchor,
            proposals,
            CausalVerifyOptions {
                checkpoint,
                terminal_ids,
                minimum_margin: self.verify_margin.filter(|_| !self.fitted_argmax_only),
                started: None,
                timing: None,
                window: Some(self.fitted_window),
            },
        )
    }

    fn reconstruct_fitted_history(
        &self,
        target: (&ModelConfig, &ModelWeights),
        checkpoint: &FittedCheckpoint,
        prefill_prefix: usize,
    ) -> Result<MlxKVCache, String> {
        let (cfg, weights) = target;
        let mut rebuilt = checkpoint.cache.clone();
        let (prefill, singleton) = checkpoint.inputs.split_at(prefill_prefix);
        // Both slices contain consumed inputs only. The current window's
        // anchor is read exactly once by replay_fitted_prefix.
        // A configured prefix changes only a disposable prefill witness. The
        // canonical fallback of either witness policy always has zero prefill rows.
        let witness_layers = self.fitted_witness_serial_layers;
        for chunk in prefill.chunks(if witness_layers.is_some() { 8 } else { 64 }) {
            if chunk.len() == 1 {
                self.singleton_graph(target, &mut rebuilt, chunk[0])?;
            } else if let Some(layers) = witness_layers {
                replay_fitted_layer_chunk(cfg, weights, &mut rebuilt, chunk, layers, false)?;
            } else {
                let start = rebuilt.seq_len();
                crate::model::forward_cache_only(cfg, weights, chunk, &mut rebuilt, start);
                rebuilt.advance(chunk.len());
                if rebuilt.hard_cap_exhausted() {
                    return Err("fitted checkpoint prefill exceeded KV capacity".into());
                }
            }
            try_eval(&rebuilt.collect_eval_refs())?;
        }
        let chunks = singleton.chunks(if self.fitted_journal_ffn { 4 } else { 8 });
        let count = chunks.len();
        for (index, chunk) in chunks.enumerate() {
            if self.fitted_grouped_replay && chunk.len() > 1 {
                replay_fitted_layer_chunk(
                    cfg,
                    weights,
                    &mut rebuilt,
                    chunk,
                    weights.layers.len(),
                    self.fitted_journal_ffn,
                )?;
            } else {
                for &input in chunk {
                    self.singleton_graph(target, &mut rebuilt, input)?;
                }
            }
            eval_fitted_history_chunk(
                &rebuilt,
                self.fitted_overlap_recovery && prefill_prefix == 0,
                index,
                count,
            )?;
        }
        Ok(rebuilt)
    }

    fn replay_fitted_prefix(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        verified_prefix: &[u32],
        verify_rows: usize,
        uncertain_tail: bool,
    ) -> Result<AxDraftRound, String> {
        if self.fitted_grouped_replay && !verified_prefix.is_empty() {
            let mut provisional = cache.clone();
            let mut predictions = Vec::with_capacity(verified_prefix.len() + 1);
            let mut states = Vec::with_capacity(verified_prefix.len() + 1);
            for &input in std::iter::once(&anchor).chain(verified_prefix) {
                let (token, hidden) = self.singleton_graph(target, &mut provisional, input)?;
                predictions.push(reshape(&token, &[1], None));
                states.push(hidden);
            }
            let predicted = concatenate(&predictions.iter().collect::<Vec<_>>(), 0, None);
            let hidden = concatenate(&states.iter().collect::<Vec<_>>(), 1, None);
            try_eval(&[&predicted, &hidden])?;
            let chosen = predicted.data_u32();
            let count = verified_prefix.len();
            if chosen[..count] == *verified_prefix {
                let next_hidden = take(&hidden, &ids(&[count as u32]), 1, None);
                *cache = provisional;
                return Ok(AxDraftRound {
                    committed_predecessors: Some(hidden_prefix(&hidden, count)),
                    tokens: chosen.to_vec(),
                    next_hidden,
                    rows: verify_rows + count + 1,
                    accepted: count,
                    verify_fallback: true,
                    rechecked_tail: uncertain_tail,
                    pair_proposal: None,
                });
            }
            // A mismatch inside the trusted prefix invalidates the later KV.
            // Rebuild only through the first mismatch from the original cache.
            let first = chosen
                .iter()
                .zip(verified_prefix)
                .position(|(a, b)| a != b)
                .ok_or("invalid grouped fitted prefix")?;
            return self.replay_fitted_singletons(
                target,
                cache,
                anchor,
                &verified_prefix[..first],
                verify_rows + count + 1,
                uncertain_tail,
            );
        }
        self.replay_fitted_singletons(
            target,
            cache,
            anchor,
            verified_prefix,
            verify_rows,
            uncertain_tail,
        )
    }

    fn replay_fitted_singletons(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        verified_prefix: &[u32],
        verify_rows: usize,
        uncertain_tail: bool,
    ) -> Result<AxDraftRound, String> {
        let mut rebuilt = cache.clone();
        let mut prefix = Vec::with_capacity(verified_prefix.len());
        let mut hidden = Vec::with_capacity(verified_prefix.len());
        let mut input = anchor;
        for row in 0..=verified_prefix.len() {
            let mut single = self.singleton(target, &mut rebuilt, input, false)?;
            let chosen = single.tokens[0];
            if row == verified_prefix.len() || chosen != verified_prefix[row] {
                single.accepted = prefix.len();
                single.committed_predecessors = if hidden.is_empty() {
                    None
                } else {
                    let refs = hidden.iter().collect::<Vec<_>>();
                    Some(mlx_sys::concatenate(&refs, 1, None))
                };
                prefix.push(chosen);
                single.tokens = prefix;
                single.rows = verify_rows + row + 1;
                single.rechecked_tail = uncertain_tail;
                single.verify_fallback = true;
                *cache = rebuilt;
                return Ok(single);
            }
            prefix.push(chosen);
            hidden.push(single.next_hidden);
            input = chosen;
        }
        Err("invalid fitted draft acceptance boundary".into())
    }

    fn audit_fitted_layers(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &MlxKVCache,
        tokens: &[u32],
        layers: &[usize],
        wide: &[MlxArray],
        stages: &layer_capture::GdnStages,
    ) -> Result<(), String> {
        let _direct = crate::fastpath::scoped_qwen_linear_mtp_exact(false);
        let _scope = layer_capture::capture_fitted_audit(layers);
        let mut canonical = cache.clone();
        let width = target.0.hidden_size;
        let wide: Vec<_> = wide
            .iter()
            .map(|v| contiguous(&astype(v, MlxDtype::Float32, None), None))
            .collect();
        try_eval(&wide.iter().collect::<Vec<_>>())?;
        for (row, &token) in tokens.iter().enumerate() {
            self.singleton(target, &mut canonical, token, false)?;
            let single_stages = layer_capture::take_fitted_stages();
            let stage_refs: Vec<_> = single_stages.values().chain(stages.values()).collect();
            try_eval(&stage_refs)?;
            let mut differences = Vec::new();
            for (name, one) in &single_stages {
                if let Some(many) = stages.get(name) {
                    let shape = many.shape();
                    if shape.get(1) != Some(&(tokens.len() as i32))
                        || one.shape().get(1) != Some(&1)
                    {
                        return Err(format!(
                            "unexpected fitted GDN row layout for {name}: {shape:?}"
                        ));
                    }
                    let reference = one.data_f32();
                    let width = reference.len();
                    let actual = many
                        .data_f32()
                        .get(row * width..(row + 1) * width)
                        .ok_or("invalid fitted GDN audit shape")?;
                    let changed = actual
                        .iter()
                        .zip(reference)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    differences.push((*name, changed, width));
                }
            }
            tracing::info!(offset = cache.seq_len(), row, wide = ?stages.keys(), single = ?single_stages.keys(), ?differences, "AX fitted first GDN stage audit");
            let observed = layer_capture::take().ok_or("missing fitted singleton audit layers")?;
            let observed: Vec<_> = observed
                .iter()
                .map(|v| contiguous(&astype(v, MlxDtype::Float32, None), None))
                .collect();
            try_eval(&observed.iter().collect::<Vec<_>>())?;
            let mut first_layer = None;
            let mut peaks = Vec::with_capacity(layers.len());
            for (layer, (batched, single)) in wide.iter().zip(observed.iter()).enumerate() {
                let values = batched.data_f32();
                let one = single.data_f32();
                let range = row * width..(row + 1) * width;
                let slice = values.get(range).ok_or("invalid fitted audit row")?;
                if one.len() != width {
                    return Err("invalid fitted singleton audit width".into());
                }
                let mut peak = 0.0_f32;
                for (&x, &y) in slice.iter().zip(one) {
                    if x.to_bits() != y.to_bits() {
                        first_layer.get_or_insert(layer);
                    }
                    peak = peak.max((x - y).abs());
                }
                peaks.push(peak);
            }
            tracing::info!(
                offset = cache.seq_len(),
                row,
                ?first_layer,
                ?peaks,
                "AX fitted target layer residual audit"
            );
        }
        Ok(())
    }

    fn verify_causal_block(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &MlxArray,
        CausalVerifyOptions {
            checkpoint,
            terminal_ids,
            minimum_margin,
            started,
            timing,
            window,
        }: CausalVerifyOptions<'_>,
    ) -> Result<AxDraftRound, String> {
        let (cfg, weights) = target;
        let block = concatenate(&[&ids(&[anchor]), proposals], 0, None);
        let rows = block.shape()[0] as usize;
        let clock = if let Some(started) = started {
            try_eval(&[&block])?;
            Some((started.elapsed(), Instant::now()))
        } else {
            None
        };

        let offset = cache.seq_len();
        let mut verified = cache.clone();
        verified.begin_linear_prefix_capture(1);
        if (2..=8).contains(&rows) {
            verified.fitted_gdn_inputs = self.fitted_gdn_inputs;
        }
        if self.fitted_serial_core {
            verified.enable_serial_gdn_core(cfg.layer_count);
        } else {
            verified.enable_serial_target_prefix(self.fitted_serial_prefix);
        }
        let window_scope = window.map(|mode| {
            crate::fastpath::scoped_qwen_linear_mtp_exact(mode == WindowArithmetic::Exact)
        });
        let relaxed = !crate::fastpath::qwen_linear_mtp_exact_enabled();
        let verify_guard = crate::fastpath::scoped_qwen_linear_mtp_target_verify(relaxed);
        let qmm_guard = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm_with_row_qmv(
            relaxed,
            self.fitted_row_qmv,
        );
        let layer_audit = (self.fitted_audit_offset == Some(offset)).then(|| {
            let layers: Vec<_> = (0..weights.layers.len()).collect();
            let guard = layer_capture::capture_fitted_audit(&layers);
            (
                layers,
                guard,
                crate::model::shared::verify_qmm::fitted_qmv_graphs(),
            )
        });
        let (logits, post_norm) = self.features.capture(|| {
            let mut forward = |config| {
                forward_all_positions_with_post_norm_ids(
                    config,
                    weights,
                    &block,
                    rows,
                    &mut verified,
                    offset,
                    true,
                )
            };
            if window.is_some() && !self.fitted_selective_pair {
                Ok(forward(cfg))
            } else if let Some((identity, variant, profile)) = &self.selective_pair_config {
                if *identity != cfg.compile_cache_identity || relaxed {
                    return Err(
                        "selective MXFP4 requires its configured target and exact profile".into(),
                    );
                }
                Ok(crate::model::shared::with_ax_draft_selective_mxfp4(
                    *profile,
                    || forward(variant),
                ))
            } else {
                Ok(forward(cfg))
            }
        })?;
        if let Some((layers, guard, before)) = layer_audit {
            let projected = crate::model::shared::verify_qmm::fitted_qmv_graphs() - before;
            tracing::info!(
                offset,
                rows,
                projected,
                "AX fitted QMV graph construction audit"
            );
            let wide = layer_capture::take().ok_or("missing fitted verification audit layers")?;
            let stages = layer_capture::take_fitted_stages();
            drop(guard);
            try_eval(&[&block])?;
            self.audit_fitted_layers(target, cache, block.data_u32(), &layers, &wide, &stages)?;
        }
        verified.advance(rows);
        if verified.hard_cap_exhausted() {
            return Err("AX Draft exceeded the KV capacity".into());
        }
        let predicted = argmax(&logits, None);
        let score_range = self.fitted_margin_rows.bounds(rows);
        let measured = if self.fitted_trace_margins || self.fitted_audit_tie_head {
            0..rows
        } else {
            score_range.clone()
        };
        let top = (!measured.is_empty() && (minimum_margin.is_some() || self.fitted_trace_margins))
            .then(|| verifier_margin_scores(&logits, &predicted, measured.clone()));
        let early_commit = rows == 2 && !relaxed && self.selective_pair_config.is_some();
        let select_hidden =
            |row| self.prepare_proposal_hidden(take(&post_norm, &ids(&[row]), 1, None));
        let pair_fence = early_commit
            || (rows == 2 && self.fitted_pair_fence && self.fitted_mtp_depth.is_some());
        let first_hidden = pair_fence.then(|| select_hidden(0));
        let second_hidden = pair_fence.then(|| select_hidden(1));
        if pair_fence {
            // Either row may be committed. Materialize both GDN outcomes
            // and hidden rows with the token decision before choosing on CPU.
            let mut refs = verified.collect_eval_refs();
            verified.append_linear_prefix_eval_refs(&mut refs);
            refs.extend([&predicted, &block]);
            refs.extend(top.as_ref());
            refs.extend(first_hidden.as_ref());
            refs.extend(second_hidden.as_ref());
            try_eval(&refs)?;
        } else if let Some(top) = &top {
            try_eval(&[&predicted, &block, top])?;
        } else {
            try_eval(&[&predicted, &block])?;
        }
        let clock = clock.map(|(proposal, verify)| (proposal, verify.elapsed(), Instant::now()));
        let proposals = &block.data_u32()[1..];
        let pair_proposal = (rows == 2).then(|| proposals[0]);
        let (mut accepted, mut tokens, eligible) =
            greedy_window_until_terminal(proposals, predicted.data_u32(), terminal_ids)
                .map_err(|error| error.to_string())?;
        if self.fitted_trace_margins
            && let Some(top) = &top
        {
            tracing::info!(
                offset, accepted, logit_dtype = ?logits.dtype(), ?proposals, predicted = ?&predicted.data_u32()[..=accepted],
                scores = ?&top.data_f32()[..2 * (accepted + 1)],
                "AX fitted pre-recheck scores"
            );
        }
        let mut recheck_prefix = None;
        if let (Some(minimum), Some(top)) = (minimum_margin, top.as_ref()) {
            let scores = top.data_f32();
            if self.fitted_audit_tie_head {
                for (row, pair) in scores.chunks_exact(2).take(accepted + 1).enumerate() {
                    if pair[0].is_finite() && pair[0] == pair[1] {
                        fitted_tie_head(
                            &weights.lm_head,
                            &logits,
                            &post_norm,
                            offset,
                            row,
                            pair[0],
                            TieDecision::Audit(predicted.data_u32()[row]),
                        )?;
                    }
                }
            }
            let start = 2 * (score_range.start - measured.start);
            let end = start + 2 * score_range.len();
            let high_acceptance = checkpoint
                .as_deref()
                .is_some_and(FittedCheckpoint::high_acceptance);
            let exact_ties_only = self.fitted_replay.routes_on_acceptance() && !high_acceptance;
            let routed_consensus = matches!(
                self.fitted_replay,
                FittedReplay::CheckpointRoutedConsensus
                    | FittedReplay::CheckpointPrefillWitness
                    | FittedReplay::CheckpointPrefillVote
            ) && high_acceptance;
            let margin_uncertain = first_uncertain_margin(
                &scores[start..end],
                score_range.start,
                accepted,
                if exact_ties_only { 0.0 } else { minimum },
                self.fitted_keep_ties,
                (self.fitted_adjacent_margin && !exact_ties_only).then(|| logits.dtype()),
            );
            // A pre-existing margin recheck retains ownership of its decision.
            let check_anchor = self.fitted_anchor_recheck
                && margin_uncertain.is_none()
                && accepted == 0
                && eligible > 0
                && logits.dtype() == MlxDtype::Bfloat16
                && adjacent_native_row(&scores[start..end], score_range.start, 0, logits.dtype())
                    .is_some();
            let native_end = if check_anchor {
                Some(0)
            } else if (self.fitted_native_bonus
                || (self.fitted_bf16_bonus && logits.dtype() == MlxDtype::Bfloat16))
                && native_boundary_reached(
                    accepted,
                    eligible,
                    proposals.len(),
                    self.fitted_native_boundary,
                )
            {
                adjacent_native_row(
                    &scores[start..end],
                    score_range.start,
                    accepted,
                    logits.dtype(),
                )
            } else {
                None
            };
            let mut uncertain = margin_uncertain.or(native_end);
            if self.fitted_replay.uses_checkpoint()
                && let Some(row) = uncertain
            {
                let checkpoint = checkpoint.ok_or("missing fitted singleton checkpoint")?;
                if checkpoint.cache.seq_len() + checkpoint.inputs.len() != offset {
                    return Err("fitted replay does not reach the current window".into());
                }
                drop(verified);
                drop(qmm_guard);
                drop(verify_guard);
                drop(window_scope);
                let at = 2 * (row - measured.start);
                let gap = (scores[at] - scores[at + 1]).abs();
                if check_anchor {
                    // A rejected first proposal publishes one target token. Compare
                    // the wide row with a singleton at the same cache boundary.
                    // Only a disagreement pays for the full checkpoint reconstruction.
                    let mut local_cache = cache.clone();
                    let mut local = self.replay_fitted_singletons(
                        target,
                        &mut local_cache,
                        anchor,
                        &[],
                        rows,
                        true,
                    )?;
                    if local.tokens[0] == tokens[0] {
                        *cache = local_cache;
                        local.pair_proposal = pair_proposal;
                        tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, "AX fitted anchor singleton agrees");
                        return Ok(local);
                    }
                    tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, "AX fitted anchor needs canonical replay");
                }
                if (self.fitted_replay == FittedReplay::CheckpointConsensus || routed_consensus)
                    && gap == 0.0
                    && scores[at].is_finite()
                    && fitted_tie_head(
                        &weights.lm_head,
                        &logits,
                        &post_norm,
                        offset,
                        row,
                        scores[at],
                        TieDecision::Rescore,
                    )? == Some(tokens[row])
                {
                    // Agreement on the final token is insufficient if a
                    // preceding token changed during the singleton check.
                    let mut live = cache.clone();
                    let mut round = self.replay_fitted_prefix(
                        target,
                        &mut live,
                        anchor,
                        &tokens[..row],
                        rows,
                        true,
                    )?;
                    if round.tokens == tokens[..=row] {
                        *cache = live;
                        round.pair_proposal = pair_proposal;
                        tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, row,
                            "AX fitted tie consensus");
                        return Ok(round);
                    }
                }
                if (routed_consensus
                    || matches!(
                        self.fitted_replay,
                        FittedReplay::CheckpointTies
                            | FittedReplay::CheckpointConsensus
                            | FittedReplay::CheckpointVeto
                    ))
                    && gap.is_finite()
                    && gap > 0.0
                    && native_end != Some(row)
                {
                    // Recheck the live speculative window. The journal still
                    // tracks its full consumed history from the last canonical
                    // checkpoint and can recover on a later exact tie.
                    let mut trial = (self.fitted_replay == FittedReplay::CheckpointVeto
                        || routed_consensus)
                        .then(|| cache.clone());
                    let mut round = self.replay_fitted_prefix(
                        target,
                        trial.as_mut().unwrap_or(&mut *cache),
                        anchor,
                        &tokens[..row],
                        rows,
                        true,
                    )?;
                    if trial.is_some()
                        && reinstates_rejected_draft(proposals, &tokens, &round.tokens, row)
                    {
                        tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, row,
                            "AX fitted rejected proposal adjudication");
                    } else {
                        if let Some(live) = trial {
                            *cache = live;
                        }
                        round.pair_proposal = pair_proposal;
                        tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, row, gap,
                            "AX fitted local margin replay");
                        return Ok(round);
                    }
                }
                if native_end == Some(row) && self.fitted_native_boundary && row < eligible {
                    tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, row,
                        "AX fitted native correction adjudication");
                } else if native_end == Some(row) && self.fitted_native_bonus {
                    tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, row,
                        "AX fitted native bonus adjudication");
                } else if native_end == Some(row) {
                    tracing::debug!(target: "ax_engine_mlx::checkpoint_replay", offset, row,
                        "AX fitted BF16 bonus adjudication");
                }
                let vote = self.fitted_replay == FittedReplay::CheckpointPrefillVote;
                if (self.fitted_replay == FittedReplay::CheckpointPrefillWitness || vote)
                    && gap.is_finite()
                    && !(self.fitted_canonical_bonus && native_end == Some(row))
                    && checkpoint.inputs.len() > self.fitted_witness_singleton_tail
                    && checkpoint.inputs.len() >= 32
                {
                    let witness_start = Instant::now();
                    let expected = &tokens[..=row];
                    let mut live = cache.clone();
                    let local = self.replay_fitted_prefix(
                        target,
                        &mut live,
                        anchor,
                        &tokens[..row],
                        rows,
                        true,
                    )?;
                    if local.tokens == expected
                        || (vote
                            && local.tokens.get(..row) == Some(&expected[..row])
                            && local.tokens.len() == row + 1)
                    {
                        let mut witness = self.reconstruct_fitted_history(
                            target,
                            checkpoint,
                            checkpoint.inputs.len() - self.fitted_witness_singleton_tail,
                        )?;
                        let predicted = self.replay_fitted_prefix(
                            target,
                            &mut witness,
                            anchor,
                            &tokens[..row],
                            rows,
                            true,
                        )?;
                        let source = prefill_vote(expected, &local.tokens, &predicted.tokens);
                        let agreed = source.is_some();
                        tracing::debug!(target: "ax_engine_mlx::checkpoint_replay",
                            offset, row, inputs = checkpoint.inputs.len(), agreed, ?source,
                            expected = ?expected.get(row), local = ?local.tokens.get(row), witness = ?predicted.tokens.get(row),
                            elapsed_us = witness_start.elapsed().as_micros() as u64,
                            "AX fitted historical prefill witness");
                        if let Some(source) = source {
                            // The chosen token, hidden and live cache must come
                            // from the same singleton path. The canonical journal
                            // remains at its last fully reconstructed boundary.
                            let evaluated =
                                local.rows + predicted.rows - rows + checkpoint.inputs.len();
                            let (mut round, state) = match source {
                                WitnessState::Live => (local, live),
                                WitnessState::Prefill => (predicted, witness),
                            };
                            *cache = state;
                            round.pair_proposal = pair_proposal;
                            round.rows = evaluated;
                            return Ok(round);
                        }
                    }
                }
                let replay_start = Instant::now();
                let prefill_prefix = if self.fitted_replay == FittedReplay::CheckpointPrefill {
                    checkpoint.inputs.len()
                } else {
                    0
                };
                let mut rebuilt =
                    self.reconstruct_fitted_history(target, checkpoint, prefill_prefix)?;
                let mut round = self.replay_fitted_prefix(
                    target,
                    &mut rebuilt,
                    anchor,
                    &tokens[..row],
                    rows,
                    true,
                )?;
                round.pair_proposal = pair_proposal;
                round.rows += checkpoint.inputs.len();
                tracing::debug!(target: "ax_engine_mlx::checkpoint_replay",
                    offset,
                    row,
                    replayed_inputs = checkpoint.inputs.len(),
                    replay_us = replay_start.elapsed().as_micros() as u64,
                    accepted = round.accepted,
                    "AX fitted checkpoint replay"
                );
                *cache = rebuilt.clone();
                checkpoint.cache = rebuilt;
                checkpoint.inputs.clear();
                checkpoint.recent = None;
                return Ok(round);
            }
            if matches!(
                self.fitted_replay,
                FittedReplay::Rescore | FittedReplay::GuardedRescore
            ) && let Some(row) = uncertain
            {
                let at = 2 * (row - measured.start);
                if scores[at].is_finite()
                    && scores[at] == scores[at + 1]
                    && let Some(winner) = fitted_tie_head(
                        &weights.lm_head,
                        &logits,
                        &post_norm,
                        offset,
                        row,
                        scores[at],
                        if self.fitted_replay == FittedReplay::GuardedRescore {
                            TieDecision::Guarded(predicted.data_u32()[row])
                        } else {
                            TieDecision::Rescore
                        },
                    )?
                {
                    // The rescored winner becomes the next unconsumed anchor.
                    // Discard later predictions, even when it matches the proposal.
                    tokens.truncate(row + 1);
                    tokens[row] = winner;
                    accepted = row;
                    uncertain = None;
                }
            }
            recheck_prefix = uncertain.filter(|&row| {
                row > 0
                    && ((self.recheck_pair_tail && early_commit)
                        || (self.resident_prefix_recheck && window.is_some()))
            });
            if self.fitted_replay == FittedReplay::Refresh
                && let Some(row) = uncertain
            {
                // Inputs through this row are already known. Rebuild their target
                // KV from the pre-window boundary, but keep the original raw
                // winner if the consumed prefix survived replay. The winner is
                // the next anchor, so it has not been written to either cache.
                drop(verified);
                drop(qmm_guard);
                drop(verify_guard);
                drop(window_scope);
                let mut round =
                    self.replay_fitted_prefix(target, cache, anchor, &tokens[..row], rows, true)?;
                keep_rebuilt_anchor(&mut round.tokens, round.accepted, row, tokens[row]);
                round.pair_proposal = pair_proposal;
                return Ok(round);
            }
            if let Some(row) = uncertain
                && recheck_prefix.is_none()
            {
                drop(verified);
                drop(qmm_guard);
                drop(verify_guard);
                drop(window_scope);
                let direct_start = timing.as_ref().map(|_| Instant::now());
                let mut round = self.singleton(target, cache, anchor, true)?;
                if self.fitted_replay == FittedReplay::Retain {
                    keep_rebuilt_anchor(&mut round.tokens, round.accepted, row, tokens[row]);
                }
                round.rows = rows + 1;
                round.pair_proposal = pair_proposal;
                if let (Some(timing), Some((proposal, verify, _)), Some(direct_start)) =
                    (timing, clock, direct_start)
                {
                    timing.proposal += proposal;
                    timing.verify += verify;
                    timing.direct += direct_start.elapsed();
                }
                return Ok(round);
            }
        }
        if let Some(count) = self
            .fitted_replay
            .prefix(accepted, eligible, recheck_prefix)
        {
            // A singleton recheck on a trimmed batched cache can differ from
            // the same singleton reached one row at a time from this boundary.
            // Rebuild only the required rows before constructing any trimmed KV.
            drop(verified);
            drop(qmm_guard);
            drop(verify_guard);
            drop(window_scope);
            return self.replay_fitted_prefix(
                target,
                cache,
                anchor,
                &tokens[..count],
                rows,
                recheck_prefix.is_some(),
            );
        }
        let keep = recheck_prefix.unwrap_or(accepted + 1);
        let mut commit_ready = pair_fence;
        if keep < rows {
            // The captured GDN checkpoint covers only the anchor. Longer
            // partial accepts rebuild their state from the kept projections.
            let checkpoint = keep == 1 && verified.restore_linear_prefix_checkpoint();
            // Projection replay produces fresh state and needs its own eval.
            commit_ready &= checkpoint;
            let restored = checkpoint
                || weights
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|(_, layer)| layer.linear_attn.is_some())
                    .all(|(index, layer)| {
                        if verified.serial_target_layer(index)
                            || verified.serial_gdn_core_layer(index)
                        {
                            return verified.restore_serial_gdn_row(index, keep);
                        }
                        replay_linear_attention_mtp_prefix(
                            cfg,
                            layer,
                            cache,
                            &mut verified,
                            index,
                            keep,
                        )
                    });
            if !restored || !verified.trim_to(offset + keep) {
                return Err("AX Draft could not restore the causal verifier prefix".into());
            }
        }
        let next_hidden = if keep == 1 {
            first_hidden
        } else {
            second_hidden
        }
        .unwrap_or_else(|| select_hidden((keep - 1) as u32));
        if !commit_ready {
            let mut ready = verified.collect_eval_refs();
            ready.push(&next_hidden);
            try_eval(&ready)?;
        }
        verified.clear_linear_prefix_checkpoint();
        if let Some(prefix) = recheck_prefix {
            // Kept state covers the anchor and the first prefix - 1 proposals.
            // The exact singleton consumes the last trusted proposal, and owns
            // both the new hidden row and the token at the first uncertain row.
            drop(qmm_guard);
            drop(verify_guard);
            drop(window_scope);
            let direct_start = timing.as_ref().map(|_| Instant::now());
            let mut round = self.singleton(target, &mut verified, tokens[prefix - 1], true)?;
            round.tokens.splice(0..0, tokens[..prefix].iter().copied());
            round.rows = rows + 1;
            round.accepted = prefix;
            if self.fitted_replay == FittedReplay::Retain {
                // Keep the same cache and consumed prefix as a normal recheck.
                // Only the final, as-yet unconsumed output comes from the window.
                keep_rebuilt_anchor(&mut round.tokens, prefix, prefix, tokens[prefix]);
            }
            if self.fitted_mtp_depth.is_some() {
                round.committed_predecessors = Some(hidden_prefix(&post_norm, prefix));
            }
            tracing::debug!(target: "ax_engine_mlx::ax_draft", prefix, rows, "AX Draft retained prefix before singleton");
            round.rechecked_tail = true;
            round.pair_proposal = pair_proposal;
            *cache = verified;
            if let (Some(timing), Some((proposal, verify, commit)), Some(direct_start)) =
                (timing, clock, direct_start)
            {
                timing.proposal += proposal;
                timing.verify += verify;
                timing.commit += direct_start.duration_since(commit);
                timing.direct += direct_start.elapsed();
            }
            return Ok(round);
        }
        *cache = verified;
        if let (Some(timing), Some((proposal, verify, commit))) = (timing, clock) {
            timing.proposal += proposal;
            timing.verify += verify;
            timing.commit += commit.elapsed();
        }
        Ok(AxDraftRound {
            committed_predecessors: (self.fitted_mtp_depth.is_some() && accepted > 0)
                .then(|| hidden_prefix(&post_norm, accepted)),
            tokens,
            next_hidden,
            rows,
            accepted,
            verify_fallback: false,
            rechecked_tail: false,
            pair_proposal,
        })
    }

    /// Verify a causal pair or a packed tree, then commit only the accepted prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_round(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        hidden: &MlxArray,
        anchor: u32,
        rows: i32,
        remaining: usize,
        minimum_margin: Option<f32>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let rows = rows.min(i32::try_from(remaining).unwrap_or(i32::MAX));
        if hidden.shape() != [1, 1, self.config.hidden_size] {
            return Err("AX Draft received an incompatible pre-anchor feature row".into());
        }
        if minimum_margin.is_some_and(|margin| rows != 2 || margin < 0.0 || !margin.is_finite()) {
            return Err("AX Draft margin requires two rows and a finite nonnegative value".into());
        }
        if self.verify_margin.is_some() && rows != 2 {
            return Err("AX Draft verifier margin requires two rows".into());
        }
        if rows == 2 {
            return self.decode_two_rows(target, cache, hidden, anchor, minimum_margin, timing);
        }
        let start = timing.as_ref().map(|_| Instant::now());
        let tree = self
            .proposal(hidden, anchor, rows)
            .ok_or("unsupported AX Draft proposal shape")?;
        let verify_start = if let Some(start) = start {
            // MLX builds lazy graphs. Materialize the layout only in the profiling run.
            try_eval(&[
                &tree.ids,
                &tree.parent,
                &tree.depth,
                &tree.tail_src,
                &tree.visible,
            ])?;
            Some((start.elapsed(), Instant::now()))
        } else {
            None
        };
        let mut verified = cache.clone();
        verified.begin_linear_prefix_capture(1);
        let offset = cache.seq_len();
        let (cfg, weights) = target;
        let _verify = crate::fastpath::scoped_qwen_linear_mtp_target_verify(true);
        let _qmm = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(true);
        let (forward, features) = self.features.capture(|| {
            let forward = forward_tree_verify(cfg, weights, &tree, &mut verified, offset)
                .ok_or("target declined the AX Draft tree")?;
            let post_norm = forward.post_norm.clone();
            Ok((forward, post_norm))
        })?;
        verified.advance(rows as usize);
        if verified.hard_cap_exhausted() {
            return Err("AX Draft exceeded the KV capacity".into());
        }
        let predictions = argmax(&forward.logits, None);
        let parents = astype(&tree.parent, MlxDtype::Float32, None);
        try_eval(&[&predictions, &tree.ids, &parents])?;
        let commit_start =
            verify_start.map(|(proposal, start)| (proposal, start.elapsed(), Instant::now()));
        let parents: Vec<_> = parents
            .data_f32()
            .iter()
            .map(|&value| value as i32)
            .collect();
        let walk = accepted_path(tree.ids.data_u32(), &parents, predictions.data_u32())
            .ok_or("invalid AX Draft verifier output")?;
        let mut tokens = walk.tokens;
        tokens.truncate(remaining);
        let accepted = tokens.len().min(walk.path.len() - 1);
        let path = &walk.path[..=accepted];
        if !commit_tree_path(cfg, weights, cache, &mut verified, &forward, offset, path) {
            return Err("AX Draft could not commit the verified prefix".into());
        }
        let next_hidden = take(&features, &ids(&[path[accepted] as u32]), 1, None);
        let mut ready = verified.collect_eval_refs();
        ready.push(&next_hidden);
        try_eval(&ready)?;
        verified.clear_linear_prefix_checkpoint();
        *cache = verified;
        if let (Some(timing), Some((proposal, verify, start))) = (timing, commit_start) {
            timing.proposal += proposal;
            timing.verify += verify;
            timing.commit += start.elapsed();
        }
        Ok(AxDraftRound {
            committed_predecessors: None,
            tokens,
            next_hidden,
            rows: rows as usize,
            accepted,
            verify_fallback: false,
            rechecked_tail: false,
            pair_proposal: None,
        })
    }
}

#[cfg(test)]
#[test]
fn checkpoint_proposal_margin_defaults_to_previous_serving_value() {
    let mut config = serde_json::json!({
        "version": 3, "hidden_size": 5120, "target_vocab_size": 248320,
        "width": 256, "depth": 7, "rank": 16, "vocabulary": [0, 1, 2, 3],
    });
    let legacy: Config = serde_json::from_value(config.clone()).unwrap();
    assert_eq!(legacy.proposal_margin, 1.0);
    config["proposal_margin"] = serde_json::json!(1.75);
    let tuned: Config = serde_json::from_value(config.clone()).unwrap();
    assert_eq!(tuned.proposal_margin, 1.75);
    config["proposal_margin"] = serde_json::json!("NaN");
    assert!(serde_json::from_value::<Config>(config).is_err());
}

#[cfg(test)]
#[path = "ax_draft/branch_probe.rs"]
mod branch_probe;

#[cfg(test)]
#[path = "ax_draft/small_probe.rs"]
mod small_probe;

#[cfg(test)]
mod verify_margin_tests {
    use super::{
        MlxArray, MlxDtype, argmax, astype, first_uncertain_row, needs_singleton, reshape,
        topk_axis, try_eval, verifier_top_two,
    };

    #[test]
    fn top_two_is_contiguous_across_f32_rows() -> Result<(), String> {
        let logits = reshape(
            &MlxArray::from_f32_slice(&[3.0, 0.0, 1.0, 2.0, 0.25, 0.125, 0.0, -1.0]),
            &[2, 4],
            None,
        );
        let top = verifier_top_two(&logits, &argmax(&logits, None));
        try_eval(&[&top])?;
        assert!(!needs_singleton(top.data_f32(), 0, 0.125));
        assert!(needs_singleton(top.data_f32(), 1, 0.125));
        Ok(())
    }

    #[test]
    fn verifier_scatter_preserves_strided_logits_and_duplicate_winners() -> Result<(), String> {
        let backing = reshape(
            &MlxArray::from_f32_slice(&[
                5.0, 99.0, 5.0, 98.0, 1.0, 97.0, 2.0, 96.0, 8.0, 95.0, 3.0, 94.0,
            ]),
            &[2, 6],
            None,
        );
        let logits = super::slice(&backing, &[0, 0], &[2, 6], &[1, 2], None);
        let top = verifier_top_two(&logits, &argmax(&logits, None));
        try_eval(&[&top])?;
        assert_eq!(top.data_f32(), &[5.0, 5.0, 8.0, 3.0]);
        let retained = super::contiguous(&logits, None);
        try_eval(&[&retained])?;
        assert_eq!(retained.data_f32(), &[5.0, 5.0, 1.0, 2.0, 8.0, 3.0]);
        Ok(())
    }

    #[test]
    fn checks_only_rows_that_supply_output_tokens() {
        let scores = [3.0, 1.0, 0.25, 0.125];
        assert!(!needs_singleton(&scores, 0, 0.125));
        assert!(needs_singleton(&scores, 1, 0.125));
        assert!(!needs_singleton(&scores, 1, 0.0625));
    }

    #[test]
    fn uncertain_row_bounds_prefix_and_includes_the_bonus() {
        let mut scores = [2.0, 0.0].repeat(8);
        assert_eq!(first_uncertain_row(&scores, 7, 0.125), None);
        for row in (0..8).rev() {
            scores[row * 2] = 0.125;
            assert_eq!(first_uncertain_row(&scores, 7, 0.125), Some(row));
            if row > 0 {
                assert_eq!(first_uncertain_row(&scores, row - 1, 0.125), None);
            }
        }
    }

    #[test]
    fn rechecks_ties_and_nonfinite_margins() {
        assert!(needs_singleton(&[1.0, 1.0, 1.0, 0.0], 0, 0.0));
        assert!(needs_singleton(&[f32::INFINITY, 0.0, 1.0, 0.0], 0, 0.0));
    }

    #[test]
    fn verifier_reduction_preserves_sort_margins() -> Result<(), String> {
        let width = 248_320;
        let cases = [
            [0.0, 5.0, 1.0, 4.875],
            [-1.0, 2.0, 2.0, 1.0],
            [f32::NAN, 1.0, 2.0, 3.0],
            [f32::NEG_INFINITY, 1.0, 2.0, 3.0],
            [f32::INFINITY, 1.0, 2.0, 3.0],
            [f32::NEG_INFINITY; 4],
        ];
        let mut values = vec![f32::NEG_INFINITY; cases.len() * width];
        for (row, scores) in values.chunks_exact_mut(width).zip(cases) {
            for (index, score) in [0, 127, 8192, width - 1].into_iter().zip(scores) {
                row[index] = score;
            }
        }
        let rows = reshape(
            &MlxArray::from_f32_slice(&values),
            &[cases.len() as i32, width as i32],
            None,
        );
        for dtype in [MlxDtype::Float16, MlxDtype::Bfloat16, MlxDtype::Float32] {
            let logits = astype(&rows, dtype, None);
            let actual = verifier_top_two(&logits, &argmax(&logits, None));
            let expected = super::contiguous(
                &astype(&topk_axis(&logits, 2, -1, None), MlxDtype::Float32, None),
                None,
            );
            try_eval(&[&actual, &expected])?;
            for policy in [
                super::MarginRows::Anchor,
                super::MarginRows::Tail,
                super::MarginRows::Bonus,
            ] {
                let range = policy.bounds(cases.len());
                let subset =
                    super::verifier_margin_scores(&logits, &argmax(&logits, None), range.clone());
                try_eval(&[&subset])?;
                let full = &actual.data_f32()[2 * range.start..2 * range.end];
                assert_eq!(subset.data_f32().len(), full.len());
                assert!(
                    subset
                        .data_f32()
                        .iter()
                        .zip(full)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            for (actual, expected) in actual
                .data_f32()
                .chunks_exact(2)
                .zip(expected.data_f32().chunks_exact(2))
            {
                let fallback = needs_singleton(actual, 0, 0.125);
                let actual = actual[0] - actual[1];
                let expected = (expected[0] - expected[1]).abs();
                assert_eq!(actual.is_finite(), expected.is_finite());
                assert_eq!(fallback, !expected.is_finite() || expected <= 0.125);
                if expected.is_finite() {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn fitted_replay_distinguishes_uncertain_tails_and_partial_acceptance() {
    assert_eq!(FittedReplay::Off.prefix(2, 4, Some(1)), None);
    assert_eq!(FittedReplay::Retain.prefix(2, 4, Some(1)), None);
    assert_eq!(FittedReplay::UncertainTail.prefix(1, 4, None), None);
    assert_eq!(FittedReplay::UncertainTail.prefix(3, 4, Some(2)), Some(2));
    assert_eq!(FittedReplay::Partial.prefix(0, 4, None), Some(0));
    assert_eq!(FittedReplay::Partial.prefix(2, 4, None), Some(2));
    assert_eq!(FittedReplay::Partial.prefix(4, 4, None), None);
    assert_eq!(FittedReplay::Partial.prefix(4, 4, Some(3)), Some(3));
}
