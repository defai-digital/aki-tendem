//! Experimental greedy draft vocabulary fitted on teacher continuations.
use super::*;
use crate::weights::QuantizedWeight;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Vocabulary {
    schema: String,
    tokens: Vec<u32>,
    bias: Vec<f32>,
}

pub(crate) struct CompactReadout {
    pub(crate) gate: Option<crate::ax_draft::resident_gate::ResidentGate>,
    retrieval: Option<super::retrieval_readout::RetrievalReadout>,
    residual: Option<super::readout_residual::ReadoutResidual>,
    weight: QuantizedWeight,
    tokens: MlxArray,
    bias: MlxArray,
}

pub(crate) struct FirstProposalProfile {
    pub ids: Vec<u32>,
    pub scores: Vec<f32>,
    pub group_scores: Option<Vec<f32>>,
}

/// Contribution of each quantization group to a candidate logit. Scaling a
/// group of post-norm hidden channels changes its logit by this value times
/// the relative gain. CompactReadout::load validates the affine layout.
fn candidate_group_scores(
    weight: &QuantizedWeight,
    hidden: &MlxArray,
    indices: &MlxArray,
) -> MlxArray {
    let gather = |a: &MlxArray| mlx_sys::contiguous(&take(a, indices, 0, None), None);
    let scales = gather(weight.scales.as_ref().expect("compact scales"));
    let biases = gather(weight.biases.as_ref().expect("compact biases"));
    let dense = mlx_sys::dequantize_with_mode(
        &gather(&weight.weight),
        &scales,
        Some(&biases),
        Some(weight.group_size),
        Some(weight.bits),
        weight.mlx_quantization_mode(),
        None,
        Some(MlxDtype::Float32),
        None,
    );
    let channels = dense.shape()[1];
    let products = mlx_sys::multiply(
        &dense,
        &reshape(&astype(hidden, MlxDtype::Float32, None), &[channels], None),
        None,
    );
    let grouped = reshape(
        &products,
        &[
            indices.shape()[0],
            channels / weight.group_size,
            weight.group_size,
        ],
        None,
    );
    mlx_sys::contiguous(&mlx_sys::sum_axis(&grouped, -1, false, None), None)
}

impl CompactReadout {
    pub(crate) fn load(
        path: &Path,
        pack_dir: &Path,
        head: &QuantizedWeight,
        cfg: &ModelConfig,
    ) -> Result<Self, String> {
        // Token IDs and fit statistics belong to this target export.
        for (name, expected) in [
            (
                "tokenizer.json",
                "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
            ),
            (
                "axquant_manifest.json",
                "ee704531cca3bbe083f8acb3e65d34c972d24b95b076aa51b77f21b01cd62bb1",
            ),
        ] {
            let bytes = std::fs::read(pack_dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
            if format!("{:x}", Sha256::digest(bytes)) != expected {
                return Err(format!("AX MTP vocabulary requires the pinned 27B {name}"));
            }
        }
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let v: Vocabulary =
            serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
        let rows = cfg.vocab_size as i32;
        let width = cfg.hidden_size as i32;
        if v.schema != "ax-qwen38-27b-mtp-readout-v1"
            || cfg.model_family != "qwen3_5"
            || cfg.vocab_size != 248320
            || cfg.hidden_size != 5120
            || !matches!(head.bits, 3 | 4 | 6 | 8)
            || head.group_size != 64
            || head.mode != "affine"
            || head.linear_bias.is_some()
            || head.weight.shape() != [rows, width * head.bits / 32]
            || !head
                .scales
                .as_ref()
                .is_some_and(|a| a.shape() == [rows, width / 64])
            || !head
                .biases
                .as_ref()
                .is_some_and(|a| a.shape() == [rows, width / 64])
            || v.tokens.len() < 2
            || v.tokens.len() != v.bias.len()
            || v.tokens.windows(2).any(|p| p[0] >= p[1])
            || v.tokens.iter().any(|&t| t as usize >= cfg.vocab_size)
            || [248044, 248046]
                .iter()
                .any(|end| v.tokens.binary_search(end).is_err())
            || v.bias.iter().any(|b| !b.is_finite() || b.abs() > 8.0)
        {
            return Err("incompatible AX MTP draft vocabulary or target pack".into());
        }
        let tokens = MlxArray::from_raw_data(
            v.tokens.as_ptr().cast(),
            std::mem::size_of_val(v.tokens.as_slice()),
            &[v.tokens.len() as i32],
            MlxDtype::Uint32,
        );
        let bias = MlxArray::from_f32_slice(&v.bias);
        let gather = |a: &MlxArray| mlx_sys::contiguous(&take(a, &tokens, 0, None), None);
        let mut weight = QuantizedWeight::new(
            gather(&head.weight),
            head.scales.as_ref().map(gather),
            head.biases.as_ref().map(gather),
        );
        weight.bits = head.bits;
        weight.group_size = head.group_size;
        let mut arrays = vec![&tokens, &bias, &weight.weight];
        arrays.extend(weight.scales.as_ref());
        arrays.extend(weight.biases.as_ref());
        mlx_sys::try_eval(&arrays)?;
        tracing::info!(
            rows = v.tokens.len(),
            "loaded AX compact greedy MTP readout"
        );
        let residual = std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_READOUT_RESIDUAL")
            .map(|path| {
                super::readout_residual::ReadoutResidual::load(Path::new(&path), width, head.bits)
            })
            .transpose()?;
        let retrieval = std::env::var_os("AX_DRAFT_EXPERIMENT_RETRIEVAL_HEAD")
            .map(|dir| {
                super::retrieval_readout::RetrievalReadout::load(
                    Path::new(&dir),
                    path,
                    width,
                    v.tokens.len() as i32,
                    head.bits,
                )
            })
            .transpose()?;
        if retrieval.is_some() {
            tracing::info!("loaded fitted compact Q3 retrieval head");
        }
        Ok(Self {
            retrieval,
            residual,
            gate: std::env::var_os("AX_MLX_EXPERIMENT_MTP_READOUT_GATE")
                .map(|path| crate::ax_draft::resident_gate::ResidentGate::load(Path::new(&path)))
                .transpose()?,
            weight,
            tokens,
            bias,
        })
    }

    /// Read a small set of actual competing proposals for offline bias fitting.
    pub(crate) fn profile_first(
        &self,
        hidden: &MlxArray,
        cfg: &ModelConfig,
        profile_groups: bool,
    ) -> Result<FirstProposalProfile, String> {
        let adapted = self.residual.as_ref().map(|model| model.apply(hidden));
        let hidden = adapted.as_ref().unwrap_or(hidden);
        let scores = self.project_scores(hidden, cfg);
        let (indices, ids, logits) = compact_rivals(&self.tokens, &scores);
        let grouped =
            profile_groups.then(|| candidate_group_scores(&self.weight, hidden, &indices));
        let mut outputs = vec![&ids, &logits];
        outputs.extend(grouped.as_ref());
        mlx_sys::try_eval(&outputs)?;
        Ok(FirstProposalProfile {
            ids: ids.data_u32().to_vec(),
            scores: logits.data_f32().to_vec(),
            group_scores: grouped.map(|values| values.data_f32().to_vec()),
        })
    }

    pub(crate) fn greedy_token(&self, hidden: &MlxArray, cfg: &ModelConfig) -> MlxArray {
        if let Some(retrieval) = &self.retrieval {
            let adapted = self.residual.as_ref().map(|model| model.apply(hidden));
            let row = retrieval.greedy_row(
                adapted.as_ref().unwrap_or(hidden),
                &self.weight,
                &self.bias,
                cfg,
            );
            return take(&self.tokens, &row, 0, None);
        }
        take(
            &self.tokens,
            &lazy_argmax_logits(&self.scores(hidden, cfg)),
            0,
            None,
        )
    }

    pub(crate) fn profiled_rivals(
        &self,
        hidden: &MlxArray,
        cfg: &ModelConfig,
    ) -> (MlxArray, MlxArray, MlxArray) {
        let scores = self.scores(hidden, cfg);
        let winner = take(&self.tokens, &lazy_argmax_logits(&scores), 0, None);
        let (_, ids, values) = compact_rivals(&self.tokens, &scores);
        (winner, ids, values)
    }

    /// Both results depend on the logits that selected this actual proposal.
    pub(crate) fn profiled_token(
        &self,
        hidden: &MlxArray,
        cfg: &ModelConfig,
    ) -> (MlxArray, MlxArray) {
        let scores = self.scores(hidden, cfg);
        compact_token_and_pair(&self.tokens, &scores)
    }

    fn scores(&self, hidden: &MlxArray, cfg: &ModelConfig) -> MlxArray {
        match &self.residual {
            Some(model) => self.project_scores(&model.apply(hidden), cfg),
            None => self.project_scores(hidden, cfg),
        }
    }

    fn project_scores(&self, hidden: &MlxArray, cfg: &ModelConfig) -> MlxArray {
        if let Some(retrieval) = &self.retrieval {
            return retrieval.scores(hidden, &self.weight, &self.bias, cfg);
        }
        let raw = qw(hidden, &self.weight);
        let compact = add(
            &reshape(
                &astype(&raw, MlxDtype::Float32, None),
                &self.tokens.shape(),
                None,
            ),
            &self.bias,
            None,
        );
        apply_final_logit_softcap(cfg, &compact)
    }
}

fn compact_token_and_pair(tokens: &MlxArray, scores: &MlxArray) -> (MlxArray, MlxArray) {
    let token = take(tokens, &lazy_argmax_logits(scores), 0, None);
    (token, mlx_sys::topk(scores, 2, None))
}

fn compact_rivals(tokens: &MlxArray, scores: &MlxArray) -> (MlxArray, MlxArray, MlxArray) {
    let count = tokens.shape()[0];
    let start = count - count.min(8);
    let order = mlx_sys::argpartition_axis(scores, start, 0, None);
    let indices = mlx_sys::slice_last_dim(&order, start, count, None);
    let ids = mlx_sys::contiguous(&take(tokens, &indices, 0, None), None);
    let logits = mlx_sys::contiguous(&take(scores, &indices, 0, None), None);
    (indices, ids, logits)
}

pub(crate) fn greedy_token(
    hidden: &MlxArray,
    head: &MtpWeights,
    weights: &ModelWeights,
    cfg: &ModelConfig,
) -> MlxArray {
    match head.compact_readout.as_ref() {
        Some(readout) => readout.greedy_token(hidden, cfg),
        None => lazy_argmax_logits(&mtp_post_norm_to_logits(hidden, head, weights, cfg)),
    }
}

#[test]
fn fitted_profiled_compact_scores_share_the_greedy_winner_and_preserve_ties() {
    let vocabulary = MlxArray::from_f32_slice(&[71., 11., 43., 19.]);
    for (values, winner, expected_pair) in [
        ([2., 5., 3., 4.], 11., [4., 5.]),
        ([5., 5., 1., 2.], 71., [5., 5.]),
        ([-2., -7., -1., -9.], 43., [-2., -1.]),
    ] {
        let scores = MlxArray::from_f32_slice(&values);
        let (token, pair) = compact_token_and_pair(&vocabulary, &scores);
        mlx_sys::try_eval(&[&token, &pair]).unwrap();
        assert_eq!(token.data_f32(), &[winner]);
        let mut ranked = pair.data_f32().to_vec();
        ranked.sort_by(f32::total_cmp);
        assert_eq!(ranked, expected_pair);
    }
}

#[test]
fn fitted_position_rivals_keep_exact_scores_and_token_ids() {
    let token_ids = [503., 11., 23., 81., 76., 19., 401., 98., 54., 67.];
    let values = [-4., 7., 3., -6., 9., 9., 2., 1., 5., 0.];
    let tokens = MlxArray::from_f32_slice(&token_ids);
    let scores = MlxArray::from_f32_slice(&values);
    let (_, ids, logits) = compact_rivals(&tokens, &scores);
    let (winner, pair) = compact_token_and_pair(&tokens, &scores);
    mlx_sys::try_eval(&[&ids, &logits, &winner, &pair]).unwrap();
    let mut captured: Vec<_> = ids
        .data_f32()
        .iter()
        .copied()
        .zip(logits.data_f32().iter().copied())
        .collect();
    captured.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(
        captured,
        [
            (11., 7.),
            (19., 9.),
            (23., 3.),
            (54., 5.),
            (67., 0.),
            (76., 9.),
            (98., 1.),
            (401., 2.)
        ]
    );
    assert_eq!(winner.data_f32(), &[76.]);
    assert_eq!(pair.data_f32(), &[9., 9.]);
}

#[test]
fn fitted_candidate_group_scores_preserve_group_boundaries_and_candidate_order() {
    let mut values = vec![0.; 256];
    for (group, scale) in [1., 2., 4., 8.].into_iter().enumerate() {
        values[group * 64] = scale;
    }
    let dense = reshape(&MlxArray::from_f32_slice(&values), &[2, 128], None);
    let packed = mlx_sys::quantize(
        &dense,
        Some(64),
        Some(4),
        mlx_sys::MlxQuantizationMode::Affine,
        None,
        None,
    );
    let mut weights = QuantizedWeight::new(
        packed[0].clone(),
        Some(packed[1].clone()),
        Some(packed[2].clone()),
    );
    weights.bits = 4;
    weights.group_size = 64;
    let mut x = vec![0.; 128];
    x[0] = 3.;
    x[64] = -1.;
    let indices = astype(&MlxArray::from_f32_slice(&[1., 0.]), MlxDtype::Uint32, None);
    let scores = candidate_group_scores(&weights, &MlxArray::from_f32_slice(&x), &indices);
    mlx_sys::try_eval(&[&scores]).unwrap();
    for (&value, expected) in scores.data_f32().iter().zip([12., -8., 3., -2.]) {
        assert!(
            (value - expected).abs() < 0.01,
            "{value} differs from {expected}"
        );
    }
    assert_eq!(scores.shape(), [2, 2]);
}
