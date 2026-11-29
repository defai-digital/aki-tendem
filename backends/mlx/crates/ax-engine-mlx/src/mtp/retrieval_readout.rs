//! Retrieve compact vocabulary rows with a fitted PCA head, then score those rows
//! with the existing draft head. Missing rows cannot win argmax or profile top-k.
use crate::model::ModelConfig;
use crate::weights::QuantizedWeight;
use mlx_sys::{
    MlxArray, MlxDtype, add, argpartition_axis, astype, broadcast_to, matmul, negative,
    put_along_axis, quantized_matmul, reshape, slice, subtract, take,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    rank: i32,
    candidates: i32,
    parent_sha256: String,
    payload_sha256: String,
}

pub(super) struct RetrievalReadout {
    center: MlxArray,
    encoder: MlxArray,
    weight: MlxArray,
    scales: MlxArray,
    biases: MlxArray,
    intercept: MlxArray,
    candidates: i32,
    indexed_q3: bool,
}

impl RetrievalReadout {
    pub(super) fn load(
        dir: &Path,
        parent: &Path,
        width: i32,
        rows: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let read = |p: &Path| std::fs::read(p).map_err(|e| e.to_string());
        let manifest: Manifest = serde_json::from_slice(&read(&dir.join("retrieval.json"))?)
            .map_err(|e| e.to_string())?;
        let rank = manifest.rank;
        if manifest.version != 1
            || bits != 3
            || !(64..=512).contains(&rank)
            || rank % 64 != 0
            || !(8..=rows).contains(&manifest.candidates)
            || manifest.parent_sha256 != format!("{:x}", Sha256::digest(read(parent)?))
        {
            return Err("retrieval head does not match compact Q3 readout".into());
        }
        let path = dir.join("retrieval.safetensors");
        if manifest.payload_sha256 != format!("{:x}", Sha256::digest(read(&path)?)) {
            return Err("retrieval tensor checksum differs from its manifest".into());
        }
        let mut tensors = mlx_sys::load_safetensors(&path, None)?;
        let mut tensor = |name: &str, shape: &[i32], dtype: MlxDtype| {
            tensors
                .remove(name)
                .filter(|x| x.shape() == shape && x.dtype() == dtype)
                .ok_or_else(|| format!("invalid retrieval tensor {name}"))
        };
        Ok(Self {
            center: tensor("center", &[width], MlxDtype::Float32)?,
            encoder: tensor("encoder", &[width, rank], MlxDtype::Bfloat16)?,
            weight: tensor("weight", &[rows, rank / 4], MlxDtype::Uint32)?,
            scales: tensor("scales", &[rows, rank / 64], MlxDtype::Bfloat16)?,
            biases: tensor("biases", &[rows, rank / 64], MlxDtype::Bfloat16)?,
            intercept: tensor("intercept", &[rows], MlxDtype::Float32)?,
            candidates: manifest.candidates,
            indexed_q3: std::env::var_os("AX_DRAFT_EXPERIMENT_INDEXED_Q3")
                .is_some_and(|v| v == "1"),
        })
    }

    fn candidates(
        &self,
        hidden: &MlxArray,
        parent: &QuantizedWeight,
        bias: &MlxArray,
        cfg: &ModelConfig,
    ) -> (MlxArray, MlxArray) {
        let center = subtract(&astype(hidden, MlxDtype::Float32, None), &self.center, None);
        let z = matmul(
            &astype(&center, MlxDtype::Bfloat16, None),
            &self.encoder,
            None,
        );
        let coarse = quantized_matmul(
            &z,
            &self.weight,
            &self.scales,
            Some(&self.biases),
            true,
            Some(64),
            Some(8),
            None,
        );
        let coarse = add(
            &reshape(
                &astype(&coarse, MlxDtype::Float32, None),
                &bias.shape(),
                None,
            ),
            &self.intercept,
            None,
        );
        let ranked = argpartition_axis(&negative(&coarse, None), self.candidates - 1, 0, None);
        let indices = slice(&ranked, &[0], &[self.candidates], &[1], None);
        let fine = selected_scores(hidden, parent, bias, &indices, self.indexed_q3);
        let fine = super::apply_final_logit_softcap(cfg, &fine);
        (indices, fine)
    }

    pub(super) fn greedy_row(
        &self,
        hidden: &MlxArray,
        parent: &QuantizedWeight,
        bias: &MlxArray,
        cfg: &ModelConfig,
    ) -> MlxArray {
        let (indices, fine) = self.candidates(hidden, parent, bias, cfg);
        first_winning_row(&indices, &fine)
    }

    pub(super) fn scores(
        &self,
        hidden: &MlxArray,
        parent: &QuantizedWeight,
        bias: &MlxArray,
        cfg: &ModelConfig,
    ) -> MlxArray {
        let (indices, fine) = self.candidates(hidden, parent, bias, cfg);
        scatter_scores(&indices, &fine, bias.shape()[0])
    }
}

fn indexed_projection(
    hidden: &MlxArray,
    parent: &QuantizedWeight,
    indices: &MlxArray,
) -> Option<MlxArray> {
    use mlx_sys::{KernelOutputSpec, KernelTemplateArg, MlxMetalKernel};
    static KERNEL: std::sync::OnceLock<MlxMetalKernel> = std::sync::OnceLock::new();
    let shape = hidden.shape();
    let (&width, leading) = shape.split_last()?;
    let count = *indices.shape().first()?;
    let scales = parent.scales.as_ref()?;
    let offsets = parent.biases.as_ref()?;
    let rows = *parent.weight.shape().first()?;
    if width <= 0
        || width % 512 != 0
        || leading.iter().any(|&s| s != 1)
        || count <= 0
        || count % 8 != 0
        || indices.shape() != [count]
        || indices.dtype() != MlxDtype::Uint32
        || hidden.dtype() != MlxDtype::Bfloat16
        || parent.bits != 3
        || parent.group_size != 64
        || parent.weight.dtype() != MlxDtype::Uint32
        || parent.weight.shape() != [rows, width / 32 * 3]
        || scales.shape() != [rows, width / 64]
        || offsets.shape() != scales.shape()
        || scales.dtype() != MlxDtype::Bfloat16
        || offsets.dtype() != MlxDtype::Bfloat16
    {
        return None;
    }
    let kernel = KERNEL.get_or_init(|| {
        MlxMetalKernel::new(
            "tendem_indexed_affine_q3",
            &["x", "rows", "packed", "scales", "offsets"],
            &["score"],
            include_str!("indexed_q3.metal"),
            "",
            true,
        )
    });
    let projected = kernel
        .try_apply_with_template(
            &[hidden, indices, &parent.weight, scales, offsets],
            &[KernelOutputSpec {
                shape: vec![count],
                dtype: MlxDtype::Bfloat16,
            }],
            &[KernelTemplateArg::Int {
                name: "D",
                value: width,
            }],
            (count.checked_mul(8)?, 1, 1),
            (64, 1, 1),
            None,
        )
        .ok()?
        .pop()?;
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!(width, count, "using indexed Q3 retrieval projection"));
    Some(projected)
}

fn selected_scores(
    hidden: &MlxArray,
    parent: &QuantizedWeight,
    bias: &MlxArray,
    indices: &MlxArray,
    indexed: bool,
) -> MlxArray {
    let gather = |w: &MlxArray| take(w, indices, 0, None);
    let raw = indexed
        .then(|| indexed_projection(hidden, parent, indices))
        .flatten()
        .unwrap_or_else(|| {
            quantized_matmul(
                hidden,
                &gather(&parent.weight),
                &gather(parent.scales.as_ref().expect("validated compact scales")),
                Some(&gather(
                    parent.biases.as_ref().expect("validated compact biases"),
                )),
                true,
                Some(parent.group_size),
                Some(parent.bits),
                None,
            )
        });
    add(
        &reshape(
            &astype(&raw, MlxDtype::Float32, None),
            &indices.shape(),
            None,
        ),
        &gather(bias),
        None,
    )
}

// Score ties use the earliest compact vocabulary row, independent of the
// argpartition order. Negated signed rows turn min(row) into a max reduction.
fn first_winning_row(indices: &MlxArray, scores: &MlxArray) -> MlxArray {
    let best = mlx_sys::max_axis(scores, 0, false, None);
    let tied = mlx_sys::equal(scores, &best, None);
    let signed = astype(indices, MlxDtype::Int32, None);
    // The last candidate row is also a valid fallback if a NaN maximum
    // leaves every equality false. For finite scores it cannot beat a tie.
    let last = mlx_sys::max_axis(&signed, 0, false, None);
    let keys = mlx_sys::where_cond(
        &tied,
        &negative(&signed, None),
        &negative(&last, None),
        None,
    );
    let row = negative(&mlx_sys::max_axis(&keys, 0, true, None), None);
    astype(&row, MlxDtype::Uint32, None)
}

fn scatter_scores(indices: &MlxArray, values: &MlxArray, rows: i32) -> MlxArray {
    let masked = broadcast_to(
        &MlxArray::from_f32_slice(&[f32::NEG_INFINITY]),
        &[rows],
        None,
    );
    put_along_axis(&masked, indices, values, 0, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retrieval_reranks_the_same_q3_rows_scales_and_biases_as_the_parent() {
        let values: Vec<f32> = (0..64 * 512)
            .map(|i| ((i * 113 % 199) as f32 - 99.) * (1. + (i / 512) as f32) / 100.)
            .collect();
        let dense = astype(
            &reshape(&MlxArray::from_f32_slice(&values), &[64, 512], None),
            MlxDtype::Bfloat16,
            None,
        );
        let packed = mlx_sys::quantize(
            &dense,
            Some(64),
            Some(3),
            mlx_sys::MlxQuantizationMode::Affine,
            None,
            None,
        );
        let mut parent = QuantizedWeight::new(
            packed[0].clone(),
            Some(packed[1].clone()),
            Some(packed[2].clone()),
        );
        parent.bits = 3;
        parent.group_size = 64;
        let h = slice(&dense, &[0, 0], &[1, 512], &[1, 1], None);
        let bias =
            MlxArray::from_f32_slice(&(0..64).map(|i| (i as f32 - 20.) / 7.).collect::<Vec<_>>());
        let ix = astype(
            &MlxArray::from_f32_slice(&[51., 0., 17., 32., 1., 61., 3., 40.]),
            MlxDtype::Uint32,
            None,
        );
        let full = add(
            &reshape(
                &astype(&crate::mtp::qw(&h, &parent), MlxDtype::Float32, None),
                &[64],
                None,
            ),
            &bias,
            None,
        );
        let expected = take(&full, &ix, 0, None);
        let selected = selected_scores(&h, &parent, &bias, &ix, false);
        let indexed = indexed_projection(&h, &parent, &ix).expect("eligible BF16 Q3 projection");
        let indexed = add(
            &astype(&indexed, MlxDtype::Float32, None),
            &take(&bias, &ix, 0, None),
            None,
        );
        mlx_sys::eval(&[&indexed, &expected]);
        assert_eq!(indexed.data_f32(), expected.data_f32());
        mlx_sys::eval(&[&expected, &selected]);
        assert_eq!(selected.data_f32(), expected.data_f32());

        let matrix = reshape(&dense, &[512, 64], None);
        let strided = reshape(
            &slice(&matrix, &[0, 0], &[512, 1], &[1, 1], None),
            &[1, 512],
            None,
        );
        let repeats = astype(
            &MlxArray::from_f32_slice(&[63., 0., 0., 32., 31., 2., 63., 1.]),
            MlxDtype::Uint32,
            None,
        );
        let want = selected_scores(&strided, &parent, &bias, &repeats, false);
        let got = selected_scores(&strided, &parent, &bias, &repeats, true);
        mlx_sys::eval(&[&want, &got]);
        assert_eq!(got.data_f32(), want.data_f32());
        let ragged = slice(&repeats, &[0], &[7], &[1], None);
        assert!(indexed_projection(&strided, &parent, &ragged).is_none());
    }
    #[test]
    fn retrieval_scatter_preserves_parent_tie_order_and_masks_missing_rows() {
        let ix = astype(
            &MlxArray::from_f32_slice(&[5., 1., 3.]),
            MlxDtype::Uint32,
            None,
        );
        let scores = MlxArray::from_f32_slice(&[2., 2., -3.]);
        let winner = first_winning_row(&ix, &scores);
        let negative_winner = first_winning_row(&ix, &MlxArray::from_f32_slice(&[-4., -6., -4.]));
        mlx_sys::eval(&[&winner, &negative_winner]);
        assert_eq!(winner.data_u32(), &[1]);
        assert_eq!(negative_winner.data_u32(), &[3]);
        let nan_winner = first_winning_row(&ix, &MlxArray::from_f32_slice(&[f32::NAN; 3]));
        mlx_sys::eval(&[&nan_winner]);
        assert!(ix.data_u32().contains(&nan_winner.data_u32()[0]));
        let logits = scatter_scores(&ix, &scores, 7);
        let token = crate::mtp::lazy_argmax_logits(&logits);
        mlx_sys::eval(&[&logits, &token]);
        assert_eq!(token.shape(), winner.shape());
        assert_eq!(token.dtype(), winner.dtype());
        assert_eq!(token.data_u32(), winner.data_u32());
        assert_eq!(
            logits.data_f32(),
            &[
                f32::NEG_INFINITY,
                2.,
                f32::NEG_INFINITY,
                -3.,
                f32::NEG_INFINITY,
                2.,
                f32::NEG_INFINITY
            ]
        );
    }
}
