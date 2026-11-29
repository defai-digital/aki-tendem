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
        let fine = selected_scores(hidden, parent, bias, &indices);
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

fn selected_scores(
    hidden: &MlxArray,
    parent: &QuantizedWeight,
    bias: &MlxArray,
    indices: &MlxArray,
) -> MlxArray {
    let gather = |w: &MlxArray| take(w, indices, 0, None);
    let raw = quantized_matmul(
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
    );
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
        let values: Vec<f32> = (0..64 * 128)
            .map(|i| ((i * 113 % 199) as f32 - 99.) * (1. + (i / 128) as f32) / 100.)
            .collect();
        let dense = astype(
            &reshape(&MlxArray::from_f32_slice(&values), &[64, 128], None),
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
        let h = slice(&dense, &[0, 0], &[1, 128], &[1, 1], None);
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
        let selected = selected_scores(&h, &parent, &bias, &ix);
        mlx_sys::eval(&[&expected, &selected]);
        assert_eq!(selected.data_f32(), expected.data_f32());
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
