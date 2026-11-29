//! Low-rank correction fitted to reached draft decisions. The corrected hidden
//! is a readout input only and never becomes the next MTP recurrence state.
use mlx_sys::{MlxArray, MlxDtype, add, astype, matmul, reshape};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    schema: String,
    student_sha256: String,
    primary_readout_sha256: String,
    width: i32,
    rank: i32,
    draft_bits: i32,
    left: Vec<f32>,
    latent_bias: Vec<f32>,
    right: Vec<f32>,
    shift: Vec<f32>,
}

struct Factors {
    left: MlxArray,
    bias: MlxArray,
    right: MlxArray,
}

pub(super) struct ReadoutResidual {
    factors: Option<Factors>,
    shift: MlxArray,
}

impl ReadoutResidual {
    pub(super) fn load(path: &Path, width: i32, bits: i32) -> Result<Self, String> {
        let primary = std::env::var_os("AX_MLX_EXPERIMENT_MTP_READOUT")
            .ok_or("missing primary readout for fitted residual")?;
        let student = std::env::var_os("AX_DRAFT_EXPERIMENT_FITTED_MTP_BLOCK")
            .ok_or("missing fitted student for readout residual")?;
        // The fitted-block loader already validates this manifest against the
        // actual student bytes and the target pack before the readout is built.
        #[derive(Deserialize)]
        struct Manifest {
            student_sha256: String,
        }
        let manifest: Manifest = serde_json::from_slice(
            &std::fs::read(Path::new(&student).join("ax-draft.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let parent = std::fs::read(primary).map_err(|e| e.to_string())?;
        let p: Parameters = serde_json::from_reader(std::io::BufReader::new(
            std::fs::File::open(path).map_err(|e| e.to_string())?,
        ))
        .map_err(|e| e.to_string())?;
        if p.schema != "ax-fitted-postnorm-residual-v1"
            || p.width != width
            || p.draft_bits != bits
            || p.student_sha256 != manifest.student_sha256
            || p.primary_readout_sha256 != format!("{:x}", Sha256::digest(parent))
        {
            return Err(
                "readout residual does not match fitted student, vocabulary or precision".into(),
            );
        }
        Self::from_parameters(p)
    }

    fn from_parameters(p: Parameters) -> Result<Self, String> {
        if p.width <= 0
            || !(0..=64).contains(&p.rank)
            || p.left.len() != p.width as usize * p.rank as usize
            || p.right.len() != p.left.len()
            || p.latent_bias.len() != p.rank as usize
            || p.shift.len() != p.width as usize
            || p.left
                .iter()
                .chain(&p.right)
                .chain(&p.latent_bias)
                .chain(&p.shift)
                .any(|x| !x.is_finite())
        {
            return Err("invalid fitted readout residual factors".into());
        }
        let factors = (p.rank > 0).then(|| Factors {
            left: reshape(&MlxArray::from_f32_slice(&p.left), &[p.width, p.rank], None),
            bias: MlxArray::from_f32_slice(&p.latent_bias),
            right: reshape(
                &MlxArray::from_f32_slice(&p.right),
                &[p.rank, p.width],
                None,
            ),
        });
        Ok(Self {
            factors,
            shift: MlxArray::from_f32_slice(&p.shift),
        })
    }

    pub(super) fn apply(&self, hidden: &MlxArray) -> MlxArray {
        let input = astype(hidden, MlxDtype::Float32, None);
        let delta = match &self.factors {
            Some(f) => {
                let latent = add(&matmul(&input, &f.left, None), &f.bias, None);
                add(&matmul(&latent, &f.right, None), &self.shift, None)
            }
            None => self.shift.clone(),
        };
        astype(&add(&input, &delta, None), hidden.dtype(), None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_readout_residual_respects_matrix_orientation_and_preserves_the_recurrent_input() {
        let input = reshape(
            &MlxArray::from_f32_slice(&[1., 2., -1., 1., 0., 1.]),
            &[2, 1, 3],
            None,
        );
        let p = |rank| Parameters {
            schema: String::new(),
            student_sha256: String::new(),
            primary_readout_sha256: String::new(),
            width: 3,
            draft_bits: 3,
            rank,
            left: vec![1., 0., 0., 1., 1., -1.],
            latent_bias: vec![1., -1.],
            right: vec![1., 2., 0., 0., 1., 3.],
            shift: vec![0.5, 1., -1.],
        };
        let model = ReadoutResidual::from_parameters(p(2)).unwrap();
        let out = model.apply(&input);
        mlx_sys::try_eval(&[&input, &out]).unwrap();
        assert_eq!(out.shape(), input.shape());
        assert_eq!(out.data_f32(), &[2.5, 7., 4., 4.5, 5., -6.]);
        assert_eq!(input.data_f32(), &[1., 2., -1., 1., 0., 1.]);
        let mut zero = p(0);
        zero.left.clear();
        zero.right.clear();
        zero.latent_bias.clear();
        zero.shift.fill(0.);
        let half = astype(&input, MlxDtype::Bfloat16, None);
        let restored = ReadoutResidual::from_parameters(zero).unwrap().apply(&half);
        assert_eq!(restored.dtype(), half.dtype());
        let check = astype(&restored, MlxDtype::Float32, None);
        mlx_sys::try_eval(&[&check]).unwrap();
        assert_eq!(check.data_f32(), input.data_f32());
        let mut invalid = p(2);
        invalid.left[0] = f32::NAN;
        assert!(ReadoutResidual::from_parameters(invalid).is_err());
    }
}
