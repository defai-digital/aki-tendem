//! Greedy single-proposal benchmark for a target-feature-conditioned student.
use crate::{
    expert_stream::{ExpertQuantizationMode, expert_layer_budget, stream_experts_mode_checked},
    model::{
        embed_tokens,
        qwen4_exp::{self, LogitRows, Qwen4ExpState},
        qwen4_exp_mtp::verify_one,
        shared::{ProjectionBatchPolicy, qw_with_policy},
    },
    native_mtp_probe::NativeMtpStats,
    qwen4_moe::{Qwen4MoeRequest, greedy_id},
    weights::qwen4_exp::{Qwen4ExpTargetSchedule, Qwen4ExpWeights, load_with_schedule_admission},
};
use ax_engine_core::NativeModelArtifacts;
use mlx_sys::{MlxArray, MlxDtype, add, astype, concatenate, matmul, rms_norm, slice, try_eval};
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};

pub struct FeatureStudent {
    target: Qwen4ExpWeights,
    encoder: MlxArray,
    decoder: MlxArray,
    bias: MlxArray,
}

fn file_hash(path: &Path) -> Result<String, String> {
    let mut hash = Sha256::new();
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    std::io::copy(&mut file, &mut hash).map_err(|e| e.to_string())?;
    Ok(format!("{:x}", hash.finalize()))
}

impl FeatureStudent {
    pub fn open(root: &Path, bundle: &Path, token_fit: bool) -> Result<Self, String> {
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(bundle.join("student.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let arm = if token_fit { "token_fit" } else { "joint" };
        let checkpoint = bundle.join(format!("{arm}.safetensors"));
        let index = "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d";
        if meta["schema"] != "ax-tendem.feature-student.v1"
            || meta["rank"] != 128
            || meta["head_shard"]
                != "a96513da886db131a3d2b89d5bf7f047c92aa2e2cb3c6795ba40b2d6f356f821"
            || meta["target_index"] != index
            || file_hash(&root.join("model.safetensors.index.json"))? != index
            || file_hash(&root.join("axquant_manifest.json"))?
                != "b182d7c266fe7bccfc7e4a8ea3331de7a1cfe30795404152b7f1f170842fadd0"
            || meta["weights"][arm] != file_hash(&checkpoint)?
        {
            return Err("unexpected feature student or target".into());
        }
        let mut tensors = mlx_sys::load_safetensors(&checkpoint, None)?;
        let mut weight = |name: &str, shape: &[i32]| -> Result<MlxArray, String> {
            let arr = tensors
                .remove(name)
                .ok_or_else(|| format!("missing {name}"))?;
            if arr.dtype() != MlxDtype::Bfloat16 || arr.shape() != shape {
                return Err(format!("unexpected {name} dtype or shape"));
            }
            Ok(astype(&arr, MlxDtype::Float32, None))
        };
        let encoder = weight("encoder", &[4096, 128])?;
        let decoder = weight("decoder", &[128, 2048])?;
        let bias = weight("bias", &[2048])?;
        let artifacts = NativeModelArtifacts::open_qwen4_35b(root).map_err(|e| e.to_string())?;
        let target = load_with_schedule_admission(
            root,
            artifacts.manifest(),
            stream_experts_mode_checked().map_err(|e| e.to_string())?,
            expert_layer_budget(),
            Some(ExpertQuantizationMode::Mxfp4),
            None,
        )
        .map_err(|e| e.to_string())?;
        if !matches!(
            target.target_schedule,
            Qwen4ExpTargetSchedule::CanonicalSingleton
        ) {
            return Err("feature student requires the singleton verifier".into());
        }
        Ok(Self {
            target,
            encoder,
            decoder,
            bias,
        })
    }

    fn propose(&self, hidden: &MlxArray, anchor: u32) -> Result<u32, String> {
        let rows = hidden.shape()[1];
        let last = slice(
            hidden,
            &[0, rows - 1, 0],
            &[1, rows, 2048],
            &[1, 1, 1],
            None,
        );
        let embed = mlx_sys::reshape(
            &embed_tokens(&[anchor], &self.target.token_embedding, 2048),
            &[1, 1, 2048],
            None,
        );
        let normalize =
            |x: &MlxArray| rms_norm(&astype(x, MlxDtype::Float32, None), None, 1e-6, None);
        let x = concatenate(&[&normalize(&last), &normalize(&embed)], 2, None);
        let mid = matmul(&x, &self.encoder, None);
        let h = astype(
            &add(&matmul(&mid, &self.decoder, None), &self.bias, None),
            MlxDtype::Bfloat16,
            None,
        );
        let logits = qw_with_policy(&h, &self.target.lm_head, ProjectionBatchPolicy::Shared);
        let row = astype(&logits, MlxDtype::Float32, None);
        try_eval(&[&row]).map_err(|e| e.to_string())?;
        greedy_id(row.data_f32())
    }

    pub fn generate(&self, req: &Qwen4MoeRequest) -> Result<(Vec<u32>, NativeMtpStats), String> {
        req.validate()?;
        if !req.media.is_empty() {
            return Err("text-only student benchmark".into());
        }
        let end = [248044, 248046];
        let mut output = qwen4_exp::forward_with_rows(
            &self.target,
            &req.token_ids,
            &Qwen4ExpState::new(&self.target, 0),
            0,
            ProjectionBatchPolicy::Shared,
            LogitRows::Last,
        )?;
        let row = astype(&output.logits, MlxDtype::Float32, None);
        try_eval(&[&row]).map_err(|e| e.to_string())?;
        let mut anchor = greedy_id(row.data_f32())?;
        let mut ids = Vec::new();
        let mut stats = NativeMtpStats::default();
        while !end.contains(&anchor) {
            ids.push(anchor);
            let remaining = req.max_new_tokens - ids.len();
            if remaining == 0 {
                break;
            }
            let mut draft = 0;
            if remaining > 1 {
                let t = Instant::now();
                draft = self.propose(&output.hidden, anchor)?;
                stats.draft_us += t.elapsed().as_micros() as u64;
                stats.proposed += 1;
            }
            let step = verify_one(
                &self.target,
                &output.state,
                0,
                anchor,
                draft,
                remaining,
                &end,
            )?;
            stats.verify_us += u64::from(step.correction_wall_us) + u64::from(step.bonus_wall_us);
            stats.rounds += 1;
            if step.accepted {
                ids.push(draft);
                stats.accepted += 1;
            }
            anchor = step.next_primary;
            output = step.after_draft.unwrap_or(step.after_primary);
        }
        Ok((ids, stats))
    }
}
