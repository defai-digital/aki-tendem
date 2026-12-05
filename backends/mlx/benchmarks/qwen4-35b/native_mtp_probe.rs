//! Text-only diagnostic for the Qwen4-35B native MTP with the same quantized trunk as direct.
use crate::{
    model::{
        qwen4_exp::{self, LogitRows, Qwen4ExpState},
        qwen4_exp_mtp::Qwen4ExpDraftCursor,
        shared::ProjectionBatchPolicy,
    },
    qwen4_moe::{Qwen4MoeRequest, greedy_id},
    weights::{
        qwen4_exp::{Qwen4ExpTargetSchedule, Qwen4ExpWeights, load_with_schedule_admission},
        qwen4_exp_mtp,
    },
};
use ax_engine_core::NativeModelArtifacts;
use mlx_sys::{MlxDtype, astype, try_eval};
use std::path::Path;

pub struct NativeMtpProbe {
    trunk: Qwen4ExpWeights,
    head: qwen4_exp_mtp::Qwen4ExpMtpWeights,
}

#[derive(Default, serde::Serialize)]
pub struct NativeMtpStats {
    pub rounds: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub draft_us: u64,
    pub verify_us: u64,
    pub rejection_us: u64,
}

impl NativeMtpProbe {
    pub fn open(root: &Path) -> Result<Self, String> {
        let artifacts = NativeModelArtifacts::open_qwen4_35b(root).map_err(|e| e.to_string())?;
        use crate::expert_stream::ExpertQuantizationMode;
        use sha2::{Digest, Sha256};
        for (name, expected) in [
            (
                "axquant_manifest.json",
                "b182d7c266fe7bccfc7e4a8ea3331de7a1cfe30795404152b7f1f170842fadd0",
            ),
            (
                "model.safetensors.index.json",
                "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d",
            ),
        ] {
            let bytes = std::fs::read(root.join(name)).map_err(|e| e.to_string())?;
            if format!("{:x}", Sha256::digest(bytes)) != expected {
                return Err(format!("unexpected Qwen4-35B MXFP4 {name}"));
            }
        }
        let trunk = load_with_schedule_admission(
            root,
            artifacts.manifest(),
            crate::expert_stream::stream_experts_mode_checked().map_err(|e| e.to_string())?,
            crate::expert_stream::expert_layer_budget(),
            Some(ExpertQuantizationMode::Mxfp4),
            None,
        )
        .map_err(|e| e.to_string())?;
        if !matches!(
            trunk.target_schedule,
            Qwen4ExpTargetSchedule::CanonicalSingleton
        ) {
            return Err(format!(
                "native MTP requires the canonical singleton verifier: {:?}",
                trunk.target_schedule
            ));
        }
        let head =
            qwen4_exp_mtp::load(root, artifacts.manifest(), &trunk).map_err(|e| e.to_string())?;
        Ok(Self { trunk, head })
    }

    pub fn generate(
        &self,
        request: &Qwen4MoeRequest,
    ) -> Result<(Vec<u32>, NativeMtpStats), String> {
        request.validate()?;
        if !request.media.is_empty() {
            return Err("native MTP benchmark accepts text only".into());
        }
        let owner = 0;
        let terminal = [248044, 248046];
        let prefill = qwen4_exp::forward_with_rows(
            &self.trunk,
            &request.token_ids,
            &Qwen4ExpState::new(&self.trunk, owner),
            owner,
            ProjectionBatchPolicy::Shared,
            LogitRows::Last,
        )?;
        let logits = astype(&prefill.logits, MlxDtype::Float32, None);
        try_eval(&[&logits]).map_err(|e| e.to_string())?;
        let mut primary = greedy_id(logits.data_f32())?;
        let mut stats = NativeMtpStats::default();
        if terminal.contains(&primary) {
            return Ok((vec![], stats));
        }
        let mut ids = vec![primary];
        if ids.len() == request.max_new_tokens {
            return Ok((ids, stats));
        }
        let mut cursor = Qwen4ExpDraftCursor::new(&self.head, owner);
        cursor.absorb(&self.head, &request.token_ids, &prefill.stream_hidden)?;
        let mut state = prefill.state;
        while ids.len() < request.max_new_tokens {
            let remaining = request.max_new_tokens - ids.len();
            let step = cursor.step(
                &self.trunk,
                &self.head,
                &state,
                owner,
                primary,
                remaining,
                &terminal,
            )?;
            if step.emitted.is_empty() || step.emitted.len() > remaining {
                return Err("invalid MTP commit length".into());
            }
            stats.rounds += 1;
            stats.proposed += step.drafted;
            stats.accepted += step.accepted_drafts;
            stats.draft_us += u64::from(step.draft_wall_us);
            stats.verify_us += u64::from(step.verify_wall_us);
            stats.rejection_us += u64::from(step.rejection_wall_us);
            for token in step.emitted {
                if terminal.contains(&token) {
                    return Ok((ids, stats));
                }
                if token > 248076 {
                    return Err("native MTP verifier returned an undefined token".into());
                }
                ids.push(token);
                primary = token;
            }
            state = step.trunk_state;
        }
        Ok((ids, stats))
    }
}
