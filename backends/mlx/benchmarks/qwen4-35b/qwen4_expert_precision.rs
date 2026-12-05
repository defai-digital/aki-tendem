//! Compare fitted 384-channel BF16 and affine8 draft experts on the same target.
use ax_engine_mlx::{
    native_mtp_probe::{NativeMtpProbe, PairMode},
    qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession},
};
use serde_json::json;
use std::{io::Read, path::Path, time::Instant};

enum Session {
    Direct(Qwen4MoeSession),
    Mtp(NativeMtpProbe),
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut session = match args.as_slice() {
        [target, mode] if mode == "direct" => {
            Session::Direct(Qwen4MoeSession::open(Path::new(target), false)?)
        }
        [target, mode, bundle] if mode == "compact-q4-shared-prompt" => Session::Mtp(
            NativeMtpProbe::open_released_compact(Path::new(target), Path::new(bundle))?,
        ),
        [target, mode, rest @ ..]
            if (mode == "full-q4-shared-prompt" && rest.is_empty())
                || ((mode == "compact-width384" || mode == "compact-width384-affine8")
                    && rest.len() == 1) =>
        {
            let mut probe = if let Some(path) = rest.first() {
                NativeMtpProbe::open_width384(Path::new(target), Path::new(path))?
            } else {
                NativeMtpProbe::open_pair(Path::new(target), PairMode::parse("conditional12")?)?
            };
            if mode == "compact-width384-affine8" {
                let bytes = probe.pack_width384_experts()?;
                if bytes != (1_207_959_552, 641_728_512) {
                    return Err(format!("unexpected 384-wide expert payload: {bytes:?}"));
                }
                eprintln!("draft_expert_bytes bf16={} affine8={}", bytes.0, bytes.1);
            }
            probe.quantize_draft_readout(4)?;
            probe.share_prompt_projections();
            Session::Mtp(probe)
        }
        _ => return Err("expected TARGET direct or TARGET COMPACT_MODE BUNDLE".into()),
    };
    let mut bytes = Vec::new();
    std::io::stdin()
        .take(1_048_577)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 1_048_576 {
        return Err("input panel is too large".into());
    }
    let requests: Vec<Qwen4MoeRequest> =
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    for request in requests {
        let started = Instant::now();
        let (ids, ns, stats) = match &mut session {
            Session::Direct(target) => {
                let ids = target.generate(&request)?;
                (ids, started.elapsed().as_nanos(), None)
            }
            Session::Mtp(model) => {
                let (ids, stats) = model.generate(&request)?;
                (ids, started.elapsed().as_nanos(), Some(stats))
            }
        };
        println!(
            "{}",
            json!({"token_ids":ids, "elapsed_ns":ns, "stats":stats})
        );
    }
    Ok(())
}
