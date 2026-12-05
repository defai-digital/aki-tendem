//! Compare prompt cache geometry and first-proposal logits before target verification.
use ax_engine_mlx::{
    native_mtp_probe::{NativeMtpProbe, PairMode},
    qwen4_moe::Qwen4MoeRequest,
};
use std::{io::Read, path::Path};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [target, bundle] = args.as_slice() else {
        return Err("usage: qwen4_prompt_audit TARGET BUNDLE".into());
    };
    let mut probe = NativeMtpProbe::open_pair_with_bundle(
        Path::new(target),
        Some(Path::new(bundle)),
        PairMode::parse("conditional12")?,
    )?;
    probe.quantize_draft_readout(4)?;
    let mut input = Vec::new();
    std::io::stdin()
        .take(1_048_577)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    if input.len() > 1_048_576 {
        return Err("input panel is too large".into());
    }
    let requests: Vec<Qwen4MoeRequest> =
        serde_json::from_slice(&input).map_err(|e| e.to_string())?;
    for request in requests {
        println!("{}", probe.audit_prompt_cache(&request)?);
    }
    Ok(())
}
