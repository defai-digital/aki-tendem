//! Compare MTP predictions on singleton target histories, outside timed serving.
use ax_engine_mlx::{
    native_mtp_probe::{NativeMtpProbe, PairMode},
    qwen4_moe::Qwen4MoeRequest,
};
use std::{io::Read, path::Path};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (root, precision, bundle) = match args.as_slice() {
        [root, precision] => (root, precision, None),
        [root, precision, bundle] => (root, precision, Some(Path::new(bundle))),
        _ => return Err("expected TARGET bf16|affine4 [COMPACT_BUNDLE]".into()),
    };
    let mut probe = NativeMtpProbe::open_pair_with_bundle(
        Path::new(root),
        bundle,
        PairMode::parse("conditional12")?,
    )?;
    match precision.to_str() {
        Some("bf16") => (),
        Some("affine4") => probe.quantize_draft_readout(4)?,
        _ => return Err("unknown readout precision".into()),
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .take(1_048_577)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 1_048_576 {
        return Err("input panel is too large".into());
    }
    let cases: Vec<Qwen4MoeRequest> = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    for case in cases {
        println!("{}", probe.score_prefixes(&case)?);
    }
    Ok(())
}
