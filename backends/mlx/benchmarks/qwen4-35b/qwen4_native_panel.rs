//! Compare native Qwen MTP and direct decoding without a separate draft checkpoint.
use ax_engine_mlx::{
    native_mtp_probe::NativeMtpProbe,
    qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession},
};
use std::{io::Read, path::Path, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    enum Lane {
        Direct(Qwen4MoeSession),
        Mtp(NativeMtpProbe),
    }
    let mut lane = match args.as_slice() {
        [root, mode] if mode == "direct" => {
            Lane::Direct(Qwen4MoeSession::open(Path::new(root), false)?)
        }
        [root, mode] if mode == "mtp" => Lane::Mtp(NativeMtpProbe::open(Path::new(root))?),
        [root, mode, bundle] if mode == "compact" => Lane::Mtp(NativeMtpProbe::open_with_bundle(
            Path::new(root),
            Some(Path::new(bundle)),
        )?),
        _ => return Err("usage: qwen4_native_panel TARGET direct|mtp|compact [BUNDLE]".into()),
    };
    let mut input = Vec::new();
    std::io::stdin()
        .take(1_048_577)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    if input.len() > 1_048_576 {
        return Err("oversize panel".into());
    }
    let requests: Vec<Qwen4MoeRequest> =
        serde_json::from_slice(&input).map_err(|e| e.to_string())?;
    for request in requests {
        let started = Instant::now();
        let (ids, stats) = match &mut lane {
            Lane::Direct(session) => (session.generate(&request)?, None),
            Lane::Mtp(session) => {
                let (ids, stats) = session.generate(&request)?;
                (ids, Some(stats))
            }
        };
        println!(
            "{}",
            serde_json::json!({"token_ids":ids,"elapsed_ns":started.elapsed().as_nanos() as u64,"mtp":stats})
        );
    }
    Ok(())
}
