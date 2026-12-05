//! Measure a switch to singleton decoding from the committed compact verifier state.
use ax_engine_mlx::{
    native_mtp_probe::NativeMtpProbe,
    qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession},
};
use serde_json::json;
use std::{io::Read, path::Path, time::Instant};

enum Session {
    Direct(Qwen4MoeSession),
    Compact(NativeMtpProbe, bool),
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut session = match args.as_slice() {
        [target, mode] if mode == "direct" => {
            Session::Direct(Qwen4MoeSession::open(Path::new(target), false)?)
        }
        [target, mode, bundle]
            if mode == "compact-q4-shared-prompt" || mode == "compact-handoff" =>
        {
            Session::Compact(
                NativeMtpProbe::open_released_compact(Path::new(target), Path::new(bundle))?,
                mode == "compact-handoff",
            )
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
            Session::Compact(model, handoff) => {
                let (ids, stats) = model.generate_with_handoff(&request, *handoff)?;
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
