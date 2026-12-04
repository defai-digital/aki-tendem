//! Alternate two resident drafters on each request, reversing order on the second pass.
use ax_engine_mlx::qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession};
use std::{io::Read, path::Path, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [target, parent, candidate] = args.as_slice() else {
        return Err("usage: qwen4_paired_panel TARGET PUBLIC_DRAFT CANDIDATE_DRAFT".into());
    };
    for name in [
        "AX_TENDEM_SELECTOR_TRACE",
        "AX_TENDEM_FEATURE_TRACE",
        "AX_TENDEM_PROJECTION_TRACE",
    ] {
        if std::env::var_os(name).is_some() {
            return Err(format!("timed panel cannot use {name}"));
        }
    }
    let mut sessions = [
        Qwen4MoeSession::open_with_dflash2(Path::new(target), Path::new(parent))?,
        Qwen4MoeSession::open_with_dflash2(Path::new(target), Path::new(candidate))?,
    ];
    let mut input = String::new();
    std::io::stdin()
        .take(1_048_577)
        .read_to_string(&mut input)
        .map_err(|e| e.to_string())?;
    if input.len() > 1_048_576 {
        return Err("paired panel exceeds 1 MiB".into());
    }
    let requests: Vec<Qwen4MoeRequest> = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    let (warm, cases) = requests.split_first().ok_or("missing warmup")?;
    for session in &mut sessions {
        session.generate(warm)?;
    }
    for pass in 0..2 {
        for (index, request) in cases.iter().enumerate() {
            for order in 0..2 {
                let lane = (pass + index + order) % 2;
                let session = &mut sessions[lane];
                let start = Instant::now();
                let ids = session.generate(request)?;
                let ns = start.elapsed().as_nanos() as u64;
                let stats = session.last_dflash2_stats().ok_or("no draft counters")?;
                println!(
                    "{}",
                    serde_json::json!({
                        "pass": pass, "index": index, "order": order, "lane": lane,
                        "elapsed_ns": ns, "token_ids": ids, "rounds": stats.rounds
                    })
                );
            }
        }
    }
    Ok(())
}
