//! Run a bounded text-only diagnostic panel with one resident Qwen4 model.
use ax_engine_mlx::qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession};
use std::{io::Read, path::Path};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut session = match args.as_slice() {
        [target] => Qwen4MoeSession::open(Path::new(target), false)?,
        [target, flag, draft] if flag == "--dflash2" => {
            Qwen4MoeSession::open_with_dflash2(Path::new(target), Path::new(draft))?
        }
        _ => return Err("usage: qwen4_selector_panel TARGET [--dflash2 DRAFT]".into()),
    };
    let mut input = String::new();
    std::io::stdin().take(1_048_577).read_to_string(&mut input).map_err(|e| e.to_string())?;
    if input.len() > 1_048_576 {
        return Err("panel exceeds 1 MiB".into());
    }
    let requests: Vec<Qwen4MoeRequest> = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    let timed = std::env::var_os("AX_TENDEM_TIMED").is_some();
    for (index, request) in requests.iter().enumerate() {
        if !request.media.is_empty() {
            return Err("text-only panel".into());
        }
        eprintln!("TENDEM_CASE {index}");
        let started = std::time::Instant::now();
        let ids = session.generate(request)?;
        let elapsed = started.elapsed();
        let mut result = serde_json::json!({ "token_ids": ids });
        if timed {
            result["elapsed_ns"] = serde_json::json!(elapsed.as_nanos() as u64);
        }
        if let Some(stats) = session.last_dflash2_stats() {
            result["dflash2"] = serde_json::json!(stats);
        }
        println!("{result}");
    }
    Ok(())
}
