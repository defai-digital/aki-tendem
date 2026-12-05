use ax_engine_mlx::qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession};
use std::{io::Read, path::Path, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut sessions = match args.as_slice() {
        [flag, target, public, base, wide] if flag == "--ranked" => {
            let root = Path::new(target);
            [
                Qwen4MoeSession::open(root, false)?,
                Qwen4MoeSession::open_with_dflash2(root, Path::new(public))?,
                Qwen4MoeSession::open_with_dflash2(root, Path::new(base))?,
                Qwen4MoeSession::open_with_dflash2(root, Path::new(wide))?,
            ]
        }
        [target, public, candidate, control_spec, tendem_spec] => {
            let root = Path::new(target);
            [
                Qwen4MoeSession::open(root, false)?,
                Qwen4MoeSession::open_with_dflash2(root, Path::new(public))?,
                Qwen4MoeSession::open_with_tendem(root, Path::new(public), Path::new(control_spec))?,
                Qwen4MoeSession::open_with_tendem(root, Path::new(candidate), Path::new(tendem_spec))?,
            ]
        }
        _ => return Err("expected TARGET PUBLIC CANDIDATE CONTROL_SPEC TENDEM_SPEC or --ranked TARGET PUBLIC BASE WIDE".into()),
    };
    let mut input = String::new();
    std::io::stdin()
        .take(1_048_577)
        .read_to_string(&mut input)
        .map_err(|e| e.to_string())?;
    if input.len() > 1_048_576 {
        return Err("request panel exceeds 1 MiB".into());
    }
    let requests: Vec<Qwen4MoeRequest> = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    let (warm, cases) = requests.split_first().ok_or("empty panel")?;
    for s in &mut sessions {
        s.generate(warm)?;
    }
    // Balanced Williams square, so each directed first-order carryover occurs equally often.
    let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    for pass in 0..4 {
        for (index, req) in cases.iter().enumerate() {
            for (order, &lane) in orders[(pass + index) % 4].iter().enumerate() {
                let s = &mut sessions[lane];
                let start = Instant::now();
                let ids = s.generate(req)?;
                let elapsed_ns = start.elapsed().as_nanos() as u64;
                let rounds = s.last_dflash2_stats().map(|v| v.rounds);
                println!(
                    "{}",
                    serde_json::json!({"pass":pass,"index":index,"order":order,"lane":lane,"elapsed_ns":elapsed_ns,"rounds":rounds,"token_ids":ids})
                );
            }
        }
    }
    Ok(())
}
