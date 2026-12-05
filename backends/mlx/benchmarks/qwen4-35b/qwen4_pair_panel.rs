use ax_engine_mlx::{
    native_mtp_probe::{MatchedTarget, NativeMtpProbe, PairMode},
    qwen4_moe::Qwen4MoeRequest,
};
use std::{io::Read, path::Path, time::Instant};
fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    enum Probe {
        Matched(MatchedTarget, PairMode, bool),
        Native(NativeMtpProbe),
        Feature(ax_engine_mlx::feature_student_probe::FeatureStudent),
    }
    let probe = match args.as_slice() {
        [target, action, mode] if action == "matched" || action == "audit" => {
            let mode = PairMode::parse(mode)?;
            Probe::Matched(
                MatchedTarget::open(Path::new(target))?,
                mode,
                action == "audit",
            )
        }
        [target, action, mode] if action == "serve" => Probe::Native(NativeMtpProbe::open_pair(
            Path::new(target),
            PairMode::parse(mode)?,
        )?),
        [target, action, mode, bundle] if action == "serve-feature" => Probe::Feature(
            ax_engine_mlx::feature_student_probe::FeatureStudent::open_pair(
                Path::new(target),
                Path::new(bundle),
                PairMode::parse(mode)?,
            )?,
        ),
        _ => {
            return Err(
                "usage: qwen4_pair_panel TARGET audit|matched|serve|serve-feature MODE [BUNDLE]"
                    .into(),
            );
        }
    };
    let mut input = Vec::new();
    std::io::stdin()
        .take(1_048_577)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    if input.len() > 1_048_576 {
        return Err("oversize input panel".into());
    }
    let requests: Vec<Qwen4MoeRequest> =
        serde_json::from_slice(&input).map_err(|e| e.to_string())?;
    for request in requests {
        let start = Instant::now();
        let (ids, stats) = match &probe {
            Probe::Matched(session, mode, audit) => {
                println!("{}", session.matched_pair(&request, *mode, *audit)?);
                continue;
            }
            Probe::Native(session) => session.generate(&request)?,
            Probe::Feature(student) => student.generate(&request)?,
        };
        let row = serde_json::json!({"token_ids":ids,"mtp":stats,"elapsed_ns":start.elapsed().as_nanos() as u64});
        println!("{row}");
    }
    Ok(())
}
