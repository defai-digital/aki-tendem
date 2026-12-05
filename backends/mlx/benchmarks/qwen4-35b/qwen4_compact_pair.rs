//! Compare the frozen compact/full MTP verifier schedules and public controls.
use ax_engine_mlx::{
    native_mtp_probe::{NativeMtpProbe, PairMode},
    qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession},
};
use serde_json::{Value, json};
use std::{io::Read, path::Path, time::Instant};

enum Session {
    Target(Qwen4MoeSession),
    Mtp(NativeMtpProbe),
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut session = match args.as_slice() {
        [root, mode] if mode == "direct" => {
            Session::Target(Qwen4MoeSession::open(Path::new(root), false)?)
        }
        [root, mode, draft] if mode == "public" || mode == "tendem" => Session::Target(
            Qwen4MoeSession::open_with_dflash2(Path::new(root), Path::new(draft))?,
        ),
        [root, mode] if mode == "full-single" => {
            Session::Mtp(NativeMtpProbe::open(Path::new(root))?)
        }
        [root, mode] if mode == "full-pair" => Session::Mtp(NativeMtpProbe::open_pair(
            Path::new(root),
            PairMode::parse("tiles12")?,
        )?),
        [root, mode, bundle] if mode == "compact-single" => Session::Mtp(
            NativeMtpProbe::open_with_bundle(Path::new(root), Some(Path::new(bundle)))?,
        ),
        [root, mode, bundle] => {
            let (precision, verifier) = match mode.to_str() {
                Some("compact-pair") => (None, "tiles12"),
                Some("compact-q4") => (Some(4), "tiles12"),
                Some("compact-q4-conditional") => (Some(4), "conditional12"),
                Some("compact-prefix0") => (Some(4), "prefix0"),
                Some("compact-prefix12") => (Some(4), "prefix12"),
                Some("compact-prefix24") => (Some(4), "prefix24"),
                Some("compact-q8") => (Some(8), "tiles12"),
                _ => return Err("unknown compact MTP route".into()),
            };
            let mut probe = NativeMtpProbe::open_pair_with_bundle(
                Path::new(root),
                Some(Path::new(bundle)),
                PairMode::parse(verifier)?,
            )?;
            if let Some(bits) = precision {
                probe.quantize_draft_readout(bits)?;
            }
            Session::Mtp(probe)
        }
        _ => return Err("usage: qwen4_compact_pair TARGET ROUTE [DRAFTER]".into()),
    };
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
    for req in requests {
        let begin = Instant::now();
        let (ids, ns, stats) = match &mut session {
            Session::Target(target) => {
                let ids = target.generate(&req)?;
                (
                    ids,
                    begin.elapsed().as_nanos() as u64,
                    json!(target.last_dflash2_stats()),
                )
            }
            Session::Mtp(model) => {
                let (ids, stats) = model.generate(&req)?;
                (ids, begin.elapsed().as_nanos() as u64, json!(stats))
            }
        };
        let row: Value = json!({"token_ids":ids,"elapsed_ns":ns,"stats":stats});
        println!("{row}");
    }
    Ok(())
}
