//! Compare width-two and sequential target work at identical committed prefixes.
use crate::{
    model::{
        qwen4_exp::{self, LogitRows, Qwen4ExpOutput, Qwen4ExpState},
        shared::ProjectionBatchPolicy,
    },
    native_mtp_probe::PairMode,
    qwen4_moe::{Qwen4MoeRequest, greedy_id},
    weights::qwen4_exp::Qwen4ExpWeights,
};
use serde_json::{Value, json};
use std::time::Instant;

fn compare_state(actual: &Qwen4ExpState, reference: &Qwen4ExpState) -> Result<Value, String> {
    use mlx_sys::{MlxDtype, astype, not_equal, reshape, stack, sum_axis, try_eval};
    let left = actual.arrays();
    let right = reference.arrays();
    let geometry = left.len() == right.len()
        && left
            .iter()
            .zip(&right)
            .all(|(a, b)| a.dtype() == b.dtype() && a.shape() == b.shape());
    let unequal = if geometry && !left.is_empty() {
        let diffs = left
            .iter()
            .zip(&right)
            .map(|(a, b)| {
                let diff = astype(&not_equal(a, b, None), MlxDtype::Uint32, None);
                sum_axis(&reshape(&diff, &[-1], None), 0, false, None)
            })
            .collect::<Vec<_>>();
        let counts = stack(&diffs.iter().collect::<Vec<_>>(), 0, None);
        try_eval(&[&counts])?;
        Some(counts.data_u32().iter().filter(|&&n| n != 0).count())
    } else {
        None
    };
    Ok(
        json!({"arrays":left.len(),"same_layout":geometry,"unequal_arrays":unequal,"same_text_history":actual.same_text_history(reference)}),
    )
}

pub(crate) fn matched(
    trunk: &Qwen4ExpWeights,
    request: &Qwen4MoeRequest,
    mode: PairMode,
    audit: bool,
) -> Result<Value, String> {
    request.validate()?;
    if !request.media.is_empty() {
        return Err("text required".into());
    }
    let single = |tokens: &[u32], state: &Qwen4ExpState| {
        qwen4_exp::forward_with_rows(
            trunk,
            tokens,
            state,
            0,
            ProjectionBatchPolicy::Shared,
            LogitRows::Last,
        )
    };
    let reference = single(&request.token_ids, &Qwen4ExpState::new(trunk, 0))?;
    let mut state = reference.state;
    let mut primary = greedy_id(reference.logits.data_f32())?;
    let terminal = |id| matches!(id, 248044 | 248046);
    let mut probes = Vec::new();
    for offset in (0..request.max_new_tokens.saturating_sub(2).min(8)).step_by(2) {
        if terminal(primary) {
            break;
        }
        let first = single(&[primary], &state)?;
        let draft = greedy_id(first.logits.data_f32())?;
        if terminal(draft) {
            break;
        }
        let second = single(&[draft], &first.state)?;
        let bonus = greedy_id(second.logits.data_f32())?;
        let run_pair = |second_id| {
            let pair = [primary, second_id];
            if let Some(tile) = mode.tile() {
                let (first, last) = qwen4_exp::forward_pair_tiles(trunk, &pair, &state, 0, tile)?;
                Ok::<_, String>((Some(first), last))
            } else {
                Ok((None, mode.forward(trunk, &pair, &state, 0)?))
            }
        };
        let (midpoint, trial) = run_pair(draft)?;
        let inspect = |out: &Qwen4ExpOutput,
                       row: usize,
                       expected: &Qwen4ExpOutput|
         -> Result<Value, String> {
            let truth = expected.logits.data_f32();
            let found = out
                .logits
                .data_f32()
                .chunks_exact(truth.len())
                .nth(row)
                .ok_or("missing logit row")?;
            let delta = found
                .iter()
                .zip(truth)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            Ok(
                json!({"target":greedy_id(truth)?,"observed":greedy_id(found)?,"max_abs_logits":delta}),
            )
        };
        let mut rollback_state = Value::Null;
        let rejected_resume = if midpoint.is_some() {
            let wrong = if draft == 1 { 2 } else { 1 };
            let (saved, _) = run_pair(wrong)?;
            let saved = saved.ok_or("missing rollback checkpoint")?;
            if audit {
                rollback_state = compare_state(&saved.state, &first.state)?;
            }
            let resumed = single(&[draft], &saved.state)?;
            inspect(&resumed, 0, &second)?
        } else {
            Value::Null
        };
        let continuation = if terminal(bonus) {
            Value::Null
        } else {
            let a = single(&[bonus], &second.state)?;
            let b = single(&[bonus], &trial.state)?;
            inspect(&b, 0, &a)?
        };
        let accepted_state = if audit {
            compare_state(&trial.state, &second.state)?
        } else {
            Value::Null
        };
        // Pair timings exclude token selection and run after both paths have warmed up.
        let mut serial_ns = 0u64;
        let mut pair_ns = 0u64;
        for serial in [true, false, false, true] {
            let start = Instant::now();
            if serial {
                let a = single(&[primary], &state)?;
                let _b = single(&[draft], &a.state)?;
                serial_ns += start.elapsed().as_nanos() as u64;
            } else {
                let _b = run_pair(draft)?;
                pair_ns += start.elapsed().as_nanos() as u64;
            }
        }
        probes.push(json!({"rollback_state":rollback_state,"accepted_state":accepted_state,"offset":offset,"inputs":[primary,draft],"row0":inspect(midpoint.as_ref().unwrap_or(&trial),0,&first)?,"row1":inspect(&trial,usize::from(midpoint.is_none()),&second)?,"rejected_resume":rejected_resume,"resumed":continuation,"serial_ns":serial_ns,"pair_ns":pair_ns}));
        state = second.state;
        primary = bonus;
    }
    Ok(json!(probes))
}
