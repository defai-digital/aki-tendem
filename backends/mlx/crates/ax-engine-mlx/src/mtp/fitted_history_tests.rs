use super::*;
use ax_engine_core::NativeModelArtifacts;
use mlx_sys::{MlxDtype, contiguous, reshape, try_eval};
use std::path::Path;

fn token(id: u32) -> MlxArray {
    MlxArray::from_raw_data((&id as *const u32).cast(), 4, &[1], MlxDtype::Uint32)
}

fn assert_identical(a: &MlxArray, b: &MlxArray) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    let values = [a, b].map(|x| contiguous(&astype(x, MlxDtype::Float32, None), None));
    try_eval(&[&values[0], &values[1]]).unwrap();
    assert!(
        values[0]
            .data_f32()
            .iter()
            .zip(values[1].data_f32())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
#[ignore = "set AX_DRAFT_TEST_SMALL to a native Qwen pack with an MTP head"]
fn refold_history_tail_past_learned_depth_matches_clean_committed_cache() {
    let pack = std::env::var_os("AX_DRAFT_TEST_SMALL").expect("AX_DRAFT_TEST_SMALL");
    let artifacts = NativeModelArtifacts::from_dir(Path::new(&pack)).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let head = weights.mtp.as_ref().unwrap();
    let width = cfg.hidden_size;
    let data: Vec<f32> = (0..8 * width)
        .map(|i| ((i * 17 % 241) as f32 - 120.) / 128.)
        .collect();
    let hidden = MlxArray::from_raw_data(
        data.as_ptr().cast(),
        data.len() * 4,
        &[1, 8, width as i32],
        MlxDtype::Float32,
    );
    let hidden = astype(
        &hidden,
        crate::fastpath::activation_dtype_for_family(&cfg.model_family),
        None,
    );
    let rows = |at: usize, n: usize| {
        slice(
            &hidden,
            &[0, at as i32, 0],
            &[1, (at + n) as i32, width as i32],
            &[1, 1, 1],
            None,
        )
    };
    let committed = [14, 91, 5, 88, 127, 70, 38];
    let mut anchor = MlxKVCache::new(1);
    anchor.rope_offset = 17;
    let _ = mtp_head_forward(
        head,
        &rows(0, 1),
        &token(23),
        &weights,
        &mut anchor,
        &cfg,
        None,
    );
    assert_eq!(anchor.seq_len(), 1);
    // A learned round can already have deferred two accepted rows when the
    // controller starts running target-only steps. Resume on the next anchor.
    for carried in [0, 2] {
        let mut pending = (carried > 0).then(|| (rows(0, carried), committed[..carried].to_vec()));
        for (index, &id) in committed.iter().enumerate().take(6).skip(carried) {
            append_committed_mtp_row(&mut pending, &rows(index, 1), id);
        }
        let (saved, mut ids) = pending.unwrap();
        assert_eq!(ids, committed[..6]);
        assert_identical(&saved, &rows(0, 6));
        ids.push(committed[6]);
        let full = concatenate(&[&saved, &rows(6, 1)], 1, None);
        let mut resumed = anchor.clone();
        let mut clean = anchor.clone();
        assert!(
            mtp_fold_committed_last_row(head, &saved, &ids, &weights, &mut resumed, &cfg, 18)
                .is_none()
        );
        assert_eq!(resumed.seq_len(), 1);
        let (h, id) =
            mtp_fold_committed_last_row(head, &full, &ids, &weights, &mut resumed, &cfg, 18)
                .unwrap();
        let (reference, expected) = mtp_fold_committed_last_row(
            head,
            &rows(0, 7),
            &committed,
            &weights,
            &mut clean,
            &cfg,
            18,
        )
        .unwrap();
        assert_eq!(resumed.seq_len(), 8);
        let (a, b) = resumed.logical_layer_kv(0).unwrap();
        let (c, d) = clean.logical_layer_kv(0).unwrap();
        assert_identical(&a, &c);
        assert_identical(&b, &d);
        assert_identical(&h, &reference);
        try_eval(&[&id, &expected]).unwrap();
        assert_eq!(id.data_u32(), expected.data_u32());
    }
    for (learned, accepted) in [
        (1, 0),
        (1, 4),
        (2, 0),
        (2, 1),
        (2, 2),
        (3, 1),
        (3, 5),
        (3, 7),
        (4, 2),
    ] {
        let mut proposed = anchor.clone();
        for i in 1..learned {
            let _ = mtp_head_forward(
                head,
                &rows(i, 1),
                &token(199 + i as u32),
                &weights,
                &mut proposed,
                &cfg,
                None,
            );
        }
        if accepted > 1 {
            let before = proposed.seq_len();
            assert!(!mtp_refold_accepted_cache_kv_batched(
                head,
                &rows(0, 1),
                &committed[..accepted],
                &weights,
                &mut proposed,
                &cfg,
                1
            ));
            assert_eq!(proposed.seq_len(), before);
        }
        let h = rows(0, accepted.max(1));
        assert!(mtp_refold_accepted_cache_kv_batched(
            head,
            &h,
            &committed[..accepted],
            &weights,
            &mut proposed,
            &cfg,
            1
        ));
        let (anchor_k, anchor_v) = anchor.logical_layer_kv(0).unwrap();
        let mut clean = MlxKVCache::new(1);
        clean.rope_offset = anchor.rope_offset;
        let (k, v) = if accepted == 0 {
            (anchor_k, anchor_v)
        } else {
            let mut tail = MlxKVCache::new(1);
            mtp_warmup_cache_kv_batched(
                head,
                &h,
                &committed[..accepted],
                &weights,
                &mut tail,
                &cfg,
                18,
            );
            let (k, v) = tail.logical_layer_kv(0).unwrap();
            (
                concatenate(&[&anchor_k, &k], 2, None),
                concatenate(&[&anchor_v, &v], 2, None),
            )
        };
        clean.set_layer_kv_logical(0, k, v, 1 + accepted);
        assert_eq!(proposed.seq_len(), clean.seq_len());
        assert_eq!(proposed.rope_offset, clean.rope_offset);
        let (a, b) = proposed.logical_layer_kv(0).unwrap();
        let (c, d) = clean.logical_layer_kv(0).unwrap();
        assert_identical(&a, &c);
        assert_identical(&b, &d);
        let next = |cache: &mut MlxKVCache| {
            let out = mtp_head_forward(
                head,
                &rows(accepted, 1),
                &token(47),
                &weights,
                cache,
                &cfg,
                None,
            );
            let h = mtp_hidden_post_norm(&out, head, &cfg);
            reshape(
                &compact_readout::greedy_token(&h, head, &weights, &cfg),
                &[1],
                None,
            )
        };
        let x = next(&mut proposed);
        let y = next(&mut clean);
        try_eval(&[&x, &y]).unwrap();
        assert_eq!(x.data_u32(), y.data_u32());
    }
}

#[test]
#[ignore = "set AX_DRAFT_TEST_SMALL to a native dense Qwen pack with an MTP head"]
fn fitted_suffix_changes_hidden_at_boundary_and_preserves_current_kv() {
    let pack = std::env::var_os("AX_DRAFT_TEST_SMALL").expect("AX_DRAFT_TEST_SMALL");
    let artifacts = NativeModelArtifacts::from_dir(Path::new(&pack)).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let mut weights = crate::weights::load_weights(&artifacts).unwrap();
    let head = weights.mtp.as_mut().unwrap();
    // Swap the independently trained gate and up matrices to make a distinct,
    // shape-compatible suffix without a second model download.
    let suffix = crate::weights::LayerWeights {
        gate_proj: Some(head.ffn_layer.up_proj.clone().unwrap()),
        up_proj: Some(head.ffn_layer.gate_proj.clone().unwrap()),
        down_proj: Some(head.ffn_layer.down_proj.clone().unwrap()),
        ..crate::weights::empty_mtp_ffn_layer(&head.attn_norm, &head.ffn_norm)
    };
    head.fitted_suffix_ffn = Some((2, suffix));
    let head = weights.mtp.as_ref().unwrap();
    let hidden = embed_tokens_arr(&token(13), &weights.token_embedding, cfg.hidden_size);
    let hidden = astype(
        &hidden,
        crate::fastpath::activation_dtype_for_family(&cfg.model_family),
        None,
    );
    let mut cache = MlxKVCache::new(1);
    let h = mtp_head_forward(head, &hidden, &token(17), &weights, &mut cache, &cfg, None);
    let mut wide_cache = cache.clone();
    let wide = mtp_head_forward(head, &h, &token(23), &weights, &mut wide_cache, &cfg, None);
    for pos in [0, 1, 2, 3] {
        let mut test_cache = cache.clone();
        let actual =
            fitted_proposal_forward(head, &h, &token(23), &weights, &mut test_cache, &cfg, pos);
        let (k, v) = test_cache.logical_layer_kv(0).unwrap();
        let (wk, wv) = wide_cache.logical_layer_kv(0).unwrap();
        assert_identical(&k, &wk);
        assert_identical(&v, &wv);
        if pos < 2 {
            assert_identical(&wide, &actual);
        } else {
            let pair =
                [&wide, &actual].map(|x| contiguous(&astype(x, MlxDtype::Float32, None), None));
            try_eval(&[&pair[0], &pair[1]]).unwrap();
            assert!(
                pair[0]
                    .data_f32()
                    .iter()
                    .zip(pair[1].data_f32())
                    .any(|(a, b)| a != b)
            );
        }
    }
}
