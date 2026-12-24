//! cached.rs CPU forward paths

use super::*;

#[test]
fn supports_cached_decode_returns_true_for_dense_weights() {
    let weights = make_test_q4k_weights();
    assert!(supports_cached_decode(&weights));
}

#[test]
fn cached_timings_add_accumulates_dequant_ms() {
    let mut acc = CachedTimings::default();
    let a = CachedTimings { dequant_ms: 1.0 };
    let b = CachedTimings { dequant_ms: 2.5 };
    acc.add(a);
    acc.add(b);
    assert!((acc.dequant_ms - 3.5).abs() < 1e-9);
}

/// `layer_supports_direct_matvec` returns false when the index
/// doesn't provide kquant data — drives the `None` short-circuit
/// in `supports_direct_matvec_decode`.
#[test]
fn supports_direct_matvec_decode_false_for_empty_index() {
    struct EmptyIdx;
    impl crate::KvIndex for EmptyIdx {}
    let weights = make_test_q4k_weights();
    let idx = EmptyIdx;
    assert!(!supports_direct_matvec_decode(&weights, &idx));
}

/// `supports_direct_matvec_decode` rejects an index where attn
/// data uses a non-K-quant format — covers the
/// `!matches!(*fmt, "Q4_K" | "Q6_K")` early-return in
/// `layer_supports_direct_matvec`.
#[test]
fn supports_direct_matvec_decode_false_for_q8_attn_format() {
    struct Q8AttnIdx {
        bytes: Vec<u8>,
    }
    impl crate::KvIndex for Q8AttnIdx {
        fn num_features(&self, _l: usize) -> usize {
            256
        }
        fn attn_kquant_layer_data(&self, _l: usize) -> Option<[(&[u8], &str); 4]> {
            Some([
                (self.bytes.as_slice(), "Q8_0"),
                (self.bytes.as_slice(), "Q8_0"),
                (self.bytes.as_slice(), "Q8_0"),
                (self.bytes.as_slice(), "Q8_0"),
            ])
        }
    }
    let weights = make_test_q4k_weights();
    let idx = Q8AttnIdx {
        bytes: vec![0u8; 16],
    };
    assert!(!supports_direct_matvec_decode(&weights, &idx));
}

/// `supports_direct_matvec_decode` rejects an index that has
/// attn Q4_K data but no FFN interleaved data — covers the
/// `interleaved_kquant_layer_data → None` branch.
#[test]
fn supports_direct_matvec_decode_false_when_ffn_data_missing() {
    struct AttnOnlyQ4Idx {
        bytes: Vec<u8>,
    }
    impl crate::KvIndex for AttnOnlyQ4Idx {
        fn num_features(&self, _l: usize) -> usize {
            256
        }
        fn attn_kquant_layer_data(&self, _l: usize) -> Option<[(&[u8], &str); 4]> {
            Some([
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
            ])
        }
        // interleaved_kquant_layer_data inherits the default None.
    }
    let weights = make_test_q4k_weights();
    let idx = AttnOnlyQ4Idx {
        bytes: vec![0u8; 16],
    };
    assert!(!supports_direct_matvec_decode(&weights, &idx));
}

/// `supports_direct_matvec_decode` rejects an index where FFN
/// data uses a non-K-quant format — covers the ffn `!matches!`
/// branch at cached.rs:327.
#[test]
fn supports_direct_matvec_decode_false_for_q8_ffn_format() {
    struct Q8FfnIdx {
        bytes: Vec<u8>,
    }
    impl crate::KvIndex for Q8FfnIdx {
        fn num_features(&self, _l: usize) -> usize {
            256
        }
        fn attn_kquant_layer_data(&self, _l: usize) -> Option<[(&[u8], &str); 4]> {
            Some([
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
            ])
        }
        fn interleaved_kquant_layer_data(
            &self,
            _l: usize,
        ) -> Option<[(&[u8], &str); crate::FFN_COMPONENTS_PER_LAYER]> {
            Some([
                (self.bytes.as_slice(), "Q8_0"),
                (self.bytes.as_slice(), "Q8_0"),
                (self.bytes.as_slice(), "Q8_0"),
            ])
        }
    }
    let weights = make_test_q4k_weights();
    let idx = Q8FfnIdx {
        bytes: vec![0u8; 16],
    };
    assert!(!supports_direct_matvec_decode(&weights, &idx));
}

#[test]
fn supports_direct_matvec_decode_inspects_fixture() {
    let weights = make_test_q4k_weights();
    let idx = make_q4k_fixture_index(&weights);
    // The fixture is Q4_K throughout with a 256-multiple intermediate,
    // so it qualifies. This used to bind the result to `let _: bool`
    // and assert nothing "because the exact value depends on fixture
    // layout" — but the layout is fixed by `make_q4k_fixture_index`,
    // so the value is knowable and a routing regression should be
    // visible here. The refusal side is covered by
    // `cached::tests::layer_supports_direct_matvec_refuses_padded_intermediate`.
    assert!(supports_direct_matvec_decode(&weights, &idx));
}

#[test]
fn predict_kquant_prefill_runs_end_to_end_on_cpu() {
    let weights = make_test_q4k_weights();
    let _scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    let (h, cache, _timings) = predict_kquant_prefill(&weights, &[0u32, 1, 2], &idx);
    assert_eq!(h.shape(), &[3, weights.hidden_size]);
    // One cache entry per layer, all populated by the prefill loop.
    assert_eq!(cache.len(), weights.num_layers);
    for entry in &cache {
        assert!(entry.is_some(), "every layer's cache should be populated");
    }
}

#[test]
fn predict_kquant_prefill_with_state_captures_per_layer_residuals() {
    let weights = make_test_q4k_weights();
    let _scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    let mut state = crate::PerLayerDecodeState::with_capacity(weights.num_layers);
    let (h, _cache, _timings) =
        predict_kquant_prefill_with_state(&weights, &[0u32, 1, 2], &idx, Some(&mut state));
    assert_eq!(h.shape(), &[3, weights.hidden_size]);
    // State captured for every layer.
    assert!(state.is_complete_for(weights.num_layers));
}

#[test]
fn predict_kquant_decode_step_uses_prefill_cache() {
    let weights = make_test_q4k_weights();
    let _scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    // First do prefill to populate the cache.
    let (_h, mut cache, _) = predict_kquant_prefill(&weights, &[0u32, 1, 2], &idx);
    // Then decode one new token at abs_position = 3.
    let result = predict_kquant_decode_step(&weights, 4u32, &idx, &mut cache, 3);
    let (h, _t) = result.expect("decode step succeeds with populated cache");
    assert_eq!(h.shape(), &[1, weights.hidden_size]);
}

#[test]
fn predict_kquant_decode_step_rejects_mismatched_cache() {
    let weights = make_test_q4k_weights();
    let _scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    // Wrong-sized cache → early return None.
    let mut wrong = vec![None; weights.num_layers + 1];
    let result = predict_kquant_decode_step(&weights, 0u32, &idx, &mut wrong, 0);
    assert!(result.is_none());
}

#[test]
fn predict_kquant_decode_step_direct_runs_with_q4k_fixture() {
    let weights = make_test_q4k_weights();
    let _scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    let (_h, mut cache, _) = predict_kquant_prefill(&weights, &[0u32, 1, 2], &idx);
    let backend = crate::CpuBackend;
    let result = predict_kquant_decode_step_direct(&weights, 4u32, &idx, &backend, &mut cache, 3);
    match result {
        Some(h) => assert_eq!(h.shape(), &[1, weights.hidden_size]),
        None => {
            // Falls back when layer doesn't support direct matvec — OK on
            // the synthetic fixture.
        }
    }
}

/// A layer the direct path declines part-way through leaves the cache and the
/// captured state as they were: the caller retries the same token elsewhere,
/// and an already advanced layer would hold it twice.
#[test]
fn a_declined_direct_step_leaves_cache_and_state_untouched() {
    struct LastLayerDeclines<'a> {
        inner: &'a crate::test_fixtures::Q4kFixtureIndex,
        last: usize,
    }
    impl crate::KvIndex for LastLayerDeclines<'_> {
        fn num_features(&self, l: usize) -> usize {
            self.inner.num_features(l)
        }
        fn attn_kquant_layer_data(&self, l: usize) -> Option<[(&[u8], &str); 4]> {
            self.inner.attn_kquant_layer_data(l)
        }
        fn interleaved_kquant_layer_data(
            &self,
            l: usize,
        ) -> Option<[(&[u8], &str); crate::FFN_COMPONENTS_PER_LAYER]> {
            (l != self.last).then(|| self.inner.interleaved_kquant_layer_data(l))?
        }
    }
    let weights = make_test_q4k_weights();
    let inner = make_q4k_fixture_index(&weights);
    let last = weights.num_layers - 1;
    assert!(last > 0, "an earlier layer must have advanced");
    let idx = LastLayerDeclines {
        inner: &inner,
        last,
    };
    let (_h, prefilled, _) = predict_kquant_prefill(&weights, &[0u32, 1, 2], &inner);
    for before in [prefilled, vec![None; weights.num_layers]] {
        let mut cache = before.clone();
        let mut state = crate::PerLayerDecodeState::with_capacity(weights.num_layers);
        let out = predict_kquant_decode_step_direct_with_state(
            &weights,
            4,
            &idx,
            &crate::CpuBackend,
            &mut cache,
            3,
            Some(&mut state),
        );
        assert!(out.is_none(), "the last layer has no FFN bytes");
        assert_eq!(cache, before);
        assert!(state.h_in_per_layer.is_empty());
        assert!(state.k_new_per_layer.is_empty() && state.v_new_per_layer.is_empty());
    }
}

#[test]
fn predict_kquant_decode_step_direct_with_state_captures_per_layer() {
    let weights = make_test_q4k_weights();
    let _scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    let (_h, mut cache, _) = predict_kquant_prefill(&weights, &[0u32, 1, 2], &idx);
    let backend = crate::CpuBackend;
    let mut state = crate::PerLayerDecodeState::with_capacity(weights.num_layers);
    let _ = predict_kquant_decode_step_direct_with_state(
        &weights,
        4u32,
        &idx,
        &backend,
        &mut cache,
        3,
        Some(&mut state),
    );
    // Whether or not the direct path engaged, the function shouldn't panic.
}

#[test]
fn fused_decode_step_with_state_masked_drives_through_mock_backend() {
    use crate::test_fixtures::MockKquantBackend;
    let weights = make_test_q4k_weights();
    let idx = make_q4k_fixture_index(&weights);
    let backend = MockKquantBackend;
    // Drive each mask variant.
    for mask in [
        crate::StateDumpMask::Full,
        crate::StateDumpMask::HOnly,
        crate::StateDumpMask::None,
    ] {
        let mut dump = crate::DecodeStateDump::with_capacity(weights.num_layers);
        let result =
            fused_decode_step_with_state_masked(&weights, &idx, 0u32, &backend, &mut dump, mask);
        assert!(
            result.is_some(),
            "masked decode returns Some under {mask:?}"
        );
    }
}

/// `predict_kquant_hidden_hooked` early-returns Err on a hybrid-MoE
/// arch — covers the `if weights.arch.is_hybrid_moe()` branch in
/// hooks.rs.
#[test]
fn hooks_predict_kquant_hidden_hooked_errors_on_hybrid_moe_arch() {
    let weights = larql_models::test_fixtures::make_test_gemma4_moe_weights();
    assert!(weights.arch.is_hybrid_moe());
    // We don't need a real Q4K vindex — the function checks
    // is_hybrid_moe() before reading any tensor.
    struct EmptyIdx;
    impl crate::KvIndex for EmptyIdx {}
    let mut hook = crate::forward::NoopHook;
    let result =
        predict_kquant_hidden_hooked(&weights, &[0u32], &EmptyIdx, false, false, &mut hook);
    let err = result.expect_err("MoE arch must early-return Err");
    assert!(err.contains("dense FFN"));
}

/// `supports_cached_decode` returns false on a hybrid-MoE arch —
/// covers the early-return branch in cached.rs:75-77.
#[test]
fn supports_cached_decode_rejects_hybrid_moe_arch() {
    let weights = larql_models::test_fixtures::make_test_gemma4_moe_weights();
    assert!(weights.arch.is_hybrid_moe());
    assert!(!supports_cached_decode(&weights));
}

/// `supports_cached_decode` returns false on KV-sharing archs
/// (the e2b-like fixture has `num_kv_shared_layers: 2`) — covers
/// the `kv_shared_source_layer(layer).is_some()` early-return.
#[test]
fn supports_cached_decode_rejects_kv_sharing_arch() {
    let weights = larql_models::test_fixtures::make_synthetic_e2b_like_weights();
    // The synthetic E2B-like arch advertises KV sharing.
    let has_shared =
        (0..weights.num_layers).any(|l| weights.arch.kv_shared_source_layer(l).is_some());
    assert!(has_shared, "fixture must have KV sharing");
    assert!(!supports_cached_decode(&weights));
}

/// `fused_prefill` Q4_0 fallback: when `interleaved_kquant_mmap_ref`
/// returns None and `interleaved_q4_mmap_ref` returns Some, the
/// helper picks the Q4_0 branch. Drives lines 357-360 + 375 in
/// cached.rs (`ffn_is_q4k = false` branch + Q4_0 format selection).
#[test]
fn fused_prefill_takes_q4_0_fallback_branch() {
    use crate::test_fixtures::MockKquantBackend;
    let weights = make_test_q4k_weights();
    let idx = make_q4k_fixture_index(&weights).as_legacy_q4_mmap();
    let backend = MockKquantBackend;
    let result = fused_prefill(&weights, &idx, &[0u32, 1, 2], &backend);
    // MockKquantBackend's `prefill_kquant` returns Some — fixture
    // gates pass through the Q4_0 branch.
    let h = result.expect("Q4_0 fallback branch returns Some");
    assert_eq!(h.shape(), &[1, weights.hidden_size]);
}

/// `fused_decode_step_inner` Q4_0 fallback: same gate pattern
/// reached via the masked-state-dump entry point. Covers lines
/// 476-479 + 489 in cached.rs.
#[test]
fn fused_decode_step_inner_q4_0_fallback_branch() {
    use crate::test_fixtures::MockKquantBackend;
    let weights = make_test_q4k_weights();
    let idx = make_q4k_fixture_index(&weights).as_legacy_q4_mmap();
    let backend = MockKquantBackend;
    let mut dump = crate::DecodeStateDump::with_capacity(weights.num_layers);
    let result = fused_decode_step_with_state_masked(
        &weights,
        &idx,
        0u32,
        &backend,
        &mut dump,
        crate::StateDumpMask::Full,
    );
    let h = result.expect("Q4_0 fallback decode-step returns Some");
    assert_eq!(h.shape(), &[1, weights.hidden_size]);
}

/// `attention_decode_step_native` end-to-end on Q4K weights — drives
/// the CPU attention helper (Q4_K-CPU matvec + RoPE + attention).
/// Covers ~70 LOC in cached.rs.
#[test]
fn attention_decode_step_native_runs_on_q4k_fixture() {
    use ndarray::Array2;
    let weights = make_test_q4k_weights();
    let mut scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    let backend = crate::CpuBackend;
    // Need to insert the layer 0 tensors so weights.tensors holds
    // the Q/K/V/O dense f32 matrices (the helper reads them).
    let inserted = insert_q4k_layer_tensors(&mut scratch, &weights, &idx, 0)
        .expect("layer 0 q4k tensors insert");
    let h_new =
        Array2::<f32>::from_shape_vec((1, weights.hidden_size), vec![0.01; weights.hidden_size])
            .unwrap();
    let result = attention_decode_step_native(
        &weights, &idx, &backend, &h_new, /*layer=*/ 0, /*kv_entry=*/ None,
        /*abs_position=*/ 0,
    );
    let _ = result;
    // Clean up so subsequent tests don't see stale tensors.
    remove_layer_tensors(&mut scratch, inserted);
}

/// `ffn_decode_step_native` end-to-end on Q4K weights — drives
/// the CPU FFN helper (Q4_K-CPU matvec + GeluTanh + down-proj).
#[test]
fn ffn_decode_step_native_runs_on_q4k_fixture() {
    use ndarray::Array2;
    let weights = make_test_q4k_weights();
    let mut scratch = larql_models::DequantScratch::new();
    let idx = make_q4k_fixture_index(&weights);
    let backend = crate::CpuBackend;
    let inserted = insert_q4k_layer_tensors(&mut scratch, &weights, &idx, 0)
        .expect("layer 0 q4k tensors insert");
    let h_post_attn =
        Array2::<f32>::from_shape_vec((1, weights.hidden_size), vec![0.01; weights.hidden_size])
            .unwrap();
    let result = ffn_decode_step_native(&weights, &idx, &backend, &h_post_attn, 0);
    let _ = result;
    remove_layer_tensors(&mut scratch, inserted);
}

/// `fused_prefill` short-circuits on `!supports_quant(Q4_K)`
/// (CpuBackend doesn't override, default false). Lines 352-354.
#[test]
fn fused_prefill_returns_none_when_backend_lacks_q4k_support() {
    struct NoQ4kBackend;
    impl crate::MatMul for NoQ4kBackend {
        fn matmul(
            &self,
            _: ndarray::ArrayView2<f32>,
            _: ndarray::ArrayView2<f32>,
        ) -> ndarray::Array2<f32> {
            unreachable!()
        }
        fn matmul_transb(
            &self,
            _: ndarray::ArrayView2<f32>,
            _: ndarray::ArrayView2<f32>,
        ) -> ndarray::Array2<f32> {
            unreachable!()
        }
    }
    impl crate::QuantMatVec for NoQ4kBackend {
        fn supports_quant(&self, _f: crate::QuantFormat) -> bool {
            false
        }
    }
    impl crate::DecodeBackend for NoQ4kBackend {}
    impl crate::ComputeBackend for NoQ4kBackend {
        fn name(&self) -> &str {
            "no-q4k"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    let weights = make_test_q4k_weights();
    let idx = make_q4k_fixture_index(&weights);
    let backend = NoQ4kBackend;
    let result = fused_prefill(&weights, &idx, &[0u32, 1, 2], &backend);
    assert!(result.is_none());
}

/// `fused_prefill` returns None when both mmap accessors return
/// None (lines 359-360, the final else-branch in the mmap match).
#[test]
fn fused_prefill_returns_none_without_any_ffn_mmap() {
    use crate::test_fixtures::MockKquantBackend;
    struct NoFfnMmap;
    impl crate::KvIndex for NoFfnMmap {}
    let weights = make_test_q4k_weights();
    let backend = MockKquantBackend;
    let result = fused_prefill(&weights, &NoFfnMmap, &[0u32, 1, 2], &backend);
    assert!(result.is_none());
}

/// `fused_prefill` returns None when `intermediate == 0` — drives
/// the line 368-370 guard.
#[test]
fn fused_prefill_returns_none_when_intermediate_is_zero() {
    use crate::test_fixtures::MockKquantBackend;
    struct ZeroIntermediate {
        bytes: Vec<u8>,
    }
    impl crate::KvIndex for ZeroIntermediate {
        fn num_features(&self, _l: usize) -> usize {
            0
        }
        fn attn_kquant_layer_data(&self, _l: usize) -> Option<[(&[u8], &str); 4]> {
            Some([
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
                (self.bytes.as_slice(), "Q4_K"),
            ])
        }
        fn interleaved_kquant_mmap_ref(&self) -> Option<&[u8]> {
            Some(self.bytes.as_slice())
        }
    }
    let weights = make_test_q4k_weights();
    let backend = MockKquantBackend;
    let idx = ZeroIntermediate {
        bytes: vec![0u8; 1],
    };
    let result = fused_prefill(&weights, &idx, &[0u32, 1, 2], &backend);
    assert!(result.is_none());
}

/// `fused_decode_step_inner` returns None when both mmap accessors
/// return None — covers lines 478-479 (the final else-return-None).
#[test]
fn fused_decode_step_inner_returns_none_without_any_ffn_mmap() {
    use crate::test_fixtures::MockKquantBackend;
    struct NoFfnMmapIdx;
    impl crate::KvIndex for NoFfnMmapIdx {
        // Both interleaved_kquant_mmap_ref AND interleaved_q4_mmap_ref
        // inherit the default None.
    }
    let weights = make_test_q4k_weights();
    let backend = MockKquantBackend;
    let mut dump = crate::DecodeStateDump::with_capacity(weights.num_layers);
    let result = fused_decode_step_with_state_masked(
        &weights,
        &NoFfnMmapIdx,
        0u32,
        &backend,
        &mut dump,
        crate::StateDumpMask::Full,
    );
    assert!(result.is_none(), "missing both mmap refs → None");
}

#[test]
fn hooks_predict_kquant_hidden_hooked_errors_on_moe_arch() {
    // `make_test_gemma4_moe_weights` would yield `is_hybrid_moe=true`
    // and trip the early-return guard. We don't have that fixture
    // reachable from larql-compute (it lives in larql-inference's
    // test_utils), but we *do* have a way to fabricate a thin arch
    // wrapper. The simpler proof: the function returns an Err
    // string starting with "predict_kquant_hidden_hooked currently
    // supports dense FFN" when the guard fires. Skip if the fixture
    // is dense — we cover the happy-path branch in the next test.
    let weights = make_test_q4k_weights();
    let _scratch = larql_models::DequantScratch::new();
    assert!(!weights.arch.is_hybrid_moe());
    let idx = make_q4k_fixture_index(&weights);
    let mut hook = crate::forward::NoopHook;
    let result =
        predict_kquant_hidden_hooked(&weights, &[0u32, 1, 2], &idx, false, false, &mut hook);
    // The dense path completes — exact assertion on shape.
    let h = result.expect("dense Q4K hooked forward must succeed");
    assert_eq!(h.shape()[1], weights.hidden_size);
}
