//! What a generator says when a step fails or nothing is left to choose.

use super::*;

const PROMPT: [u32; 2] = [0, 1];
const MAX_NEW: usize = 5;

/// The checked driver over `stub`, on a model that emits no stop token early.
fn run_checked(stub: StubEngine) -> EngineGeneration {
    let weights = make_test_weights();
    let tokenizer = make_test_tokenizer(weights.vocab_size);
    let ffn = WeightFfn { weights: &weights };
    let mut engine = crate::AnyEngine::Kv(Box::new(stub));
    generate_with_engine_checked(
        &mut engine,
        &weights,
        &tokenizer,
        &ffn,
        &PROMPT,
        MAX_NEW,
        |_, _| {},
    )
}

#[test]
fn a_decode_failure_is_returned_with_the_tokens_before_it() {
    let mut stub = fresh_stub();
    stub.fail_decode_after = Some(1);
    let out = run_checked(stub);
    // One token from the prefill, one from the decode that worked.
    assert_eq!(out.tokens.len(), 2);
    let error = out.error.expect("the failure is returned");
    assert!(error.to_string().contains("fail_decode_after"), "{error}");
}

#[test]
fn a_prefill_failure_is_returned_with_no_tokens() {
    let mut stub = fresh_stub();
    stub.fail_prefill = true;
    let out = run_checked(stub);
    assert!(out.tokens.is_empty());
    let error = out.error.expect("the failure is returned");
    assert!(error.to_string().contains("fail_prefill"), "{error}");
}

#[test]
fn a_prefill_failure_from_a_built_hidden_state_is_returned() {
    let weights = make_test_weights();
    let tokenizer = make_test_tokenizer(weights.vocab_size);
    let ffn = WeightFfn { weights: &weights };
    let mut stub = fresh_stub();
    stub.fail_prefill = true;
    let mut engine = crate::AnyEngine::Kv(Box::new(stub));
    let hidden = Array2::<f32>::zeros((PROMPT.len(), weights.hidden_size));
    let out = generate_with_engine_from_hidden_checked(
        &mut engine,
        &weights,
        &tokenizer,
        &ffn,
        &hidden,
        MAX_NEW,
        |_, _| {},
    );
    assert!(out.tokens.is_empty() && out.error.is_some());
}

#[test]
fn a_run_that_finishes_reports_no_error() {
    let out = run_checked(fresh_stub());
    assert!(out.error.is_none());
    assert!(!out.tokens.is_empty());
}

#[test]
fn a_mask_that_forbids_every_token_ends_generation() {
    let weights = make_test_weights();
    let tokenizer = make_test_tokenizer(weights.vocab_size);
    let ffn = WeightFfn { weights: &weights };
    const ALLOWED: u32 = 3;
    let ids = generate_cached_constrained(
        &weights,
        &tokenizer,
        &ffn,
        &PROMPT,
        MAX_NEW,
        |generated, logits| {
            for (id, logit) in logits.iter_mut().enumerate() {
                if !generated.is_empty() || id != ALLOWED as usize {
                    *logit = f32::NEG_INFINITY;
                }
            }
        },
        |_, _| {},
    );
    assert_eq!(ids, [ALLOWED]);
}

/// The generators without room for an error still return what they emitted.
#[test]
fn an_unchecked_generator_keeps_the_tokens_before_the_failure() {
    let weights = make_test_weights();
    let tokenizer = make_test_tokenizer(weights.vocab_size);
    let ffn = WeightFfn { weights: &weights };
    let mut stub = fresh_stub();
    stub.fail_decode_after = Some(1);
    let mut engine = crate::AnyEngine::Kv(Box::new(stub));
    let mut streamed = Vec::new();
    let tokens = generate_with_engine(
        &mut engine,
        &weights,
        &tokenizer,
        &ffn,
        &PROMPT,
        MAX_NEW,
        |id, _| streamed.push(id),
    );
    assert_eq!(tokens.len(), 2);
    assert_eq!(tokens, streamed);
}

/// An all-NaN row used to select token 0.
#[test]
fn logits_that_are_all_nan_choose_nothing() {
    let mut weights = make_test_weights();
    weights.lm_head.fill(f32::NAN);
    let tokenizer = make_test_tokenizer(weights.vocab_size);
    let ffn = WeightFfn { weights: &weights };
    let mut masked = 0;
    let ids = generate_cached_constrained(
        &weights,
        &tokenizer,
        &ffn,
        &PROMPT,
        MAX_NEW,
        |_, _| masked += 1,
        |_, _| {},
    );
    assert!(ids.is_empty(), "{ids:?}");
    assert_eq!(masked, 0, "a mask has nothing to choose between");
}
