//! Operator-resume qualification on the golden plan: one position resumed
//! from the carrier entering a layer above the first, with a query head's
//! mixed value substituted at that layer.
//!
//! The identity case must be the plain run bit for bit, a foreign head
//! value must move the output, and what the seam cannot express must
//! refuse before the position advances. The golden plan has two layers, so
//! the resume layer is its second; a real model's deeper resume is an
//! in-run identity gate, not this test's claim.
use super::decode::fixture;
use crate::format::vindex3::fixtures::{G_LAYERS, G_Q_HEADS, G_TOKENS};
use crate::format::vindex3::opplan::exec::{
    backend::PlanBackend,
    decode::DecodeSession,
    intervene::InterventionPlan,
    intervene_heads::{HeadAddress, HeadCapture, HeadIntervention, HeadInterventionPlan},
    kv::RowKvState,
    observe::{
        AttentionHeadRecord, CarrierWriteRecord, NoopObserver, StepEvent, StepObserver,
        SublayerSite,
    },
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
    reference::ReferenceBackend,
};
use crate::format::vindex3::opplan::ComponentOpPlan;

/// The layer the position is resumed at.
const RESUME: usize = G_LAYERS - 1;
/// The query head whose value is substituted.
const HEAD: usize = 1;

/// The carrier entering `RESUME`, the final carrier, and every head's mixed
/// value at `RESUME`, all at the observed position.
struct Tap {
    entering: Vec<f32>,
    last: Vec<f32>,
    heads: HeadCapture,
}

impl Tap {
    fn at(position: usize) -> Self {
        Self {
            entering: Vec::new(),
            last: Vec::new(),
            heads: HeadCapture::at((0..G_Q_HEADS).map(|h| (RESUME, h, position))),
        }
    }
}

impl StepObserver for Tap {
    fn event(&mut self, _: StepEvent) {}
    fn wants_attention_heads(&self) -> bool {
        true
    }
    fn attention_head(&mut self, layer: usize, record: AttentionHeadRecord<'_>) {
        self.heads.observe(layer, &record);
    }
    fn carrier_write(&mut self, r: CarrierWriteRecord<'_>) {
        self.last = r.after.to_vec();
        if let Some(scale) = r.layer_scale {
            for v in &mut self.last {
                *v *= scale;
            }
        }
        if r.layer + 1 == RESUME && r.site == SublayerSite::Ffn {
            self.entering = self.last.clone();
        }
    }
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// What a plain run leaves at the final prompt position.
struct Natural {
    prefix: RowKvState,
    position: usize,
    tap: Tap,
    logits: Vec<f32>,
}

fn natural<B: PlanBackend>(
    plan: &ComponentOpPlan,
    full: &PreparedOperands,
    backend: &B,
) -> Natural {
    let mut prefix = RowKvState::default();
    {
        let mut session = DecodeSession::over_prepared(plan, full, backend, &mut prefix).unwrap();
        for &t in &G_TOKENS[..G_TOKENS.len() - 1] {
            session.step_observed(t, &mut NoopObserver).unwrap();
        }
    }
    let mut state = prefix.clone();
    let mut session = DecodeSession::over_prepared(plan, full, backend, &mut state).unwrap();
    let position = session.position();
    let mut tap = Tap::at(position);
    let logits = session
        .step_observed(*G_TOKENS.last().unwrap(), &mut tap)
        .unwrap()
        .logits
        .unwrap();
    assert_eq!(tap.entering.len(), full.hidden());
    assert_eq!(tap.heads.captured(), G_Q_HEADS);
    Natural {
        prefix,
        position,
        tap,
        logits,
    }
}

fn operands<B: PlanBackend>(
    plan: &ComponentOpPlan,
    store: &OperandStore,
    backend: &B,
) -> (PreparedOperands, PreparedOperands) {
    let full = PreparedOperands::load(plan, store, backend, ExecutionSlice::Full).unwrap();
    let tail = PreparedOperands::load(
        plan,
        store,
        backend,
        ExecutionSlice::LayerRange {
            start: RESUME,
            end: plan.layers.len(),
        },
    )
    .unwrap();
    (full, tail)
}

/// Resume the final position from `carrier` under `heads`; the logits and
/// how many head interventions fired.
fn resume<B: PlanBackend>(
    plan: &ComponentOpPlan,
    full: &PreparedOperands,
    tail: &PreparedOperands,
    backend: &B,
    prefix: &RowKvState,
    carrier: &[f32],
    heads: &HeadInterventionPlan,
) -> (Vec<f32>, usize) {
    let mut state = prefix.clone();
    let mut session = DecodeSession::over_prepared(plan, tail, backend, &mut state).unwrap();
    let mut last = Tap::at(session.position());
    let out = session
        .step_from_carrier_intervened(carrier, &mut last, &InterventionPlan::none(), heads)
        .unwrap();
    assert!(
        out.logits.is_none(),
        "a layer-range image has no vocabulary exit"
    );
    let logits = full.head_logits(backend, &last.last).unwrap().unwrap();
    (logits, out.head_firings.len())
}

macro_rules! on_both_backends {
    (|$backend:ident| $body:block) => {{
        {
            let $backend: &ReferenceBackend = &ReferenceBackend::new();
            $body
        }
        {
            let $backend: &ProductionBackend = &ProductionBackend::new();
            $body
        }
    }};
}

// The golden plan can host the qualification: a layer above the first to
// resume at, and the substituted head among its query heads.
const _: () = assert!(RESUME >= 1);
const _: () = assert!(HEAD < G_Q_HEADS);

#[test]
fn resuming_with_a_heads_own_value_replaced_is_the_plain_run_bit_for_bit() {
    let (_dir, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (full, tail) = operands(&plan, &store, backend);
        let run = natural(&plan, &full, backend);

        // The resume alone, with nothing substituted.
        let (plain, fired) = resume(
            &plan,
            &full,
            &tail,
            backend,
            &run.prefix,
            &run.tap.entering,
            &HeadInterventionPlan::none(),
        );
        assert_eq!(fired, 0);
        assert!(
            bits_equal(&plain, &run.logits),
            "resume is not the plain run"
        );

        // Every head in turn, replaced by its own captured value.
        for head in 0..G_Q_HEADS {
            let own = run
                .tap
                .heads
                .intervention(
                    "run-A",
                    (RESUME, head, run.position),
                    HeadAddress::new(RESUME, head, [run.position]).unwrap(),
                )
                .unwrap();
            let heads = HeadInterventionPlan::none().with(own).unwrap();
            let (logits, fired) = resume(
                &plan,
                &full,
                &tail,
                backend,
                &run.prefix,
                &run.tap.entering,
                &heads,
            );
            assert_eq!(fired, 1, "the identity substitution fires exactly once");
            assert!(
                bits_equal(&logits, &run.logits),
                "identity substitution at head {head} moved the output"
            );
        }
    });
}

#[test]
fn a_foreign_or_zeroed_head_value_at_the_resume_layer_moves_the_output() {
    let (_dir, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (full, tail) = operands(&plan, &store, backend);
        let run = natural(&plan, &full, backend);
        let address = || HeadAddress::new(RESUME, HEAD, [run.position]).unwrap();

        let zeroed = HeadInterventionPlan::none()
            .with(HeadIntervention::zero(address()))
            .unwrap();
        let (logits, fired) = resume(
            &plan,
            &full,
            &tail,
            backend,
            &run.prefix,
            &run.tap.entering,
            &zeroed,
        );
        assert_eq!(fired, 1);
        assert!(
            !bits_equal(&logits, &run.logits),
            "zeroing a head changed nothing"
        );

        // Another head's value, substituted into this head's slot.
        let other = (HEAD + 1) % G_Q_HEADS;
        let foreign = run
            .tap
            .heads
            .intervention("run-A", (RESUME, other, run.position), address())
            .unwrap();
        let (logits, fired) = resume(
            &plan,
            &full,
            &tail,
            backend,
            &run.prefix,
            &run.tap.entering,
            &HeadInterventionPlan::none().with(foreign).unwrap(),
        );
        assert_eq!(fired, 1);
        assert!(
            !bits_equal(&logits, &run.logits),
            "a foreign head value changed nothing"
        );
    });
}

#[test]
fn a_different_entering_carrier_moves_the_output() {
    let (_dir, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (full, tail) = operands(&plan, &store, backend);
        let run = natural(&plan, &full, backend);
        let mut shifted = run.tap.entering.clone();
        shifted[0] += 1.0;
        let (logits, _) = resume(
            &plan,
            &full,
            &tail,
            backend,
            &run.prefix,
            &shifted,
            &HeadInterventionPlan::none(),
        );
        assert!(!bits_equal(&logits, &run.logits));
    });
}

#[test]
fn what_the_seam_cannot_express_refuses_before_the_position_advances() {
    let (_dir, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (full, tail) = operands(&plan, &store, backend);
        let run = natural(&plan, &full, backend);
        let none = InterventionPlan::none();
        let no_heads = HeadInterventionPlan::none();

        let mut state = run.prefix.clone();
        let mut session = DecodeSession::over_prepared(&plan, &tail, backend, &mut state).unwrap();
        let position = session.position();
        let mut refuse = |carrier: &[f32], heads: &HeadInterventionPlan, what: &str| {
            let result =
                session.step_from_carrier_intervened(carrier, &mut NoopObserver, &none, heads);
            assert!(result.is_err(), "{what} was admitted");
            assert_eq!(session.position(), position, "{what} advanced the position");
        };

        // A head below the resumed range: that layer does not execute here.
        let below = HeadInterventionPlan::none()
            .with(HeadIntervention::zero(
                HeadAddress::new(RESUME - 1, HEAD, [position]).unwrap(),
            ))
            .unwrap();
        refuse(&run.tap.entering, &below, "a head below the resumed range");

        // A head the layer does not have.
        let missing = HeadInterventionPlan::none()
            .with(HeadIntervention::zero(
                HeadAddress::new(RESUME, G_Q_HEADS, [position]).unwrap(),
            ))
            .unwrap();
        refuse(
            &run.tap.entering,
            &missing,
            "a head past the layer's query heads",
        );

        // A carrier of the wrong width, and a non-finite one.
        refuse(&run.tap.entering[1..], &no_heads, "a short carrier");
        let mut poisoned = run.tap.entering.clone();
        poisoned[0] = f32::INFINITY;
        refuse(&poisoned, &no_heads, "a non-finite carrier");

        // A head value of the wrong width is refused when it is declared.
        let vector = run
            .tap
            .heads
            .get(RESUME, HEAD, run.position)
            .unwrap()
            .to_vec();
        let provenance =
            crate::format::vindex3::opplan::exec::intervene::VectorProvenance::Literal {
                sha256: crate::format::vindex3::opplan::exec::intervene::vector_sha256(
                    &vector[1..],
                ),
            };
        let short = HeadIntervention::replace(
            HeadAddress::new(RESUME, HEAD, [position]).unwrap(),
            vector[1..].to_vec(),
            provenance,
        )
        .and_then(|i| HeadInterventionPlan::none().with(i));
        match short {
            Err(_) => {}
            Ok(heads) => refuse(&run.tap.entering, &heads, "a short head value"),
        }

        // Carrier entry is a layer-range entry: a full image refuses it.
        let mut state = run.prefix.clone();
        let mut whole = DecodeSession::over_prepared(&plan, &full, backend, &mut state).unwrap();
        let position = whole.position();
        assert!(whole
            .step_from_carrier_intervened(&run.tap.entering, &mut NoopObserver, &none, &no_heads)
            .is_err());
        assert_eq!(whole.position(), position);
    });
}
