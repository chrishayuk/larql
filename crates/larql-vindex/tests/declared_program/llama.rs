//! Gates A1 to A5 of QLM-VINDEX-003 stage A, in that protocol's words.

use std::collections::BTreeMap;
use std::sync::Arc;

use larql_models::config::PositionPolicy;
use larql_program::kernel::Kernels;
use larql_program::{admit, continuation, Budget, Limits, Machine, ProgramError, Tensor, Value};
use larql_vindex::format::vindex3::encode::encode_system;
use larql_vindex::format::vindex3::fixtures::{
    dense_f32_model, DENSE_HEAD_DIM, DENSE_HIDDEN, DENSE_INTERMEDIATE, DENSE_KV_HEADS,
    DENSE_LAYERS, DENSE_Q_HEADS, DENSE_VOCAB,
};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::decode::DecodeSession;
use larql_vindex::format::vindex3::opplan::exec::kv::RowKvState;
use larql_vindex::format::vindex3::opplan::exec::observe::{
    CarrierWriteRecord, StepEvent, StepObserver, SublayerSite,
};
use larql_vindex::format::vindex3::opplan::exec::operands::{OperandStore, RepresentationSource};
use larql_vindex::format::vindex3::opplan::exec::reference::ReferenceBackend;
use larql_vindex::format::vindex3::opplan::{
    plan_component_ops, ComponentOpPlan, LayerFfn, OperandRef,
};

use crate::llama_program::{llama, Defect, Shape};

const LIMITS: Limits = Limits {
    elements: 1 << 20,
    statements: 10_000,
    depth: 8,
};
const BUDGET: Budget = Budget {
    work_per_step: 1 << 24,
};

pub(crate) struct Model {
    _checkpoint: Option<tempfile::TempDir>,
    _container: tempfile::TempDir,
    pub(crate) component: String,
    pub(crate) plan: ComponentOpPlan,
    pub(crate) store: OperandStore,
}

/// Stage A's model, for comparing ids.
pub(crate) fn model_a() -> Model {
    model()
}

fn model() -> Model {
    let checkpoint = tempfile::tempdir().unwrap();
    dense_f32_model(checkpoint.path());
    let mut m = model_of(checkpoint.path());
    m._checkpoint = Some(checkpoint);
    m
}

/// A checkpoint where it is, encoded by LARQL into a new ordinary container.
pub(crate) fn model_of(checkpoint: &std::path::Path) -> Model {
    let inventory = larql_models::inventory::build_inventory(checkpoint).unwrap();
    let container = tempfile::tempdir().unwrap();
    let component = "target".to_string();
    encode_system(&[(component.clone(), inventory)], container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), &component).unwrap();
    assert!(outcome.closed(), "{:?}", outcome.defects);
    let store = OperandStore::open_for(
        container.path(),
        &inspection,
        None,
        RepresentationSource::Stored,
    )
    .unwrap();
    Model {
        plan: outcome.plan.unwrap(),
        store,
        component,
        _checkpoint: None,
        _container: container,
    }
}

impl Model {
    /// What the program calls each operand, and a check that the plan has
    /// nothing this program leaves out.
    pub(crate) fn operands(&self) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        let mut bind = |name: String, operand: &OperandRef| {
            let data = self.store.load(operand).unwrap();
            out.insert(name, Arc::new(Tensor::f32s(&operand.shape, data).unwrap()));
        };
        let embedding = self.plan.embedding.as_ref().unwrap();
        assert!(embedding.scale.is_none() && embedding.norm.is_none());
        assert!(embedding.position.is_none());
        bind("embedding".into(), &embedding.table);
        let output = self.plan.output.as_ref().unwrap();
        assert!(output.multiplier.is_none() && output.softcapping.is_none());
        bind("head".into(), &output.projection);
        let last = self.plan.final_norm.as_ref().unwrap();
        assert!(last.bias.is_none());
        bind("final.gain".into(), &last.weight);
        for (l, layer) in self.plan.layers.iter().enumerate() {
            assert!(layer.post_attention_norm.is_none() && layer.post_ffn_norm.is_none());
            assert!(layer.layer_scale.is_none());
            for (name, norm) in [
                ("ln_1", layer.pre_attention_norm.as_ref().unwrap()),
                ("ln_2", layer.pre_ffn_norm.as_ref().unwrap()),
            ] {
                assert!(norm.bias.is_none());
                bind(format!("{l}.{name}.gain"), &norm.weight);
            }
            let a = layer.attention.softmax().unwrap();
            assert!(a.q_bias.is_none() && a.k_bias.is_none() && a.v_bias.is_none());
            assert!(a.qk_norm.is_none() && a.output_gate.is_none() && a.query_scale.is_none());
            assert!(a.logit_softcapping.is_none() && a.window.is_none() && !a.v_from_k);
            let Some(LayerFfn::Dense(f)) = &layer.ffn else {
                panic!("a dense FFN")
            };
            assert!(f.up_bias.is_none() && f.down_bias.is_none());
            for (name, weight) in [
                ("q", &a.q),
                ("k", &a.k),
                ("v", &a.v),
                ("o", &a.o),
                ("gate", f.gate.as_ref().unwrap()),
                ("up", &f.up),
                ("down", &f.down),
            ] {
                bind(format!("{l}.{name}.weight"), weight);
            }
        }
        out
    }

    pub(crate) fn shape(&self) -> Shape {
        let first = &self.plan.layers[0];
        let attention = first.attention.softmax().unwrap();
        let PositionPolicy::Rope { theta } = attention.position else {
            panic!("plain rotary positions, got {:?}", attention.position)
        };
        let norm = first.pre_attention_norm.as_ref().unwrap();
        for layer in &self.plan.layers {
            let a = layer.attention.softmax().unwrap();
            assert_eq!(a.position, attention.position);
            assert_eq!(a.score_scale, attention.score_scale);
            for n in [&layer.pre_attention_norm, &layer.pre_ffn_norm] {
                let n = n.as_ref().unwrap();
                assert_eq!((n.eps, n.weight_offset), (norm.eps, norm.weight_offset));
            }
        }
        let last = self.plan.final_norm.as_ref().unwrap();
        assert_eq!(
            (last.eps, last.weight_offset),
            (norm.eps, norm.weight_offset)
        );
        let embedding = self.plan.embedding.as_ref().unwrap();
        let Some(LayerFfn::Dense(ffn)) = &first.ffn else {
            panic!("a dense FFN")
        };
        Shape {
            vocab: embedding.vocab_size,
            width: embedding.table.shape[1],
            layers: self.plan.layers.len(),
            q_heads: attention.num_q_heads,
            kv_heads: attention.num_kv_heads,
            head: attention.head_dim,
            inner: ffn.intermediate_size,
            eps: format!("{:?}", norm.eps),
            gain_offset: format!("{:?}", norm.weight_offset),
            theta: format!("{theta:?}"),
            score_scale: format!("{:?}", attention.score_scale as f32),
        }
    }
}

pub(crate) type Stages = BTreeMap<String, Vec<f32>>;

#[derive(Default)]
struct Watch(Stages);

impl StepObserver for Watch {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, r: CarrierWriteRecord<'_>) {
        assert_eq!(r.layer_scale, None);
        let site = match r.site {
            SublayerSite::Attention => "after_attention",
            SublayerSite::Ffn => "after_layer",
        };
        self.0
            .insert(format!("{}.{site}", r.layer), r.after.to_vec());
    }
}

pub(crate) fn stepped(m: &Model, tokens: &[u32]) -> Vec<Stages> {
    let state = Box::new(RowKvState::default());
    let mut session = DecodeSession::new(&m.plan, &m.store, &ReferenceBackend, state).unwrap();
    tokens
        .iter()
        .map(|&t| {
            let mut watch = Watch::default();
            let step = session.step_observed(t, &mut watch).unwrap();
            watch.0.insert("logits".into(), step.logits.unwrap());
            watch.0
        })
        .collect()
}

pub(crate) fn stages_of(machine: &Machine<'_>, returned: &[Value]) -> Stages {
    let mut stages: Stages = machine
        .observed()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_f32().unwrap().to_vec()))
        .collect();
    stages.insert("logits".into(), returned[0].as_f32().unwrap().to_vec());
    stages
}

fn declared(m: &Model, defect: Defect, tokens: &[u32]) -> Vec<Stages> {
    declared_with(m, defect, tokens, LIMITS, BUDGET)
}

pub(crate) fn declared_with(
    m: &Model,
    defect: Defect,
    tokens: &[u32],
    limits: Limits,
    budget: Budget,
) -> Vec<Stages> {
    let admitted = admit(llama(&m.shape(), defect), limits).unwrap();
    let kernels = Kernels::none();
    let mut machine = Machine::new(&admitted, m.operands(), &kernels, budget).unwrap();
    tokens
        .iter()
        .map(|&t| {
            let returned = machine.feed(Some(t as usize)).unwrap();
            stages_of(&machine, &returned)
        })
        .collect()
}

#[derive(Default, Debug)]
pub(crate) struct Compared {
    pub(crate) values: usize,
    pub(crate) other_bits: usize,
    pub(crate) largest: f32,
}

impl Compared {
    pub(crate) fn add(&mut self, want: &[Stages], got: &[Stages]) {
        assert_eq!(want.len(), got.len());
        for (w, g) in want.iter().zip(got) {
            assert!(w.keys().eq(g.keys()), "{:?} {:?}", w.keys(), g.keys());
            for (x, y) in w.values().flatten().zip(g.values().flatten()) {
                self.values += 1;
                self.other_bits += usize::from(x.to_bits() != y.to_bits());
                self.largest = self.largest.max((x - y).abs());
            }
        }
    }
}

fn tokens(seed: u64, len: usize) -> Vec<u32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 33) % DENSE_VOCAB as u64) as u32
        })
        .collect()
}

const TWELVE: u64 = 20_261_213;
const LONG: u64 = 20_261_214;

#[test]
fn a1_twelve_positions_are_the_reference_bit_for_bit() {
    let m = model();
    let shape = m.shape();
    assert_eq!(
        (
            shape.vocab,
            shape.width,
            shape.layers,
            shape.q_heads,
            shape.kv_heads
        ),
        (
            DENSE_VOCAB,
            DENSE_HIDDEN,
            DENSE_LAYERS,
            DENSE_Q_HEADS,
            DENSE_KV_HEADS
        )
    );
    assert_eq!(
        (shape.head, shape.inner),
        (DENSE_HEAD_DIM, DENSE_INTERMEDIATE)
    );
    let input = tokens(TWELVE, 12);
    let mut c = Compared::default();
    c.add(&stepped(&m, &input), &declared(&m, Defect::None, &input));
    println!("A1 12 positions: {c:?}");
    assert!(c.values > 4_000);
    assert_eq!(c.other_bits, 0, "{c:?}");
}

#[test]
fn a2_positions_zero_and_one_and_a_run_of_two_hundred() {
    let m = model();
    let mut c = Compared::default();
    for input in [tokens(TWELVE, 1), tokens(TWELVE + 1, 2), tokens(LONG, 200)] {
        c.add(&stepped(&m, &input), &declared(&m, Defect::None, &input));
    }
    println!("A2 1, 2 and 200 positions: {c:?}");
    assert_eq!(c.other_bits, 0, "{c:?}");
}

#[test]
fn a3_every_defect_breaks_bit_identity() {
    let m = model();
    let input = tokens(TWELVE, 12);
    let want = stepped(&m, &input);
    let mut unnoticed = Vec::new();
    for defect in [
        Defect::KeysOnlyRotated,
        Defect::NeighbouringPairs,
        Defect::PositionOffByOne,
        Defect::FrequenciesInF32,
        Defect::WrongGroup,
        Defect::MeanSubtracted,
        Defect::GateAndUpExchanged,
        Defect::SineNegated,
    ] {
        let mut c = Compared::default();
        c.add(&want, &declared(&m, defect, &input));
        println!("A3 {defect:?}: {c:?}");
        if c.other_bits == 0 {
            unnoticed.push(defect);
        }
    }
    assert!(unnoticed.is_empty(), "not noticed: {unnoticed:?}");
}

#[test]
fn a4_pow_is_refused_on_integers_and_mixed_types_and_a_non_finite_result_keeps_the_state() {
    let program = |a: &str, b: &str, input: bool| {
        serde_json::json!({
            "program": {
                "regions": { "r": { "dtype": "f64", "shape": [1], "growth": "append",
                                     "init": "empty", "reset": "sequence" } },
                "definitions": {},
                "entries": { "step": {
                    "input": if input { serde_json::json!({ "name": "t", "below": 4 }) } else { serde_json::Value::Null },
                    "body": [
                        { "let": ["kept"], "op": "const", "dtype": "f64", "value": "1" },
                        { "let": ["first"], "op": "reshape", "shape": [1], "in": ["kept"] },
                        { "op": "append", "region": "r", "in": ["first"] },
                        { "let": ["x"], "op": "const", "dtype": a, "value": "10" },
                        { "let": ["y"], "op": "const", "dtype": b, "value": "400" },
                        { "let": ["z"], "op": "pow", "in": ["x", "y"] },
                        { "let": ["row"], "op": "reshape", "shape": [1], "in": ["z"] },
                        { "op": "append", "region": "r", "in": ["row"] },
                        { "let": ["seen"], "op": "read", "region": "r" },
                    ],
                    "returns": ["z", "seen"],
                }},
            },
            "numerics": { "order": "ascending", "authority": "this test", "tolerance": "0", "class": "exact" },
            "operands": {},
            "carried": {},
        })
    };
    let declare = |a, b| serde_json::from_value(program(a, b, true)).unwrap();
    for (a, b) in [("i64", "i64"), ("f64", "f32"), ("i64", "f64")] {
        let refused = admit(declare(a, b), LIMITS).unwrap_err();
        println!("A4 pow({a}, {b}): {refused}");
    }
    // 10^400 is not finite in f64: the row appended before it must not stay
    let admitted = admit(declare("f64", "f64"), LIMITS).unwrap();
    let kernels = Kernels::none();
    let mut machine = Machine::new(&admitted, BTreeMap::new(), &kernels, BUDGET).unwrap();
    let before = machine.state().clone();
    let error = machine.feed(Some(0)).unwrap_err();
    assert!(matches!(error, ProgramError::Step(_)), "{error}");
    assert_eq!(&before, machine.state());
    println!("A4 10^400 in f64: {error}");
}

#[test]
fn a5_resumed_at_position_one_hundred_gives_the_same_bits() {
    let m = model();
    let input = tokens(LONG, 200);
    let whole = declared(&m, Defect::None, &input);
    let admitted = admit(llama(&m.shape(), Defect::None), LIMITS).unwrap();
    let kernels = Kernels::none();
    let mut first = Machine::new(&admitted, m.operands(), &kernels, BUDGET).unwrap();
    for &t in &input[..100] {
        first.feed(Some(t as usize)).unwrap();
    }
    let saved = continuation::save(&first, &m.component);
    drop(first);
    let mut second = Machine::new(&admitted, m.operands(), &kernels, BUDGET).unwrap();
    continuation::load(&mut second, &m.component, &saved).unwrap();
    let rest: Vec<Stages> = input[100..]
        .iter()
        .map(|&t| {
            let returned = second.feed(Some(t as usize)).unwrap();
            stages_of(&second, &returned)
        })
        .collect();
    let mut c = Compared::default();
    c.add(&whole[100..], &rest);
    println!("A5 resumed at 100 of 200: {c:?}");
    assert_eq!(c.other_bits, 0, "{c:?}");
}
