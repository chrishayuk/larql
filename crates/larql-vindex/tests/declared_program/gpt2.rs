//! Gates N1 to N6 of QLM-VINDEX-002, in that protocol's words.

use std::collections::BTreeMap;
use std::sync::Arc;

use larql_program::kernel::Kernels;
use larql_program::{admit, Budget, Limits, Machine, ProgramError, Tensor, Value};
use larql_vindex::format::vindex3::encode::encode_system;
use larql_vindex::format::vindex3::fixtures_gpt2::{
    miniature_gpt2, GPT2_EPS, GPT2_HEADS, GPT2_HIDDEN, GPT2_INNER, GPT2_LAYERS, GPT2_POSITIONS,
    GPT2_TOKENS, GPT2_VOCAB,
};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::backend::PlanBackend;
use larql_vindex::format::vindex3::opplan::exec::decode::DecodeSession;
use larql_vindex::format::vindex3::opplan::exec::execute_plan;
use larql_vindex::format::vindex3::opplan::exec::kv::RowKvState;
use larql_vindex::format::vindex3::opplan::exec::observe::{
    CarrierWriteRecord, StepEvent, StepObserver, SublayerSite,
};
use larql_vindex::format::vindex3::opplan::exec::operands::{OperandStore, RepresentationSource};
use larql_vindex::format::vindex3::opplan::exec::production::ProductionBackend;
use larql_vindex::format::vindex3::opplan::exec::reference::ReferenceBackend;
use larql_vindex::format::vindex3::opplan::{
    plan_component_ops, ComponentOpPlan, LayerFfn, OperandRef,
};

use crate::program::{gpt2, Defect, Shape};

const COMPONENT: &str = "target";
const LIMITS: Limits = Limits {
    elements: 1 << 20,
    statements: 10_000,
    depth: 8,
};
const BUDGET: Budget = Budget {
    work_per_step: 1 << 22,
};

/// The encoded container, its ordinary plan and its stored operands.
pub(crate) struct Model {
    _checkpoint: Option<tempfile::TempDir>,
    _container: Option<tempfile::TempDir>,
    pub(crate) plan: ComponentOpPlan,
    pub(crate) store: OperandStore,
}

/// An existing ordinary container, read where it is, from its stored form.
pub(crate) fn model_at(container: &std::path::Path) -> Model {
    let inspection = inspect_container(container, false).unwrap();
    let outcome = plan_component_ops(&inspection, container, COMPONENT).unwrap();
    assert!(outcome.closed(), "{:?}", outcome.defects);
    let store =
        OperandStore::open_for(container, &inspection, None, RepresentationSource::Stored).unwrap();
    Model {
        plan: outcome.plan.unwrap(),
        store,
        _checkpoint: None,
        _container: None,
    }
}

pub(crate) fn model() -> Model {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_gpt2(checkpoint.path());
    let inventory = larql_models::inventory::build_inventory(checkpoint.path()).unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_system(&[(COMPONENT.to_string(), inventory)], container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), COMPONENT).unwrap();
    assert!(outcome.closed(), "{:?}", outcome.defects);
    // the stored representation, explicitly: never a derived pack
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
        _checkpoint: Some(checkpoint),
        _container: Some(container),
    }
}

impl Model {
    /// What the program calls each operand the plan binds.
    pub(crate) fn operands(&self) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        let mut bind = |name: String, operand: &OperandRef| {
            let data = self.store.load(operand).unwrap();
            out.insert(name, Arc::new(Tensor::f32s(&operand.shape, data).unwrap()));
        };
        let embedding = self.plan.embedding.as_ref().unwrap();
        bind("embedding".into(), &embedding.table);
        bind(
            "positions".into(),
            &embedding.position.as_ref().unwrap().table,
        );
        let last = self.plan.final_norm.as_ref().unwrap();
        bind("final.gain".into(), &last.weight);
        bind("final.bias".into(), last.bias.as_ref().unwrap());
        for (l, layer) in self.plan.layers.iter().enumerate() {
            for (name, norm) in [
                ("ln_1", layer.pre_attention_norm.as_ref().unwrap()),
                ("ln_2", layer.pre_ffn_norm.as_ref().unwrap()),
            ] {
                bind(format!("{l}.{name}.gain"), &norm.weight);
                bind(format!("{l}.{name}.bias"), norm.bias.as_ref().unwrap());
            }
            let a = layer.attention.softmax().unwrap();
            let Some(LayerFfn::Dense(f)) = &layer.ffn else {
                panic!("a dense FFN")
            };
            for (name, weight, bias) in [
                ("q", &a.q, &a.q_bias),
                ("k", &a.k, &a.k_bias),
                ("v", &a.v, &a.v_bias),
                ("o", &a.o, &a.o_bias),
                ("up", &f.up, &f.up_bias),
                ("down", &f.down, &f.down_bias),
            ] {
                bind(format!("{l}.{name}.weight"), weight);
                bind(format!("{l}.{name}.bias"), bias.as_ref().unwrap());
            }
        }
        out
    }

    pub(crate) fn shape(&self) -> Shape {
        let attention = self.plan.layers[0].attention.softmax().unwrap();
        Shape {
            vocab: GPT2_VOCAB,
            positions: GPT2_POSITIONS,
            width: GPT2_HIDDEN,
            layers: GPT2_LAYERS,
            heads: GPT2_HEADS,
            inner: GPT2_INNER,
            eps: GPT2_EPS.to_string(),
            score_scale: (attention.score_scale as f32).to_string(),
        }
    }
}

/// Every compared value of one position, by stage.
pub(crate) type Stages = BTreeMap<String, Vec<f32>>;

#[derive(Default)]
pub(crate) struct Watch(pub(crate) Stages);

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

/// Every position, stepped. Stops at the first refusal, which it returns.
pub(crate) fn stepped<B: PlanBackend>(
    m: &Model,
    backend: &B,
    tokens: &[u32],
) -> (Vec<Stages>, Option<String>) {
    let state = Box::new(RowKvState::default());
    let mut session = DecodeSession::new(&m.plan, &m.store, backend, state).unwrap();
    let mut out = Vec::new();
    for &t in tokens {
        let mut watch = Watch::default();
        match session.step_observed(t, &mut watch) {
            Ok(step) => {
                watch.0.insert("logits".into(), step.logits.unwrap());
                out.push(watch.0);
            }
            Err(e) => return (out, Some(e.to_string())),
        }
    }
    (out, None)
}

fn declared(m: &Model, defect: Defect, tokens: &[u32]) -> (Vec<Stages>, Option<ProgramError>) {
    let admitted = admit(gpt2(&m.shape(), defect), LIMITS).unwrap();
    let kernels = Kernels::none();
    let mut machine = Machine::new(&admitted, m.operands(), &kernels, BUDGET).unwrap();
    fed(&mut machine, tokens)
}

/// Each token in turn, stopping at the first refusal, which must leave the
/// state as it was.
pub(crate) fn fed(
    machine: &mut Machine<'_>,
    tokens: &[u32],
) -> (Vec<Stages>, Option<ProgramError>) {
    let mut out = Vec::new();
    for &t in tokens {
        let before = machine.state().clone();
        match machine.feed(Some(t as usize)) {
            Ok(returned) => {
                let mut stages: Stages = machine
                    .observed()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_f32().unwrap().to_vec()))
                    .collect();
                stages.insert("logits".into(), returned[0].as_f32().unwrap().to_vec());
                out.push(stages);
            }
            Err(e) => {
                assert_eq!(&before, machine.state(), "a failed step changed the state");
                return (out, Some(e));
            }
        }
    }
    (out, None)
}

/// Values compared, values with another bit, largest difference.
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

/// The fixture's own tokens, then 20 generated sequences of 1 to 16.
fn inputs() -> Vec<Vec<u32>> {
    let mut seed = 20_261_212u64;
    let mut next = |below: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % below
    };
    let mut all = vec![GPT2_TOKENS.to_vec()];
    for _ in 0..20 {
        let len = 1 + next(GPT2_POSITIONS as u64);
        all.push((0..len).map(|_| next(GPT2_VOCAB as u64) as u32).collect());
    }
    all
}

fn over_inputs(m: &Model, got: impl Fn(&[u32]) -> Vec<Stages>) -> Compared {
    let mut c = Compared::default();
    for tokens in inputs() {
        let (want, refusal) = stepped(m, &ReferenceBackend, &tokens);
        assert_eq!(refusal, None);
        c.add(&want, &got(&tokens));
    }
    c
}

#[test]
fn n1_the_program_is_the_reference_bit_for_bit_at_every_stage() {
    let m = model();
    let c = over_inputs(&m, |t| {
        let (got, refusal) = declared(&m, Defect::None, t);
        assert_eq!(refusal, None);
        got
    });
    println!("N1 declared program against stepped reference: {c:?}");
    assert!(c.values > 10_000);
    assert_eq!(c.other_bits, 0, "{c:?}");
}

#[test]
fn n3_both_refuse_a_position_past_the_table_and_keep_their_state() {
    let m = model();
    let tokens = [1u32; GPT2_POSITIONS + 1];
    let (want, theirs) = stepped(&m, &ReferenceBackend, &tokens);
    let (got, ours) = declared(&m, Defect::None, &tokens);
    assert_eq!((want.len(), got.len()), (GPT2_POSITIONS, GPT2_POSITIONS));
    println!(
        "N3 reference: {}\nN3 program: {}",
        theirs.unwrap(),
        ours.unwrap()
    );
}

#[test]
fn n4_every_defect_breaks_bit_identity() {
    let m = model();
    for defect in [
        Defect::KeyAndValueExchanged,
        Defect::PositionOffByOne,
        Defect::NormBiasDropped,
        Defect::NormInF32,
        Defect::ScoreScaleRemoved,
        Defect::OneSumDescending,
    ] {
        let mut c = Compared::default();
        let (want, _) = stepped(&m, &ReferenceBackend, &GPT2_TOKENS);
        let (got, refusal) = declared(&m, defect, &GPT2_TOKENS);
        assert_eq!(refusal, None);
        c.add(&want, &got);
        println!("N4 {defect:?}: {c:?}");
        assert!(c.other_bits > 0, "{defect:?} was not noticed");
    }
}

#[test]
fn n5_n6_how_far_the_other_executors_are_from_the_stepped_reference() {
    let m = model();
    let production = ProductionBackend::new();
    let c = over_inputs(&m, |t| stepped(&m, &production, t).0);
    println!("N5 production stepped against stepped reference: {c:?}");

    let mut batch = Compared::default();
    for tokens in inputs() {
        let (want, _) = stepped(&m, &ReferenceBackend, &tokens);
        let got = execute_plan(&m.plan, &m.store, &tokens, &ReferenceBackend).unwrap();
        let only = |v: &[f32]| vec![Stages::from([("logits".into(), v.to_vec())])];
        batch.add(
            &only(&want.last().unwrap()["logits"]),
            &only(&got.logits.unwrap()),
        );
    }
    println!("N6 reference in batch against stepped reference, last logits: {batch:?}");
}
