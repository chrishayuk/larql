//! The lowered session against the reference interpreter, on miniatures of
//! the LayerNorm families.
//!
//! The device keeps its matrices in f16, so each checkpoint is first rounded
//! to values f16 holds exactly: both sides then run the same weights and the
//! comparison is of the arithmetic alone.

mod blocks;
mod families;
mod input_position;
mod ops;

use std::path::Path;

use larql_compute_metal::MetalBackend;
use larql_models::quant::half::{decode_f16, encode_f16};

use super::super::LoweredSession;
use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::backend::{WeightFormat, WeightFormats};
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};

const COMPONENT: &str = "target";
/// f32 device arithmetic against the f64 reference, on logits.
const TOLERANCE: f32 = 1e-5;
/// How many tolerances a dropped or substituted op must move the logits.
const VISIBLE: f32 = 10.0;
/// The matmul-against-GEMV bound of `test_lowering_block_rows`, relative.
const MATMUL_PARITY: f64 = 1e-5;
/// KV rows a session is given; every miniature's prompt fits.
const CAPACITY: usize = 24;

/// A miniature, encoded and planned.
struct Miniature {
    plan: ComponentOpPlan,
    store: OperandStore,
    /// The store maps files in here.
    _container: tempfile::TempDir,
}

/// Round every f32 tensor a checkpoint shard stores to its nearest f16
/// values. A stored mask is bytes, and stays as written.
fn round_to_f16(shard: &Path) {
    let mut bytes = std::fs::read(shard).unwrap();
    let (length, rest) = bytes.split_at_mut(8);
    let header = u64::from_le_bytes(length.try_into().unwrap()) as usize;
    let (header, data) = rest.split_at_mut(header);
    let header: serde_json::Value = serde_json::from_slice(header).unwrap();
    for tensor in header.as_object().unwrap().values() {
        if tensor["dtype"] != "F32" {
            continue;
        }
        let at = |end: usize| tensor["data_offsets"][end].as_u64().unwrap() as usize;
        let slots = data[at(0)..at(1)].as_chunks_mut().0;
        let values: Vec<f32> = slots.iter().map(|b| f32::from_le_bytes(*b)).collect();
        for (slot, value) in slots.iter_mut().zip(decode_f16(&encode_f16(&values))) {
            *slot = value.to_le_bytes();
        }
    }
    std::fs::write(shard, bytes).unwrap();
}

fn miniature<M>(write: impl FnOnce(&Path) -> M) -> Miniature {
    let checkpoint = tempfile::tempdir().unwrap();
    write(checkpoint.path());
    for entry in std::fs::read_dir(checkpoint.path()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "safetensors") {
            round_to_f16(&path);
        }
    }
    let inventory = larql_models::inventory::build_inventory(checkpoint.path()).unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_system(&[(COMPONENT.to_string(), inventory)], container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), COMPONENT).unwrap();
    assert!(outcome.closed(), "defects: {:?}", outcome.defects);
    Miniature {
        plan: outcome.plan.unwrap(),
        store: OperandStore::open(container.path(), &inspection).unwrap(),
        _container: container,
    }
}

impl Miniature {
    /// Every position's logits from the reference interpreter under `plan`,
    /// which may be a mutation of this miniature's own.
    fn reference(&self, plan: &ComponentOpPlan, tokens: &[u32]) -> Vec<Vec<f32>> {
        let state = Box::new(RowKvState::default());
        DecodeSession::new(plan, &self.store, &ReferenceBackend, state)
            .unwrap()
            .step_many_logits(tokens)
            .unwrap()
    }

    /// Hand `body` a lowered session of [`CAPACITY`] positions under `plan`.
    fn lowered<T>(
        &self,
        plan: &ComponentOpPlan,
        body: impl FnOnce(&mut LoweredSession<'_>) -> T,
    ) -> T {
        let gpu = MetalBackend::new().expect("a Metal device and its shaders");
        let formats = WeightFormats::uniform(WeightFormat::F16);
        let mut keep = Vec::new();
        let mut session =
            LoweredSession::new(&gpu, plan, &self.store, formats, CAPACITY, &mut keep).unwrap();
        body(&mut session)
    }

    /// Why the lowering will not run this plan.
    fn refused(&self) -> String {
        let gpu = MetalBackend::new().expect("a Metal device and its shaders");
        let formats = WeightFormats::uniform(WeightFormat::F16);
        let mut keep = Vec::new();
        LoweredSession::new(&gpu, &self.plan, &self.store, formats, CAPACITY, &mut keep)
            .err()
            .expect("must be refused")
            .to_string()
    }

    /// Every position's logits, stepped through the lowered session.
    fn stepped(&self, plan: &ComponentOpPlan, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.lowered(plan, |session| step_each(session, tokens))
    }

    /// The declared plan runs as the reference runs it; and so does each
    /// mutated plan, which computes something else. A lowering that ignored
    /// the mutated fact would leave the two apart by more than the tolerance.
    fn assert_reads_every_fact(&self, tokens: &[u32], mutations: &[(&str, Mutate)]) {
        let want = self.reference(&self.plan, tokens);
        assert_close("as declared", &want, &self.stepped(&self.plan, tokens));
        for (fact, mutate) in mutations {
            let mut plan = self.plan.clone();
            mutate(&mut plan);
            let changed = self.reference(&plan, tokens);
            let moved = max_diff(&want, &changed);
            assert!(moved > VISIBLE * TOLERANCE, "{fact} moves only {moved}");
            assert_close(fact, &changed, &self.stepped(&plan, tokens));
        }
    }

    /// Greedy decode through the device gather chain, against the same ids
    /// fed one by one by the host — the same ids and the same logit bits —
    /// and against one verify block: the same ids, and logits within the
    /// bound the block's matmul has always had against the step's GEMV. The
    /// norm, bias and activation kernels are bit-identical between the two,
    /// which `larql-compute-metal` gates on its own.
    fn assert_every_arm_agrees(&self, prompt: &[u32], decoded: usize) {
        self.lowered(&self.plan, |session| {
            let mut ids = vec![session.prefill(prompt).unwrap().unwrap()];
            session.begin_decode();
            for _ in 0..decoded {
                ids.push(session.step(*ids.last().unwrap()).unwrap().unwrap());
            }
            // Drain the look-ahead before reading: it writes the logits.
            let last = session.quiesce();
            let greedy = session.last_logits().unwrap();
            assert!(last.is_some(), "the chain ran a look-ahead");

            session.reset();
            session.prefill(prompt).unwrap();
            let fed = &ids[..=decoded];
            let forced: Vec<_> = fed
                .iter()
                .map(|&id| {
                    let next = session.step(id).unwrap().unwrap();
                    (next, session.last_logits().unwrap())
                })
                .collect();
            let next: Vec<u32> = forced.iter().map(|(id, _)| *id).collect();
            assert_eq!(next[..decoded], ids[1..], "greedy ids");
            assert_eq!(Some(next[decoded]), last, "the look-ahead's id");
            assert_eq!(bits(&greedy), bits(&forced[decoded].1), "greedy bits");

            session.reset();
            session.prefill(prompt).unwrap();
            assert_eq!(session.verify(fed).unwrap(), next, "block ids");
            for (row, (_, want)) in forced.iter().enumerate() {
                let got = session.block_logits(row).unwrap();
                let off = relative_rms(want, &got);
                assert!(off < MATMUL_PARITY, "block row {row} is off by {off:.2e}");
            }
        });
    }
}

type Mutate = fn(&mut ComponentOpPlan);

fn step_each(session: &mut LoweredSession<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
    tokens
        .iter()
        .map(|&token| {
            session.step(token).unwrap();
            session.last_logits().expect("the miniature has a head")
        })
        .collect()
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

fn relative_rms(want: &[f32], got: &[f32]) -> f64 {
    let square = |v: f32| f64::from(v).powi(2);
    let off: f64 = want.iter().zip(got).map(|(a, b)| square(a - b)).sum();
    (off / want.iter().map(|v| square(*v)).sum::<f64>()).sqrt()
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn assert_close(what: &str, want: &[Vec<f32>], got: &[Vec<f32>]) {
    let drift = max_diff(want, got);
    let largest = want.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(
        drift < TOLERANCE,
        "{what} drifts by {drift} on logits of up to {largest}"
    );
}
