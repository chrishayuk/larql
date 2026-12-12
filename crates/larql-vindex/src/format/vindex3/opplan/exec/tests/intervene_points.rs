//! Site interventions at the input and write points, on the golden plan:
//! the no-op law at a write, a zeroed write as the carrier it leaves, a
//! routed input read exactly as the routed point, firings that name their
//! point, a declaration hash that names points while leaving an output
//! address's hash as it was, and every route admission refuses.

use std::collections::BTreeMap;

use super::decode::fixture;
use super::golden::{G_HIDDEN, G_LAYERS, G_TOKENS};
use crate::format::vindex3::opplan::exec::backend::PlanBackend;
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::intervene::{
    vector_sha256, Address, Firing, Intervention, InterventionKind, InterventionPlan,
    VectorProvenance,
};
use crate::format::vindex3::opplan::exec::intervene_expr::{Basis, Expr, Vector};
use crate::format::vindex3::opplan::exec::intervene_heads::HeadInterventionPlan;
use crate::format::vindex3::opplan::exec::intervene_points::{Point, PointAddress};
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::observe::{
    CarrierWriteRecord, StepEvent, StepObserver, SublayerSite,
};
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::ComponentOpPlan;

type Key = (usize, SublayerSite, usize);

/// The position this file intervenes at.
const P: usize = 3;

/// Every write's `delta` and `after`, keyed by address.
#[derive(Default)]
struct Writes {
    delta: BTreeMap<Key, Vec<f32>>,
    after: BTreeMap<Key, Vec<f32>>,
}

impl StepObserver for Writes {
    fn event(&mut self, _event: StepEvent) {}

    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        let key = (record.layer, record.site, record.position);
        self.delta.insert(key, record.delta.to_vec());
        self.after.insert(key, record.after.to_vec());
    }
}

fn run<B: PlanBackend>(
    plan: &ComponentOpPlan,
    store: &OperandStore,
    backend: &B,
    interventions: &InterventionPlan,
) -> (Vec<Vec<f32>>, Writes, Vec<Firing>) {
    let mut session =
        DecodeSession::new(plan, store, backend, Box::new(RowKvState::default())).unwrap();
    let mut writes = Writes::default();
    let mut firings = Vec::new();
    let logits = G_TOKENS
        .iter()
        .map(|&t| {
            let out = session
                .step_intervened(t, &mut writes, interventions, &HeadInterventionPlan::none())
                .unwrap();
            firings.extend(out.firings);
            out.logits.unwrap()
        })
        .collect();
    (logits, writes, firings)
}

fn at(layer: usize, site: SublayerSite, point: Point) -> Address {
    Address::new(layer, site, [P]).unwrap().at_point(point)
}

fn literal(values: Vec<f32>) -> (Vec<f32>, VectorProvenance) {
    let sha256 = vector_sha256(&values);
    (values, VectorProvenance::Literal { sha256 })
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn logits_equal(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| bits_equal(x, y))
}

fn one(intervention: Intervention) -> InterventionPlan {
    InterventionPlan::none().with(intervention).unwrap()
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

#[test]
fn adding_zero_at_a_write_is_the_plain_run_and_fires_once_at_its_point() {
    let (_c, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (plain, plain_writes, _) = run(&plan, &store, backend, &InterventionPlan::none());
        let (zeros, provenance) = literal(vec![0.0; G_HIDDEN]);
        let add = one(
            Intervention::add(at(0, SublayerSite::Ffn, Point::Write), zeros, provenance).unwrap(),
        );
        let (added, added_writes, firings) = run(&plan, &store, backend, &add);
        assert!(
            logits_equal(&plain, &added),
            "add(0) at a write moved the logits"
        );
        for (key, delta) in &plain_writes.delta {
            assert!(
                bits_equal(delta, &added_writes.delta[key]),
                "add(0) moved the write at {key:?}"
            );
        }
        assert_eq!(
            firings,
            vec![Firing {
                layer: 0,
                site: SublayerSite::Ffn,
                point: Point::Write,
                position: P,
                kind: InterventionKind::Add,
            }]
        );
    });
}

#[test]
fn a_zeroed_write_leaves_the_carrier_it_entered_and_changes_what_follows() {
    let (_c, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (plain, plain_writes, _) = run(&plan, &store, backend, &InterventionPlan::none());
        let zero = one(Intervention::zero(at(0, SublayerSite::Ffn, Point::Write)));
        let (zeroed, writes, _) = run(&plan, &store, backend, &zero);
        let entered = &plain_writes.after[&(0, SublayerSite::Attention, P)];
        assert!(writes.delta[&(0, SublayerSite::Ffn, P)]
            .iter()
            .all(|v| *v == 0.0));
        assert!(bits_equal(
            &writes.after[&(0, SublayerSite::Ffn, P)],
            entered
        ));
        assert!(
            !logits_equal(&plain, &zeroed),
            "a zeroed FFN write changed nothing"
        );
        // The same change spelled at the output: the carrier replaced by the one it entered.
        let (vector, provenance) = literal(entered.clone());
        let replace =
            one(
                Intervention::replace(at(0, SublayerSite::Ffn, Point::Output), vector, provenance)
                    .unwrap(),
            );
        let (replaced, _, _) = run(&plan, &store, backend, &replace);
        assert!(
            logits_equal(&zeroed, &replaced),
            "a zeroed write is not its output replaced"
        );
    });
}

/// A routed FFN input reads exactly the routed point: routing the FFN's
/// input to the layer's attention input is the FFN of a run whose
/// attention write was zeroed there, while the stream keeps the write.
#[test]
fn a_routed_input_is_read_as_the_point_it_names() {
    let (_c, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (_, plain_writes, _) = run(&plan, &store, backend, &InterventionPlan::none());
        let routed = one(Intervention::route(
            at(1, SublayerSite::Ffn, Point::Input),
            PointAddress::new(1, SublayerSite::Attention, Point::Input),
        ));
        let (_, routed_writes, firings) = run(&plan, &store, backend, &routed);
        let attention_zeroed = one(Intervention::zero(at(
            1,
            SublayerSite::Attention,
            Point::Write,
        )));
        let (_, zeroed_writes, _) = run(&plan, &store, backend, &attention_zeroed);
        let key = (1, SublayerSite::Ffn, P);
        assert!(bits_equal(
            &routed_writes.delta[&key],
            &zeroed_writes.delta[&key]
        ));
        assert!(!bits_equal(
            &routed_writes.delta[&key],
            &plain_writes.delta[&key]
        ));
        // The stream still carries the attention write: the routed run's attention write is the plain one.
        let attention = (1, SublayerSite::Attention, P);
        assert!(bits_equal(
            &routed_writes.delta[&attention],
            &plain_writes.delta[&attention]
        ));
        assert_eq!(firings.len(), 1);
        assert_eq!(
            (firings[0].point, firings[0].kind),
            (Point::Input, InterventionKind::Route)
        );
    });
}

#[test]
fn a_route_from_an_earlier_layer_and_an_input_zero_fire_where_declared() {
    let (_c, plan, store) = fixture();
    let backend = &ReferenceBackend::new();
    let (plain, _, _) = run(&plan, &store, backend, &InterventionPlan::none());
    let plan_b = InterventionPlan::none()
        .with(Intervention::route(
            at(1, SublayerSite::Ffn, Point::Input),
            PointAddress::new(0, SublayerSite::Ffn, Point::Write),
        ))
        .unwrap()
        .with(Intervention::zero(at(
            G_LAYERS - 1,
            SublayerSite::Attention,
            Point::Input,
        )))
        .unwrap();
    let (moved, _, firings) = run(&plan, &store, backend, &plan_b);
    assert!(!logits_equal(&plain, &moved));
    let points: Vec<_> = firings.iter().map(|f| (f.layer, f.site, f.point)).collect();
    assert_eq!(
        points,
        vec![
            (1, SublayerSite::Attention, Point::Input),
            (1, SublayerSite::Ffn, Point::Input)
        ]
    );
}

#[test]
fn the_declaration_hash_names_points_and_routes_and_leaves_outputs_as_they_were() {
    let output = one(Intervention::zero(
        Address::new(0, SublayerSite::Ffn, [P]).unwrap(),
    ));
    let spelled = one(Intervention::zero(at(0, SublayerSite::Ffn, Point::Output)));
    let write = one(Intervention::zero(at(0, SublayerSite::Ffn, Point::Write)));
    let route = |source| {
        one(Intervention::route(
            at(1, SublayerSite::Ffn, Point::Input),
            source,
        ))
        .declaration_sha256()
    };
    assert_eq!(output.declaration_sha256(), spelled.declaration_sha256());
    assert_ne!(output.declaration_sha256(), write.declaration_sha256());
    assert_ne!(
        route(PointAddress::new(0, SublayerSite::Ffn, Point::Write)),
        route(PointAddress::new(1, SublayerSite::Attention, Point::Input))
    );
    // Two points of one site at one position are two addresses, not a clash.
    assert!(write
        .with(Intervention::zero(at(0, SublayerSite::Ffn, Point::Input)))
        .is_ok());
}

#[test]
fn admission_refuses_a_route_it_cannot_honour() {
    let (_c, plan, store) = fixture();
    let backend = ReferenceBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();
    let refused = |target: Address, source: PointAddress| {
        one(Intervention::route(target, source))
            .admit(&plan, &ops)
            .unwrap_err()
            .to_string()
    };
    let later = refused(
        at(0, SublayerSite::Ffn, Point::Input),
        PointAddress::new(0, SublayerSite::Ffn, Point::Write),
    );
    assert!(later.contains("has not executed"), "{later}");
    let output = refused(
        at(1, SublayerSite::Ffn, Point::Output),
        PointAddress::new(0, SublayerSite::Ffn, Point::Write),
    );
    assert!(
        output.contains("routes feed an input or a write"),
        "{output}"
    );
    let from_output = refused(
        at(1, SublayerSite::Ffn, Point::Input),
        PointAddress::new(0, SublayerSite::Attention, Point::Output),
    );
    assert!(from_output.contains("ffn.input"), "{from_output}");
    let off = refused(
        at(1, SublayerSite::Ffn, Point::Input),
        PointAddress::new(G_LAYERS + 3, SublayerSite::Attention, Point::Input),
    );
    assert!(off.contains("does not execute"), "{off}");
    assert!(one(Intervention::route(
        at(1, SublayerSite::Ffn, Point::Write),
        PointAddress::new(0, SublayerSite::Ffn, Point::Write),
    ))
    .admit(&plan, &ops)
    .is_ok());
}

#[test]
fn points_spell_their_names_and_order_one_position() {
    assert_eq!(
        [Point::Input, Point::Write, Point::Output].map(Point::name),
        ["input", "write", "output"]
    );
    let order = |l, s, p| PointAddress::new(l, s, p).order();
    assert!(
        order(0, SublayerSite::Attention, Point::Output)
            < order(0, SublayerSite::Ffn, Point::Input)
    );
    assert!(
        order(0, SublayerSite::Ffn, Point::Output)
            < order(1, SublayerSite::Attention, Point::Input)
    );
    assert_eq!(
        PointAddress::new(1, SublayerSite::Ffn, Point::Write).label(),
        "layer 1 ffn.write"
    );
    assert_eq!(InterventionKind::Route.name(), "route");
}

// ── Computed values (`intervene_expr`) ──────────────────────────────

fn point(layer: usize, site: SublayerSite, point: Point) -> Expr {
    Expr::Point(PointAddress::new(layer, site, point))
}

fn ffn(arg: Expr, shared: bool) -> Expr {
    Expr::Branch {
        arg: Box::new(arg),
        shared,
    }
}

#[test]
fn the_branch_on_its_own_input_is_the_plain_run_shared_or_not() {
    let (_c, plan, store) = fixture();
    on_both_backends!(|backend| {
        let (plain, plain_writes, _) = run(&plan, &store, backend, &InterventionPlan::none());
        for shared in [false, true] {
            let own = one(Intervention::computed(
                at(1, SublayerSite::Ffn, Point::Write),
                ffn(point(1, SublayerSite::Ffn, Point::Input), shared),
            ));
            let (logits, writes, firings) = run(&plan, &store, backend, &own);
            assert!(logits_equal(&plain, &logits), "shared {shared}");
            let key = (1, SublayerSite::Ffn, P);
            assert!(bits_equal(&plain_writes.delta[&key], &writes.delta[&key]));
            assert_eq!(firings[0].kind, InterventionKind::Route);
        }
    });
}

/// F(x + a) = [F(x) + F(a) − F(0)] + I(x, a): the additive part and the
/// interaction, computed separately and put back together, are the write.
#[test]
fn the_additive_part_and_the_interaction_sum_to_the_write() {
    let (_c, plan, store) = fixture();
    let backend = &ReferenceBackend::new();
    let x = || point(1, SublayerSite::Attention, Point::Input);
    let a = || point(1, SublayerSite::Attention, Point::Write);
    let additive = || {
        Expr::Sum(vec![
            ffn(x(), false),
            ffn(a(), false),
            Expr::Scale(-1.0, Box::new(ffn(Expr::Zero, false))),
        ])
    };
    let interaction = || {
        Expr::Sum(vec![
            ffn(Expr::Sum(vec![x(), a()]), false),
            Expr::Scale(-1.0, Box::new(additive())),
        ])
    };
    let (_, plain, _) = run(&plan, &store, backend, &InterventionPlan::none());
    let parts = |e: Expr| {
        let (_, writes, _) = run(
            &plan,
            &store,
            backend,
            &one(Intervention::computed(
                at(1, SublayerSite::Ffn, Point::Write),
                e,
            )),
        );
        writes.delta[&(1, SublayerSite::Ffn, P)].clone()
    };
    let (add, inter) = (parts(additive()), parts(interaction()));
    let write = &plain.delta[&(1, SublayerSite::Ffn, P)];
    for ((w, s), i) in write.iter().zip(&add).zip(&inter) {
        assert!(
            (w - (s + i)).abs() <= 1e-5 * (1.0 + w.abs()),
            "{w} vs {s} + {i}"
        );
    }
    assert!(
        inter.iter().any(|v| v.abs() > 1e-6),
        "the fixture's FFN has no interaction"
    );
}

#[test]
fn a_branch_anywhere_but_an_ffn_write_is_refused_and_values_hash_apart() {
    let (_c, plan, store) = fixture();
    let backend = ReferenceBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();
    let e = one(Intervention::computed(
        at(1, SublayerSite::Ffn, Point::Input),
        ffn(Expr::Zero, false),
    ))
    .admit(&plan, &ops)
    .unwrap_err()
    .to_string();
    assert!(e.contains("only an FFN write"), "{e}");
    let late = one(Intervention::computed(
        at(0, SublayerSite::Ffn, Point::Write),
        ffn(point(1, SublayerSite::Attention, Point::Input), false),
    ))
    .admit(&plan, &ops)
    .unwrap_err()
    .to_string();
    assert!(late.contains("has not executed"), "{late}");
    let hash = |e: Expr| {
        one(Intervention::computed(
            at(1, SublayerSite::Ffn, Point::Write),
            e,
        ))
        .declaration_sha256()
    };
    let x = point(1, SublayerSite::Ffn, Point::Input);
    assert_ne!(hash(ffn(x.clone(), false)), hash(ffn(x.clone(), true)));
    assert_ne!(hash(x.clone()), hash(Expr::Scale(2.0, Box::new(x.clone()))));
    assert_ne!(hash(Expr::Zero), hash(Expr::Sum(vec![])));
    assert!(ffn(x.clone(), true).applies_branch() && !x.applies_branch());
    assert!(Expr::Scale(2.0, Box::new(ffn(Expr::Zero, false))).applies_branch());
    assert!(!Expr::Scale(2.0, Box::new(x.clone())).applies_branch());
    let missing = Expr::Sum(vec![Expr::Zero, Expr::Scale(-1.0, Box::new(x.clone()))])
        .eval(2, &|_| None, &mut |_, _| {
            unreachable!("no branch is applied")
        })
        .unwrap_err()
        .to_string();
    assert!(
        missing.contains("layer 1 ffn.input") && missing.contains("no value"),
        "{missing}"
    );
    let value = Expr::Sum(vec![x.clone(), Expr::Scale(-0.5, Box::new(x.clone()))])
        .eval(2, &|_| Some(vec![2.0, -4.0]), &mut |_, _| {
            unreachable!("no branch is applied")
        })
        .unwrap();
    assert_eq!(value, vec![1.0, -2.0]);
    assert_eq!(Expr::Sum(vec![x.clone(), ffn(x, false)]).points().len(), 2);
}

fn basis(rows: Vec<Vec<f32>>) -> std::sync::Arc<Basis> {
    let sha = crate::format::vindex3::opplan::exec::intervene::vector_sha256(&rows.concat());
    std::sync::Arc::new(Basis::new(rows, sha).unwrap())
}

fn unit(width: usize, i: usize) -> Vec<f32> {
    (0..width).map(|j| if j == i { 1.0 } else { 0.0 }).collect()
}

#[test]
fn projecting_onto_a_full_basis_is_the_run_and_onto_part_of_one_keeps_only_that_part() {
    let (_c, plan, store) = fixture();
    let backend = &ReferenceBackend::new();
    let key = (1, SublayerSite::Ffn, P);
    let (plain, writes, _) = run(&plan, &store, backend, &InterventionPlan::none());
    let width = writes.delta[&key].len();
    let project = |b| {
        one(Intervention::computed(
            at(1, SublayerSite::Ffn, Point::Write),
            Expr::Project {
                arg: Box::new(ffn(point(1, SublayerSite::Ffn, Point::Input), false)),
                basis: b,
            },
        ))
    };
    let full = basis((0..width).map(|i| unit(width, i)).collect());
    let (logits, _, _) = run(&plan, &store, backend, &project(full.clone()));
    assert!(logits_equal(&plain, &logits));
    let (_, part, firings) = run(
        &plan,
        &store,
        backend,
        &project(basis(vec![unit(width, 0)])),
    );
    let (got, want) = (&part.delta[&key], &writes.delta[&key]);
    assert_eq!(got[0], want[0]);
    assert!(got[1..].iter().all(|v| *v == 0.0));
    assert_eq!(firings.len(), 1);
    let hash = |b| project(b).declaration_sha256();
    assert_ne!(hash(full), hash(basis(vec![unit(width, 0)])));
}

#[test]
fn a_basis_that_is_not_orthonormal_or_does_not_fit_is_refused() {
    let refused = |rows: Vec<Vec<f32>>| Basis::new(rows, String::new()).unwrap_err().to_string();
    assert!(refused(vec![]).contains("at least one"));
    assert!(refused(vec![vec![1.0, 0.0], vec![1.0]]).contains("direction 1 is 1 wide"));
    assert!(refused(vec![vec![2.0, 0.0]]).contains("not orthonormal"));
    assert!(refused(vec![vec![1.0, 0.0], vec![0.6, 0.8]]).contains("direction 0 · direction 1"));
    let b = basis(vec![unit(3, 2)]);
    assert_eq!((b.width(), b.rank()), (3, 1));
    assert!(!b.sha256().is_empty());
    let narrow = Expr::Project {
        arg: Box::new(Expr::Zero),
        basis: b,
    }
    .eval(4, &|_| None, &mut |_, _| {
        unreachable!("no branch is applied")
    })
    .unwrap_err()
    .to_string();
    assert!(narrow.contains("3 wide and the value 4"), "{narrow}");
}

fn vector(values: Vec<f32>) -> std::sync::Arc<Vector> {
    let sha = crate::format::vindex3::opplan::exec::intervene::vector_sha256(&values);
    std::sync::Arc::new(Vector::new(values, sha).unwrap())
}

#[test]
fn a_supplied_vector_equal_to_the_write_is_the_run_and_others_change_it() {
    let (_c, plan, store) = fixture();
    let backend = &ReferenceBackend::new();
    let key = (1, SublayerSite::Ffn, P);
    let (plain, writes, _) = run(&plan, &store, backend, &InterventionPlan::none());
    let own = writes.delta[&key].clone();
    let supply = |v: Vec<f32>| {
        one(Intervention::computed(
            at(1, SublayerSite::Ffn, Point::Write),
            Expr::Vector(vector(v)),
        ))
    };
    let (logits, _, firings) = run(&plan, &store, backend, &supply(own.clone()));
    assert!(logits_equal(&plain, &logits));
    assert_eq!(firings.len(), 1);
    let doubled: Vec<f32> = own.iter().map(|v| 2.0 * v).collect();
    let (logits, got, _) = run(&plan, &store, backend, &supply(doubled.clone()));
    assert!(!logits_equal(&plain, &logits));
    assert!(bits_equal(&got.delta[&key], &doubled));
    let hash = |v| supply(v).declaration_sha256();
    assert_ne!(hash(own.clone()), hash(doubled));
    let v = Expr::Vector(vector(own));
    assert!(v.points().is_empty() && !v.applies_branch());
}

#[test]
fn a_vector_that_is_empty_not_finite_or_the_wrong_width_is_refused() {
    let refused = |values: Vec<f32>| Vector::new(values, String::new()).unwrap_err().to_string();
    assert!(refused(vec![]).contains("at least one value"));
    assert!(refused(vec![1.0, f32::NAN]).contains("value 1"));
    let v = vector(vec![1.0, 2.0, 3.0]);
    assert_eq!(v.width(), 3);
    assert!(!v.sha256().is_empty());
    let narrow = Expr::Vector(v)
        .eval(4, &|_| None, &mut |_, _| {
            unreachable!("no branch is applied")
        })
        .unwrap_err()
        .to_string();
    assert!(narrow.contains("3 wide and the value 4"), "{narrow}");
}
