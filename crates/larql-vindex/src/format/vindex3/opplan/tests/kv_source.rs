//! What a container that shares keys and values between layers must say,
//! and what is refused when its graph is altered (GEMMA4-E4B-1, K1, K3, K4,
//! K7, P-PRES3, P-PRES4 and C6 to C8).

use serde_json::{json, Value};

use crate::format::vindex3::encode::SYSTEM_GRAPH_JSON;
use crate::format::vindex3::fixtures::{encode_fixture_container, replace_graph};
use crate::format::vindex3::fixtures_gemma4_shared::*;
use crate::format::vindex3::graph::{GraphFeature, GRAPH_SCHEMA, GRAPH_SCHEMA_FEATURES};
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::intervene_heads::{
    HeadAddress, HeadIntervention, HeadInterventionPlan,
};
use crate::format::vindex3::opplan::exec::intervene_rows::{CacheRow, CacheRowIntervention};
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::{plan_component_ops, ClosureDefect, OperandRef};

const COMPONENT: &str = "target";
/// A sliding reader; its source is layer 2.
const READER: usize = 4;

struct Container {
    _checkpoint: tempfile::TempDir,
    dir: tempfile::TempDir,
}

fn container(readers: usize) -> Container {
    let checkpoint = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let write = |at: &std::path::Path| {
        miniature_gemma4_shared(
            at,
            SharedForm {
                readers,
                ..Default::default()
            },
        );
    };
    encode_fixture_container(write, checkpoint.path(), dir.path(), "gemma4");
    Container {
        _checkpoint: checkpoint,
        dir,
    }
}

impl Container {
    fn graph(&self) -> Value {
        let text = std::fs::read_to_string(self.dir.path().join(SYSTEM_GRAPH_JSON)).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    fn alter(&self, change: impl FnOnce(&mut Value)) {
        let mut graph = self.graph();
        change(&mut graph);
        replace_graph(&self.dir.path().join(SYSTEM_GRAPH_JSON), graph.to_string());
    }

    /// Every defect of the altered container's plan, as text.
    fn defects(&self) -> Vec<ClosureDefect> {
        let inspection = inspect_container(self.dir.path(), false).unwrap();
        plan_component_ops(&inspection, self.dir.path(), COMPONENT)
            .unwrap()
            .defects
    }

    fn refusal_to_open(&self) -> String {
        inspect_container(self.dir.path(), false)
            .expect_err("the altered graph must not open")
            .to_string()
    }
}

fn layer(graph: &mut Value, layer: usize) -> &mut Value {
    &mut graph["components"][0]["attention"][layer]
}

fn reads(producer: usize) -> Value {
    json!({"layer": {"producer": {"layer": producer, "site": "attention_kv"}}})
}

fn stack(graph: &mut Value) -> &mut Value {
    graph["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|o| o["kind"] == "decoder_stack")
        .unwrap()
}

#[test]
fn only_a_graph_that_shares_is_written_at_the_new_schema() {
    let sharing = container(READERS);
    let graph = sharing.graph();
    assert_eq!(graph["schema"], GRAPH_SCHEMA_FEATURES);
    assert_eq!(graph["required_features"], json!(["kv_source"]));
    let inspection = inspect_container(sharing.dir.path(), false).unwrap();
    assert_eq!(inspection.graph.required_features, [GraphFeature::KvSource]);

    let plain = container(0).graph();
    assert_eq!(plain["schema"], GRAPH_SCHEMA);
    let text = plain.to_string();
    for new in ["required_features", "kv_source", "retained"] {
        assert!(!text.contains(new), "{new} in a graph that shares nothing");
    }
}

#[test]
fn a_graph_that_misstates_its_features_does_not_open() {
    for (change, named) in [
        (json!(["kv_source", "time_travel"]), "time_travel"),
        (json!([]), "lists no required features"),
        (Value::Null, "lists no required features"),
    ] {
        let altered = container(READERS);
        altered.alter(|g| g["required_features"] = change);
        let refused = altered.refusal_to_open();
        assert!(refused.contains(named), "{refused}");
    }

    // The relationship smuggled into a graph an older reader would accept.
    let forged = container(READERS);
    forged.alter(|g| {
        g["schema"] = json!(GRAPH_SCHEMA);
        g.as_object_mut().unwrap().remove("required_features");
    });
    let refused = forged.refusal_to_open();
    assert!(refused.contains("its contents use [KvSource]"), "{refused}");
}

#[test]
fn a_producer_that_cannot_serve_its_reader_is_refused_by_name() {
    type Change = fn(&mut Value);
    let cases: [(&str, Change); 8] = [
        ("has not run yet", |g| {
            layer(g, READER)["kv_source"] = reads(READER)
        }),
        ("computes none of its own", |g| {
            layer(g, READER + 1)["kv_source"] = reads(READER)
        }),
        ("different span or window", |g| {
            layer(g, READER)["kv_source"] = reads(3)
        }),
        ("different span or window", |g| {
            layer(g, READER)["window"] = json!(SHARED_WINDOW + 1)
        }),
        ("different position policy", |g| {
            layer(g, READER)["position"]["theta"] = json!(FULL_THETA)
        }),
        ("different head geometry", |g| {
            layer(g, READER)["geometry"]["num_kv_heads"] = json!(1)
        }),
        ("different head geometry", |g| {
            layer(g, READER)["geometry"]["head_dim"] = json!(SHARED_HEAD_DIM / 2)
        }),
        ("its K projection", |g| {
            layer(g, READER)["v_from_k"] = json!(true)
        }),
    ];
    for (named, change) in cases {
        let altered = container(READERS);
        altered.alter(change);
        let defects = altered.defects();
        assert!(
            defects.iter().any(|d| d.to_string().contains(named)),
            "{named}: {defects:?}"
        );
    }
}

/// Turning a reader into an ordinary layer must not wake the weights it was
/// told to ignore.
#[test]
fn a_reader_made_to_compute_its_own_rows_is_refused() {
    let altered = container(READERS);
    altered.alter(|g| {
        layer(g, READER)
            .as_object_mut()
            .unwrap()
            .remove("kv_source");
    });
    let bound = altered
        .defects()
        .into_iter()
        .filter(|d| matches!(d, ClosureDefect::RetainedTensorBound { .. }))
        .count();
    assert_eq!(bound, 3, "its K, V and key norm");
}

#[test]
fn a_kept_tensor_needs_a_reason_the_graph_bears_out() {
    type Change = fn(&mut Value);
    let cases: [(&str, Change); 3] = [
        ("a weight the reader does use", |g| {
            let kept = json!({"tensor": "4.self_attn.q_proj.weight",
                              "reason": {"shadowed_by_kv_source": {"layer": READER}}});
            stack(g)["retained"].as_array_mut().unwrap().push(kept);
        }),
        ("the wrong layer", |g| {
            stack(g)["retained"][0]["reason"] = json!({"shadowed_by_kv_source": {"layer": 0}});
        }),
        ("an unmarked one", |g| {
            stack(g)["retained"].as_array_mut().unwrap().pop();
        }),
    ];
    for (case, change) in cases {
        let altered = container(READERS);
        altered.alter(change);
        let defects = altered.defects();
        assert!(
            defects.iter().any(|d| {
                matches!(d, ClosureDefect::RetainedWithoutReason { .. })
                    && d.to_string().contains("disagree")
            }),
            "{case}: {defects:?}"
        );
    }
}

/// The bytes are in the container and match the source, and no read path
/// hands them to an operation, whoever asks.
#[test]
fn the_store_refuses_to_read_a_kept_tensor() {
    let sharing = container(READERS);
    let inspection = inspect_container(sharing.dir.path(), false).unwrap();
    let store = OperandStore::open(sharing.dir.path(), &inspection).unwrap();
    let stack = inspection
        .graph
        .objects
        .iter()
        .find(|o| !o.retained.is_empty())
        .unwrap();
    let forged = OperandRef {
        object: stack.id.clone(),
        tensor: stack.retained[0].tensor.clone(),
        dtype: "F32".to_string(),
        shape: vec![],
    };
    for refused in [
        store.load(&forged).err(),
        store.load_raw_range(&forged, 4, 0, 4).err(),
        store.map_region(&forged, 4).err(),
    ] {
        let refused = refused
            .expect("a kept tensor is not an operand")
            .to_string();
        assert!(refused.contains("no operation may bind it"), "{refused}");
    }
}

/// A slice with a reader and not its producer would need rows from another
/// host. One that holds both, or neither, is fine.
#[test]
fn a_slice_that_parts_a_reader_from_its_producer_is_refused() {
    let sharing = container(READERS);
    let inspection = inspect_container(sharing.dir.path(), false).unwrap();
    let store = OperandStore::open(sharing.dir.path(), &inspection).unwrap();
    let plan = plan_component_ops(&inspection, sharing.dir.path(), COMPONENT)
        .unwrap()
        .plan
        .unwrap();
    let load = |start, end| {
        let slice = ExecutionSlice::LayerRange { start, end };
        PreparedOperands::load(&plan, &store, &ReferenceBackend, slice)
    };
    load(0, READER).expect("no reader");
    load(2, 6).expect("both readers and both producers");
    let refused = load(3, 6).err().expect("layer 2 is missing").to_string();
    assert!(
        refused.contains("holds layer 4 and not layer 2"),
        "{refused}"
    );
}

/// A reader keeps no rows to change, and its heads are not wired for
/// intervention: both say so before anything runs, rather than doing
/// nothing. The same row at the producer is accepted.
#[test]
fn an_intervention_a_reader_cannot_honour_is_refused() {
    let sharing = container(READERS);
    let inspection = inspect_container(sharing.dir.path(), false).unwrap();
    let store = OperandStore::open(sharing.dir.path(), &inspection).unwrap();
    let plan = plan_component_ops(&inspection, sharing.dir.path(), COMPONENT)
        .unwrap()
        .plan
        .unwrap();
    let ops =
        PreparedOperands::load(&plan, &store, &ReferenceBackend, ExecutionSlice::Full).unwrap();
    let row = |layer| {
        HeadInterventionPlan::default()
            .with_cache_row(CacheRowIntervention::zero(CacheRow::Key, layer, 0, [0]).unwrap())
            .unwrap()
    };
    let head = HeadInterventionPlan::default()
        .with(HeadIntervention::zero(
            HeadAddress::new(READER, 0, [0]).unwrap(),
        ))
        .unwrap();
    for refused in [row(READER), head] {
        let refused = refused.admit(&plan, &ops).unwrap_err().to_string();
        assert!(refused.contains("layer 4"), "{refused}");
    }
    // The caller admits rows separately from heads.
    row(2).cache_rows().admit(&plan, &ops).unwrap();
}
