//! A deleted feature is gone from every path that reads the overlay.

use larql_vindex::ndarray::{array, Array1, Array2};
use larql_vindex::{
    FeatureMeta, GateLookup, PatchOp, PatchOverrides, PatchedVindex, VectorIndex, VindexPatch,
};

const LAYER: usize = 0;
const HIDDEN: usize = 2;
const FEATURES: usize = 12;
/// The feature the query below ranks first.
const STRONGEST: usize = FEATURES - 1;

fn meta(token: &str) -> FeatureMeta {
    FeatureMeta {
        top_token: token.into(),
        top_token_id: 1,
        c_score: 0.5,
        top_k: vec![],
    }
}

/// One layer whose features score 1, 2, 3, … against [`query`].
fn index() -> VectorIndex {
    let gate = Array2::from_shape_fn((FEATURES, HIDDEN), |(f, h)| {
        if h == 0 {
            (f + 1) as f32
        } else {
            0.0
        }
    });
    let metas = (0..FEATURES)
        .map(|f| Some(meta(&format!("t{f}"))))
        .collect();
    VectorIndex::new(vec![Some(gate)], vec![Some(metas)], 1, HIDDEN)
}

fn query() -> Array1<f32> {
    array![1.0, 0.0]
}

fn features(hits: Vec<(usize, f32)>) -> Vec<usize> {
    hits.into_iter().map(|(feature, _)| feature).collect()
}

/// With a tombstone and no gate override, the batched path used to ask the
/// base alone, which still selected the deleted feature.
#[test]
fn a_tombstone_alone_removes_the_feature_from_every_selection() {
    let mut patched = PatchedVindex::new(index());
    let batch = query().insert_axis(larql_vindex::ndarray::Axis(0));
    assert_eq!(patched.gate_knn_batch(LAYER, &batch, 1), [STRONGEST]);
    assert!(!patched.has_overrides_at(LAYER));

    patched.delete_feature(LAYER, STRONGEST);

    assert_eq!(patched.gate_knn_batch(LAYER, &batch, 1), [STRONGEST - 1]);
    assert_eq!(
        features(patched.gate_knn(LAYER, &query(), 1)),
        [STRONGEST - 1]
    );
    assert!(GateLookup::gate_walk(&patched, LAYER, &query(), 1).is_none());
    assert!(
        patched.has_overrides_at(LAYER),
        "dense paths skip the overlay unless this says so"
    );
}

#[test]
fn a_delete_drops_the_up_and_down_vectors_of_its_slot() {
    let vectors = || {
        let mut patched = PatchedVindex::new(index());
        for feature in [2, 3] {
            patched.insert_feature(LAYER, feature, vec![0.0, 9.0], meta("new"));
            patched.set_up_vector(LAYER, feature, vec![1.0, 1.0]);
            patched.set_down_vector(LAYER, feature, vec![2.0, 2.0]);
        }
        patched
    };
    let mut direct = vectors();
    direct.delete_feature(LAYER, 2);
    let mut by_patch = vectors();
    by_patch
        .try_apply_patch(patch(vec![PatchOp::Delete {
            layer: LAYER,
            feature: 2,
            reason: None,
        }]))
        .unwrap();
    for patched in [direct, by_patch] {
        assert!(patched.up_override_at(LAYER, 2).is_none());
        assert!(patched.down_override_at(LAYER, 2).is_none());
        assert!(patched.up_override_at(LAYER, 3).is_some());
        assert!(patched.down_override_at(LAYER, 3).is_some());
    }
}

fn patch(operations: Vec<PatchOp>) -> VindexPatch {
    VindexPatch {
        version: 1,
        base_model: "test/overlay".into(),
        base_checksum: None,
        created_at: String::new(),
        description: Some("edit".into()),
        author: None,
        tags: Vec::new(),
        operations,
    }
}

#[test]
fn removing_the_deleting_patch_restores_the_vectors_the_base_had() {
    let mut base = index();
    base.set_down_vector(LAYER, 2, vec![5.0, 5.0]);
    let mut patched = PatchedVindex::new(base);
    patched
        .try_apply_patch(patch(vec![PatchOp::Delete {
            layer: LAYER,
            feature: 2,
            reason: None,
        }]))
        .unwrap();
    assert!(patched.down_override_at(LAYER, 2).is_none());
    patched.remove_patch(0);
    assert_eq!(patched.down_override_at(LAYER, 2), Some(&[5.0, 5.0][..]));
}

/// Overrides that lower the strongest features used to use up the window the
/// base was asked for, so features just below it never appeared.
#[test]
fn overrides_that_lower_the_top_features_uncover_the_ones_below() {
    const TOP_K: usize = 2;
    let mut patched = PatchedVindex::new(index());
    // More slots than two oversampled windows hold.
    let lowered = 9;
    for feature in FEATURES - lowered..FEATURES {
        patched.insert_feature(LAYER, feature, vec![0.0, 1.0], meta("low"));
    }
    assert_eq!(
        features(patched.gate_knn(LAYER, &query(), TOP_K)),
        [FEATURES - lowered - 1, FEATURES - lowered - 2]
    );
}
