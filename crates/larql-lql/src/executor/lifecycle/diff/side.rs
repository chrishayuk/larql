//! One side of a VINDEX2 DIFF: its slot records, the vectors its session
//! edited, its KNN facts and its relation labels.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

use larql_vindex::format::filenames::KNN_STORE_BIN;
use larql_vindex::{FeatureMeta, KnnStore, PatchOp, PatchedVindex, VectorIndex};

use crate::ast::VindexRef;
use crate::error::LqlError;
use crate::executor::{Backend, Session};
use crate::relations::RelationClassifier;

/// The gate, up and down vectors a session wrote at one slot, over whatever
/// its vindex stores there.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct SlotVectors<'a> {
    pub(super) gate: Option<&'a [f32]>,
    pub(super) up: Option<&'a [f32]>,
    pub(super) down: Option<&'a [f32]>,
}

/// The fact an INSERT put at a slot.
pub(super) struct SlotFact<'a> {
    pub(super) entity: &'a str,
    pub(super) relation: Option<&'a str>,
}

pub(super) struct DiffSide<'a> {
    pub(super) path: PathBuf,
    pub(super) model: String,
    records: Records<'a>,
    pub(super) knn: Cow<'a, KnnStore>,
    classifier: Labels<'a>,
    /// By slot, the last INSERT the session holds for it.
    facts: HashMap<(usize, usize), SlotFact<'a>>,
}

/// A side's relation labels: read from its directory, or the session's own.
enum Labels<'a> {
    Loaded(Option<RelationClassifier>),
    Session(Option<&'a RelationClassifier>),
}

impl Labels<'_> {
    fn get(&self) -> Option<&RelationClassifier> {
        match self {
            Self::Loaded(classifier) => classifier.as_ref(),
            Self::Session(classifier) => *classifier,
        }
    }
}

enum Records<'a> {
    /// A vindex loaded from disk.
    Loaded(Box<VectorIndex>),
    /// The session's bound vindex, read through its patch overlay.
    Session(&'a PatchedVindex),
}

impl DiffSide<'_> {
    fn overlay(&self) -> Option<&PatchedVindex> {
        match &self.records {
            Records::Loaded(_) => None,
            Records::Session(patched) => Some(patched),
        }
    }

    pub(super) fn loaded_layers(&self) -> Vec<usize> {
        match &self.records {
            Records::Loaded(index) => index.loaded_layers(),
            Records::Session(patched) => patched.loaded_layers(),
        }
    }

    pub(super) fn num_features(&self, layer: usize) -> usize {
        match &self.records {
            Records::Loaded(index) => index.num_features(layer),
            Records::Session(patched) => patched.num_features(layer),
        }
    }

    pub(super) fn feature_meta(&self, layer: usize, feature: usize) -> Option<FeatureMeta> {
        match &self.records {
            Records::Loaded(index) => index.feature_meta(layer, feature),
            Records::Session(patched) => patched.feature_meta(layer, feature),
        }
    }

    pub(super) fn is_deleted(&self, layer: usize, feature: usize) -> bool {
        self.overlay()
            .is_some_and(|patched| patched.is_deleted(layer, feature))
    }

    /// Empty for a deleted slot: the vectors an earlier INSERT left there run nothing.
    pub(super) fn vectors(&self, layer: usize, feature: usize) -> SlotVectors<'_> {
        match self.overlay() {
            Some(patched) if !patched.is_deleted(layer, feature) => SlotVectors {
                gate: patched.overrides_gate_at(layer, feature),
                up: patched.up_override_at(layer, feature),
                down: patched.down_override_at(layer, feature),
            },
            _ => SlotVectors::default(),
        }
    }

    /// Whether the session holds a live vector its vindex does not store.
    pub(super) fn has_session_vectors(&self) -> bool {
        self.overlay().is_some_and(|patched| {
            let slots: BTreeSet<(usize, usize)> = patched
                .overrides_gate_iter()
                .map(|(layer, feature, _)| (layer, feature))
                .chain(patched.up_overrides().keys().copied())
                .chain(patched.down_overrides().keys().copied())
                .collect();
            slots.into_iter().any(|(l, f)| !patched.is_deleted(l, f))
        })
    }

    pub(super) fn fact(&self, layer: usize, feature: usize) -> Option<&SlotFact<'_>> {
        self.facts.get(&(layer, feature))
    }

    /// Whether this side can say what relation a slot stands for.
    pub(super) fn has_relations(&self) -> bool {
        self.classifier.get().is_some() || !self.facts.is_empty()
    }

    pub(super) fn is_relation(&self, layer: usize, feature: usize, wanted: &str) -> bool {
        let asserted = self.fact(layer, feature).and_then(|fact| fact.relation);
        let label = self
            .classifier
            .get()
            .and_then(|rc| rc.label_for_feature(layer, feature));
        asserted
            .into_iter()
            .chain(label)
            .any(|relation| relation.eq_ignore_ascii_case(wanted))
    }
}

impl Session {
    /// One side of a VINDEX2 DIFF.
    ///
    /// `CURRENT` is the session: the bound vindex with its patch overlay,
    /// which is what the user has in front of them. Loading the bound path
    /// from disk instead showed the base files, so `DIFF "base" CURRENT`
    /// after any number of edits reported no differences.
    pub(super) fn diff_side(&self, side: &VindexRef) -> Result<DiffSide<'_>, LqlError> {
        if let (
            VindexRef::Current,
            Backend::Vindex {
                path,
                config,
                patched,
                relation_classifier,
                ..
            },
        ) = (side, &self.backend)
        {
            return Ok(DiffSide {
                path: path.clone(),
                model: config.model.clone(),
                records: Records::Session(patched),
                knn: Cow::Borrowed(&patched.knn_store),
                classifier: Labels::Session(relation_classifier.as_ref()),
                facts: slot_facts(patched),
            });
        }
        let path = self.resolve_vindex_ref(side)?;
        let config = larql_vindex::load_vindex_config(&path)
            .map_err(|e| LqlError::exec(format!("failed to load {}", path.display()), e))?;
        let mut cb = larql_vindex::SilentLoadCallbacks;
        let index = VectorIndex::load_vindex(&path, &mut cb)
            .map_err(|e| LqlError::exec(format!("failed to load {}", path.display()), e))?;
        let knn_path = path.join(KNN_STORE_BIN);
        let knn = if knn_path.exists() {
            super::super::use_cmd::load_base_knn(&knn_path)?
        } else {
            KnnStore::default()
        };
        Ok(DiffSide {
            model: config.model,
            records: Records::Loaded(Box::new(index)),
            knn: Cow::Owned(knn),
            classifier: Labels::Loaded(RelationClassifier::from_vindex(&path)),
            facts: HashMap::new(),
            path,
        })
    }

    /// Resolve a VindexRef to a concrete path.
    fn resolve_vindex_ref(&self, vref: &VindexRef) -> Result<PathBuf, LqlError> {
        match vref {
            VindexRef::Current => match &self.backend {
                Backend::Vindex { path, .. } => Ok(path.clone()),
                Backend::Weight { model_id, .. } => Err(LqlError::Execution(
                    crate::executor::extract_hint::extract_first(
                        "CURRENT refers to a live model, not a vindex",
                        model_id,
                    ),
                )),
                _ => Err(LqlError::NoBackend),
            },
            VindexRef::Path(p) => {
                let path = PathBuf::from(p);
                if !path.exists() {
                    return Err(LqlError::Execution(format!(
                        "vindex not found: {}",
                        path.display()
                    )));
                }
                Ok(path)
            }
        }
    }
}

/// The facts the overlay's INSERTs name, by slot; a later INSERT replaces an earlier one.
fn slot_facts(patched: &PatchedVindex) -> HashMap<(usize, usize), SlotFact<'_>> {
    patched
        .patches
        .iter()
        .flat_map(|patch| &patch.operations)
        .chain(patched.session_ops().iter().map(|(_, op)| op))
        .filter_map(|op| match op {
            PatchOp::Insert {
                layer,
                feature,
                entity,
                relation,
                ..
            } => Some((
                (*layer, *feature),
                SlotFact {
                    entity,
                    relation: relation.as_deref(),
                },
            )),
            _ => None,
        })
        .collect()
}
