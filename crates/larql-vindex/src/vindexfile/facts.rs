//! The facts a build has in hand, and where each one lives.
//!
//! A `DELETE` directive names a fact. A feature record of the base carries a
//! target token and no entity or relation, so the only facts it can name are
//! the ones listed here: those an earlier directive installed, and those the
//! base's retrieval store holds by name.

use crate::error::VindexError;
use crate::patch::core::PatchOp;
use crate::patch::fact_key::FactKey;
use crate::patch::knn_store::KnnStore;

/// A fact as a directive names it. A patch insert may carry no relation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Fact {
    pub entity: String,
    pub relation: Option<String>,
    pub target: String,
}

impl Fact {
    pub(super) fn new(entity: &str, relation: Option<&str>, target: &str) -> Self {
        Self {
            entity: entity.to_string(),
            relation: relation.map(str::to_string),
            target: target.to_string(),
        }
    }

    fn key(&self) -> Option<FactKey> {
        let relation = self.relation.as_deref()?;
        Some(FactKey::new(&self.entity, relation))
    }
}

/// Where an installed fact is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Place {
    /// A feature slot, written by a patch against `base_model`.
    Slot {
        layer: usize,
        feature: usize,
        base_model: String,
    },
    /// The retrieval store, addressed by entity and relation.
    Retrieval,
}

/// What removing one fact takes.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Removal {
    /// Slots to delete, and the model their patch was written against.
    pub slots: Vec<(usize, usize)>,
    pub base_model: String,
    /// Whether the retrieval store holds the fact too.
    pub retrieval: bool,
}

impl Removal {
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty() && !self.retrieval
    }
}

/// The facts a `DELETE` can name, in the order they were installed.
#[derive(Debug, Default)]
pub(super) struct InstalledFacts {
    facts: Vec<(Fact, Place)>,
}

impl InstalledFacts {
    /// Record every fact the base's retrieval store holds.
    pub(super) fn record_store(&mut self, store: &KnnStore) {
        for (_, entry) in store.ordered_entries() {
            self.install_retrieval(&entry.entity, &entry.relation, &entry.target_token);
        }
    }

    /// Record a fact stored in the retrieval store.
    pub(super) fn install_retrieval(&mut self, entity: &str, relation: &str, target: &str) {
        let fact = Fact::new(entity, Some(relation), target);
        self.facts.push((fact, Place::Retrieval));
    }

    /// Forget whatever fact was installed at the slot.
    fn vacate(&mut self, at: (usize, usize)) {
        self.facts.retain(|(_, place)| {
            !matches!(place, Place::Slot { layer, feature, .. } if (*layer, *feature) == at)
        });
    }

    /// Follow a patch's operations in order. An update of a slot ends the
    /// fact that was there: it rewrites the record, which may no longer be
    /// that fact.
    pub(super) fn record_patch(&mut self, base_model: &str, operations: &[PatchOp]) {
        for op in operations {
            match op {
                PatchOp::Insert {
                    layer,
                    feature,
                    relation,
                    entity,
                    target,
                    ..
                } => {
                    self.vacate((*layer, *feature));
                    self.facts.push((
                        Fact::new(entity, relation.as_deref(), target),
                        Place::Slot {
                            layer: *layer,
                            feature: *feature,
                            base_model: base_model.to_string(),
                        },
                    ));
                }
                PatchOp::Delete { layer, feature, .. } | PatchOp::Update { layer, feature, .. } => {
                    self.vacate((*layer, *feature))
                }
                PatchOp::InsertKnn {
                    entity,
                    relation,
                    target,
                    ..
                } => self.install_retrieval(entity, relation, target),
                PatchOp::DeleteKnn { entity } => {
                    let entity = entity.to_lowercase();
                    self.facts.retain(|(fact, place)| {
                        *place != Place::Retrieval || fact.entity.to_lowercase() != entity
                    });
                }
                PatchOp::DeleteKnnFact { entity, relation } => {
                    let key = FactKey::new(entity, relation);
                    self.facts.retain(|(fact, place)| {
                        *place != Place::Retrieval || fact.key().as_ref() != Some(&key)
                    });
                }
                PatchOp::UpdateKnnFact {
                    entity,
                    relation,
                    target,
                    ..
                } => {
                    let key = FactKey::new(entity, relation);
                    for (fact, place) in &mut self.facts {
                        if *place == Place::Retrieval && fact.key().as_ref() == Some(&key) {
                            fact.target = target.clone();
                        }
                    }
                }
                PatchOp::WeightDelta(_)
                | PatchOp::StructuredWeight(_)
                | PatchOp::LowRankColumnsWeight(_) => {}
            }
        }
    }

    /// Take every installed instance of `fact` out, and say where each was.
    ///
    /// The retrieval store removes by entity and relation, so a second fact
    /// under the same pair with another target would go with it: refused.
    pub(super) fn remove(&mut self, fact: &Fact) -> Result<Removal, VindexError> {
        let mut removal = Removal::default();
        for (_, place) in self.facts.iter().filter(|(installed, _)| installed == fact) {
            match place {
                Place::Slot {
                    layer,
                    feature,
                    base_model,
                } => {
                    removal.slots.push((*layer, *feature));
                    removal.base_model.clone_from(base_model);
                }
                Place::Retrieval => removal.retrieval = true,
            }
        }
        if removal.retrieval {
            let key = fact.key();
            let shared = self.facts.iter().find(|(other, place)| {
                *place == Place::Retrieval && other != fact && other.key() == key
            });
            if let Some((other, _)) = shared {
                return Err(VindexError::Parse(format!(
                    "DELETE of target \"{}\": the retrieval store also holds (\"{}\", \"{}\", \
                     \"{}\"), and it removes by entity and relation, so both would go. Delete \
                     them with a PATCH and INSERT the one to keep",
                    fact.target,
                    other.entity,
                    other.relation.as_deref().unwrap_or_default(),
                    other.target,
                )));
            }
        }
        self.facts.retain(|(installed, _)| installed != fact);
        Ok(removal)
    }
}
