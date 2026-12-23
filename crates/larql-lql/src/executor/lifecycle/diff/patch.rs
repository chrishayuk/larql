//! `DIFF … INTO PATCH`: the operations that turn side A into side B.
//!
//! A patch holds slot records, the vectors a session wrote, and KNN facts. A
//! difference it cannot hold (stored weights that differ, a session edit on
//! side A) is refused by name, since the patch would be applied as the whole
//! difference.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use larql_vindex::format::filenames::{DOWN_META_BIN, KNN_STORE_BIN};
use larql_vindex::patch::core::{decode_gate_vector, encode_gate_vector, PatchDownMeta};
use larql_vindex::{normalize_fact_part, KnnEntry, KnnStore, PatchOp};

use super::side::DiffSide;
use super::{DiffFilter, SlotChange};
use crate::error::LqlError;

/// How far two KNN keys may be apart, per element, and still be the same key.
/// Keys are unit vectors and `knn_store.bin` holds them as f16, so a fact is
/// this far from its own saved copy: half an f16 step at 1.0, doubled because
/// applying a patch normalises the rounded key again.
const KEY_TOLERANCE: f32 = f32::EPSILON * 8192.0;

/// Bytes read at a time when two weight files are compared.
const COMPARE_CHUNK: usize = 1 << 20;

/// The operations that turn `a` into `b`, or the refusal that names what no
/// patch can carry.
pub(super) fn operations(
    a: &DiffSide<'_>,
    b: &DiffSide<'_>,
    changes: &[SlotChange],
    filter: &DiffFilter<'_>,
) -> Result<Vec<PatchOp>, LqlError> {
    let refuse = |what: String| {
        Err(LqlError::Execution(format!(
            "DIFF INTO PATCH refused: {what}. No patch was written."
        )))
    };
    // The patch turns A into B, so A's model is the one it applies to. APPLY
    // PATCH refuses a patch whose model is not the bound one, so a patch
    // across two models, or from an index that names none, could never be
    // applied as what it claims to be.
    if a.model.is_empty() || a.model != b.model {
        return refuse(format!(
            "{} was built from `{}` and {} from `{}`. A patch is applied to the one model it \
             names, so both sides must be that model",
            a.path.display(),
            a.model,
            b.path.display(),
            b.model
        ));
    }
    if a.has_session_vectors() {
        return refuse(
            "the first side is CURRENT and holds inserted vectors, which a patch cannot take \
             back. Diff from the vindex on disk, or REMOVE the patches that inserted them"
                .into(),
        );
    }
    if let Some(name) = differing_weight_file(&a.path, &b.path)? {
        return refuse(format!(
            "{name} differs between {} and {}, and a patch holds edits to slots and not two \
             models' stored weights. Keep the edits as a patch (SAVE PATCH) before COMPILE, or \
             diff the vindex they were made on against CURRENT",
            a.path.display(),
            b.path.display()
        ));
    }
    if let Some(change) = changes
        .iter()
        .find(|c| c.feature >= a.num_features(c.layer))
    {
        return refuse(format!(
            "L{}/F{} exists only in {}, and a patch cannot add a slot",
            change.layer,
            change.feature,
            b.path.display()
        ));
    }
    let mut operations: Vec<PatchOp> = changes.iter().map(|c| slot_op(b, c)).collect();
    if !same_facts(&a.knn, &b.knn) {
        if filter.is_set() {
            return refuse(
                "the two sides hold different KNN facts, which LAYER and RELATION do not select. \
                 Drop the filter to extract the whole difference"
                    .into(),
            );
        }
        match knn_ops(&a.knn, &b.knn) {
            Some(ops) => operations.extend(ops),
            None => {
                return refuse(
                    "the KNN facts of the two sides differ in a way delete and insert \
                     operations do not reproduce"
                        .into(),
                )
            }
        }
    }
    Ok(operations)
}

fn slot_op(b: &DiffSide<'_>, change: &SlotChange) -> PatchOp {
    let (layer, feature) = (change.layer, change.feature);
    let down_meta = change.b.as_ref().map(|meta| PatchDownMeta {
        top_token: meta.top_token.clone(),
        top_token_id: meta.top_token_id,
        c_score: meta.c_score,
    });
    let vectors = b.vectors(layer, feature);
    if change.gone {
        return PatchOp::Delete {
            layer,
            feature,
            reason: Some("removed in target".into()),
        };
    }
    let gate_vector_b64 = vectors.gate.map(encode_gate_vector);
    let up_vector_b64 = vectors.up.map(encode_gate_vector);
    let down_vector_b64 = vectors.down.map(encode_gate_vector);
    let fact = b.fact(layer, feature);
    match (&change.b, fact) {
        // An INSERT over a slot the base labels keeps the fact it named.
        (Some(meta), fact) if fact.is_some() || change.a.is_none() => PatchOp::Insert {
            layer,
            feature,
            relation: fact.and_then(|f| f.relation).map(str::to_string),
            entity: fact.map(|f| f.entity.to_string()).unwrap_or_default(),
            target: meta.top_token.clone(),
            confidence: Some(meta.c_score),
            gate_vector_b64,
            up_vector_b64,
            down_vector_b64,
            down_meta,
        },
        _ => PatchOp::Update {
            layer,
            feature,
            gate_vector_b64,
            up_vector_b64,
            down_vector_b64,
            down_meta,
        },
    }
}

/// Whether two entries say the same fact by the same key.
pub(super) fn same_entry(a: &KnnEntry, b: &KnnEntry) -> bool {
    a.entity == b.entity
        && a.relation == b.relation
        && a.target_id == b.target_id
        && a.target_token == b.target_token
        && a.confidence == b.confidence
        && a.key.len() == b.key.len()
        && a.key
            .iter()
            .zip(&b.key)
            .all(|(x, y)| (x - y).abs() <= KEY_TOLERANCE)
}

fn same_facts(a: &KnnStore, b: &KnnStore) -> bool {
    let (a, b) = (a.ordered_entries(), b.ordered_entries());
    a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|((la, ea), (lb, eb))| la == lb && same_entry(ea, eb))
}

/// The operations that turn store `a` into store `b`, checked by running them
/// on a copy of `a`. The facts that differ are replaced; where that leaves the
/// entries in another order (order breaks a tie between equal scores), every
/// fact is.
fn knn_ops(a: &KnnStore, b: &KnnStore) -> Option<Vec<PatchOp>> {
    let (from, to) = (by_fact(a), by_fact(b));
    let changed = |key: &(String, String)| match (from.get(key), to.get(key)) {
        (Some(x), Some(y)) => {
            x.len() != y.len()
                || x.iter()
                    .zip(y)
                    .any(|((la, ea), (lb, eb))| la != lb || !same_entry(ea, eb))
        }
        _ => true,
    };
    [false, true].into_iter().find_map(|all| {
        let replaced = |key: &(String, String)| all || changed(key);
        let deletes = from.iter().filter(|(key, _)| replaced(key)).map(|(_, es)| {
            let (_, entry) = es[0];
            PatchOp::DeleteKnnFact {
                entity: entry.entity.clone(),
                relation: entry.relation.clone(),
            }
        });
        let inserts = b
            .ordered_entries()
            .into_iter()
            .filter(|(_, entry)| replaced(&fact_key(entry)))
            .map(|(layer, entry)| PatchOp::InsertKnn {
                layer,
                entity: entry.entity.clone(),
                relation: entry.relation.clone(),
                target: entry.target_token.clone(),
                target_id: entry.target_id,
                confidence: Some(entry.confidence),
                key_vector_b64: encode_gate_vector(&entry.key),
            });
        let ops: Vec<PatchOp> = deletes.chain(inserts).collect();
        reproduces(a, b, &ops).then_some(ops)
    })
}

fn reproduces(a: &KnnStore, b: &KnnStore, ops: &[PatchOp]) -> bool {
    let mut store = a.clone();
    for op in ops {
        let PatchOp::InsertKnn {
            layer,
            entity,
            relation,
            target,
            target_id,
            confidence: Some(confidence),
            key_vector_b64,
        } = op
        else {
            store.apply_fact_op(op);
            continue;
        };
        let Ok(key) = decode_gate_vector(key_vector_b64) else {
            return false;
        };
        store.add(
            *layer,
            key,
            *target_id,
            target.clone(),
            entity.clone(),
            relation.clone(),
            *confidence,
        );
    }
    same_facts(&store, b)
}

fn fact_key(entry: &KnnEntry) -> (String, String) {
    (
        normalize_fact_part(&entry.entity),
        normalize_fact_part(&entry.relation),
    )
}

type FactEntries<'a> = BTreeMap<(String, String), Vec<(usize, &'a KnnEntry)>>;

fn by_fact(store: &KnnStore) -> FactEntries<'_> {
    let mut facts = FactEntries::new();
    for (layer, entry) in store.ordered_entries() {
        facts
            .entry(fact_key(entry))
            .or_default()
            .push((layer, entry));
    }
    facts
}

/// The first weight file both directories hold with different bytes. The
/// slot records and the KNN store are compared by content elsewhere; a file
/// only one side holds is another extraction tier or encoding, not an edit.
fn differing_weight_file(a: &Path, b: &Path) -> Result<Option<String>, LqlError> {
    let mut names = Vec::new();
    weight_files(a, Path::new(""), &mut names)
        .map_err(|e| LqlError::exec(format!("failed to list {}", a.display()), e))?;
    names.sort();
    for name in names {
        let (left, right) = (a.join(&name), b.join(&name));
        if right.is_file()
            && !same_bytes(&left, &right)
                .map_err(|e| LqlError::exec(format!("failed to compare {}", name.display()), e))?
        {
            return Ok(Some(name.display().to_string()));
        }
    }
    Ok(None)
}

fn weight_files(root: &Path, under: &Path, names: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(root.join(under))? {
        let name = under.join(entry?.file_name());
        let path = root.join(&name);
        if path.is_dir() {
            weight_files(root, &name, names)?;
        } else if name
            .extension()
            .is_some_and(|e| e == "bin" || e == "weights")
            && name != Path::new(DOWN_META_BIN)
            && name != Path::new(KNN_STORE_BIN)
        {
            names.push(name);
        }
    }
    Ok(())
}

fn same_bytes(a: &Path, b: &Path) -> std::io::Result<bool> {
    let (a, b) = (a.canonicalize()?, b.canonicalize()?);
    if a == b {
        return Ok(true);
    }
    let (meta_a, meta_b) = (a.metadata()?, b.metadata()?);
    if meta_a.len() != meta_b.len() {
        return Ok(false);
    }
    // COMPILE hard-links what it does not rewrite.
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (meta_a.dev(), meta_a.ino()) == (meta_b.dev(), meta_b.ino()) {
            return Ok(true);
        }
    }
    let (mut a, mut b) = (std::fs::File::open(a)?, std::fs::File::open(b)?);
    let (mut left, mut right) = (vec![0u8; COMPARE_CHUNK], vec![0u8; COMPARE_CHUNK]);
    let mut remaining = meta_a.len();
    while remaining > 0 {
        let want = usize::try_from(remaining).map_or(COMPARE_CHUNK, |r| r.min(COMPARE_CHUNK));
        a.read_exact(&mut left[..want])?;
        b.read_exact(&mut right[..want])?;
        if left[..want] != right[..want] {
            return Ok(false);
        }
        remaining -= want as u64;
    }
    Ok(true)
}
