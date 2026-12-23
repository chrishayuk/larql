//! `DIFF a b [INTO PATCH p]` — two-way vindex diff with optional
//! extraction as a `.vlp` patch file.

use crate::ast::VindexRef;
use crate::error::LqlError;
use crate::executor::{Backend, Session};

use side::DiffSide;

mod patch;
mod side;

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_diff(
        &self,
        a: &VindexRef,
        b: &VindexRef,
        layer_filter: Option<u32>,
        relation: Option<&str>,
        limit: Option<u32>,
        into_patch: Option<&str>,
        physical: bool,
    ) -> Result<Vec<String>, LqlError> {
        // The one V2/V3 decision for DIFF: a side is V3 when its path
        // carries the V3 generation marker, or when CURRENT is bound
        // to a V3 container. Mixed-generation diffs are a later rung.
        let is_v3 = |r: &VindexRef| -> bool {
            match r {
                VindexRef::Current => matches!(self.backend, Backend::Vindex3 { .. }),
                VindexRef::Path(p) => matches!(
                    larql_vindex::format::generation::detect_generation(std::path::Path::new(p)),
                    Ok(larql_vindex::format::generation::ContainerGeneration::V3)
                ),
            }
        };
        match (is_v3(a), is_v3(b)) {
            (true, true) => {
                return self.exec_diff_v3(a, b, layer_filter, relation, limit, into_patch, physical)
            }
            (false, false) => {}
            _ => {
                return Err(LqlError::Execution(
                    "DIFF across generations (one VINDEX2 side, one VINDEX3 side) is a \
                     later rung — realise both models in one generation first"
                        .into(),
                ))
            }
        }
        if physical {
            return Err(LqlError::Execution(
                "DIFF … PHYSICAL is a VINDEX3 report (segment-level); VINDEX2 sides use \
                 the default logical diff"
                    .into(),
            ));
        }
        let filter = DiffFilter {
            layer: layer_filter.map(|l| l as usize),
            relation,
        };
        let (a, b) = (self.diff_side(a)?, self.diff_side(b)?);
        if relation.is_some() && !a.has_relations() && !b.has_relations() {
            return Err(LqlError::Execution(
                "DIFF ... RELATION needs relation labels, and neither side has any. Drop the \
                 clause, or diff vindexes that carry relation labels"
                    .into(),
            ));
        }
        let limit = limit.unwrap_or(DEFAULT_LIMIT) as usize;
        let changes = slot_changes(&a, &b, &filter);
        let facts = fact_changes(&a, &b, &filter);

        let mut out = vec![
            format!("Diff: {} vs {}", a.path.display(), b.path.display()),
            format!(
                "{:<8} {:<8} {:<20} {:<20} {:>10}",
                "Layer", "Feature", "A (token)", "B (token)", "Status"
            ),
            "-".repeat(70),
        ];
        let rows: Vec<String> = changes
            .iter()
            .map(SlotChange::row)
            .chain(facts)
            .take(limit)
            .collect();
        if rows.is_empty() && changes.is_empty() {
            out.push("  (no differences found)".into());
        } else {
            let shown = rows.len();
            out.extend(rows);
            out.push(format!("\n{shown} differences shown (limit {limit})"));
        }
        if a.path != b.path {
            out.push(
                "note: slot records, session vectors and KNN facts are compared; the weights \
                 stored in the two directories are not"
                    .into(),
            );
        }

        if let Some(patch_path) = into_patch {
            let operations = patch::operations(&a, &b, &changes, &filter)?;
            let patch = larql_vindex::VindexPatch {
                version: 1,
                base_model: a.model.clone(),
                base_checksum: None,
                created_at: String::new(),
                description: Some(format!(
                    "Diff: {} vs {}",
                    a.path.display(),
                    b.path.display()
                )),
                author: None,
                tags: vec![],
                operations,
            };

            let (ins, upd, del) = patch.counts();
            patch
                .save(std::path::Path::new(patch_path))
                .map_err(|e| LqlError::exec("failed to save patch", e))?;
            out.push(format!(
                "Extracted: {} ({} ops: {} inserts, {} updates, {} deletes)",
                patch_path,
                patch.len(),
                ins,
                upd,
                del,
            ));
        }

        Ok(out)
    }
}

/// Rows listed without `LIMIT`.
const DEFAULT_LIMIT: u32 = 20;

/// The part of the difference `LAYER` and `RELATION` ask for.
struct DiffFilter<'a> {
    layer: Option<usize>,
    relation: Option<&'a str>,
}

impl DiffFilter<'_> {
    fn is_set(&self) -> bool {
        self.layer.is_some() || self.relation.is_some()
    }

    fn wants_layer(&self, layer: usize) -> bool {
        self.layer.is_none_or(|wanted| wanted == layer)
    }
}

/// One slot the two sides disagree on.
struct SlotChange {
    layer: usize,
    feature: usize,
    a: Option<larql_vindex::FeatureMeta>,
    b: Option<larql_vindex::FeatureMeta>,
    /// Side B dropped the slot's record: it is deleted there, or holds none.
    gone: bool,
}

impl SlotChange {
    fn row(&self) -> String {
        let token = |meta: &Option<larql_vindex::FeatureMeta>| {
            meta.as_ref()
                .map_or_else(|| "-".to_string(), |m| m.top_token.clone())
        };
        let status = match (&self.a, &self.b) {
            _ if self.gone => "removed",
            (None, Some(_)) => "added",
            (Some(a), Some(b)) if !same_record(a, b) => "modified",
            _ => "vectors",
        };
        format!(
            "L{:<7} F{:<7} {:<20} {:<20} {:>10}",
            self.layer,
            self.feature,
            token(&self.a),
            token(&self.b),
            status
        )
    }
}

fn same_record(a: &larql_vindex::FeatureMeta, b: &larql_vindex::FeatureMeta) -> bool {
    a.top_token == b.top_token && a.top_token_id == b.top_token_id && a.c_score == b.c_score
}

/// Every slot whose record, vectors or deletion differ, layer by layer. A
/// layer only one side has is all "added" or all "removed".
fn slot_changes(a: &DiffSide<'_>, b: &DiffSide<'_>, filter: &DiffFilter<'_>) -> Vec<SlotChange> {
    let mut layers = a.loaded_layers();
    layers.extend(b.loaded_layers());
    layers.sort_unstable();
    layers.dedup();
    let mut changes = Vec::new();
    for layer in layers.into_iter().filter(|l| filter.wants_layer(*l)) {
        for feature in 0..a.num_features(layer).max(b.num_features(layer)) {
            // `feature_meta` covers both heap (mutation overrides) and mmap
            // (the production read path).
            let (meta_a, meta_b) = (
                a.feature_meta(layer, feature),
                b.feature_meta(layer, feature),
            );
            // A deletion differs from a slot that never held a record, but not
            // the other way round: with no record on side B there is nothing
            // to put back.
            let deleted = b.is_deleted(layer, feature) && !a.is_deleted(layer, feature);
            let same = match (&meta_a, &meta_b) {
                (Some(x), Some(y)) => same_record(x, y),
                (None, None) => true,
                _ => false,
            } && a.vectors(layer, feature) == b.vectors(layer, feature)
                && !deleted;
            let wanted = |relation: &str| {
                a.is_relation(layer, feature, relation) || b.is_relation(layer, feature, relation)
            };
            if same || !filter.relation.is_none_or(wanted) {
                continue;
            }
            changes.push(SlotChange {
                layer,
                feature,
                gone: deleted || (meta_a.is_some() && meta_b.is_none()),
                a: meta_a,
                b: meta_b,
            });
        }
    }
    changes
}

/// One row for each KNN fact only one side holds.
fn fact_changes(a: &DiffSide<'_>, b: &DiffSide<'_>, filter: &DiffFilter<'_>) -> Vec<String> {
    let only_in = |here: &DiffSide<'_>, there: &DiffSide<'_>, status: &str| -> Vec<String> {
        let others = there.knn.ordered_entries();
        here.knn
            .ordered_entries()
            .into_iter()
            .filter(|(layer, _)| filter.wants_layer(*layer))
            .filter(|(_, entry)| {
                filter
                    .relation
                    .is_none_or(|relation| entry.relation.eq_ignore_ascii_case(relation))
            })
            .filter(|(layer, entry)| {
                !others
                    .iter()
                    .any(|(l, other)| l == layer && patch::same_entry(entry, other))
            })
            .map(|(layer, entry)| {
                format!(
                    "L{layer:<7} {:<8} {} —[{}]→ {} {status:>10}",
                    "KNN", entry.entity, entry.relation, entry.target_token
                )
            })
            .collect()
    };
    let mut rows = only_in(a, b, "removed");
    rows.extend(only_in(b, a, "added"));
    rows
}

#[cfg(test)]
mod tests;
