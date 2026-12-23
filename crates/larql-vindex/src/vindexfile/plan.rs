//! Turn a Vindexfile into the ordered edits a build applies to its base.
//!
//! Planning reads the Vindexfile's inputs and refuses, by name, every
//! directive a build could not carry into its output. It writes nothing and
//! loads no weights: applying the steps and storing the result is the
//! caller's, through the same session that serves `APPLY PATCH`, `INSERT`
//! and `COMPILE`.

use std::path::{Path, PathBuf};

use super::facts::{Fact, InstalledFacts};
use super::{Vindexfile, VindexfileDirective};
use crate::error::VindexError;
use crate::format::filenames::KNN_STORE_BIN;
use crate::format::huggingface::{is_hf_path, resolve_hf_vindex_complete};
use crate::patch::core::{PatchOp, VindexPatch};
use crate::patch::knn_store::KnnStore;

/// Patch format version of the deletions a plan writes.
const PATCH_VERSION: u32 = 1;

/// A build: the base it starts from and the edits to apply, in order.
#[derive(Debug, Clone)]
pub struct VindexfilePlan {
    /// The base vindex's directory. A build only reads it.
    pub base: PathBuf,
    pub steps: Vec<VindexfileStep>,
}

/// One edit of a build.
#[derive(Debug, Clone)]
pub enum VindexfileStep {
    /// Apply the `.vlp` at `path`, which the Vindexfile calls `reference`.
    ApplyPatch { reference: String, path: PathBuf },
    /// Assert a fact.
    Insert {
        entity: String,
        relation: String,
        target: String,
    },
    /// Delete the feature slots a patch installed a fact in.
    DeleteSlots(VindexPatch),
    /// Delete the asserted fact the retrieval store holds under this pair.
    DeleteFact { entity: String, relation: String },
}

/// Plan the build of `vf`, or of its `stage` on top of the shared directives.
pub fn plan_vindexfile_build(
    vf: &Vindexfile,
    stage: Option<&str>,
    working_dir: &Path,
) -> Result<VindexfilePlan, VindexError> {
    let directives = selected_directives(vf, stage)?;
    refuse_uncarried(&directives)?;
    let base = resolve_base(base_reference(&directives)?, working_dir)?;

    let mut installed = InstalledFacts::default();
    let store = base.join(KNN_STORE_BIN);
    if store.exists() {
        installed.record_store(&KnnStore::load(&store).map_err(VindexError::Parse)?);
    }

    let mut steps = Vec::new();
    for directive in directives {
        match directive {
            VindexfileDirective::Patch(reference) => {
                let path = resolve_local_path(reference, working_dir)?;
                let patch = VindexPatch::load(&path)?;
                installed.record_patch(&patch.base_model, &patch.operations);
                steps.push(VindexfileStep::ApplyPatch {
                    reference: reference.clone(),
                    path,
                });
            }
            VindexfileDirective::Insert {
                entity,
                relation,
                target,
            } => {
                installed.install_retrieval(entity, relation, target);
                steps.push(VindexfileStep::Insert {
                    entity: entity.clone(),
                    relation: relation.clone(),
                    target: target.clone(),
                });
            }
            VindexfileDirective::Delete {
                entity,
                relation,
                target,
            } => steps.extend(plan_delete(&mut installed, entity, relation, target)?),
            // FROM is resolved above, and the rest were refused there.
            VindexfileDirective::From(_)
            | VindexfileDirective::Labels(_)
            | VindexfileDirective::Expose(_) => {}
        }
    }
    Ok(VindexfilePlan { base, steps })
}

/// The shared directives, followed by those of `stage` when one is named.
fn selected_directives<'a>(
    vf: &'a Vindexfile,
    stage: Option<&str>,
) -> Result<Vec<&'a VindexfileDirective>, VindexError> {
    let mut directives: Vec<&VindexfileDirective> = vf.directives.iter().collect();
    if let Some(name) = stage {
        let stage = vf
            .stages
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| VindexError::Parse(format!("stage not found: {name}")))?;
        directives.extend(&stage.directives);
    }
    Ok(directives)
}

/// The one `FROM` reference. Two would leave one base silently unused.
fn base_reference<'a>(directives: &[&'a VindexfileDirective]) -> Result<&'a str, VindexError> {
    let mut bases = directives.iter().filter_map(|d| match d {
        VindexfileDirective::From(reference) => Some(reference.as_str()),
        _ => None,
    });
    let base = bases
        .next()
        .ok_or_else(|| VindexError::Parse("Vindexfile missing FROM directive".into()))?;
    match bases.next() {
        None => Ok(base),
        Some(second) => Err(VindexError::Parse(format!(
            "a build starts from one base, and this Vindexfile names two: FROM {base} and FROM \
             {second}. Remove one, or carry its edits as a PATCH"
        ))),
    }
}

/// Refuse the directives the output has no way to hold.
fn refuse_uncarried(directives: &[&VindexfileDirective]) -> Result<(), VindexError> {
    for directive in directives {
        let refusal = match directive {
            VindexfileDirective::Labels(reference) => format!(
                "LABELS {reference}: a build does not store a labels file in its output. Remove \
                 the directive, and keep the labels beside the built vindex"
            ),
            VindexfileDirective::Expose(levels) => format!(
                "EXPOSE {}: a build does not change what its base holds; the output has the \
                 base's extract level. Remove the directive, and build FROM a base of the level \
                 you want",
                levels.join(" ")
            ),
            // A repo resolves to a directory of vindex files, and nothing says
            // which file of a patch repo is the patch.
            VindexfileDirective::Patch(reference) if is_hf_path(reference) => format!(
                "PATCH {reference}: a build does not fetch patches from HuggingFace. Download the \
                 .vlp file and name its local path"
            ),
            _ => continue,
        };
        return Err(VindexError::Parse(refusal));
    }
    Ok(())
}

fn plan_delete(
    installed: &mut InstalledFacts,
    entity: &str,
    relation: &str,
    target: &str,
) -> Result<Vec<VindexfileStep>, VindexError> {
    let removal = installed.remove(&Fact::new(entity, Some(relation), target))?;
    if removal.is_empty() {
        return Err(VindexError::Parse(format!(
            "DELETE (\"{entity}\", \"{relation}\", \"{target}\"): no INSERT or PATCH in this \
             Vindexfile installed that fact, and the base's retrieval store does not hold it. A \
             feature of the base vindex has no entity or relation to match, so it cannot be \
             deleted by fact; delete it by slot with a PATCH"
        )));
    }
    let mut steps = Vec::new();
    if !removal.slots.is_empty() {
        steps.push(VindexfileStep::DeleteSlots(VindexPatch {
            version: PATCH_VERSION,
            base_model: removal.base_model,
            base_checksum: None,
            created_at: String::new(),
            description: Some(format!("DELETE {entity} {relation} {target}")),
            author: None,
            tags: Vec::new(),
            operations: removal
                .slots
                .into_iter()
                .map(|(layer, feature)| PatchOp::Delete {
                    layer,
                    feature,
                    reason: None,
                })
                .collect(),
        }));
    }
    if removal.retrieval {
        steps.push(VindexfileStep::DeleteFact {
            entity: entity.to_string(),
            relation: relation.to_string(),
        });
    }
    Ok(steps)
}

/// Resolve the `FROM` reference. An `hf://` base is fetched whole, weights
/// included, into the HuggingFace cache: a build copies every file of it.
pub(super) fn resolve_base(path: &str, working_dir: &Path) -> Result<PathBuf, VindexError> {
    if is_hf_path(path) {
        return resolve_hf_vindex_complete(path);
    }
    resolve_local_path(path, working_dir)
}

/// Resolve a path relative to the Vindexfile's directory.
pub(super) fn resolve_local_path(path: &str, working_dir: &Path) -> Result<PathBuf, VindexError> {
    if path.starts_with("https://") || path.starts_with("http://") {
        return Err(VindexError::Parse(format!(
            "remote URLs not yet implemented in Vindexfile: {path} \
             — download manually and use a local path"
        )));
    }
    let resolved = working_dir.join(path);
    if !resolved.exists() {
        return Err(VindexError::Parse(format!(
            "path not found: {}",
            resolved.display()
        )));
    }
    Ok(resolved)
}
