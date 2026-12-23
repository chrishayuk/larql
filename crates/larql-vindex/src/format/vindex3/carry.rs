//! The files a derived container takes from its source unchanged.
//!
//! COMPILE, COMPACT and REPRESENT each write a new container beside an old
//! one, and each used to keep its own list of what travels besides the
//! segments. The lists disagreed: a table the index still named was left
//! behind, so the output refused to open, and the generation config and
//! chat template vanished, so it opened and answered differently. This is
//! the one list.

use std::collections::BTreeSet;
use std::path::Path;

use super::encode::checkpoint::CHECKPOINT_CAPABILITY_FILES;
use super::index::Vindex3Index;
use super::write::MOE_MANIFEST_JSON;
use crate::error::VindexError;

/// The sidecar files `index` names, segments and graph apart. An index
/// that travels must take every one of them along: a reader refuses a
/// table that is named and absent.
fn named_sidecars(index: &Vindex3Index) -> impl Iterator<Item = &str> {
    [
        &index.moe_manifest,
        &index.auxiliary_references,
        &index.representation_attestations,
        &index.weight_patches,
    ]
    .into_iter()
    .filter_map(|name| name.as_deref())
}

/// Files that carry a capability or a programme and are recognised by
/// name, whether or not the index names them.
fn recognised_sidecars<'a>() -> impl Iterator<Item = &'a str> {
    CHECKPOINT_CAPABILITY_FILES
        .into_iter()
        .chain([MOE_MANIFEST_JSON])
}

/// Everything besides segments, graph and index that a container derived
/// from one with this `index` keeps.
pub(super) fn carried_sidecars(index: &Vindex3Index) -> BTreeSet<String> {
    named_sidecars(index)
        .chain(recognised_sidecars())
        .map(str::to_string)
        .collect()
}

/// Refuse a source that lacks a sidecar its own index names, before a
/// derived container repeats the broken promise.
pub(super) fn check_named_sidecars(src: &Path, index: &Vindex3Index) -> Result<(), VindexError> {
    for name in named_sidecars(index) {
        if !src.join(name).exists() {
            return Err(VindexError::Parse(format!(
                "the index names `{name}`, which is missing from the source container {}",
                src.display()
            )));
        }
    }
    Ok(())
}

/// Copy [`carried_sidecars`] and `also` from `src` into `out`. A
/// recognised file the source does not hold is skipped; one the index
/// names is an error. Copied, not linked: these are small, and a caller
/// may rewrite one in the output.
pub(super) fn copy_sidecars(
    src: &Path,
    out: &Path,
    index: &Vindex3Index,
    also: &[&str],
) -> Result<(), VindexError> {
    check_named_sidecars(src, index)?;
    let mut names = carried_sidecars(index);
    names.extend(also.iter().map(|name| name.to_string()));
    for name in names {
        let from = src.join(&name);
        if from.exists() {
            std::fs::copy(&from, super::container_path::prepare_write(out, &name)?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
