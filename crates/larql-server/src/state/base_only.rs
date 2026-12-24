//! The unpatched index, for the routes that can read nothing else.
//!
//! The generation loops and the quantised FFN read the base index directly.
//! They do not see the patch overlay, so on a patched model they would answer
//! as if the patches had not been applied. They ask here, and are refused.

use larql_vindex::{PatchedVindex, VectorIndex};

use crate::error::ServerError;

/// The base index of `patched`, or a refusal when `patched` holds edits that
/// `surface` would ignore.
pub fn base_only<'a>(
    patched: &'a PatchedVindex,
    surface: &str,
) -> Result<&'a VectorIndex, ServerError> {
    let edited = patched.has_vector_or_meta_overrides()
        || !patched.knn_store.same_entries(patched.base_knn());
    if edited {
        return Err(ServerError::Conflict(format!(
            "this model has edits applied (patches or inserts), and {surface} reads only the \
             unpatched weights, so it would answer without them. Remove the patches \
             (DELETE /v1/patches/{{name}}), ask POST /v1/infer, which applies them, or serve a \
             vindex they were compiled into (COMPILE CURRENT INTO VINDEX)"
        )));
    }
    Ok(patched.base())
}
