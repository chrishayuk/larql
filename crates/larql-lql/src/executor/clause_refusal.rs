//! Refusing a clause the bound backend does not implement.
//!
//! A clause that is parsed and then dropped gives an answer to a different
//! statement with nothing to say so. Every executor that cannot honour a
//! clause names it here before anything runs.

use crate::error::LqlError;

/// How a refusal names the `USE REMOTE` binding.
pub(crate) const ON_REMOTE: &str = "on a remote backend";
/// How a refusal names a VINDEX3 binding.
pub(crate) const ON_VINDEX3: &str = "on a VINDEX3 container";
/// How a refusal names a `USE MODEL` binding.
pub(crate) const ON_WEIGHTS: &str = "on live model weights (USE MODEL)";
/// How a refusal names a clause no backend implements.
pub(crate) const ANYWHERE: &str = "by this statement";

/// Refuse `statement` if any clause of `clauses` was given: each is the
/// clause's name and whether the statement carries it. `wherever` completes
/// "… not supported".
pub(crate) fn refuse_clauses(
    statement: &str,
    wherever: &str,
    clauses: &[(&str, bool)],
) -> Result<(), LqlError> {
    let given: Vec<&str> = clauses
        .iter()
        .filter(|(_, given)| *given)
        .map(|(name, _)| *name)
        .collect();
    if given.is_empty() {
        return Ok(());
    }
    Err(LqlError::Execution(format!(
        "{statement}: {} not supported {wherever}, so nothing was run; drop the clause to run \
         the rest of the statement",
        given.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_given_clauses_are_refused_and_each_is_named() {
        assert!(refuse_clauses("WALK", ON_REMOTE, &[("MODE DENSE", false)]).is_ok());
        let error = refuse_clauses(
            "WALK",
            ON_REMOTE,
            &[("MODE DENSE", true), ("TOP", false), ("COMPARE", true)],
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("WALK: MODE DENSE, COMPARE not supported on a remote backend"),
            "{error}"
        );
        assert!(!error.contains("TOP"), "{error}");
    }
}
