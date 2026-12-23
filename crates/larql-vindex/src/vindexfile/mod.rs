//! Vindexfile — declarative model builds.
//!
//! A Vindexfile is like a Dockerfile for model knowledge: a base vindex plus
//! the patches and inline edits to apply to it.
//!
//! ```text
//! FROM hf://chrishayuk/gemma-3-4b-it-vindex
//! PATCH ./patches/company-facts.vlp
//! INSERT ("Acme Corp", "headquarters", "London")
//! DELETE entity = "Acme Corp" AND relation = "competitor" AND target = "WrongCo"
//! ```
//!
//! `DELETE` removes a fact that an earlier `INSERT` or `PATCH` installed, or
//! that the base's retrieval store holds, matched on entity, relation and
//! target exactly. A feature of the base vindex carries only its target
//! token, so it cannot be deleted by fact, and a `DELETE` that matches
//! nothing fails the build.
//!
//! `LABELS` and `EXPOSE` parse, and [`plan_vindexfile_build`] refuses them:
//! a build's output has nowhere to keep what they ask for.

mod facts;
mod parser;
mod plan;

#[cfg(test)]
mod tests;

pub use parser::{
    parse_vindexfile, parse_vindexfile_str, Vindexfile, VindexfileDirective, VindexfileStage,
};
pub use plan::{plan_vindexfile_build, VindexfilePlan, VindexfileStep};
