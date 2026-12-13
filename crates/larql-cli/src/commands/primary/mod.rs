//! Primary user-facing verbs: `run`, `pull`, `list`, `show`, `rm`.
//!
//! These wrap the lower-level `extraction::*` commands behind a slimmer
//! flag set and ollama-style ergonomics. Research/power-user tooling lives
//! under `larql dev <subcmd>`.

pub mod accuracy_cmd;
pub mod bench;
pub mod cache;
pub mod capabilities_cmd;
pub mod card_cmd;
pub(crate) mod continuation;
pub mod dec_bench;
pub mod diag_cmd;
pub mod doctor;
pub mod hf_auto;
pub mod inspect_hf_cmd;
#[cfg(feature = "research")]
pub mod k3_ledger;
pub mod link_cmd;
pub mod list_cmd;
pub mod lql_help;
pub mod lql_session;
pub mod model_cmd;
#[cfg(feature = "research")]
pub mod optimizer_mcp;
pub mod publish_cmd;
pub mod pull_cmd;
pub mod recipe_cmd;
pub mod registry_cmd;
pub mod rm_cmd;
pub mod run_cmd;
pub mod run_cmd_image;
pub mod run_cmd_speak;
pub mod run_cmd_vindex3;
pub mod serve_cmd;
pub mod serve_resolve;
pub mod server_capabilities_cmd;
#[cfg(unix)]
pub mod session_service;
pub mod shannon_cmd;
pub mod shannon_trace;
pub mod show_cmd;
pub mod slice_cmd;
pub mod speak_serve;
pub mod vindex3_cmd;
