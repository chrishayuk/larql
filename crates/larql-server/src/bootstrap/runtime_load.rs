//! What `POST /v1/runtime/model` may load, and with which options.
//!
//! A model loaded at runtime runs under the flags this server was started
//! with. Without that, a `--no-infer` or `--layers 0-9` server would serve
//! the replacement in full.

use std::path::Path;

use super::models::check_memory;
use super::SourceKind;
use super::{classify_source, load_artifact, BoxError, Cli, LoadVindexOptions, LoadedArtifact};
use crate::state::RouterTopology;

pub const ALLOW_MODEL_SOURCE_FLAG: &str = "--allow-model-source";

/// The sources `POST /v1/runtime/model` accepts (`--allow-model-source`).
/// None named means any, as before the flag existed.
#[derive(Clone, Debug, Default)]
pub struct ModelSources(Vec<String>);

impl ModelSources {
    pub fn new(allowed: Vec<String>) -> Self {
        Self(allowed)
    }

    pub fn is_unrestricted(&self) -> bool {
        self.0.is_empty()
    }

    /// Refuse `source` unless one of the named sources covers it.
    pub fn check(&self, source: &str) -> Result<(), String> {
        if self.is_unrestricted() {
            return Ok(());
        }
        let kind = classify_source(source);
        let covered = self
            .0
            .iter()
            .filter(|allowed| classify_source(allowed) == kind)
            .any(|allowed| match kind {
                SourceKind::Local => is_inside(source, allowed),
                SourceKind::Hf => repo_is_under(source, allowed),
                SourceKind::Registry => source == allowed,
            });
        if covered {
            return Ok(());
        }
        Err(format!(
            "'{source}' is not a model source this server may load. It was started with \
             {ALLOW_MODEL_SOURCE_FLAG} for: {}",
            self.0.join(", ")
        ))
    }
}

/// Whether the local path `source` is `allowed` or inside it, with symbolic
/// links and `..` resolved. A path that does not exist is not inside.
fn is_inside(source: &str, allowed: &str) -> bool {
    let resolved = |path: &str| Path::new(path).canonicalize().ok();
    match (resolved(source), resolved(allowed)) {
        (Some(source), Some(allowed)) => source.starts_with(allowed),
        _ => false,
    }
}

/// Whether `source` is the repository `allowed`, a revision of it, or in the
/// organisation `allowed` names. `hf://org` does not cover `hf://org-two`.
fn repo_is_under(source: &str, allowed: &str) -> bool {
    if source.split('/').any(|part| part == "..") {
        return false;
    }
    match source.strip_prefix(allowed.trim_end_matches('/')) {
        Some(rest) => rest.is_empty() || rest.starts_with(['/', '@']),
        None => false,
    }
}

/// The boot flags a runtime load keeps.
#[derive(Clone, Default)]
pub struct RuntimeLoadPolicy {
    pub options: LoadVindexOptions,
    pub sources: ModelSources,
    /// The memory pre-flight's headroom, or `None` when the server was started
    /// without the check (`--no-memcheck`, `--lazy-weights`).
    pub memcheck_headroom_mib: Option<u64>,
}

impl RuntimeLoadPolicy {
    pub fn from_cli(cli: &Cli, options: LoadVindexOptions) -> Self {
        Self {
            options,
            sources: ModelSources::new(cli.allow_model_source.clone()),
            memcheck_headroom_mib: (!cli.no_memcheck && !cli.lazy_weights)
                .then_some(cli.memcheck_headroom_mib),
        }
    }

    /// Load `source` on `backend` under the boot flags.
    pub fn load(
        &self,
        source: &str,
        backend: crate::vindex3::V3Backend,
    ) -> Result<LoadedArtifact, BoxError> {
        self.sources.check(source)?;
        let artifact = load_artifact(
            source,
            LoadVindexOptions {
                v3_backend: backend,
                ..self.options.clone()
            },
        )?;
        if let (LoadedArtifact::V2(model), Some(headroom)) = (&artifact, self.memcheck_headroom_mib)
        {
            check_memory(headroom, &[model.as_ref()])?;
        }
        Ok(artifact)
    }
}

/// Said at startup when anyone who can reach this server's address can make it
/// load a model from anywhere, including one it has to download.
pub(super) fn open_sources_warning(cli: &Cli, topology: RouterTopology) -> Option<String> {
    let mounted = topology == RouterTopology::SingleModel && !cli.public_explorer;
    if !mounted || cli.binds_loopback() || !cli.allow_model_source.is_empty() {
        return None;
    }
    Some(format!(
        "POST /v1/runtime/model accepts any local path, registry name or hf:// repository. \
         Name the ones it may load with {ALLOW_MODEL_SOURCE_FLAG} (repeatable)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;

    fn allowing(sources: &[&str]) -> ModelSources {
        ModelSources::new(sources.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn with_no_list_any_source_is_accepted() {
        for source in ["/any/where", "hf://any/repo", "a-registry-name"] {
            assert_eq!(ModelSources::default().check(source), Ok(()));
        }
    }

    #[test]
    fn a_repository_is_covered_by_its_organisation_or_itself() {
        let sources = allowing(&["hf://org", "hf://other/repo"]);
        for ok in ["hf://org/a", "hf://org/a@main", "hf://other/repo@v1"] {
            assert_eq!(sources.check(ok), Ok(()), "{ok}");
        }
        for bad in [
            "hf://org-two/a",
            "hf://other/repo-two",
            "hf://other/x",
            "hf://org/../other",
            "org-name",
            "/org",
        ] {
            let refusal = sources.check(bad).expect_err(bad);
            assert!(refusal.contains(ALLOW_MODEL_SOURCE_FLAG), "{refusal}");
        }
    }

    #[test]
    fn a_registry_name_covers_only_itself() {
        // A name is a registry source only once the registry has claimed it.
        let registry = larql_vindex::registry::production_registry();
        let mut names = registry.models.keys().map(String::as_str);
        let (named, other) = (names.next().expect("one"), names.next().expect("two"));
        let sources = allowing(&[named]);
        assert_eq!(sources.check(named), Ok(()));
        assert!(sources.check(other).is_err());
    }

    #[test]
    fn a_directory_covers_what_is_really_inside_it() {
        let root = tempfile::tempdir().expect("tempdir");
        let allowed = root.path().join("models");
        let outside = root.path().join("private");
        std::fs::create_dir_all(allowed.join("a.vindex")).expect("mkdir");
        std::fs::create_dir_all(&outside).expect("mkdir");
        let text = |path: &Path| path.to_str().expect("utf-8").to_string();

        let sources = ModelSources::new(vec![text(&allowed)]);
        assert_eq!(sources.check(&text(&allowed.join("a.vindex"))), Ok(()));
        for bad in [
            outside.clone(),
            allowed.join("../private"),
            allowed.join("missing"),
        ] {
            assert!(sources.check(&text(&bad)).is_err(), "{}", bad.display());
        }
    }

    #[test]
    fn the_boot_flags_carry_over() {
        let cli = Cli::parse_from(["larql-server", "/m", "--no-infer", "--no-memcheck"]);
        let options = super::super::models::load_options(&cli).expect("options");
        let policy = RuntimeLoadPolicy::from_cli(&cli, options);
        assert!(policy.options.no_infer);
        assert_eq!(policy.memcheck_headroom_mib, None);
    }

    #[test]
    fn an_open_server_is_warned_about_its_open_sources() {
        let warns = |args: &[&str]| {
            let all = ["larql-server", "/m"].iter().chain(args);
            let cli = Cli::parse_from(all);
            open_sources_warning(&cli, RouterTopology::SingleModel).is_some()
        };
        assert!(warns(&["--host", "0.0.0.0"]));
        assert!(!warns(&["--host", "127.0.0.1"]));
        assert!(!warns(&["--host", "0.0.0.0", "--allow-model-source", "/m"]));
    }
}
