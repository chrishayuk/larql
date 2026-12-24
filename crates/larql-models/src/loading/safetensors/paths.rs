//! Resolving a model reference to a directory on disk.
//!
//! Split out of `safetensors.rs` (ROADMAP H5b). This is the one concern in
//! that file with nothing to do with tensor formats — it answers "where is
//! the model", not "how is it encoded".

use std::path::{Path, PathBuf};

use crate::detect::ModelError;

use super::shards::{refuse_missing_shards, safetensors_in};
use super::{CONFIG_JSON, MODEL_PREFIX, SNAPSHOTS_DIR};

/// The cache file holding the commit `main` was at when last fetched.
const REFS_MAIN: &str = "refs/main";

/// Return the HuggingFace hub cache directory, respecting env-var overrides.
///
/// Priority (matches Python `huggingface_hub`):
/// 1. `HF_HUB_CACHE` — exact cache dir
/// 2. `HF_HOME` — HF home; hub cache = `$HF_HOME/hub`
/// 3. `HOME` (Unix) / `USERPROFILE` (Windows) — `~/.cache/huggingface/hub`
fn hf_hub_cache() -> PathBuf {
    if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        return PathBuf::from(hf_home).join("hub");
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    home.join(".cache").join("huggingface").join("hub")
}

/// Resolve a HuggingFace model ID or path to a local directory or GGUF file.
pub fn resolve_model_path(model: &str) -> Result<PathBuf, ModelError> {
    let path = PathBuf::from(model);
    if path.is_dir() {
        return Ok(path);
    }
    // Single GGUF file
    if path.is_file() && path.extension().is_some_and(|ext| ext == "gguf") {
        return Ok(path);
    }

    // Try HuggingFace cache — resolve location using the same env-var priority
    // as the Python huggingface_hub library: HF_HUB_CACHE > HF_HOME > home dir.
    let repo = hf_hub_cache().join(format!("{MODEL_PREFIX}{}", model.replace('/', "--")));
    match cached_snapshot(&repo, model)? {
        Some(snapshot) => {
            // A download that fetched only the metadata is a usable config
            // directory; one that fetched some of the weights is not a model.
            if !safetensors_in(&snapshot)?.is_empty() {
                refuse_missing_shards(&snapshot)?;
            }
            Ok(snapshot)
        }
        None => Err(ModelError::NotADirectory(path)),
    }
}

/// The snapshot of a cached repository that `main` points at.
///
/// A cache keeps every revision it ever fetched. Without a `main` ref a lone
/// snapshot is unambiguous; several are refused, because directory order says
/// nothing about which one was meant.
fn cached_snapshot(repo: &Path, model: &str) -> Result<Option<PathBuf>, ModelError> {
    let snapshots = repo.join(SNAPSHOTS_DIR);
    if !snapshots.is_dir() {
        return Ok(None);
    }
    if let Ok(commit) = std::fs::read_to_string(repo.join(REFS_MAIN)) {
        let current = snapshots.join(commit.trim());
        if is_model_snapshot(&current) {
            return Ok(Some(current));
        }
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&snapshots)?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| is_model_snapshot(path))
        .collect();
    candidates.sort();
    if candidates.len() > 1 {
        return Err(ModelError::Parse(format!(
            "{model} has {} cached snapshots and no usable `{REFS_MAIN}` to choose between them; \
             pass the snapshot directory itself (in {})",
            candidates.len(),
            snapshots.display()
        )));
    }
    Ok(candidates.pop())
}

fn is_model_snapshot(dir: &Path) -> bool {
    dir.is_dir()
        && (dir.join(CONFIG_JSON).exists()
            || safetensors_in(dir).is_ok_and(|files| !files.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::Mutex;
    use tempfile::TempDir;

    static HOME_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn resolve_model_path_existing_dir() {
        let dir = TempDir::new().unwrap();
        let result = resolve_model_path(dir.path().to_str().unwrap()).unwrap();
        assert_eq!(result, dir.path());
    }

    #[test]
    fn resolve_model_path_existing_gguf_file() {
        let dir = TempDir::new().unwrap();
        let gguf = dir.path().join("model.gguf");
        fs::write(&gguf, b"").unwrap();
        let result = resolve_model_path(gguf.to_str().unwrap()).unwrap();
        assert_eq!(result, gguf);
    }

    #[test]
    fn resolve_model_path_nonexistent_returns_error() {
        // Use a temp dir that we immediately drop, so the path is guaranteed
        // not to exist on any OS — no hardcoded Unix-style paths.
        let dir = TempDir::new().unwrap();
        let gone = dir.path().join("subdir_that_was_never_created");
        drop(dir);
        let result = resolve_model_path(gone.to_str().unwrap());
        assert!(result.is_err());
    }

    #[test]
    fn resolve_model_path_hf_cache_with_safetensors() {
        let _lock = HOME_LOCK.lock().unwrap();
        let home = TempDir::new().unwrap();
        let snapshot = home
            .path()
            .join(".cache")
            .join("huggingface")
            .join("hub")
            .join("models--org--name")
            .join("snapshots")
            .join("abc123");
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(snapshot.join("model.safetensors"), b"").unwrap();
        std::env::set_var("HOME", home.path().to_str().unwrap());
        let result = resolve_model_path("org/name").unwrap();
        std::env::remove_var("HOME");
        assert_eq!(result, snapshot);
    }

    /// A cached repository holding one config-only snapshot per name.
    fn cached_repo(commits: &[&str]) -> TempDir {
        let repo = TempDir::new().unwrap();
        for commit in commits {
            let snapshot = repo.path().join(SNAPSHOTS_DIR).join(commit);
            fs::create_dir_all(&snapshot).unwrap();
            fs::write(snapshot.join(CONFIG_JSON), b"{}").unwrap();
        }
        repo
    }

    fn point_main_at(repo: &TempDir, commit: &str) {
        fs::create_dir_all(repo.path().join("refs")).unwrap();
        fs::write(repo.path().join(REFS_MAIN), format!("{commit}\n")).unwrap();
    }

    #[test]
    fn the_snapshot_main_points_at_is_used() {
        let commits = ["aaa", "bbb", "ccc"];
        let repo = cached_repo(&commits);
        // Every choice, so that no directory order can pass by luck.
        for commit in commits {
            point_main_at(&repo, commit);
            let snapshot = cached_snapshot(repo.path(), "org/name").unwrap().unwrap();
            assert!(snapshot.ends_with(commit), "{}", snapshot.display());
        }
    }

    #[test]
    fn several_snapshots_without_a_usable_ref_are_refused() {
        let repo = cached_repo(&["aaa", "bbb"]);
        let refusal = |repo: &TempDir| {
            cached_snapshot(repo.path(), "org/name")
                .unwrap_err()
                .to_string()
        };
        assert!(refusal(&repo).contains("org/name has 2 cached snapshots"));
        point_main_at(&repo, "gone");
        assert!(refusal(&repo).contains(REFS_MAIN));
    }

    #[test]
    fn an_unknown_repository_has_no_snapshot() {
        let repo = TempDir::new().unwrap();
        assert!(cached_snapshot(repo.path(), "org/name").unwrap().is_none());
        fs::create_dir_all(repo.path().join(SNAPSHOTS_DIR).join("empty")).unwrap();
        assert!(cached_snapshot(repo.path(), "org/name").unwrap().is_none());
    }

    /// An interrupted download: the index names a shard that never arrived.
    #[test]
    fn a_partly_downloaded_snapshot_is_refused() {
        let _lock = HOME_LOCK.lock().unwrap();
        let hub = TempDir::new().unwrap();
        let snapshot = hub.path().join("models--org--name/snapshots/abc");
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(snapshot.join(CONFIG_JSON), b"{}").unwrap();
        fs::write(
            snapshot.join("model.safetensors.index.json"),
            br#"{"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}"#,
        )
        .unwrap();
        let prior_hub = std::env::var_os("HF_HUB_CACHE");
        std::env::set_var("HF_HUB_CACHE", hub.path());
        let config_only = resolve_model_path("org/name");
        fs::write(snapshot.join("a.safetensors"), b"").unwrap();
        let partial = resolve_model_path("org/name");
        match prior_hub {
            Some(v) => std::env::set_var("HF_HUB_CACHE", v),
            None => std::env::remove_var("HF_HUB_CACHE"),
        }
        assert_eq!(config_only.unwrap(), snapshot);
        let err = partial.unwrap_err().to_string();
        assert!(err.contains("b.safetensors"), "{err}");
    }

    #[test]
    fn hf_hub_cache_honours_hf_hub_cache_env() {
        let _lock = HOME_LOCK.lock().unwrap();
        let tmp = TempDir::new().unwrap();
        let prior_hub = std::env::var_os("HF_HUB_CACHE");
        let prior_home_var = std::env::var_os("HF_HOME");
        std::env::set_var("HF_HUB_CACHE", tmp.path());
        // HF_HUB_CACHE wins over HF_HOME — clear it to avoid ambiguity.
        std::env::remove_var("HF_HOME");
        let got = hf_hub_cache();
        match prior_hub {
            Some(v) => std::env::set_var("HF_HUB_CACHE", v),
            None => std::env::remove_var("HF_HUB_CACHE"),
        }
        if let Some(v) = prior_home_var {
            std::env::set_var("HF_HOME", v);
        }
        assert_eq!(got, tmp.path());
    }

    #[test]
    fn hf_hub_cache_honours_hf_home_env_when_hub_cache_unset() {
        let _lock = HOME_LOCK.lock().unwrap();
        let tmp = TempDir::new().unwrap();
        let prior_hub = std::env::var_os("HF_HUB_CACHE");
        let prior_home_var = std::env::var_os("HF_HOME");
        // HF_HUB_CACHE must be unset for the HF_HOME branch to fire.
        std::env::remove_var("HF_HUB_CACHE");
        std::env::set_var("HF_HOME", tmp.path());
        let got = hf_hub_cache();
        match prior_hub {
            Some(v) => std::env::set_var("HF_HUB_CACHE", v),
            None => std::env::remove_var("HF_HUB_CACHE"),
        }
        match prior_home_var {
            Some(v) => std::env::set_var("HF_HOME", v),
            None => std::env::remove_var("HF_HOME"),
        }
        assert_eq!(got, tmp.path().join("hub"));
    }

    #[test]
    fn resolve_model_path_hf_cache_fallback_config_json() {
        let _lock = HOME_LOCK.lock().unwrap();
        let home = TempDir::new().unwrap();
        let snapshot = home
            .path()
            .join(".cache")
            .join("huggingface")
            .join("hub")
            .join("models--org--model")
            .join("snapshots")
            .join("def456");
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(snapshot.join("config.json"), b"{}").unwrap();
        std::env::set_var("HOME", home.path().to_str().unwrap());
        let result = resolve_model_path("org/model").unwrap();
        std::env::remove_var("HOME");
        assert_eq!(result, snapshot);
    }
}
