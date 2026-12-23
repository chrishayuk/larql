//! An `hf://` base arrives complete, against a local server.

use super::*;
use crate::format::filenames::{GATE_VECTORS_BIN, INDEX_JSON};
use mockito::Matcher;
use serial_test::serial;

/// Points the Hub client at `endpoint` with an empty cache, and restores the
/// variables on drop. Tests that use it are serial: the environment is shared.
struct HubEnv {
    previous: Vec<(&'static str, Option<String>)>,
    _cache: tempfile::TempDir,
}

impl HubEnv {
    fn new(endpoint: &str) -> Self {
        let cache = tempfile::tempdir().unwrap();
        let home = cache.path().to_str().unwrap();
        let settings = [
            ("HF_ENDPOINT", Some(endpoint)),
            ("HF_HOME", Some(home)),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_TOKEN", None),
        ];
        let previous = settings
            .iter()
            .map(|(name, _)| (*name, std::env::var(name).ok()))
            .collect();
        settings.iter().for_each(|(name, value)| set(name, *value));
        Self {
            previous,
            _cache: cache,
        }
    }
}

impl Drop for HubEnv {
    fn drop(&mut self) {
        for (name, value) in &self.previous {
            set(name, value.as_deref());
        }
    }
}

fn set(name: &str, value: Option<&str>) {
    match value {
        Some(value) => std::env::set_var(name, value),
        None => std::env::remove_var(name),
    }
}

/// Serve `body` as `file` of whatever repo is asked for.
fn serve(server: &mut mockito::ServerGuard, file: &str, body: &[u8]) -> mockito::Mock {
    let path = Matcher::Regex(format!("/{}$", file.replace('.', r"\.")));
    server
        .mock("GET", path)
        .with_header("ETag", &format!("\"{file}\""))
        .with_header("X-Repo-Commit", "deadbeefcafebabe")
        .with_header("Content-Range", &format!("bytes 0-0/{}", body.len()))
        .with_header("Accept-Ranges", "bytes")
        .with_body(body)
        .create()
}

/// Fetching only the metadata left a build with a base it could not open.
#[test]
#[serial]
fn an_hf_base_is_fetched_with_its_weights() {
    let mut server = mockito::Server::new();
    let _env = HubEnv::new(&server.url());
    let _index = serve(&mut server, INDEX_JSON, br#"{"version":2}"#);
    let _gate = serve(&mut server, GATE_VECTORS_BIN, b"gate rows");

    let dir = workspace();
    let base = VindexfileDirective::From("hf://owner/base".into());
    let plan = plan(dir.path(), vec![base]).unwrap();
    assert_eq!(
        std::fs::read(plan.base.join(GATE_VECTORS_BIN)).unwrap(),
        b"gate rows"
    );
}

#[test]
#[serial]
fn an_hf_base_that_is_not_there_is_an_error() {
    let server = mockito::Server::new();
    let _env = HubEnv::new(&server.url());
    let dir = workspace();
    let base = VindexfileDirective::From("hf://owner/absent".into());
    let err = plan(dir.path(), vec![base]).unwrap_err();
    assert!(err.contains("hf://owner/absent"), "{err}");
}
