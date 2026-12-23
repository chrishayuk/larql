//! A checkpoint pull is whole or it is an error.

use super::test_support::{mock_hf_file_resolve, HfTestEnv, NoOpProgress};
use super::*;
use serial_test::serial;

const FIRST_SHARD: &str = "model-00001-of-00002.safetensors";
const SECOND_SHARD: &str = "model-00002-of-00002.safetensors";

fn serve_info(server: &mut mockito::ServerGuard) -> mockito::Mock {
    let siblings: Vec<_> = ["config.json", FIRST_SHARD, SECOND_SHARD]
        .iter()
        .map(|name| serde_json::json!({"rfilename": name}))
        .collect();
    server
        .mock(
            "GET",
            mockito::Matcher::Regex(r"/api/models/owner/repo".into()),
        )
        .with_status(200)
        .with_header("Content-Type", "application/json")
        .with_body(serde_json::json!({"sha": "deadbeef", "siblings": siblings}).to_string())
        .create()
}

#[test]
#[serial]
fn a_shard_that_does_not_download_fails_the_pull_by_name() {
    let mut server = mockito::Server::new();
    let _env = HfTestEnv::new(&server.url());
    let _info = serve_info(&mut server);
    let _config = mock_hf_file_resolve(&mut server, r"config\.json", "config", b"{}");
    let _first = mock_hf_file_resolve(&mut server, "model-00001", "first", b"one");
    let _second = server
        .mock("GET", mockito::Matcher::Regex("model-00002".into()))
        .with_status(500)
        .create();

    let err = resolve_hf_model_with_progress("hf://owner/repo", |_| NoOpProgress)
        .expect_err("a checkpoint short of a shard is not a checkpoint")
        .to_string();
    assert!(err.contains("1 of 3 files"), "{err}");
    assert!(err.contains(SECOND_SHARD), "{err}");
    assert!(!err.contains(FIRST_SHARD), "{err}");
}

#[test]
#[serial]
fn a_complete_pull_returns_the_directory_that_holds_every_file() {
    let mut server = mockito::Server::new();
    let _env = HfTestEnv::new(&server.url());
    let _info = serve_info(&mut server);
    let _config = mock_hf_file_resolve(&mut server, r"config\.json", "config", b"{}");
    let _first = mock_hf_file_resolve(&mut server, "model-00001", "first", b"one");
    let _second = mock_hf_file_resolve(&mut server, "model-00002", "second", b"two");

    let dir = resolve_hf_model_with_progress("hf://owner/repo", |_| NoOpProgress).unwrap();
    for name in ["config.json", FIRST_SHARD, SECOND_SHARD] {
        assert!(dir.join(name).exists(), "{name} is not under {dir:?}");
    }
}

#[test]
fn the_snapshot_directory_of_a_nested_file_is_the_repo_root() {
    let root = Path::new("/cache/snapshots/abc");
    for name in ["config.json", "weights/model.safetensors", "a/b/c.json"] {
        assert_eq!(
            snapshot_root(&root.join(name), name).as_deref(),
            Some(root),
            "{name}"
        );
    }
}
