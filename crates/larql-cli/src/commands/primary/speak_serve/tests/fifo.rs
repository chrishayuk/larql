//! FIFO and request-path checks. The FIFO tests are Unix-only, like the
//! code they test; the regular-file checks run everywhere.

use super::super::fifo::{check_tokens_target, classify_client_end, write_tokens_file, ClientEnd};

/// Short enough to keep a "client never came" test fast.
#[cfg(unix)]
const SHORT_WAIT: std::time::Duration = std::time::Duration::from_millis(100);
/// Generous enough for a reader thread to show up on a loaded CI box.
#[cfg(unix)]
const LONG_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

#[test]
fn tokens_target_may_be_new_or_a_regular_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("out.tokens.txt");
    check_tokens_target(&path).expect("new file");
    std::fs::write(&path, "old").expect("write");
    check_tokens_target(&path).expect("regular file");
}

#[test]
fn tokens_target_may_not_be_a_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let error = check_tokens_target(dir.path()).expect_err("directory");
    assert!(error.to_string().contains("not a regular file"), "{error}");
}

#[test]
fn tokens_file_is_created_and_truncated() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("nested/out.tokens.txt");
    write_tokens_file(&path, "a much longer first write\n").expect("first");
    write_tokens_file(&path, "short\n").expect("second");
    assert_eq!(std::fs::read_to_string(&path).expect("read"), "short\n");
}

#[test]
fn a_regular_file_is_a_client_end() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("reply.log");
    std::fs::write(&path, "").expect("write");
    let metadata = std::fs::metadata(&path).expect("stat");
    assert_eq!(
        classify_client_end(&path, &metadata).expect("regular"),
        ClientEnd::RegularFile
    );
}

#[test]
fn a_directory_is_not_a_client_end() {
    let dir = tempfile::tempdir().expect("tempdir");
    let metadata = std::fs::metadata(dir.path()).expect("stat");
    assert!(classify_client_end(dir.path(), &metadata).is_err());
}

#[cfg(unix)]
mod unix {
    use std::io::Read;
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    use std::path::Path;

    use super::super::super::fifo::{
        check_private_fifo, check_tokens_target, classify_client_end, current_uid,
        ensure_listen_fifo, open_client_end, open_listen, send_reply, ClientEnd,
    };
    use super::{LONG_WAIT, SHORT_WAIT};

    fn mode_of(path: &Path) -> u32 {
        std::fs::symlink_metadata(path)
            .expect("stat")
            .permissions()
            .mode()
            & 0o777
    }

    /// A FIFO made the way a careless (or hostile) peer would: wide open.
    fn open_fifo(path: &Path) {
        let status = std::process::Command::new("mkfifo")
            .arg("-m")
            .arg("666")
            .arg(path)
            .status()
            .expect("mkfifo(1)");
        assert!(status.success());
        // mkfifo -m bypasses the umask; make sure the bits really are set.
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o666)).expect("chmod");
    }

    #[test]
    fn listen_fifo_is_created_private() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sub/requests.fifo");
        ensure_listen_fifo(&path).expect("create");
        let metadata = std::fs::symlink_metadata(&path).expect("stat");
        assert!(metadata.file_type().is_fifo());
        assert_eq!(mode_of(&path) & 0o077, 0, "mode {:o}", mode_of(&path));
        // Idempotent: our own private FIFO is accepted on restart.
        ensure_listen_fifo(&path).expect("reuse");
    }

    /// The fix for the shared-directory hole: an existing FIFO that others
    /// can write to is refused, not adopted.
    #[test]
    fn listen_fifo_writable_by_others_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("requests.fifo");
        open_fifo(&path);
        let error = ensure_listen_fifo(&path).expect_err("group/other writable");
        assert!(
            error.to_string().contains("writable by group or others"),
            "{error}"
        );
    }

    /// A FIFO owned by another uid is refused. (Creating one needs root,
    /// so the check is driven with a uid that is not ours.)
    #[test]
    fn listen_fifo_owned_by_someone_else_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("requests.fifo");
        ensure_listen_fifo(&path).expect("create");
        let metadata = std::fs::symlink_metadata(&path).expect("stat");
        let error =
            check_private_fifo(&path, &metadata, current_uid().wrapping_add(1)).expect_err("uid");
        assert!(error.to_string().contains("owned by uid"), "{error}");
    }

    #[test]
    fn listen_path_that_is_not_a_fifo_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("requests");
        std::fs::write(&path, "").expect("write");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).expect("chmod");
        let error = ensure_listen_fifo(&path).expect_err("regular file");
        assert!(error.to_string().contains("not a FIFO"), "{error}");
    }

    /// A symlink is not followed, even to a private FIFO.
    #[test]
    fn listen_path_that_is_a_symlink_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("real.fifo");
        ensure_listen_fifo(&target).expect("create");
        let link = dir.path().join("link.fifo");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        assert!(ensure_listen_fifo(&link).is_err());
    }

    #[test]
    fn listen_fifo_with_a_nul_in_its_name_is_refused() {
        let error = ensure_listen_fifo(Path::new("bad\0name.fifo")).expect_err("nul");
        assert!(!error.to_string().is_empty());
    }

    /// The listen side reads one client's block through the verified FIFO.
    #[test]
    fn open_listen_reads_a_client_block() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("requests.fifo");
        ensure_listen_fifo(&path).expect("create");
        let writer_path = path.clone();
        let client = std::thread::spawn(move || {
            std::fs::write(&writer_path, "text: hi\n\n").expect("client write");
        });
        let mut contents = String::new();
        open_listen(&path)
            .expect("open")
            .read_to_string(&mut contents)
            .expect("read");
        client.join().expect("client");
        assert_eq!(contents, "text: hi\n\n");
    }

    #[test]
    fn a_fifo_is_a_client_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("reply.fifo");
        ensure_listen_fifo(&path).expect("create");
        let metadata = std::fs::metadata(&path).expect("stat");
        assert_eq!(
            classify_client_end(&path, &metadata).expect("fifo"),
            ClientEnd::Fifo
        );
    }

    /// The hang fix: a client end whose reader never shows up costs the
    /// wait and an error, not the server.
    #[test]
    fn client_end_without_a_reader_times_out() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("stream.fifo");
        ensure_listen_fifo(&path).expect("create");
        let error = open_client_end(&path, SHORT_WAIT).expect_err("no reader");
        assert!(error.to_string().contains("client gone"), "{error}");
        let error = send_reply(&path, "ok", SHORT_WAIT).expect_err("no reader");
        assert!(error.to_string().contains("client gone"), "{error}");
    }

    #[test]
    fn reply_reaches_a_reader() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("reply.fifo");
        ensure_listen_fifo(&path).expect("create");
        let reader_path = path.clone();
        let reader =
            std::thread::spawn(move || std::fs::read_to_string(&reader_path).expect("client read"));
        send_reply(&path, "ok frames=3", LONG_WAIT).expect("deliver");
        assert_eq!(reader.join().expect("reader"), "ok frames=3\n");
    }

    /// A regular-file reply target is appended to, never overwritten from
    /// its start.
    #[test]
    fn reply_to_a_regular_file_appends() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("reply.log");
        std::fs::write(&path, "earlier line\n").expect("write");
        send_reply(&path, "ok frames=1", SHORT_WAIT).expect("append");
        assert_eq!(
            std::fs::read_to_string(&path).expect("read"),
            "earlier line\nok frames=1\n"
        );
    }

    #[test]
    fn client_end_may_not_be_a_device() {
        let error = open_client_end(Path::new("/dev/null"), SHORT_WAIT).expect_err("device");
        assert!(error.to_string().contains("neither a FIFO"), "{error}");
    }

    #[test]
    fn client_end_must_exist() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(open_client_end(&dir.path().join("absent"), SHORT_WAIT).is_err());
    }

    /// A request cannot make the server truncate a FIFO or device.
    #[test]
    fn tokens_target_may_not_be_a_fifo_or_device() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("frames.fifo");
        ensure_listen_fifo(&path).expect("create");
        assert!(check_tokens_target(&path).is_err());
        assert!(check_tokens_target(Path::new("/dev/null")).is_err());
    }

    /// mkfifo's own failure is reported with the path.
    #[test]
    fn listen_fifo_in_an_unwritable_directory_is_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let locked = dir.path().join("locked");
        std::fs::create_dir(&locked).expect("mkdir");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o500)).expect("chmod");
        let result = ensure_listen_fifo(&locked.join("requests.fifo"));
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o700)).expect("chmod");
        let error = result.expect_err("read-only parent");
        assert!(error.to_string().contains("mkfifo"), "{error}");
    }

    /// An open failure other than "no reader yet" is returned at once.
    #[test]
    fn client_end_that_cannot_be_opened_is_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("reply.log");
        std::fs::write(&path, "").expect("write");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400)).expect("chmod");
        assert!(open_client_end(&path, SHORT_WAIT).is_err());
    }

    /// A tokens path whose parent is a file cannot even be stat'ed.
    #[test]
    fn tokens_target_under_a_file_is_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("plain");
        std::fs::write(&file, "").expect("write");
        assert!(check_tokens_target(&file.join("child")).is_err());
    }
}
