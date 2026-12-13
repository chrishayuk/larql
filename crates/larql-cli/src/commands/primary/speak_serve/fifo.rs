//! The filesystem side of the transport: the listen FIFO, and the paths a
//! request names for its frames and reply.
//!
//! Threat model: `speak-serve` is a local, same-user tool. Whoever can
//! write a request can already run `larql` as this user, so the server
//! does not try to sandbox request-named paths. What it does guard
//! against is the accidents and the cross-user cases a shared directory
//! invites:
//!
//! - the listen FIFO must be ours: created `0600`, or, if it already
//!   exists, owned by this uid with no group/other write — otherwise
//!   another user could pre-create it and feed us requests;
//! - a client end (`reply:`, `stream:`) must be a FIFO or a regular file,
//!   is opened without blocking and waited for only to a deadline (a dead
//!   client must not wedge the server), and a regular file is appended
//!   to, never overwritten from its start;
//! - a `tokens:` target must be a regular file (or not exist yet), so a
//!   request cannot truncate a device or block on a FIFO.

use std::fs::{File, Metadata};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

type BoxErr = Box<dyn std::error::Error>;

/// How long to wait for a client to open the far end of its reply or
/// stream FIFO before deciding it is gone. Short on purpose: a client
/// opens its read ends right after writing its request, so it is waiting
/// long before a reply exists. If nobody is there seconds later, nobody is
/// coming, and every extra second is one the server is unavailable.
pub(super) const CLIENT_OPEN_WAIT: Duration = Duration::from_secs(10);

/// Poll interval while waiting for a client to open its read end.
#[cfg(unix)]
const CLIENT_OPEN_POLL: Duration = Duration::from_millis(20);

/// Mode for a listen FIFO the server creates: owner read/write only.
#[cfg(unix)]
const LISTEN_FIFO_MODE: libc::mode_t = 0o600;

/// Group- and other-write permission bits: a listen FIFO carrying either
/// accepts requests from users other than its owner.
#[cfg(unix)]
const FOREIGN_WRITE_BITS: u32 = 0o022;

/// What a client-end path is allowed to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ClientEnd {
    #[cfg_attr(not(unix), allow(dead_code))]
    Fifo,
    RegularFile,
}

/// Classify an opened (or stat'ed) client end, refusing anything that is
/// neither a FIFO nor a regular file.
pub(super) fn classify_client_end(path: &Path, metadata: &Metadata) -> Result<ClientEnd, BoxErr> {
    if metadata.is_file() {
        return Ok(ClientEnd::RegularFile);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if metadata.file_type().is_fifo() {
            return Ok(ClientEnd::Fifo);
        }
    }
    Err(format!("{} is neither a FIFO nor a regular file", path.display()).into())
}

/// A `tokens:` target must be a regular file, or not exist yet.
pub(super) fn check_tokens_target(path: &Path) -> Result<(), BoxErr> {
    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => Ok(()),
        Ok(_) => Err(format!(
            "tokens: {} exists and is not a regular file",
            path.display()
        )
        .into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Write a token file for a request: refuse a non-regular target, create
/// the parent directory, truncate and write.
pub(super) fn write_tokens_file(path: &Path, contents: &str) -> Result<(), BoxErr> {
    check_tokens_target(path)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        // Non-blocking so a target swapped for a FIFO after the check
        // cannot stall the open; the type is re-checked on the open file.
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let mut file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(format!("tokens: {} is not a regular file", path.display()).into());
    }
    file.write_all(contents.as_bytes())?;
    Ok(())
}

/// Open a client end (`reply:` or `stream:`) for writing, waiting at most
/// `wait` for a FIFO's reader to appear.
///
/// The open is non-blocking: a blocking write-open on a FIFO with no
/// reader never returns, so a client that died between sending its
/// request and opening its read end would wedge the server permanently
/// (that happened; it took the speech path down until a restart). With
/// `O_NONBLOCK`, "no reader yet" is `ENXIO`, retried to the deadline. Once
/// open, the descriptor is switched back to blocking so a slow reader
/// throttles the writer instead of failing it. Regular files are opened
/// for append, so a mistyped path cannot overwrite a file's start.
#[cfg(unix)]
pub(super) fn open_client_end(path: &Path, wait: Duration) -> Result<File, BoxErr> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::time::Instant;

    // Refuse devices, sockets and directories before opening them at
    // all: opening some devices has effects of its own.
    classify_client_end(path, &std::fs::metadata(path)?)?;
    let deadline = Instant::now() + wait;
    let file = loop {
        match std::fs::OpenOptions::new()
            .append(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => break file,
            Err(error) if error.raw_os_error() == Some(libc::ENXIO) => {
                if Instant::now() >= deadline {
                    return Err(format!(
                        "no reader on {} after {:.1}s — client gone",
                        path.display(),
                        wait.as_secs_f64()
                    )
                    .into());
                }
                std::thread::sleep(CLIENT_OPEN_POLL);
            }
            Err(error) => return Err(error.into()),
        }
    };
    // The path may have been swapped between the check and the open.
    classify_client_end(path, &file.metadata()?)?;
    set_blocking(&file)?;
    Ok(file)
}

/// Client-end FIFOs need the non-blocking open above to survive a dead
/// client, which is a Unix guarantee. Rather than emulate it, say so.
#[cfg(not(unix))]
pub(super) fn open_client_end(path: &Path, _wait: Duration) -> Result<File, BoxErr> {
    Err(format!(
        "{} — reply: and stream: FIFOs are unix-only; omit reply: to take the \
         one-line reply on stdout, and use tokens: for frames",
        path.display()
    )
    .into())
}

/// Clear `O_NONBLOCK` on an open descriptor.
#[cfg(unix)]
fn set_blocking(file: &File) -> Result<(), BoxErr> {
    use std::os::unix::io::AsRawFd;

    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a valid descriptor owned by `file`, which outlives
    // both calls; F_GETFL/F_SETFL read and write only its status flags.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    // SAFETY: as above.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

/// Write one reply line to a client end.
pub(super) fn send_reply(path: &Path, reply: &str, wait: Duration) -> Result<(), BoxErr> {
    let mut end = open_client_end(path, wait)?;
    writeln!(end, "{reply}")?;
    end.flush()?;
    Ok(())
}

/// The listen FIFO must be a FIFO owned by `uid` that nobody else can
/// write to.
#[cfg(unix)]
pub(super) fn check_private_fifo(path: &Path, metadata: &Metadata, uid: u32) -> Result<(), BoxErr> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    if !metadata.file_type().is_fifo() {
        return Err(format!("{} exists and is not a FIFO", path.display()).into());
    }
    if metadata.uid() != uid {
        return Err(format!(
            "{} is owned by uid {}, not this user (uid {uid}); refusing requests \
             another user controls",
            path.display(),
            metadata.uid()
        )
        .into());
    }
    if metadata.mode() & FOREIGN_WRITE_BITS != 0 {
        return Err(format!(
            "{} is writable by group or others (mode {:o}); chmod go-w it or \
             remove it and let speak-serve create it 0600",
            path.display(),
            metadata.mode() & 0o777
        )
        .into());
    }
    Ok(())
}

/// The effective uid of this process.
#[cfg(unix)]
pub(super) fn current_uid() -> u32 {
    // SAFETY: geteuid takes no arguments, has no preconditions and
    // cannot fail.
    unsafe { libc::geteuid() }
}

/// Create the listen FIFO (`0600`) if it is not there; if it is, require
/// that it is private to this user. A symlink is not followed.
#[cfg(unix)]
pub(super) fn ensure_listen_fifo(path: &Path) -> Result<(), BoxErr> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => check_private_fifo(path, &metadata, current_uid()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            make_fifo(path)?;
            // mkfifo applies the umask, which can only remove bits; check
            // what was actually created all the same.
            check_private_fifo(path, &std::fs::symlink_metadata(path)?, current_uid())
        }
        Err(error) => Err(error.into()),
    }
}

/// Open the listen FIFO for reading — blocks until a client opens it for
/// writing — and re-check the opened file, so a path swapped after
/// [`ensure_listen_fifo`] is refused rather than read.
#[cfg(unix)]
pub(super) fn open_listen(path: &Path) -> Result<File, BoxErr> {
    let file = File::open(path)?;
    check_private_fifo(path, &file.metadata()?, current_uid())?;
    Ok(file)
}

/// `mkfifo(3)` directly rather than shelling out to `mkfifo(1)`: no
/// dependency on the binary being on `PATH`, and the mode is ours.
#[cfg(unix)]
fn make_fifo(path: &Path) -> Result<(), BoxErr> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("{} contains an interior NUL", path.display()))?;
    // SAFETY: `c_path` is a valid NUL-terminated C string that lives
    // across the call; mkfifo reads it and does not retain the pointer.
    if unsafe { libc::mkfifo(c_path.as_ptr(), LISTEN_FIFO_MODE) } != 0 {
        return Err(format!(
            "mkfifo {} failed: {}",
            path.display(),
            std::io::Error::last_os_error()
        )
        .into());
    }
    Ok(())
}

/// `--listen` is a FIFO server; the stdin path is the portable one.
#[cfg(not(unix))]
fn listen_unsupported(path: &Path) -> BoxErr {
    format!(
        "--listen {} needs a unix FIFO; on this platform pipe request \
         blocks into stdin instead",
        path.display()
    )
    .into()
}

#[cfg(not(unix))]
pub(super) fn ensure_listen_fifo(path: &Path) -> Result<(), BoxErr> {
    Err(listen_unsupported(path))
}

#[cfg(not(unix))]
pub(super) fn open_listen(path: &Path) -> Result<File, BoxErr> {
    Err(listen_unsupported(path))
}
