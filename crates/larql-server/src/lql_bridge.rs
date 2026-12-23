//! The PUBLIC_EXPLORER LQL bridge — one session, one thread, one gate.
//!
//! `POST /v1/query` executes real LQL against the served container, so
//! the statement path must end at the same seam every other transport
//! ends at: `larql_lql::Session::execute`, where the capability
//! profile is judged after parsing and before execution. This module
//! owns that session.
//!
//! Why a dedicated thread and not shared state: an LQL `Session` is a
//! deliberately single-threaded object (interior caches, a bound
//! runtime), and wrapping it in a lock would put a `!Sync` question
//! and a poisoning story inside every handler. One OS thread owns the
//! session; handlers send `(statement, reply)` jobs over a bounded
//! channel and await the oneshot. Queries serialize — correct for a
//! public endpoint that is rate-limited anyway, and the bounded queue
//! is itself back-pressure.
//!
//! What is deliberately not here: any second filter over statements.
//! The bridge does not inspect what it forwards. If a statement must
//! not run, the profile refuses it inside the session — a bridge-side
//! allowlist would be a divergent copy of that judgement.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::time::Duration;

use larql_lql::{parse, CapabilityProfile, LqlError, Session};
use tracing::{error, info};

/// How a query failed — carries the HTTP mapping the handler needs
/// without the handler matching on `LqlError` itself.
#[derive(Debug)]
pub enum QueryFailure {
    /// The statement did not parse. 400.
    Parse(String),
    /// The capability profile declined it — nothing executed. 403.
    Refused(String),
    /// Execution failed (bad address, missing capability, …). 422.
    Execution(String),
    /// The bridge thread is gone or the reply never came. 503.
    Bridge(String),
}

type QueryResult = Result<Vec<String>, QueryFailure>;

struct Job {
    statement: String,
    reply: tokio::sync::oneshot::Sender<QueryResult>,
}

/// Handle to the session-owning thread. Cheap to clone into handlers.
pub struct LqlBridge {
    tx: tokio::sync::mpsc::Sender<Job>,
    timeout: Duration,
    /// What the banner and every response name.
    pub profile: &'static str,
}

impl LqlBridge {
    /// Execute one statement on the bridged session.
    pub async fn query(&self, statement: String) -> Result<Vec<String>, QueryFailure> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.tx
            .send(Job { statement, reply })
            .await
            .map_err(|_| QueryFailure::Bridge("the query session is gone".into()))?;
        match tokio::time::timeout(self.timeout, rx).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(QueryFailure::Bridge(
                "the query session dropped the job".into(),
            )),
            Err(_) => Err(QueryFailure::Bridge(format!(
                "query timed out after {}s",
                self.timeout.as_secs()
            ))),
        }
    }
}

/// A session bound to the container `use_stmt` names, tightened to the public
/// profile.
fn bind_session(use_stmt: &str) -> Result<Session, String> {
    let mut session = Session::new();
    let stmt = parse(use_stmt).map_err(|e| e.to_string())?;
    session.execute(&stmt).map_err(|e| e.to_string())?;
    session.set_profile(CapabilityProfile::PublicExplorer);
    Ok(session)
}

fn execute(session: &mut Session, statement: &str) -> QueryResult {
    let stmt = parse(statement).map_err(|e| QueryFailure::Parse(e.to_string()))?;
    session.execute(&stmt).map_err(|e| match e {
        LqlError::Refused { .. } => QueryFailure::Refused(e.to_string()),
        other => QueryFailure::Execution(other.to_string()),
    })
}

/// Answer jobs until the sender side drops. A statement that panics fails its
/// own request; the session it may have left half-changed is replaced, so the
/// endpoint does not stay down until a restart.
fn serve<S>(
    rx: &mut tokio::sync::mpsc::Receiver<Job>,
    mut session: S,
    bind: impl Fn() -> Result<S, String>,
    execute: impl Fn(&mut S, &str) -> QueryResult,
) {
    while let Some(job) = rx.blocking_recv() {
        // The session is not used again after a panic, so nothing can see it
        // in a broken state.
        let run = AssertUnwindSafe(|| execute(&mut session, &job.statement));
        match catch_unwind(run) {
            Ok(result) => {
                let _ = job.reply.send(result);
            }
            Err(_) => {
                error!("a query panicked; binding a new session");
                let _ = job.reply.send(Err(QueryFailure::Bridge(
                    "the query failed inside the server; its session was replaced".into(),
                )));
                session = match bind() {
                    Ok(session) => session,
                    Err(e) => {
                        error!("the query session could not be bound again: {e}");
                        return;
                    }
                };
            }
        }
    }
}

/// Spawn the session thread: bind `container` under the FULL profile
/// (`USE` is a lifecycle statement `PUBLIC_EXPLORER` itself refuses),
/// tighten to `PUBLIC_EXPLORER`, then serve jobs until the sender side
/// drops. Returns once the bind has succeeded — a container that does
/// not bind fails the boot, not the first request.
pub fn spawn(
    container: &Path,
    timeout: Duration,
) -> Result<LqlBridge, Box<dyn std::error::Error + Send + Sync>> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Job>(64);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    // Backslashes double so a Windows path survives the lexer's escape pass.
    let use_stmt = format!(
        "USE \"{}\";",
        container.display().to_string().replace('\\', "\\\\")
    );

    std::thread::Builder::new()
        .name("lql-public-explorer".into())
        .spawn(move || {
            let bind = || bind_session(&use_stmt);
            match bind() {
                Ok(session) => {
                    let _ = ready_tx.send(Ok(()));
                    serve(&mut rx, session, bind, execute);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
        })?;

    ready_rx
        .recv()
        .map_err(|_| "the query session thread died during bind")??;
    info!("LQL bridge: session bound, profile PUBLIC_EXPLORER");
    Ok(LqlBridge {
        tx,
        timeout,
        profile: "PUBLIC_EXPLORER",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn a_query_that_panics_does_not_end_the_bridge() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<Job>(4);
        let bridge = LqlBridge {
            tx,
            timeout: Duration::from_secs(5),
            profile: "TEST",
        };
        let binds = AtomicUsize::new(0);
        let served = std::thread::spawn(move || {
            let bind = || Ok(binds.fetch_add(1, Ordering::SeqCst) + 1);
            serve(&mut rx, 0, bind, |session: &mut usize, statement| {
                assert!(statement != "panic", "a fault in the executor");
                Ok(vec![session.to_string()])
            });
        });

        let failed = bridge.query("panic".into()).await;
        assert!(matches!(failed, Err(QueryFailure::Bridge(_))), "{failed:?}");
        let answer = bridge.query("next".into()).await.expect("still served");
        assert_eq!(answer, ["1"], "answered by the replacement session");
        drop(bridge);
        served.join().expect("the thread ends with its senders");
    }

    /// With no session to put in place of the broken one, saying so is right.
    #[tokio::test]
    async fn a_bridge_that_cannot_bind_again_reports_it() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<Job>(4);
        let bridge = LqlBridge {
            tx,
            timeout: Duration::from_secs(5),
            profile: "TEST",
        };
        let served = std::thread::spawn(move || {
            let bind = || Err("the container is gone".to_string());
            serve(&mut rx, (), bind, |_, _| panic!("a fault in the executor"));
        });
        for _ in 0..2 {
            let failed = bridge.query("any".into()).await;
            assert!(matches!(failed, Err(QueryFailure::Bridge(_))), "{failed:?}");
        }
        served.join().expect("the thread ended by itself");
    }
}
