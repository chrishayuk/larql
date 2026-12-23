//! How much compute the server runs at once.
//!
//! `--max-concurrent` bounds work, not responses. A request that times out,
//! disconnects or streams gives its response back while a blocking thread is
//! still computing, and that thread cannot be stopped from outside. So the
//! permit a request takes is shared with every blocking task it starts
//! ([`spawn_blocking`]) and returns only when the last of them has ended.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;

use crate::http::HEALTH_PATH;

tokio::task_local! {
    static PERMIT: Arc<OwnedSemaphorePermit>;
}

/// One bound shared by every route and transport of this server.
#[derive(Clone)]
pub struct WorkLimit(Arc<Semaphore>);

impl WorkLimit {
    pub fn new(max_concurrent: usize) -> Self {
        Self(Arc::new(Semaphore::new(
            max_concurrent.min(Semaphore::MAX_PERMITS),
        )))
    }

    /// How many more requests may start now.
    pub fn available(&self) -> usize {
        self.0.available_permits()
    }

    /// Run `work` once a permit is free. The permit is held until `work` and
    /// every [`spawn_blocking`] task it started have ended.
    pub async fn run<F: Future>(&self, work: F) -> F::Output {
        let permit = Arc::clone(&self.0)
            .acquire_owned()
            .await
            .expect("the work semaphore is never closed");
        PERMIT.scope(Arc::new(permit), work).await
    }
}

/// `tokio::task::spawn_blocking`, holding the calling request's permit until
/// the closure returns. Outside a request it is the plain call.
pub fn spawn_blocking<F, R>(work: F) -> JoinHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let permit = PERMIT.try_with(Arc::clone).ok();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work()
    })
}

/// Holds one permit per request. The liveness route is exempt: with one bound
/// for every route, a busy server would otherwise look dead to its monitor.
pub async fn limit_middleware(
    State(limit): State<WorkLimit>,
    mut request: Request,
    next: Next,
) -> Response {
    if request.uri().path() == HEALTH_PATH {
        return next.run(request).await;
    }
    // For the WebSocket routes, whose work starts after this request ends.
    request.extensions_mut().insert(limit.clone());
    limit.run(next.run(request)).await
}

/// The same bound for a tower service, for the gRPC listener.
impl<S> tower::Layer<S> for WorkLimit {
    type Service = Limited<S>;

    fn layer(&self, inner: S) -> Limited<S> {
        Limited {
            inner,
            limit: self.clone(),
        }
    }
}

/// A service whose calls each hold a permit of a [`WorkLimit`].
#[derive(Clone)]
pub struct Limited<S> {
    inner: S,
    limit: WorkLimit,
}

impl<S, Request> tower::Service<Request> for Limited<S>
where
    S: tower::Service<Request>,
    S::Future: Send + 'static,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<S::Response, S::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), S::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request) -> Self::Future {
        let limit = self.limit.clone();
        let response = self.inner.call(request);
        Box::pin(async move { limit.run(response).await })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(5);

    // The handle is the value wanted: the request ends before the work does.
    #[allow(clippy::async_yields_async)]
    #[tokio::test]
    async fn the_permit_outlives_a_request_that_left_its_work_running() {
        let limit = WorkLimit::new(1);
        let (finish, wait) = std::sync::mpsc::channel::<()>();
        let task = limit
            .run(async move { spawn_blocking(move || wait.recv()) })
            .await;
        assert_eq!(limit.available(), 0, "the blocking task still runs");

        finish.send(()).expect("the task is waiting");
        let _ = task.await.expect("task");
        assert_eq!(limit.available(), 1);
    }

    #[tokio::test]
    async fn one_bound_covers_all_callers() {
        let limit = WorkLimit::new(1);
        let (release, released) = tokio::sync::oneshot::channel::<()>();
        let first = limit.clone();
        let running = tokio::spawn(async move { first.run(released).await });
        while limit.available() != 0 {
            tokio::task::yield_now().await;
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(50), limit.run(async {}))
                .await
                .is_err(),
            "a second request started past the bound"
        );
        release.send(()).expect("running");
        running.await.expect("join").expect("released");
        tokio::time::timeout(LIMIT, limit.run(async {}))
            .await
            .expect("the bound is free again");
    }

    #[tokio::test]
    async fn a_layered_service_waits_for_the_same_bound() {
        use tower::{Layer as _, Service as _, ServiceExt as _};
        let limit = WorkLimit::new(1);
        let mut service = limit.layer(tower::service_fn(
            |n: u32| async move { Ok::<_, ()>(n + 1) },
        ));
        limit
            .run(async {
                assert!(
                    tokio::time::timeout(Duration::from_millis(50), service.call(1))
                        .await
                        .is_err(),
                    "the call started past the bound"
                );
            })
            .await;
        assert_eq!(service.ready().await.expect("ready").call(1).await, Ok(2));
    }

    #[tokio::test]
    async fn a_full_server_answers_health_and_holds_everything_else() {
        use axum::body::Body;
        use tower::ServiceExt as _;
        let limit = WorkLimit::new(1);
        let app = axum::Router::new()
            .route(HEALTH_PATH, axum::routing::get(|| async { "alive" }))
            .route(
                "/work",
                axum::routing::get(|limit: axum::Extension<WorkLimit>| async move {
                    limit.available().to_string()
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                limit.clone(),
                limit_middleware,
            ));
        let get = |path: &str| {
            let request = Request::get(path).body(Body::empty()).expect("request");
            app.clone().oneshot(request)
        };
        limit
            .run(async {
                assert!(get(HEALTH_PATH)
                    .await
                    .expect("answers")
                    .status()
                    .is_success());
                let held = tokio::time::timeout(Duration::from_millis(50), get("/work")).await;
                assert!(held.is_err(), "a second request started past the bound");
            })
            .await;
        let answer = get("/work").await.expect("answers");
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX)
            .await
            .expect("body");
        assert_eq!(body, "0", "the request holds the only permit");
        assert_eq!(limit.available(), 1);
    }

    #[tokio::test]
    async fn outside_a_request_it_is_the_plain_call() {
        assert_eq!(spawn_blocking(|| 7).await.expect("join"), 7);
    }
}
