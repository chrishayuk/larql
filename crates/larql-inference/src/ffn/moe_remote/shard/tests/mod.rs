//! The gRPC transport against a loopback `ExpertService`.

use std::time::Duration;

use larql_router_protocol::{
    ExpertBatchRequest, ExpertBatchResponse, ExpertBatchResult, ExpertLayerInput,
    ExpertLayerOutput, ExpertService, ExpertServiceServer,
};
use tonic::{Request, Response, Status, Streaming};

use super::super::config::ShardConfig;
use super::super::error::RemoteMoeError;
use super::Shard;

const HIDDEN: usize = 4;
/// Long enough for a loopback reply on a busy machine.
const TIMEOUT: Duration = Duration::from_secs(2);

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Expert `e` outputs `e` in every position. A stream echoes the residual for
/// its first `stream_replies` layers and then says nothing more.
struct Experts {
    stream_replies: usize,
}

#[tonic::async_trait]
impl ExpertService for Experts {
    async fn expert_batch(
        &self,
        request: Request<ExpertBatchRequest>,
    ) -> Result<Response<ExpertBatchResponse>, Status> {
        let results = request
            .into_inner()
            .items
            .into_iter()
            .map(|item| ExpertBatchResult {
                layer: item.layer,
                expert_id: item.expert_id,
                output: bytes(&[item.expert_id as f32; HIDDEN]),
            })
            .collect();
        Ok(Response::new(ExpertBatchResponse {
            results,
            latency_ms: 0.0,
        }))
    }

    type ExpertStreamStream =
        std::pin::Pin<Box<dyn futures::Stream<Item = Result<ExpertLayerOutput, Status>> + Send>>;

    async fn expert_stream(
        &self,
        request: Request<Streaming<ExpertLayerInput>>,
    ) -> Result<Response<Self::ExpertStreamStream>, Status> {
        let mut inputs = request.into_inner();
        let mut left = self.stream_replies;
        let replies = async_stream::stream! {
            while let Ok(Some(input)) = inputs.message().await {
                if left == 0 {
                    futures::future::pending::<()>().await;
                }
                left -= 1;
                yield Ok(ExpertLayerOutput {
                    layer: input.layer,
                    h2: input.residual,
                    compute_ms: 0.0,
                });
            }
        };
        Ok(Response::new(Box::pin(replies)))
    }
}

/// A shard connected to `Experts`, served from its own thread.
fn connect(stream_replies: usize) -> Shard {
    let (address, bound) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("a runtime");
        runtime.block_on(async move {
            let any_port = "127.0.0.1:0".parse().expect("an address");
            let incoming =
                tonic::transport::server::TcpIncoming::bind(any_port).expect("bind a local port");
            address
                .send(incoming.local_addr().expect("bound"))
                .expect("the test is waiting");
            tonic::transport::Server::builder()
                .add_service(ExpertServiceServer::new(Experts { stream_replies }))
                .serve_with_incoming(incoming)
                .await
                .expect("serving");
        });
    });
    let address = bound.recv().expect("the server started");
    let mut config = ShardConfig::new(0, 7, format!("grpc://{address}"));
    config.timeout = TIMEOUT;
    config.api_key = None;
    Shard::connect(config).expect("connected")
}

fn input(layer: u32, residual: &[f32]) -> ExpertLayerInput {
    ExpertLayerInput {
        layer,
        residual: bytes(residual),
        ..Default::default()
    }
}

#[test]
fn a_layer_batch_over_grpc_weights_each_expert_by_its_own_router_weight() {
    let shard = connect(0);
    let sum = shard
        .call_layer_batch(3, &[0.0; HIDDEN], &[2, 5], &[0.5, 0.25])
        .expect("served");
    assert_eq!(sum, vec![2.0 * 0.5 + 5.0 * 0.25; HIDDEN]);
}

/// The reply timeout bounds one reply, not the life of the stream. A late
/// reply would answer the next request, so the stream ends with the timeout.
#[test]
fn a_stream_that_goes_quiet_fails_and_closes() {
    let stream = connect(2).open_stream().expect("opened");
    assert_eq!(
        stream.send_recv(input(0, &[1.0; HIDDEN])).expect("first"),
        vec![1.0; HIDDEN]
    );
    std::thread::sleep(TIMEOUT + TIMEOUT / 4);
    assert_eq!(
        stream.send_recv(input(1, &[2.0; HIDDEN])).expect("second"),
        vec![2.0; HIDDEN]
    );
    let quiet = stream.send_recv(input(2, &[3.0; HIDDEN]));
    let Err(RemoteMoeError::Unreachable { cause, .. }) = quiet else {
        panic!("no reply came: {quiet:?}");
    };
    assert!(cause.contains("no reply within"), "{cause}");
    assert!(stream.send_recv(input(3, &[4.0; HIDDEN])).is_err());
}
