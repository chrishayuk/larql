//! The whole-layer call for a mixture-of-experts model: the server runs the
//! dense half, the experts and the combine, and returns the new residual.
//!
//! Every failure is an error. The caller reads "not applicable" as leave to run
//! the layer locally, and locally there is only its dense half, so reporting a
//! failed call that way would drop the experts without a word.

use larql_execution::{BoxRefusal, RefusalKind};
use ndarray::Array2;

use super::http::{json_output_floats, RemoteFfnError, WALK_FFN_PATH};
use crate::ffn::RecordedRefusal;

/// Run `layer` on the server for the post-attention state `h`.
pub(super) fn request(
    client: &reqwest::blocking::Client,
    base_url: &str,
    layer: usize,
    h: &Array2<f32>,
) -> Result<Array2<f32>, RemoteFfnError> {
    let residual: Vec<f32> = h.iter().copied().collect();
    let response = client
        .post(format!("{base_url}{WALK_FFN_PATH}"))
        .json(&serde_json::json!({
            "layer": layer,
            "residual": residual,
            "seq_len": h.nrows(),
            "full_output": true,
            "moe_layer": true,
        }))
        .send()
        .map_err(|error| RemoteFfnError::Http {
            layer,
            cause: error.to_string(),
        })?;
    if !response.status().is_success() {
        return Err(RemoteFfnError::ServerError {
            status: response.status().as_u16(),
            body: response.text().unwrap_or_default(),
        });
    }
    let body: serde_json::Value = response
        .json()
        .map_err(|error| RemoteFfnError::BadResponse(error.to_string()))?;
    parse(&body, h.dim())
}

/// The `output` array as `shape`.
fn parse(body: &serde_json::Value, shape: (usize, usize)) -> Result<Array2<f32>, RemoteFfnError> {
    let floats = json_output_floats(body)?;
    let produced = floats.len();
    Array2::from_shape_vec(shape, floats).map_err(|_| {
        RemoteFfnError::BadResponse(format!("expected {shape:?} output floats, got {produced}"))
    })
}

/// `error` as the refusal an engine sees.
pub(super) fn refusal(layer: usize, error: &RemoteFfnError) -> BoxRefusal {
    Box::new(RecordedRefusal {
        layer,
        kind: RefusalKind::Residency,
        message: format!(
            "the remote server did not run this mixture-of-experts layer: {error}; start it \
             with `--moe-shards`, or run without `--ffn-remote`"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    /// Serves one request with `status` and `body`, and returns the base URL.
    fn serve_once(status: &'static str, body: &'static str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a local port");
        let url = format!("http://{}", listener.local_addr().expect("bound"));
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("one request");
            let mut request = Vec::new();
            let mut chunk = [0u8; 1024];
            // The request body is JSON and ends with its closing brace.
            while !request.ends_with(b"}") {
                let read = stream.read(&mut chunk).expect("request bytes");
                request.extend_from_slice(&chunk[..read]);
            }
            write!(
                stream,
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\n\
                 content-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            )
            .expect("reply");
        });
        url
    }

    fn ask(url: &str) -> Result<Array2<f32>, RemoteFfnError> {
        let h = Array2::<f32>::ones((1, 2));
        request(&reqwest::blocking::Client::new(), url, 3, &h)
    }

    #[test]
    fn a_complete_reply_is_the_layer_output() {
        let out = ask(&serve_once("200 OK", r#"{"output":[1.5,-2.0]}"#)).expect("served");
        assert_eq!(out, ndarray::array![[1.5, -2.0]]);
    }

    #[test]
    fn every_failure_is_an_error() {
        let refused = ask(&serve_once(
            "400 Bad Request",
            r#"{"error":"no --moe-shards"}"#,
        ));
        assert!(
            matches!(
                refused,
                Err(RemoteFfnError::ServerError { status: 400, .. })
            ),
            "{refused:?}"
        );
        for body in [
            "not json",
            r#"{"latency_ms":1}"#,
            r#"{"output":[1.0]}"#,
            r#"{"output":[1.0,null]}"#,
        ] {
            let reply = ask(&serve_once("200 OK", body));
            assert!(
                matches!(reply, Err(RemoteFfnError::BadResponse(_))),
                "{body}: {reply:?}"
            );
        }
        // Nothing listens on the port of a listener that is gone.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a local port");
        let url = format!("http://{}", listener.local_addr().expect("bound"));
        drop(listener);
        assert!(matches!(
            ask(&url),
            Err(RemoteFfnError::Http { layer: 3, .. })
        ));
    }

    #[test]
    fn the_refusal_names_the_layer_and_the_remedy() {
        let error = RemoteFfnError::BadResponse("short".into());
        let refusal = refusal(3, &error);
        assert_eq!(refusal.kind(), RefusalKind::Residency);
        let message = refusal.to_string();
        assert!(
            message.contains("layer 3") && message.contains("--moe-shards"),
            "{message}"
        );
    }
}
