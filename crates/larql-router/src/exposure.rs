//! Network-exposure policy for the router's listeners.
//!
//! Every listener the router opens — HTTP (`--port`), the gRPC grid
//! (`--grid-port`) and, with the `quic` feature, the QUIC grid
//! (`--quic-port`) — binds the same `--host`. The router binds loopback by
//! default and refuses to serve a keyless grid on a network address unless
//! the operator opts in with `--insecure-public`: the same convention
//! `larql-server` follows with `--api-key` / `--insecure-public`.
//!
//! The router has two credentials. The grid key guards the grid
//! (registration, drain, assign); the HTTP key guards the HTTP port. Each
//! counts only for the listener it guards: a router with no grid needs the
//! HTTP key, a router with one needs the grid key. A grid router on the
//! network without an HTTP key still starts, because deployments run that
//! way today, but its HTTP port answers anyone and startup says so
//! ([`BindRequest::open_http_warning`]).

use std::net::IpAddr;

/// Loopback by default: a router reachable from the network must be asked
/// for (see [`BindRequest::check_network_exposure`]).
pub const DEFAULT_HOST: &str = "127.0.0.1";

/// Flag that accepts a keyless network bind.
pub const INSECURE_PUBLIC_FLAG: &str = "--insecure-public";

/// Flag that supplies the grid key.
pub const GRID_KEY_FLAG: &str = "--grid-key";

/// Environment variable that supplies the grid key.
pub const GRID_KEY_ENV: &str = "LARQL_GRID_KEY";

/// Flag that supplies the key clients present on the HTTP port.
pub const HTTP_KEY_FLAG: &str = "--http-key";

/// Environment variable that supplies the HTTP key.
pub const HTTP_KEY_ENV: &str = "LARQL_ROUTER_HTTP_KEY";

/// Flag that supplies the key the router presents to its shards.
pub const SHARD_KEY_FLAG: &str = "--shard-key";

/// Environment variable that supplies the shard key.
pub const SHARD_KEY_ENV: &str = "LARQL_ROUTER_SHARD_KEY";

/// Refuse a key that was supplied but is empty: it would read as
/// protection and give none.
pub fn check_key_not_empty(flag: &str, key: Option<&str>) -> Result<(), String> {
    match key {
        Some("") => Err(format!("{flag} is empty: pass a key, or leave it unset")),
        _ => Ok(()),
    }
}

/// True when `host` is an IP literal on the loopback interface. A hostname
/// that is not an IP literal counts as a network address, as in
/// `larql-server`.
pub fn is_loopback_host(host: &str) -> bool {
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// The bind-relevant subset of the router's daemon flags.
#[derive(Debug, Clone, Copy)]
pub struct BindRequest<'a> {
    /// `--host`, shared by every listener.
    pub host: &'a str,
    /// Whether a grid listener (`--grid-port`) will be opened.
    pub grid_enabled: bool,
    /// `--grid-key` / `LARQL_GRID_KEY`. An empty key is no key.
    pub grid_key: Option<&'a str>,
    /// `--http-key` / `LARQL_ROUTER_HTTP_KEY`. An empty key is no key.
    pub http_key: Option<&'a str>,
    /// `--insecure-public`.
    pub insecure_public: bool,
}

impl BindRequest<'_> {
    fn has_http_key(&self) -> bool {
        self.http_key.is_some_and(|key| !key.is_empty())
    }

    /// The credential the router's most powerful listener needs.
    fn has_credential(&self) -> bool {
        if self.grid_enabled {
            self.grid_key.is_some_and(|key| !key.is_empty())
        } else {
            self.has_http_key()
        }
    }

    /// What to log when the HTTP port is reachable from the network and
    /// answers without a key.
    pub fn open_http_warning(&self) -> Option<String> {
        if is_loopback_host(self.host) || self.has_http_key() {
            return None;
        }
        Some(format!(
            "the HTTP port on {} answers requests without a key ({GRID_KEY_FLAG} guards the \
             grid only): pass {HTTP_KEY_FLAG} (or set {HTTP_KEY_ENV}) to require one",
            self.host
        ))
    }

    /// Refuse an unauthenticated bind to a network address unless the
    /// operator opted in with `--insecure-public`. Returns the user-facing
    /// message on refusal.
    pub fn check_network_exposure(&self) -> Result<(), String> {
        if is_loopback_host(self.host) || self.insecure_public || self.has_credential() {
            return Ok(());
        }
        let host = self.host;
        Err(if self.grid_enabled {
            format!(
                "refusing to serve the grid unauthenticated on {host}: pass {GRID_KEY_FLAG} \
                 (or set {GRID_KEY_ENV}), bind a loopback --host, or accept the exposure \
                 with {INSECURE_PUBLIC_FLAG}"
            )
        } else {
            format!(
                "refusing to serve unauthenticated on {host}: pass {HTTP_KEY_FLAG} (or set \
                 {HTTP_KEY_ENV}), bind a loopback --host, or accept the exposure with \
                 {INSECURE_PUBLIC_FLAG}"
            )
        })
    }
}
