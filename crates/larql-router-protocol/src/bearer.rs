//! `Authorization: Bearer <key>` checks, shared by every listener that
//! guards itself with one key: larql-server's HTTP and gRPC surfaces, the
//! router's grid and the router's HTTP port.
//!
//! `==` on `&str` stops at the first differing byte, so its timing tells a
//! network attacker how much of a guess was right. Both sides are hashed
//! with SHA-256 first (which hides the length) and the digests compared in
//! constant time (which hides the position of the first difference).

use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// Metadata key and HTTP header name the key travels under.
pub const AUTHORIZATION: &str = "authorization";

/// Scheme prefix of the header value.
pub const BEARER_PREFIX: &str = "Bearer ";

/// Constant-time equality on bearer tokens.
pub fn tokens_match(provided: &str, expected: &str) -> bool {
    let a = Sha256::digest(provided.as_bytes());
    let b = Sha256::digest(expected.as_bytes());
    bool::from(a.ct_eq(&b))
}

/// Whether an `authorization` value is `Bearer <expected>`.
pub fn bearer_matches(header: Option<&str>, expected: &str) -> bool {
    header
        .and_then(|h| h.strip_prefix(BEARER_PREFIX))
        .is_some_and(|token| tokens_match(token, expected))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_match_only_when_every_byte_and_the_length_agree() {
        assert!(tokens_match("secret123", "secret123"));
        assert!(!tokens_match("secret123", "wrongkey"));
        assert!(!tokens_match("short", "longer-key"));
        assert!(!tokens_match("longer-key", "short"));
        assert!(!tokens_match("aaaaaaaaaa", "aaaaaaaaab"));
        assert!(!tokens_match("", "secret123"));
        assert!(!tokens_match("secret123", ""));
        // The helper compares; refusing an empty configured key is the
        // caller's job.
        assert!(tokens_match("", ""));
    }

    #[test]
    fn only_the_exact_key_under_the_bearer_scheme_matches() {
        assert!(bearer_matches(Some("Bearer secret123"), "secret123"));
        for wrong in [
            None,
            Some("secret123"),
            Some("Basic secret123"),
            Some("Bearer secret12"),
            Some("Bearer secret1234"),
            Some("Bearer "),
        ] {
            assert!(!bearer_matches(wrong, "secret123"), "{wrong:?}");
        }
    }
}
