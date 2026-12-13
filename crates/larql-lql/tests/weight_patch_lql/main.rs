//! `UPDATE WEIGHTS`: editing stored weights through LQL, directly or as part
//! of a `.vlp` patch, and compiling the result into a new container.
//!
//! The fixture is a small BF16 container with a Q8_0 pack compiled by the
//! production compiler, so every test goes through the real derive path.

mod chained;
mod cross_language;
mod direct;
mod discard;
mod golden;
mod graph_digest;
mod lifecycle;
mod live;
mod live_refusals;
mod live_support;
mod low_rank;
mod parsing;
mod refusals;
mod sequences;
mod structured;
mod support;
mod v4_fixtures;
mod vlp;
