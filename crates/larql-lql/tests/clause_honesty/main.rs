//! A statement does all of what its clauses say, or refuses the clause by
//! name. Each test runs a clause that used to be parsed and dropped, or an
//! answer that used to leave something out without saying so.

mod compile;
mod diff;
mod explain;
mod listings;
mod support;
mod trace;
mod v2;
mod v3;
