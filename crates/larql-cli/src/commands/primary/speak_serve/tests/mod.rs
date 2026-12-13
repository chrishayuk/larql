//! Unit tests for the `speak-serve` transport — protocol parsing and
//! draining, FIFO and request-path checks, report formatting. None needs
//! a model: the model side is tested in `larql_inference::speech::resident`.

mod fifo;
mod protocol;
mod report;
