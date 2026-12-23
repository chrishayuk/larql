//! Asking a running generation to stop.
//!
//! A blocking thread cannot be aborted, so stopping is cooperative: the
//! request side raises a [`StopSignal`] when its client has gone, its deadline
//! has passed or a stop string matched, and the generation loop looks at it
//! between tokens.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A flag shared between a request and the generation it started.
#[derive(Clone, Debug, Default)]
pub struct StopSignal(Arc<AtomicBool>);

impl StopSignal {
    pub fn stop(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_stopped(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Raise the signal when the guard is dropped. A handler keeps it across
    /// its await: a client that disconnects drops the handler, and a timeout
    /// returns from it, so both stop the generation. After a normal finish
    /// nothing is left to stop.
    pub fn stop_on_drop(&self) -> StopOnDrop {
        StopOnDrop(self.clone())
    }
}

/// See [`StopSignal::stop_on_drop`].
#[must_use = "dropping the guard stops the generation"]
pub struct StopOnDrop(StopSignal);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_the_guard_stops_every_clone() {
        let signal = StopSignal::default();
        let seen = signal.clone();
        let guard = signal.stop_on_drop();
        assert!(!seen.is_stopped());
        drop(guard);
        assert!(seen.is_stopped());
    }
}
