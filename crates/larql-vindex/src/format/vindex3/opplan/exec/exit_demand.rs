//! Which rows of the final layer a request reads.
//!
//! A batched prefill is asked for one thing beyond the continuation state
//! it fills: the last position's logits. In the last executed layer every
//! earlier position still owes its K/V rows — later decoding reads them —
//! but nothing reads that position's attention output, its residual
//! updates or its FFN, because there is no next layer and the exit takes
//! one row. [`ExitDemand::LastRow`] is the request saying so; the
//! traversal then keeps the plane's last row once the layer's continuation
//! state is complete and runs the rest of the layer on it, through the
//! same code and the same kernels.
//!
//! This is an elimination, never an approximation: no value the request or
//! the continuation state depends on is computed differently. Anything
//! that can observe the omitted rows asks for [`ExitDemand::EveryRow`].

use super::{routing_trace, Plane};

/// What the caller of a traversal reads from the final layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExitDemand {
    /// Every position's final residual, or the events and planes it would
    /// produce: scores, captures, taps, per-position exits.
    EveryRow,
    /// The last position's exit and the continuation state, nothing else.
    LastRow,
}

impl ExitDemand {
    /// Whether the layer about to run may stop at its last row.
    ///
    /// Only the final executed layer qualifies: any earlier layer's rows
    /// feed the next layer's K/V. Only a single-stream plane qualifies: a
    /// bundle or a history leaves the stack through a reduction of its
    /// own. And an open routing capture is an observer of every routed
    /// row, so it keeps them all.
    pub(super) fn stops_at_last_row(self, is_final_layer: bool, plane: &Plane) -> bool {
        self == Self::LastRow
            && is_final_layer
            && matches!(plane, Plane::Rows(_))
            && !routing_trace::is_capturing()
    }
}

/// Keep only the last of `rows`; an empty or one-row list is unchanged.
pub(super) fn keep_last<T>(rows: &mut Vec<T>) {
    let unread = rows.len().saturating_sub(1);
    rows.drain(..unread);
}
