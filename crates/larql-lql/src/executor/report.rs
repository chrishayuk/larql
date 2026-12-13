//! Structured results for `larql lql --json`: a statement that has a JSON form puts its record here as it
//! computes its text, from the same values, and the batch runner takes it after the statement. A statement with
//! no JSON form puts nothing, and the batch runner refuses it rather than printing its text.

use std::cell::{Cell, RefCell};

use serde_json::Value;

use super::Session;

/// The record the statement being executed produced, when the session reports.
#[derive(Debug, Default)]
pub(crate) struct Reports {
    enabled: Cell<bool>,
    data: RefCell<Option<Value>>,
}

impl Reports {
    pub(crate) fn enabled(&self) -> bool {
        self.enabled.get()
    }

    /// Keep `value` as the statement's record; nothing when the session does not report.
    pub(crate) fn put(&self, value: Value) {
        if self.enabled() {
            *self.data.borrow_mut() = Some(value);
        }
    }

    pub(crate) fn take(&self) -> Option<Value> {
        self.data.borrow_mut().take()
    }
}

impl Session {
    /// Report structured records (`larql lql --json`). A reporting session runs `INFER` on the stepped path, the
    /// one the analysis statements share, so that every `INFER` record has one shape.
    pub fn set_reporting(&mut self, on: bool) {
        self.reports.enabled.set(on);
        self.reports.take();
    }

    /// The record the last statement produced, if it has a JSON form.
    pub fn take_report(&self) -> Option<Value> {
        self.reports.take()
    }
}
