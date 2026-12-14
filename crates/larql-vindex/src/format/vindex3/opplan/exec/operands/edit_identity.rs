//! Which edits stand on a source, by content and in order.

use serde::Serialize;
use sha2::{Digest, Sha256};

use super::overrides::OperandEdit;

/// Names the canonical form below. A change to it is a new name, so an old
/// digest is never read under a new meaning.
const CANONICAL_FORM: &[u8] = b"larql.operand-edits.v1";

/// The content of an override set: every replaced operand's bytes and every
/// edit with its values, in the order each operand applies them.
///
/// Two sets with the same identity compute the same effective operands. The
/// converse does not hold: two edits of different rows commute, and swapping
/// them still changes the identity. A reuse that could have been allowed is
/// refused; one that could be wrong is not offered.
///
/// Order is kept within an operand only, because operands do not affect each
/// other's values. An override set already holds them sorted by name.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct EditIdentity(String);

impl EditIdentity {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What an operand's entry holds next. Written before each part, so no
/// sequence of parts can be read as another.
#[derive(Clone, Copy)]
enum Part {
    Operand = 1,
    Replacement = 2,
    Row = 3,
    Column = 4,
}

pub(super) struct EditHasher(Sha256);

impl EditHasher {
    pub(super) fn new() -> Self {
        let mut hasher = Self(Sha256::new());
        hasher.bytes(CANONICAL_FORM);
        hasher
    }

    pub(super) fn operand(&mut self, object: &str, tensor: &str) {
        self.part(Part::Operand);
        self.bytes(object.as_bytes());
        self.bytes(tensor.as_bytes());
    }

    pub(super) fn replacement(&mut self, label: &str, shape: &[usize], bytes: &[u8]) {
        self.part(Part::Replacement);
        self.bytes(label.as_bytes());
        self.number(shape.len());
        shape.iter().for_each(|&d| self.number(d));
        self.bytes(bytes);
    }

    pub(super) fn edit(&mut self, edit: &OperandEdit) {
        let (part, index, values) = match edit {
            OperandEdit::Row { index, values } => (Part::Row, index, values),
            OperandEdit::Column { index, values } => (Part::Column, index, values),
        };
        self.part(part);
        self.number(*index);
        self.number(values.len());
        values.iter().for_each(|v| self.0.update(v.to_le_bytes()));
    }

    pub(super) fn finish(self) -> EditIdentity {
        EditIdentity(format!("{:x}", self.0.finalize()))
    }

    fn part(&mut self, part: Part) {
        self.0.update([part as u8]);
    }

    fn number(&mut self, n: usize) {
        self.0.update((n as u64).to_le_bytes());
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.number(bytes.len());
        self.0.update(bytes);
    }
}
