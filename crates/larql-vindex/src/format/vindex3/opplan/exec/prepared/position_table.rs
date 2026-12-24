//! The learned input position table as every executor holds it.

use larql_models::config::InputPositionEncoding;

use crate::error::VindexError;

/// The stored table with row `p` moved to position `p`.
///
/// The one place a declared row offset is applied. Every lookup, bound and
/// device binding after this reads by position, so none of them can apply
/// the offset twice or forget it.
pub(in super::super) fn rows_by_position(
    encoding: InputPositionEncoding,
    mut table: Vec<f32>,
    hidden: usize,
) -> Result<Vec<f32>, VindexError> {
    let rows = encoding.table_rows();
    if rows.checked_mul(hidden) != Some(table.len()) {
        return Err(VindexError::Parse(format!(
            "the learned input position table holds {} values, not the declared {rows} rows of \
             {hidden}",
            table.len()
        )));
    }
    table.drain(..encoding.row_offset() * hidden);
    Ok(table)
}
