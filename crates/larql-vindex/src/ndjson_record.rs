//! Checked field access for the NDJSON vector files.
//!
//! The files come from outside, so a missing field, a vector of the wrong
//! width or an absurd index is an error naming the field, not a panic and not
//! an allocation sized by the index.

use serde_json::Value;

use crate::error::VindexError;

/// Exclusive bound on a layer index. Real models have at most a few hundred.
pub(crate) const MAX_LAYERS: usize = 1 << 16;
/// Exclusive bound on a feature or token index: past any FFN width or
/// vocabulary, and small enough that per-slot bookkeeping stays in memory.
pub(crate) const MAX_SLOTS: usize = 1 << 24;

/// Read `field` as an index below `bound`.
pub(crate) fn index_field(obj: &Value, field: &str, bound: usize) -> Result<usize, VindexError> {
    let value = obj
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| VindexError::Parse(format!("missing or non-integer '{field}' field")))?;
    usize::try_from(value)
        .ok()
        .filter(|&index| index < bound)
        .ok_or_else(|| {
            VindexError::Parse(format!(
                "'{field}' is {value}; indices must be below {bound}"
            ))
        })
}

/// Read `field` as a vector of floats.
pub(crate) fn f32_vector(obj: &Value, field: &str) -> Result<Vec<f32>, VindexError> {
    obj.get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| VindexError::Parse(format!("missing or non-array '{field}' field")))?
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| VindexError::Parse(format!("non-float element in '{field}' array")))
        })
        .collect()
}

/// Refuse a vector whose width is not the model's.
pub(crate) fn check_width(
    what: &str,
    index: usize,
    vector: &[f32],
    hidden_size: usize,
) -> Result<(), VindexError> {
    if vector.len() == hidden_size {
        return Ok(());
    }
    Err(VindexError::Parse(format!(
        "{what} {index} has a vector of {} values; this file's dimension is {hidden_size}",
        vector.len()
    )))
}

/// A zeroed `rows * cols` buffer, or an error when it cannot be allocated.
pub(crate) fn zeroed(rows: usize, cols: usize) -> Result<Vec<f32>, VindexError> {
    let too_large = || {
        VindexError::Parse(format!(
            "a {rows} x {cols} matrix does not fit in memory; check the record indices"
        ))
    };
    let len = rows.checked_mul(cols).ok_or_else(too_large)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| too_large())?;
    data.resize(len, 0.0);
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_index_is_read_checked_and_bounded() {
        let obj = serde_json::json!({"layer": 3, "name": "x", "huge": u64::MAX});
        assert_eq!(index_field(&obj, "layer", 4).unwrap(), 3);
        for (field, bound) in [("layer", 3), ("huge", MAX_SLOTS), ("name", 4), ("none", 4)] {
            let err = index_field(&obj, field, bound).unwrap_err();
            assert!(err.to_string().contains(field), "{err}");
        }
    }

    #[test]
    fn a_vector_is_read_and_its_width_checked() {
        let obj = serde_json::json!({"v": [1.0, 2.0], "bad": [1.0, "x"], "n": 1});
        let v = f32_vector(&obj, "v").unwrap();
        assert_eq!(v, [1.0, 2.0]);
        assert!(f32_vector(&obj, "bad").is_err());
        assert!(f32_vector(&obj, "n").is_err());
        assert!(check_width("feature", 7, &v, 2).is_ok());
        let err = check_width("feature", 7, &v, 3).unwrap_err().to_string();
        assert!(
            err.contains("feature 7") && err.contains('2') && err.contains('3'),
            "{err}"
        );
    }

    #[test]
    fn a_buffer_that_cannot_exist_is_an_error() {
        assert_eq!(zeroed(2, 3).unwrap(), vec![0.0; 6]);
        assert!(zeroed(usize::MAX, 2).is_err());
        assert!(zeroed(usize::MAX / 8, 1).is_err());
    }
}
