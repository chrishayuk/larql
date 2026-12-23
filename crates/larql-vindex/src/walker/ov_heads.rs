//! Which slices of `v_proj` and `o_proj` make up one query head's OV circuit.
//!
//! With grouped-query attention several query heads share one value head:
//! `o_proj` has a block of columns per *query* head and `v_proj` a block of
//! rows per *KV* head. Pairing block `h` with block `h` is right only when
//! the two counts are equal.

use larql_models::WeightArray;
use ndarray::{s, Array2};

use crate::error::VindexError;

/// The OV head layout of one attention layer.
pub(super) struct OvHeads<'a> {
    w_v: &'a WeightArray,
    w_o: &'a WeightArray,
    head_dim: usize,
    num_q_heads: usize,
    /// Query heads sharing each KV head.
    group: usize,
}

impl<'a> OvHeads<'a> {
    /// Derive the layout from the tensors, refusing shapes that do not
    /// describe a whole number of query heads per KV head.
    pub(super) fn new(
        layer: usize,
        w_v: &'a WeightArray,
        w_o: &'a WeightArray,
        head_dim: usize,
    ) -> Result<Self, VindexError> {
        let (v_rows, o_cols) = (w_v.nrows(), w_o.ncols());
        let whole = head_dim > 0
            && v_rows > 0
            && v_rows.is_multiple_of(head_dim)
            && o_cols.is_multiple_of(v_rows);
        if !whole {
            return Err(VindexError::Parse(format!(
                "layer {layer}: v_proj has {v_rows} rows and o_proj {o_cols} columns, which is \
                 not a whole number of query heads per KV head at head_dim {head_dim}"
            )));
        }
        Ok(Self {
            w_v,
            w_o,
            head_dim,
            num_q_heads: o_cols / head_dim,
            group: o_cols / v_rows,
        })
    }

    pub(super) fn count(&self) -> usize {
        self.num_q_heads
    }

    /// `O_h @ V_kv(h)`, `(hidden, hidden)`, for query head `head`.
    pub(super) fn ov(&self, head: usize) -> Array2<f32> {
        let hd = self.head_dim;
        let kv = head / self.group;
        let v = self.w_v.slice(s![kv * hd..(kv + 1) * hd, ..]);
        let o = self.w_o.slice(s![.., head * hd..(head + 1) * hd]);
        o.dot(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four query heads over two KV heads, `head_dim` 1, hidden 2. Each KV
    /// row and each query column is distinct, so a wrong pairing shows.
    #[test]
    fn query_heads_pair_with_the_kv_head_of_their_group() {
        let w_v = ndarray::array![[1.0f32, 0.0], [0.0, 10.0]].into_shared();
        let w_o = ndarray::array![[1.0f32, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]].into_shared();
        let heads = OvHeads::new(0, &w_v, &w_o, 1).unwrap();
        assert_eq!(heads.count(), 4);
        let first_rows: Vec<Vec<f32>> = (0..4).map(|h| heads.ov(h).row(0).to_vec()).collect();
        assert_eq!(
            first_rows,
            [[1.0, 0.0], [2.0, 0.0], [0.0, 30.0], [0.0, 40.0]]
        );
    }

    #[test]
    fn shapes_that_are_not_whole_groups_are_refused() {
        let w_v = Array2::<f32>::zeros((2, 4)).into_shared();
        for (o_cols, head_dim) in [(3, 1), (4, 0), (4, 3)] {
            let w_o = Array2::<f32>::zeros((4, o_cols)).into_shared();
            assert!(
                OvHeads::new(0, &w_v, &w_o, head_dim).is_err(),
                "{o_cols}/{head_dim}"
            );
        }
        let empty = Array2::<f32>::zeros((0, 4)).into_shared();
        let w_o = Array2::<f32>::zeros((4, 4)).into_shared();
        assert!(OvHeads::new(0, &empty, &w_o, 1).is_err());
    }
}
