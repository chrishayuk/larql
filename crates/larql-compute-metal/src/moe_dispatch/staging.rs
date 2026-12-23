//! Copying the routed experts' weights into scratch, all of them or none.

use super::{ExpertBlockRefusal, MoeScratch};

/// One expert's `(gate_up, down)` bytes, as the caller's lookup returns them.
pub(super) type ExpertBytes<'w> = Option<(&'w [u8], &'w [u8])>;

/// An expert staged in scratch. Its slot is its index in the returned list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct StagedExpert {
    pub expert: usize,
    pub weight: f32,
}

impl MoeScratch {
    /// Stage every routed expert that carries weight.
    ///
    /// An expert that was routed to with a nonzero weight and cannot be
    /// staged refuses the block: a sum over the remaining experts is a wrong
    /// hidden state that looks like a right one. A zero-weight expert
    /// contributes nothing, so its absence is not an error.
    pub(super) fn stage_experts<'w>(
        &self,
        ids: &[usize],
        weights: &[f32],
        get_expert_bytes: &dyn Fn(usize) -> ExpertBytes<'w>,
    ) -> Result<Vec<StagedExpert>, ExpertBlockRefusal> {
        let mut staged = Vec::with_capacity(self.top_k);
        for (&expert, &weight) in ids.iter().zip(weights) {
            let (gate_up, down) = match self.checked_expert(expert, get_expert_bytes(expert)) {
                Ok(bytes) => bytes,
                Err(_) if weight == 0.0 => continue,
                Err(refusal) => return Err(refusal),
            };
            if staged.len() >= self.top_k {
                return Err(ExpertBlockRefusal::TooManyExperts {
                    capacity: self.top_k,
                });
            }
            self.copy_expert(staged.len(), gate_up, down);
            staged.push(StagedExpert { expert, weight });
        }
        Ok(staged)
    }

    /// The expert's bytes, once both slices are known to cover its shape.
    fn checked_expert<'w>(
        &self,
        expert: usize,
        bytes: ExpertBytes<'w>,
    ) -> Result<(&'w [u8], &'w [u8]), ExpertBlockRefusal> {
        let (gate_up, down) = bytes.ok_or(ExpertBlockRefusal::MissingExpert { expert })?;
        for (tensor, slice, need) in [
            ("gate/up", gate_up, 2 * self.half_bytes()),
            ("down", down, self.down_bytes()),
        ] {
            if slice.len() < need {
                return Err(ExpertBlockRefusal::ShortExpert {
                    expert,
                    tensor,
                    got: slice.len(),
                    need,
                });
            }
        }
        Ok((gate_up, down))
    }

    /// Refuse pre-staged buffers that do not cover the experts' shape. The
    /// kernels index by shape, so a short buffer is read past its end.
    pub(super) fn check_prestaged(
        &self,
        experts: &[(metal::Buffer, metal::Buffer)],
    ) -> Result<(), ExpertBlockRefusal> {
        for (expert, (gate_up, down)) in experts.iter().enumerate() {
            for (tensor, buf, need) in [
                ("gate/up", gate_up, 2 * self.half_bytes()),
                ("down", down, self.down_bytes()),
            ] {
                let got = buf.length() as usize;
                if got < need {
                    return Err(ExpertBlockRefusal::ShortExpert {
                        expert,
                        tensor,
                        got,
                        need,
                    });
                }
            }
        }
        Ok(())
    }

    /// Bytes in one expert's gate matrix, and in its up matrix.
    fn half_bytes(&self) -> usize {
        self.inter * self.row_bytes
    }

    /// Bytes in one expert's down matrix.
    fn down_bytes(&self) -> usize {
        self.hidden * self.down_row_bytes
    }

    /// Copy one checked expert into `slot`. `gate_up` is gate then up.
    fn copy_expert(&self, slot: usize, gate_up: &[u8], down: &[u8]) {
        let half = self.half_bytes();
        assert!(slot < self.top_k, "slot is bounded by stage_experts");
        let (gate, up) = gate_up[..2 * half].split_at(half);
        for (buf, offset, src) in [
            (&self.gate_buf, slot * half, gate),
            (&self.up_buf, slot * half, up),
            (&self.down_bufs[slot], 0, &down[..self.down_bytes()]),
        ] {
            // SAFETY: `gate_buf` and `up_buf` are shared-storage buffers of
            // `top_k * half` bytes and `slot < top_k`; `down_bufs[slot]` is
            // one of exactly `down_bytes()`. No encoder reads them until the
            // caller has staged every expert.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (buf.contents() as *mut u8).add(offset),
                    src.len(),
                );
            }
        }
    }
}
