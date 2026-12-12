//! A continuation that names what it continues.

use std::collections::BTreeMap;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::error::{refused, ProgramError, Result};
use crate::ir::{DType, Growth};
use crate::run::{Machine, State};
use crate::tensor::{Data, Tensor};

const MAGIC: &str = "larql-program/continuation/1";
const DIGEST: usize = 32;

/// `model` names the exact artifact: program, operands and numbers. Only a
/// machine over the same one may resume.
pub fn save(machine: &Machine<'_>, model: &str) -> Vec<u8> {
    let mut out = format!("{MAGIC}\n{model}\n{}\n", machine.steps()).into_bytes();
    for value in machine.state().values() {
        // in name order; the program gives names, types and the other extents
        let rows = value.shape.first().copied().unwrap_or(0) as u64;
        out.extend(rows.to_le_bytes());
        match &value.data {
            Data::F64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            Data::F32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            Data::I64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        }
    }
    let digest = Sha256::digest(&out);
    out.extend(digest);
    out
}

struct Reader<'b>(&'b [u8]);

impl<'b> Reader<'b> {
    fn bytes(&mut self, n: usize) -> Result<&'b [u8]> {
        match self.0.split_at_checked(n) {
            Some((head, tail)) => {
                self.0 = tail;
                Ok(head)
            }
            None => refused("continuation: too short"),
        }
    }
    fn line(&mut self) -> Result<String> {
        let Some(end) = self.0.iter().position(|&b| b == b'\n') else {
            return refused("continuation: too short");
        };
        let line = String::from_utf8_lossy(self.bytes(end)?).into_owned();
        self.bytes(1)?;
        Ok(line)
    }
    fn words<const N: usize, T>(&mut self, n: usize, read: fn([u8; N]) -> T) -> Result<Vec<T>> {
        let Some(len) = n.checked_mul(N) else {
            return refused("continuation: a region too large to hold");
        };
        let (chunks, _) = self.bytes(len)?.as_chunks::<N>();
        Ok(chunks.iter().map(|c| read(*c)).collect())
    }
}

/// Restore into `machine`. Anything unexpected is refused and the machine is
/// left as it was.
pub fn load(machine: &mut Machine<'_>, model: &str, saved: &[u8]) -> Result<()> {
    let Some(end) = saved.len().checked_sub(DIGEST) else {
        return refused("continuation: too short");
    };
    let (body, digest) = saved.split_at(end);
    if Sha256::digest(body)[..] != *digest {
        return refused("continuation: does not match its SHA-256");
    }
    let mut reader = Reader(body);
    if reader.line()? != MAGIC {
        return refused("continuation: another format");
    }
    if reader.line()? != model {
        return refused("continuation: made by another model");
    }
    let steps = reader
        .line()?
        .parse()
        .map_err(|_| ProgramError::Refused("continuation: bad step".into()))?;
    let mut state: State = BTreeMap::new();
    for (name, region) in &machine.admitted().program().regions {
        let rows = reader.words(1, u64::from_le_bytes)?[0];
        let mut shape = region.shape.clone();
        if region.growth == Growth::Append {
            let Ok(rows) = usize::try_from(rows) else {
                return refused("continuation: a region too large to hold");
            };
            shape.insert(0, rows);
        }
        let Some(n) = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) else {
            return refused("continuation: a region too large to hold");
        };
        let data = match region.dtype {
            DType::F64 => Data::F64(reader.words(n, f64::from_le_bytes)?),
            DType::F32 => Data::F32(reader.words(n, f32::from_le_bytes)?),
            DType::I64 => Data::I64(reader.words(n, i64::from_le_bytes)?),
        };
        state.insert(name.clone(), Arc::new(Tensor::new(shape, data)?));
    }
    if !reader.0.is_empty() {
        return refused("continuation: too long");
    }
    machine.restore(state, steps)
}
