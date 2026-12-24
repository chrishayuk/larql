//! Operand loading: an [`OperandRef`] to f32 values, from the container's
//! segments alone.
//!
//! Resolution is `object id → representation → segment → table entry →
//! payload bytes` — the same path closure verified, and no other. An
//! operand the store cannot resolve, or a dtype nobody has judged a
//! widening for, is an error naming the operand — never a zero-filled
//! buffer.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::super::super::encode::segment::SegmentTensor;
use super::super::OperandRef;
use crate::error::VindexError;
use crate::format::vindex3::represent::codec::streams::ResolvedAuxiliary;
use crate::format::vindex3::represent::codec::{
    CodecOperands, CodecRegistry, RepresentationExtent,
};
use crate::format::vindex3::represent::physical::{PhysicalStore, WeightRegion};

mod edit_identity;
mod instance;
mod load;
mod open;
mod overrides;
mod retained;

pub use edit_identity::EditIdentity;
#[cfg(target_os = "macos")]
pub use instance::{volume_uuid_from_descriptor, volume_uuid_from_mount};
pub use instance::{
    FileIdentity, SegmentInstance, StoreInstance, VOLUME_UUID_FROM_DESCRIPTOR,
    VOLUME_UUID_FROM_MOUNT,
};
pub use overrides::{OperandEdit, OperandOverrides};

/// Safetensors dtype labels this reference executor can widen to f32.
const DTYPE_F32: &str = "F32";
const DTYPE_BF16: &str = "BF16";
const DTYPE_F16: &str = "F16";

/// One object's segment: the opened file, payload origin, and tensor table.
struct SegmentMap {
    /// The one descriptor this segment is opened through, kept for the
    /// store's lifetime. Its header was read from it, every copied read and
    /// every mapping go through it, and [`Self::identity_at_open`] came from
    /// it.
    file: std::fs::File,
    /// This descriptor's identity when it was opened. A failure is kept,
    /// not raised: only a campaign attempt refuses to run on one.
    identity_at_open: Result<instance::FileIdentity, String>,
    /// Whether any payload was copied through [`Self::file`].
    copied: std::sync::atomic::AtomicBool,
    /// Names the file in errors and records. Never reopened.
    path: PathBuf,
    /// The segment path as the container's index declares it, relative
    /// to the container root.
    declared: String,
    /// The SHA-256 the container's index declares for this segment.
    declared_sha256: String,
    payload_start: u64,
    tensors: BTreeMap<String, SegmentTensor>,
}

/// Operand store over one container.
pub struct OperandStore {
    /// Container authority for associated artifacts such as the tokenizer.
    root: PathBuf,
    /// The codecs this store decodes through — the built-in registry
    /// unless a caller binds another, which is how a representation this
    /// build does not ship becomes executable through registration alone.
    registry: &'static CodecRegistry,
    segments: BTreeMap<String, SegmentMap>,
    /// Each object's segment mapped at most once, however many operands
    /// bind regions of it — the one physical binding a bank shares.
    mapped: std::sync::Mutex<BTreeMap<String, Arc<PhysicalStore>>>,
    /// Regions bound through `map_region`, counted beside `loads` so a
    /// test can prove a bank was bound and not read.
    regions: std::sync::atomic::AtomicUsize,
    /// Which representation each object was bound to.
    selected: BTreeMap<String, SelectedRepresentation>,
    /// Under `transient`, the encoding each tensor has in the compiled
    /// pack whose bytes are being ignored — the program the oracle must
    /// reproduce. Empty when there is no pack, which is R0.
    precision_map: BTreeMap<String, BTreeMap<String, String>>,
    /// The container's precision program, when it states one.
    program: Option<crate::format::vindex3::represent::map::PrecisionMap>,
    /// Every operand's role as the operation plan binds it, keyed
    /// `(object, tensor)`.
    ///
    /// The conformance check below must resolve a role exactly as the
    /// representation compiler did, or a legitimately compiled pack
    /// fails its own check. That is not hypothetical: when the compiler
    /// moved to plan-derived roles and this path was left on the name
    /// heuristics, Qwen3.8's `linear_attn.in_proj_qkv` compiled as
    /// `recurrence-projection` and then refused to load because
    /// `classify` still called it `unknown`. One resolution, two
    /// readers.
    plan_roles: crate::format::vindex3::represent::plan_roles::PlanRoles,
    /// Where representations were allowed to come from.
    source: RepresentationSource,
    /// Process-unique identity — see [`SourceStamp`].
    id: u64,
    /// How many operands have been read out of this store.
    ///
    /// Residency is an architectural claim ("a served model's operands
    /// are lowered once"), and a claim that can only be checked by
    /// stopwatch is a claim that regresses quietly. This counter lets a
    /// test assert the shape directly: prepare, then serve N requests,
    /// then assert the count did not move.
    loads: std::sync::atomic::AtomicU64,
    /// PHYSICAL bytes this store has actually read from disk.
    ///
    /// The observed half of preparation accounting. `loads` counts CALLS,
    /// which cannot be compared against a byte ledger — two reads of a
    /// small operand and one read of a large one are the same number.
    /// Incremented in [`Self::load_raw`] and [`Self::load_raw_range`], the paths
    /// that copy payload; `map_region` binds without reading and correctly
    /// moves neither counter.
    read_bytes: std::sync::atomic::AtomicU64,
    /// Tensors quantised at load in this session — see
    /// [`Self::runtime_quantised`].
    runtime_quantised: std::sync::atomic::AtomicU64,
    /// An open residency record of this store's loads, if one was asked for. See [`super::residency_record`].
    residency: std::sync::Mutex<Option<Vec<super::residency_record::OperandRecord>>>,
    /// The tensors behind that count, by name, in the order they were quantised: which operands this store's
    /// run does NOT execute from their stored bytes. See [`Self::runtime_quantised_tensors`].
    runtime_quantised_names: std::sync::Mutex<Vec<String>>,
    /// Tensors bound at their stored precision rather than the format the
    /// backend asked for — see [`Self::bound_at_stored_precision`].
    stored_precision: std::sync::atomic::AtomicU64,
    /// Objects the container describes whose segment is not on disk.
    ///
    /// Distinct from "not in the container": these are declared by the
    /// graph and the index, and only their bytes are elsewhere. Keeping
    /// them named is what lets the load path refuse by residency rather
    /// than by absence.
    absent: std::collections::BTreeSet<String>,
    /// Which represented object stands for each codec's declared
    /// dependency, as the container states it.
    ///
    /// Empty for every container that declares none, which is every
    /// container written before dependencies existed. The store holds it
    /// because the store is what resolves one: a codec asks for a
    /// dependency by name and never learns where it came from.
    references: crate::format::vindex3::auxiliary_references::ReferenceTable,
    /// What this container measures about its own representations.
    ///
    /// Empty for every container written before attestation existed,
    /// which is every container this build has ever read — so an empty
    /// table is the normal case and means "nothing measured", never "the
    /// file failed to load". A table the index NAMES and the container
    /// does not hold is a refusal at open, on the same terms as the
    /// reference table beside it.
    attestations: crate::format::vindex3::representation_attestations::AttestationTable,
    /// Whose measurements this build is willing to act on.
    ///
    /// [`RecognisedMethods::none`] by default, which is what a build that
    /// has qualified no measurement should say: an attestation is carried
    /// and checked either way, but an unrecognised one leaves the
    /// guarantee unavailable rather than optimistic. Recognition is a
    /// TRUST decision and belongs to the caller, not to the container
    /// making the claim about itself.
    recognised: crate::format::vindex3::representation_attestations::recognition::RecognisedMethods,
    /// Which objects this store has actually resolved an operand out of.
    ///
    /// The consumption half of the residency ledger. `load_count` says
    /// how much was read; this says *from where*, which is the question a
    /// hydration set has to answer: an execution that needs three objects
    /// must not be handed four, and the only way to know which three is
    /// to watch a real preparation ask.
    ///
    /// Recorded in [`Self::load_raw`] because that is the one resolution
    /// path — a second place to record would be a second answer.
    touched: std::sync::Mutex<std::collections::BTreeSet<String>>,
    /// Test witness at tensor granularity: one object may carry both local
    /// attention and remotely placed FFN operands.
    #[cfg(test)]
    touched_operands: std::sync::Mutex<std::collections::BTreeSet<(String, String)>>,
    /// Tensors the graph keeps and no operation may read, by object. Closure
    /// refuses a plan that binds one; this refuses the read itself, for a
    /// plan that did not come from closure.
    retained: BTreeMap<String, std::collections::BTreeSet<String>>,
}

/// How much of each dependency to read, by the name its OWNER declared.
///
/// A name absent from this is read WHOLE — the container holds all of it,
/// and reading less is a decision someone has to have made. It is the
/// shape a pin will carry once selection chooses auxiliary extents; until
/// then it is how a caller states the choice explicitly.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AuxiliaryExtents {
    by_name: BTreeMap<String, RepresentationExtent>,
}

impl AuxiliaryExtents {
    /// Every dependency read whole.
    pub fn whole() -> Self {
        Self::default()
    }

    pub fn with(mut self, name: impl Into<String>, extent: RepresentationExtent) -> Self {
        self.by_name.insert(name.into(), extent);
        self
    }

    /// The extent chosen for `name`, or `None` for "whole", which the
    /// loader resolves against the dependency's own codec.
    pub fn get(&self, name: &str) -> Option<RepresentationExtent> {
        self.by_name.get(name).copied()
    }

    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }
}

/// One dependency the loader resolved: the name its OWNER declared, the
/// shape the container records for it, and its decoded values. Owned,
/// because it lives exactly as long as the decode that reads it.
struct LoadedAuxiliary {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// Hand `resolved` dependencies to the operands a codec will see.
///
/// A free function with a NAMED lifetime: the values are owned by the
/// caller for exactly as long as the decode runs, and a closure cannot
/// say that.
fn attach_auxiliaries<'a>(
    mut operands: CodecOperands<'a>,
    resolved: &'a [LoadedAuxiliary],
) -> CodecOperands<'a> {
    for auxiliary in resolved {
        operands.auxiliaries = std::mem::take(&mut operands.auxiliaries).with(
            auxiliary.name.clone(),
            ResolvedAuxiliary {
                shape: &auxiliary.shape,
                values: &auxiliary.values,
            },
        );
    }
    operands
}

/// Where an execution representation is allowed to come from.
///
/// Deliberately separate from *which* representation execution wants. The
/// profile says "NVFP4 laid out this way"; this says whether the runtime
/// may manufacture that now or must find it already compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RepresentationSource {
    /// Use a compiled pack when one exists, otherwise quantise at load.
    #[default]
    Auto,
    /// Forbid manufacturing a representation at load.
    ///
    /// Note what this does *not* say: that every object must have a pack.
    /// A conservative role policy deliberately leaves the embedding, the
    /// norms and the router at source precision, and binding those
    /// canonically manufactures nothing. The invariant is about work, not
    /// about coverage — if the runtime would have to quantise a tensor to
    /// proceed, the run fails naming it, rather than quietly doing the
    /// work persistence exists to avoid.
    Stored,
    /// Ignore any compiled pack and quantise at load.
    ///
    /// Retained permanently, not as a migration aid: it is the oracle the
    /// compiler is checked against, and an arm that fell through to a
    /// convenient pack would stop being one.
    Transient,
}

/// Which representation an object was bound to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedRepresentation {
    /// Encoding of the bytes actually opened.
    pub encoding: String,
    /// Whether those bytes came from a compiled pack.
    pub stored: bool,
    /// The decode ABI the pack declares, when it declares one — kept so
    /// the admission that ran at open can run again against another
    /// registry ([`OperandStore::with_registry`]).
    pub codec: Option<crate::format::vindex3::represent::nvfp4_pack::CodecIdentity>,
}

impl OperandStore {}

impl OperandStore {
    /// One operand's stored bytes as a region of its object's mapped
    /// segment — bound, not read: no payload byte is copied, and the
    /// object's segment is mapped once for every region taken from it.
    /// `expected_len` is the byte count the plan's declared geometry
    /// implies; a region of any other length is a container disagreeing
    /// with the declaration and is refused rather than sliced.
    pub fn map_region(
        &self,
        operand: &OperandRef,
        expected_len: u64,
    ) -> Result<WeightRegion, VindexError> {
        self.refuse_retained(operand)?;
        let segment = self.segments.get(&operand.object).ok_or_else(|| {
            VindexError::Parse(format!("no segment for object `{}`", operand.object))
        })?;
        self.touched.lock().unwrap().insert(operand.object.clone());
        #[cfg(test)]
        self.touched_operands
            .lock()
            .unwrap()
            .insert((operand.object.clone(), operand.tensor.clone()));
        let store = {
            let mut mapped = self.mapped.lock().unwrap();
            match mapped.get(&operand.object) {
                Some(store) => store.clone(),
                None => {
                    let store = Arc::new(
                        PhysicalStore::map_opened_segment(
                            operand.object.clone(),
                            &segment.file,
                            &segment.path,
                            segment
                                .tensors
                                .iter()
                                .map(|(name, t)| (name.clone(), (t.offset, t.len)))
                                .collect(),
                            segment.payload_start,
                        )?
                        .declared_as(segment.declared.clone()),
                    );
                    mapped.insert(operand.object.clone(), store.clone());
                    store
                }
            }
        };
        let region = store.whole(&operand.tensor).ok_or_else(|| {
            VindexError::Parse(format!(
                "no tensor `{}` in `{}`'s segment",
                operand.tensor, operand.object
            ))
        })?;
        if region.len() != expected_len {
            return Err(VindexError::Parse(format!(
                "`{}`: {} stored bytes, the declared geometry implies {expected_len}; the \
                 container and the plan disagree",
                operand.tensor,
                region.len()
            )));
        }
        self.regions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(region)
    }
}

/// One operand exactly as stored: payload bytes plus the dtype label
/// that says how to read them.
pub struct RawOperand {
    pub dtype: String,
    pub bytes: Vec<u8>,
}

/// Widen stored bytes to f32 — judged dtypes only, fail-closed.
pub(crate) fn widen(dtype: &str, bytes: &[u8], name: &str) -> Result<Vec<f32>, VindexError> {
    match dtype {
        DTYPE_F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        DTYPE_BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        // IEEE half. Exact — every f16 value is representable in f32 —
        // through the one half-precision decoder the workspace already
        // judges, not a second bit-twiddling copy. First shipped estate:
        // mamba2-780m (the checkpoint is F16 throughout, where the prior
        // corpus was BF16).
        DTYPE_F16 => Ok(larql_models::quant::half::decode_f16(bytes)),
        other => Err(VindexError::Parse(format!(
            "tensor `{name}`: no judged f32 widening for dtype `{other}`"
        ))),
    }
}

/// Hands out process-unique identities for override sets and stores.
fn next_identity() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The executor's operand resolver: base representation + overlay
/// override → effective operand. Execution asks this seam, never the
/// store directly, so a mutation can alter what execution computes
/// without touching the container's bytes — and a source with no
/// overrides resolves bit-identically to the bare store.
/// The identity of one *effective* operand source: which store, and
/// which version of which overlay.
///
/// Preparation turns an effective source into a compiled artefact
/// ([`PreparedOperands`](super::prepared::PreparedOperands)), so that
/// artefact needs to be able to say which source it describes. Without
/// this, a prepared image outlives an overlay mutation and quietly
/// keeps executing the pre-edit model — the derived state becoming a
/// second authority for what the model means, which is exactly what the
/// operand seam exists to prevent.
///
/// Equality is deliberately conservative: reverting an edit produces a
/// new generation and therefore a different stamp, so a valid image can
/// be judged stale (costing one re-preparation) but a stale one can
/// never be judged valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceStamp {
    store: u64,
    /// `None` when the source is the bare store.
    overlay: Option<(u64, u64)>,
}

impl SourceStamp {
    /// Whether the source carried an overlay. The stamp says only that one
    /// did, in this process; [`OperandSource::edits`] says what it holds.
    pub fn is_overlaid(&self) -> bool {
        self.overlay.is_some()
    }

    /// Whether both come from one open store, whatever edits stand on it.
    pub fn same_store(&self, other: &Self) -> bool {
        self.store == other.store
    }
}

#[derive(Clone, Copy)]
pub struct OperandSource<'a> {
    base: &'a OperandStore,
    overrides: Option<&'a OperandOverrides>,
}

impl<'a> OperandSource<'a> {
    /// A source with overlay edits. An empty overrides value behaves
    /// exactly like the bare store.
    pub fn overlaid(base: &'a OperandStore, overrides: &'a OperandOverrides) -> Self {
        Self {
            base,
            overrides: (!overrides.is_empty()).then_some(overrides),
        }
    }

    /// The store underneath, for the facts that belong to the session
    /// rather than to one operand — which representation was selected, and
    /// how many tensors were quantised at load.
    pub fn store(&self) -> &OperandStore {
        self.base
    }

    /// The codecs this source decodes through.
    pub fn registry(&self) -> &'static CodecRegistry {
        self.base.registry()
    }

    /// This source's identity, for stamping derived artefacts.
    pub fn stamp(&self) -> SourceStamp {
        SourceStamp {
            store: self.base.id(),
            overlay: self.overrides.map(OperandOverrides::version),
        }
    }

    /// The edits standing on this source, or `None` over the bare store.
    pub fn edits(&self) -> Option<EditIdentity> {
        self.overrides.map(OperandOverrides::identity)
    }

    /// Load one operand as f32, with any overlay edits applied.
    pub fn load(&self, operand: &OperandRef) -> Result<Vec<f32>, VindexError> {
        let replaced = match self.overrides {
            Some(overrides) => overrides.replacement_values(self.base, operand)?,
            None => None,
        };
        let mut values = match replaced {
            Some(values) => values,
            None => self.base.load(operand)?,
        };
        if let Some(overrides) = self.overrides {
            overrides.apply(operand, &mut values)?;
        }
        Ok(values)
    }

    /// Whether an overlay edit stands on this operand. An edit is an
    /// f32-space fact with no representation in stored bytes, so the only
    /// realization that can honour it decodes — the selector reads this
    /// beside the registry's facts, and [`Self::load_raw`] refuses it.
    pub fn is_overridden(&self, operand: &OperandRef) -> bool {
        self.overrides.is_some_and(|o| o.is_overridden(operand))
    }

    /// Whether this operand's stored bytes are replaced by a weight patch's BF16 bytes. Such an operand keeps
    /// a stored representation and is selected and loaded through it, but the bytes it executes are not the
    /// container's: [`Self::load_raw`] hands back the replacement, never the segment.
    pub fn is_patched(&self, operand: &OperandRef) -> bool {
        self.overrides.is_some_and(|o| o.is_patched(operand))
    }

    /// The effective stored length, including whole-operand replacements.
    /// Logical row/column edits alone do not change stored length.
    pub fn stored_len(&self, operand: &OperandRef) -> Option<u64> {
        self.overrides
            .and_then(|o| o.replacement_facts(operand))
            .map(|(_, len)| len)
            .or_else(|| self.base.stored_len(operand))
    }

    /// The effective stored representation, including a whole-operand
    /// replacement's. Logical edits separately force a decoded realization.
    pub fn stored_dtype(&self, operand: &OperandRef) -> Option<&str> {
        match self.overrides.and_then(|o| o.replacement_facts(operand)) {
            Some((label, _)) => Some(label),
            None => self.base.stored_dtype(operand),
        }
    }

    /// Load one operand's stored bytes unwidened. Overlay edits are
    /// f32-space facts and cannot be represented in raw stored bytes,
    /// so an overridden operand refuses here rather than serving stale
    /// base bytes. A replaced operand hands back its replacing bytes.
    pub fn load_raw(&self, operand: &OperandRef) -> Result<RawOperand, VindexError> {
        if let Some(overrides) = self.overrides {
            if overrides.is_overridden(operand) {
                return Err(VindexError::Parse(format!(
                    "operand `{}/{}` carries overlay edits — raw (unwidened) access would \
                     bypass them; load it widened instead",
                    operand.object, operand.tensor
                )));
            }
            if let Some(raw) = overrides.replacement_raw(operand)? {
                return Ok(raw);
            }
        }
        self.base.load_raw(operand)
    }
}

impl<'a> From<&'a OperandStore> for OperandSource<'a> {
    fn from(base: &'a OperandStore) -> Self {
        Self {
            base,
            overrides: None,
        }
    }
}
