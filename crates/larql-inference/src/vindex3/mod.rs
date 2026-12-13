//! VINDEX3 inference runtime — the seam where the executable model
//! program meets the generation machinery (VI3-INF-0/1).
//!
//! A VINDEX3 container is not "reorganised weights to reconstruct a
//! transformer from" — it is a closed executable program
//! (`ComponentOpPlan`) plus its operands. The canonical interpreter in
//! `larql-vindex` owns model *meaning* (operation order, residual
//! placement, optional operations, span policy); a `PlanBackend` owns
//! only the arithmetic. This module gives that program a home inside
//! the inference runtime **without translating it back into a
//! V2-shaped model**: no [`ModelWeights`](crate::ModelWeights), no
//! family detection, no `ModelArchitecture` reconstruction.
//!
//! The seam is deliberately tiny. Generation needs logits and state
//! progression, so that is the whole contract:
//!
//! ```text
//! generate (sampler / EOS / streaming)
//!        │
//!   LogitsSession        ← format-neutral: prefill, step, position
//!        │
//!  Vindex3Session        ← wraps the canonical DecodeSession
//!        │
//!   PlanBackend          ← reference / production / Metal arithmetic
//! ```
//!
//! What deliberately does **not** exist here: a `load_vindex3() ->
//! ModelWeights` bridge, or a `match version {2 => …, 3 => …}` inside
//! `open_inference_vindex`. The two formats have different authority
//! models and converge only above [`LogitsSession`].
//!
//! Rung status: VI3-INF-0/1 — [`LogitsSession::prefill`] feeds the
//! prompt tokenwise through [`LogitsSession::step`] (a semantic
//! integration gate, not a fast path). VI3-INF-2 — continuation state
//! is a caller-side [`KvState`] provider (`session_with_kv`),
//! `prepare`d with the plan's explicit per-layer KV geometry
//! ([`LayerKvGeometry`]): row width and sliding/full window come from
//! the executable program, never from `ModelArchitecture` inference.
//! VI3-INF-3 — batch prefill populates the **same** caller provider
//! ([`Vindex3Runtime::prefill_into`]), which also owns the logical
//! continuation position, and `session_with_kv` resumes from it; no
//! batch-state → decode-state translation exists anywhere.

pub mod distributed;
mod explain;
mod generate;
pub mod input;
mod prompt;
mod resident;
mod runtime;
mod session;

pub mod attribution;
pub mod record;
#[cfg(test)]
mod tests;

pub use generate::{
    continue_session, continue_session_masked, generate_session, LogitsMask, SessionGeneration,
};
pub use larql_vindex::format::vindex3::opplan::exec::lowering::{
    LoweringError, LoweringIdentity, LoweringRegistry, SharedProvider,
};
pub use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
pub use prompt::{
    declared_prompt_bos, encode_raw_prompt, PromptEncodeError, ADD_BOS_TOKEN_KEY,
    BOS_DECLARING_FILES, BOS_TOKEN_ID_KEY,
};
pub use resident::ResidencyReport;
pub use runtime::{
    open_component, open_component_in, OpenPolicy, OpenedComponent, PreparedVindex3, Vindex3Runtime,
};
pub use session::{LogitsSession, Vindex3Session};

pub use explain::{
    ExplainAttention, ExplainEmbedding, ExplainFfn, ExplainKvGeometry, ExplainLayer,
    ExplainOperand, ExplainOutput, ExplainPlan,
};

// The continuation-state seam, re-exported so engine authors reach it
// from the runtime module without deep `larql_vindex` paths.
pub use larql_vindex::format::vindex3::opplan::exec::continuation_authority::{
    ContinuationAuthority, ContinuationConfig,
};
pub use larql_vindex::format::vindex3::opplan::exec::continuation_handoff::{
    ContinuationHandoff, ResumeRefusal,
};
pub use larql_vindex::format::vindex3::opplan::exec::continuation_identity::ContinuationIdentity;
pub use larql_vindex::format::vindex3::opplan::exec::continuation_registry::{
    BoxedContinuation, ContinuationFactory, ContinuationRegion, ContinuationRegistry,
    SelectedContinuation,
};
pub use larql_vindex::format::vindex3::opplan::exec::kv::{
    plan_kv_geometry, KvState, LayerKvGeometry,
};
// The observation seam (LQL-2 TRACE): subscribers to the canonical
// executor's step boundaries — one execution path, many consumers.
pub use larql_vindex::format::vindex3::opplan::exec::observe::{
    CarrierForm, CarrierWriteRecord, RecordingObserver, StepEvent, StepObserver, SublayerSite,
};
// V3-OBS-1's cheap consumer of the carrier tap, and the basis identity
// every projected coordinate carries.
pub use larql_vindex::format::vindex3::opplan::exec::observe_stats::{
    BasisIdentity, FixedBasis, HeadProbe, StatsObserver, WriteStats,
};
// What a run RAN — pinned realizations, the process arithmetic arm, the
// basis — for a runner to embed in its envelope; values are only
// comparable across runs whose execution fingerprints match.
pub use larql_vindex::format::vindex3::opplan::exec::provenance::{
    ExecutionProvenance, RealizationClass, RunProvenance,
};
// V3-STREAM-1: the lossless run record and the lossy live tap.
pub use record::{
    Carrier, DropLedger, EventKind, LiveTap, Receipt, RecordError, RecordedEvent, RunIdentity,
    RunRecord, RunRecorder, Site, TokenStanding, TopStanding, RECORD_SCHEMA,
};
// V3-LENS-1: the true logit lens through the executor's own head.
pub use larql_vindex::format::vindex3::opplan::exec::observe_heads::{
    HeadReader, HeadRow, HeadStats, HeadWrite, HEAD_SUM_METHOD,
};
pub use larql_vindex::format::vindex3::opplan::exec::observe_lens::{
    readout_of, LensLayers, LensReader, LensSites, LogitLens, Readout, TokenReadout, LENS_METHOD,
};
// The batch-execution taps (V3-LQL-3B): plane events streamed from the
// one traversal, consumed by residual capture and retrieval keys.
pub use larql_vindex::format::vindex3::opplan::exec::{FinalOutput, LayerTrace, PlaneEvent};
// The operand-source seam (V3-LQL-3B compose): base representation +
// overlay override → effective operand — how a mutation reaches
// execution without touching the container.
pub use larql_vindex::format::vindex3::opplan::exec::operands::{
    OperandEdit, OperandOverrides, OperandSource,
};

pub mod dense_ffn;

pub mod provider_observer;

pub mod routed_block;
pub mod routed_experts;
pub mod speculate;
