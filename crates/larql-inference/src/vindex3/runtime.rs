//! Opening a VINDEX3 container as an inference runtime.
//!
//! [`open_component`] is the **one** opening authority in the workspace:
//! inspect the container, close the component's plan, bind its operands.
//! `larql serve`, `larql run` and `larql vindex3 exec` all come through
//! it, so the same container under the same [`OpenPolicy`] means the same
//! program bound to the same bytes whichever front door was used. What
//! *executes* that program — CPU, Metal, an interpreter or a lowering —
//! is not decided here: that is a realisation, chosen by the caller and
//! handed in as the backend.

use std::path::Path;
use std::sync::Arc;

use larql_vindex::format::vindex3::inspect::{inspect_container, SystemInspection};
use larql_vindex::format::vindex3::opplan::exec::backend::PlanBackend;
use larql_vindex::format::vindex3::opplan::exec::continuation::plan_continuation_geometry;
use larql_vindex::format::vindex3::opplan::exec::continuation_authority::ContinuationConfig;
use larql_vindex::format::vindex3::opplan::exec::continuation_identity::ContinuationIdentity;
use larql_vindex::format::vindex3::opplan::exec::continuation_registry::{
    ContinuationRegistry, SelectedContinuation,
};
use larql_vindex::format::vindex3::opplan::exec::identity::ModelAuthority;
use larql_vindex::format::vindex3::opplan::exec::kv::KvState;
use larql_vindex::format::vindex3::opplan::exec::lowering::{
    LoweringIdentity, LoweringRegistry, SharedProvider,
};
use larql_vindex::format::vindex3::opplan::exec::operands::{
    OperandOverrides, OperandSource, OperandStore, RepresentationSource,
};
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::exec::{
    execute_prepared_streaming, execute_prepared_streaming_in, prefill_prepared,
    requires_continuation, FinalOutput, PlaneEvent,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ClosureDefect, ComponentOpPlan};
use larql_vindex::format::vindex3::represent::codec::CodecRegistry;

use crate::error::InferenceError;

use super::distributed::artifact_identity_of;
use super::resident::{source_of, ResidencyReport, Resident};
use super::session::{refuse_headless, Vindex3Session};

/// How a component's operands are bound when it is opened.
///
/// Two separate questions, deliberately: `want` is *what* encoding
/// execution asks for — `None` executes the canonical bytes and never
/// looks for a compiled pack, so adding packs to a container cannot
/// change what such a caller runs — and `source` is *whether* the runtime
/// may manufacture that encoding at load or must find it already
/// compiled. The default is the canonical program, which is what a
/// server binds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OpenPolicy {
    /// The stored encoding to serve from, if one is compiled.
    pub want: Option<String>,
    pub source: RepresentationSource,
}

/// What opening a component yields: the executable plan, its operand
/// store, the two identities the container declares about itself, and
/// the encoding the store was asked for.
pub struct OpenedComponent {
    /// The inspection the plan and store were built from — the
    /// container's own directory, graph and index facts — so a caller
    /// that needs them (provenance checks, representation listings)
    /// reads the same inspection the opener judged, not a second one.
    pub inspection: SystemInspection,
    pub plan: ComponentOpPlan,
    pub store: OperandStore,
    /// The container's self-declared model name (`index.model`) — the
    /// identity authority. Callers must not fall back to a directory
    /// name when this is non-empty.
    pub model_name: String,
    /// The model family the container declares.
    pub family: String,
    /// [`OpenPolicy::want`], carried so a caller can report what it
    /// asked for beside what the store bound.
    pub want: Option<String>,
}

/// Inspect the container, plan `component`'s operations, and open the
/// operand store under `policy` — solely from the container's own
/// contents. Kept outside the generic impl so the whole opening path
/// (and its refusals) is one instantiation regardless of backend.
///
/// A component whose stack does not close refuses to open, with every
/// defect in the error: an unclosed program is never "best-effort"
/// executed by anyone.
pub fn open_component(
    container: &Path,
    component: &str,
    policy: OpenPolicy,
) -> Result<OpenedComponent, InferenceError> {
    open_component_in(container, component, policy, CodecRegistry::builtin())
}

/// [`open_component`], with the operand store decoding through `codecs`
/// from the first byte — the path a caller holding codecs this build
/// does not ship (a loaded plugin) opens through.
pub fn open_component_in(
    container: &Path,
    component: &str,
    policy: OpenPolicy,
    codecs: &'static CodecRegistry,
) -> Result<OpenedComponent, InferenceError> {
    let inspection = inspect_container(container, false)?;
    let outcome = plan_component_ops(&inspection, container, component)?;
    if !outcome.closed() {
        return Err(unclosed_component(component, &outcome.defects));
    }
    let plan = outcome.plan.ok_or_else(|| {
        InferenceError::Parse(format!("component `{component}` produced no plan"))
    })?;
    let store = OperandStore::open_in(
        container,
        &inspection,
        policy.want.as_deref(),
        policy.source,
        codecs,
    )?;
    // The container names itself (`index.model`) — identity travels
    // with the artifact, never a sidecar or a directory name — and
    // declares its own family, which is the only authority a V3
    // binding has (there is no architecture registry entry to ask).
    Ok(OpenedComponent {
        plan,
        store,
        model_name: inspection.index.model.clone(),
        family: inspection.index.family.clone(),
        want: policy.want,
        inspection,
    })
}

/// Built outside the generic impl so the refusal exists (and is
/// counted) once, not once per backend instantiation. Defensive:
/// unreachable while every encoded text component carries a head,
/// kept so a headless component fails closed instead of panicking.
pub(super) fn headless_prefill_error() -> InferenceError {
    InferenceError::Parse(
        "prefill produced no logits — the component carries no output head".to_string(),
    )
}

/// A component whose stack does not fully classify into the declared
/// operations refuses to open, with the defects in the error. An
/// unclosed program must not be "best-effort" executed.
fn unclosed_component(component: &str, defects: &[ClosureDefect]) -> InferenceError {
    let listed: Vec<String> = defects.iter().map(|d| d.to_string()).collect();
    InferenceError::Parse(format!(
        "component `{component}` does not close: {}",
        listed.join("; ")
    ))
}

/// One opened container component: the executable plan, its operand
/// store, and the arithmetic backend. Owns what a [`Vindex3Session`]
/// borrows, so sessions can be created, dropped, and re-created (fresh
/// conversations) without re-planning the container.
pub struct Vindex3Runtime<B: PlanBackend> {
    plan: ComponentOpPlan,
    store: OperandStore,
    backend: B,
    /// The lowering authority this runtime was opened through, when it
    /// was opened through one (LOWERING-PLUGIN-1, L4).
    ///
    /// Shared, not owned by the prepared image: the image records which
    /// provider decided its pins, and this says which providers exist
    /// now. Keeping them apart is what makes invalidation possible — an
    /// image that held its own provider would keep a removed one alive.
    ///
    /// `None` on the direct-backend path, which named no authority: a
    /// caller that hands a provider in has declared nothing for the pins
    /// to be checked against.
    lowerings: Option<Arc<LoweringRegistry>>,
    model_name: String,
    family: String,
    /// [`artifact_identity`] of the inspection this runtime was opened
    /// from: the model a resident image is bound to.
    artifact: String,
    /// Keeps the last prepared image, when asked to.
    resident: Option<Resident>,
}

impl<B: PlanBackend> Vindex3Runtime<B> {
    /// Keep the last prepared image between calls, in at most
    /// `physical_bytes` of host memory. Without this, every call prepares
    /// its own. The image is bound to the artifact identity of the
    /// inspection this runtime was opened from, never to a path given
    /// later.
    ///
    /// Results do not change: an image is used again only when preparing now
    /// would give the same one (see [`super::resident`]). Refused on a
    /// backend that has settings it does not state.
    pub fn stay_resident(&mut self, physical_bytes: u64) -> Result<(), InferenceError> {
        if !self.backend.identity_covers_settings() {
            return Err(InferenceError::Parse(format!(
                "`{}` cannot stay resident: it has settings that change values and does not \
                 state them",
                self.backend.identity()
            )));
        }
        let model = ModelAuthority::new(self.artifact.clone())?;
        self.resident = Some(Resident::new(model, physical_bytes));
        Ok(())
    }

    /// What staying resident has done so far, or `None` when not asked to.
    pub fn residency(&self) -> Option<ResidencyReport> {
        self.resident.as_ref().map(Resident::report)
    }

    /// The operands every execution here runs on.
    fn image(
        &self,
        overrides: Option<&OperandOverrides>,
    ) -> Result<Arc<PreparedOperands>, InferenceError> {
        let Self {
            plan,
            store,
            backend,
            ..
        } = self;
        match &self.resident {
            Some(resident) => resident.image(plan, store, overrides, backend),
            None => Ok(Arc::new(PreparedOperands::load(
                plan,
                source_of(store, overrides),
                backend,
                ExecutionSlice::Full,
            )?)),
        }
    }

    fn open_session(
        &self,
        overrides: Option<&OperandOverrides>,
        continuation: &SelectedContinuation,
    ) -> Result<Vindex3Session<'_, B>, InferenceError> {
        refuse_headless(&self.plan)?;
        let ops = self.image(overrides)?;
        Vindex3Session::over_shared(&self.plan, ops, &self.backend, continuation.build())
    }

    /// Open `component` from the container as its canonical program —
    /// [`open_with`](Self::open_with) under the default [`OpenPolicy`].
    pub fn open(container: &Path, component: &str, backend: B) -> Result<Self, InferenceError> {
        Self::open_with(container, component, backend, OpenPolicy::default())
    }

    /// Open `component` from the container with its operands bound under
    /// `policy`, refusing any closure defect (see [`unclosed_component`]'s
    /// doc). The backend is the realisation; the policy is what it runs.
    pub fn open_with(
        container: &Path,
        component: &str,
        backend: B,
        policy: OpenPolicy,
    ) -> Result<Self, InferenceError> {
        let OpenedComponent {
            plan,
            store,
            model_name,
            family,
            want: _,
            inspection,
        } = open_component(container, component, policy)?;
        let artifact = artifact_identity_of(&inspection, &plan)?;
        Ok(Self {
            plan,
            store,
            backend,
            lowerings: None,
            model_name,
            family,
            artifact,
            resident: None,
        })
    }

    /// The container's browse view (V3-LQL-3A): the query surface's
    /// semantic roles bound to this runtime's own plan and operand
    /// store, so the queryable view and the executed program cannot
    /// name different bytes. `tokenizer` decodes feature annotations.
    pub fn knowledge_view(
        &self,
        tokenizer: &larql_vindex::tokenizers::Tokenizer,
    ) -> Result<larql_vindex::format::vindex3::knowledge::KnowledgeView, InferenceError> {
        Ok(
            larql_vindex::format::vindex3::knowledge::KnowledgeView::from_plan(
                &self.plan,
                &self.store,
                tokenizer,
            )?,
        )
    }

    /// The container's self-declared model name (`index.model`) — the
    /// identity authority; callers must not fall back to directory
    /// names when this is non-empty.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// The model family the container declares.
    ///
    /// Read from the same inspection that produced the plan — a V3
    /// binding has no architecture registry to ask, so the container's
    /// own declaration is the authority.
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Select `identity` under `config` from the caller's `registry` for
    /// this runtime's plan (CONTINUATION-PLUGIN-1, C3): refused here,
    /// before any state exists, if the provider cannot hold a layer the
    /// plan keeps state on.
    pub fn select_continuation(
        &self,
        registry: &ContinuationRegistry,
        identity: &ContinuationIdentity,
        config: &ContinuationConfig,
    ) -> Result<SelectedContinuation, InferenceError> {
        select_for_plan(&self.plan, registry, identity, config)
    }

    /// Open an incremental session at position zero over a fresh
    /// provider built from `continuation`. Each call loads the operands
    /// in the backend's declared weight format.
    pub fn session(
        &self,
        continuation: &SelectedContinuation,
    ) -> Result<Vindex3Session<'_, B>, InferenceError> {
        self.open_session(None, continuation)
    }

    /// [`session`](Self::session) with a mutation overlay's operand
    /// edits applied — the session captures the effective operands at
    /// construction.
    pub fn session_overlaid(
        &self,
        overrides: &OperandOverrides,
        continuation: &SelectedContinuation,
    ) -> Result<Vindex3Session<'_, B>, InferenceError> {
        self.open_session(Some(overrides), continuation)
    }

    /// Open a session whose continuation state lives in — and outlives
    /// the session as — the caller's [`KvState`] provider (VI3-INF-2).
    /// The session continues from `kv.position()`, so this is also the
    /// resume path after [`prefill_into`](Self::prefill_into). See
    /// [`Vindex3Session::with_kv_state`] for the provider contract.
    pub fn session_with_kv<'a>(
        &'a self,
        kv: &'a mut dyn KvState,
    ) -> Result<Vindex3Session<'a, B>, InferenceError> {
        refuse_headless(&self.plan)?;
        let ops = self.image(None)?;
        Vindex3Session::over_shared_with_kv(&self.plan, ops, &self.backend, kv)
    }

    /// Batch-prefill `tokens` into the caller's provider (VI3-INF-3)
    /// and return the last position's logits, so generation can sample
    /// the first continuation token before resuming decode over the
    /// **same** provider via [`session_with_kv`](Self::session_with_kv).
    /// A provider already holding state is extended from its logical
    /// position — a long prompt can prefill in chunks.
    pub fn prefill_into(
        &self,
        tokens: &[u32],
        kv: &mut dyn KvState,
    ) -> Result<Vec<f32>, InferenceError> {
        let ops = self.image(None)?;
        let out = prefill_prepared(&self.plan, &ops, tokens, &self.backend, kv)?;
        out.logits.ok_or_else(headless_prefill_error)
    }

    /// One observed analysis pass over the component's plan (V3-LQL-3B):
    /// execute `tokens` and stream every plane event — the embedded
    /// rows and each layer's residual taps — to `sink`, returning the
    /// final output. This is the **same** `traverse` every other entry
    /// point runs (observation is subscription, never a second
    /// executor); no continuation state is kept, so use it for
    /// analyses (residual capture, retrieval keys), not generation.
    ///
    /// `continuation` names who would hold state: a plan whose layers keep
    /// state beyond softmax attention runs over a fresh provider built
    /// from it, which ends with the call; a wholly-softmax plan needs none
    /// and materialises no rows.
    pub fn execute_streaming(
        &self,
        tokens: &[u32],
        continuation: &SelectedContinuation,
        sink: &mut dyn FnMut(PlaneEvent) -> Result<(), larql_vindex::VindexError>,
    ) -> Result<FinalOutput, InferenceError> {
        let ops = self.image(None)?;
        stream_over(&self.plan, &ops, tokens, &self.backend, continuation, sink)
    }

    /// The runtime's operand resolver (base representation, no
    /// overlay) — for analyses that read stored operands through the
    /// same resolution execution uses (e.g. the compose install's
    /// layer-norm statistics).
    pub fn operands(&self) -> OperandSource<'_> {
        (&self.store).into()
    }

    /// [`execute_streaming`](Self::execute_streaming) with a mutation
    /// overlay's operand edits applied (V3-LQL-3B compose): the same
    /// canonical traversal, resolving operands as base + override →
    /// effective. An empty overrides value is bit-identical to the
    /// plain call.
    pub fn execute_streaming_overlaid(
        &self,
        tokens: &[u32],
        overrides: &OperandOverrides,
        continuation: &SelectedContinuation,
        sink: &mut dyn FnMut(PlaneEvent) -> Result<(), larql_vindex::VindexError>,
    ) -> Result<FinalOutput, InferenceError> {
        let ops = self.image(Some(overrides))?;
        stream_over(&self.plan, &ops, tokens, &self.backend, continuation, sink)
    }

    /// [`prefill_into`](Self::prefill_into) with a mutation overlay's
    /// operand edits applied — generation over an edited program.
    pub fn prefill_into_overlaid(
        &self,
        tokens: &[u32],
        overrides: &OperandOverrides,
        kv: &mut dyn KvState,
    ) -> Result<Vec<f32>, InferenceError> {
        let ops = self.image(Some(overrides))?;
        let out = prefill_prepared(&self.plan, &ops, tokens, &self.backend, kv)?;
        out.logits.ok_or_else(headless_prefill_error)
    }

    /// [`session_with_kv`](Self::session_with_kv) with a mutation
    /// overlay's operand edits applied. The session captures the
    /// effective operands at construction, so the overlay may change
    /// afterwards without affecting a running continuation.
    pub fn session_with_kv_overlaid<'a>(
        &'a self,
        kv: &'a mut dyn KvState,
        overrides: &OperandOverrides,
    ) -> Result<Vindex3Session<'a, B>, InferenceError> {
        refuse_headless(&self.plan)?;
        let ops = self.image(Some(overrides))?;
        Vindex3Session::over_shared_with_kv(&self.plan, ops, &self.backend, kv)
    }

    /// The operand store this runtime loads through: where it may source representations from, and which
    /// tensors it has quantised at load so far.
    pub fn store(&self) -> &OperandStore {
        &self.store
    }

    /// The component's executable plan — the model-meaning authority.
    pub fn plan(&self) -> &ComponentOpPlan {
        &self.plan
    }

    /// The arithmetic backend this runtime executes with.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Lower this component's operands into the backend's execution
    /// form, once, and hand back the prepared model.
    ///
    /// This is the boundary between model lifetime and request
    /// lifetime. Opening a runtime plans the component and maps its
    /// store — cheap, milliseconds. *Preparing* it converts every
    /// operand into the arithmetic the backend will actually run and
    /// gives the backend its chance to place them on a device — the
    /// expensive step, and the one that must happen once per served
    /// model rather than once per request.
    ///
    /// Consumes the runtime so there is one answer to "is this model
    /// prepared", but *keeps* the operand store: it is only mmap
    /// handles, and holding it leaves the browse view
    /// ([`knowledge_view`](PreparedVindex3::knowledge_view)) and future
    /// slice preparations available on a prepared model.
    pub fn prepare(self) -> Result<PreparedVindex3<B>, InferenceError> {
        self.prepare_slice(ExecutionSlice::Full)
    }

    /// [`prepare`](Self::prepare) for part of the component: only the
    /// slice's operands are lowered. A layer-range shard pays for its
    /// own layers and nothing else.
    pub fn prepare_slice(
        self,
        slice: ExecutionSlice,
    ) -> Result<PreparedVindex3<B>, InferenceError> {
        let operands = PreparedOperands::load(&self.plan, &self.store, &self.backend, slice)?;
        Ok(PreparedVindex3 {
            plan: self.plan,
            store: self.store,
            backend: self.backend,
            lowerings: self.lowerings,
            operands,
            model_name: self.model_name,
            family: self.family,
        })
    }
}

impl Vindex3Runtime<SharedProvider> {
    /// [`open`](Self::open) on the provider `provider` names in
    /// `lowerings` — the registry-carried path every production caller
    /// opens through (LOWERING-PLUGIN-1, L3).
    pub fn open_via(
        container: &Path,
        component: &str,
        lowerings: Arc<LoweringRegistry>,
        provider: &LoweringIdentity,
    ) -> Result<Self, InferenceError> {
        Self::open_with_via(
            container,
            component,
            lowerings,
            provider,
            OpenPolicy::default(),
        )
    }

    /// [`open_with`](Self::open_with) through a registry.
    ///
    /// The provider is resolved FIRST and the container opened second: a
    /// provider the registry does not hold is refused by identity, naming
    /// every provider it does hold, before any file is touched — so the
    /// refusal is the same on a container that does not exist. Nothing
    /// here constructs a provider the caller did not register.
    ///
    /// The registry is kept, shared, as this runtime's current authority
    /// (L4): the resolved provider answers calls, and the registry is
    /// what a prepared image's pins are held against before every use.
    pub fn open_with_via(
        container: &Path,
        component: &str,
        lowerings: Arc<LoweringRegistry>,
        provider: &LoweringIdentity,
        policy: OpenPolicy,
    ) -> Result<Self, InferenceError> {
        let backend = lowerings
            .provider_shared(provider)
            .map_err(larql_vindex::error::VindexError::from)?;
        let mut runtime = Self::open_with(container, component, backend, policy)?;
        runtime.lowerings = Some(lowerings);
        Ok(runtime)
    }
}

/// A component whose operands are already in the backend's execution
/// form: the model as a server holds it.
///
/// Sessions and batch prefill both read these operands; neither loads
/// anything. That is the whole point — before this existed, a serve
/// path that batch-prefilled and then decoded materialised the model
/// twice per request.
///
/// Immutable, and therefore shareable: every concurrent request on a
/// model reads one image. Per-request state (continuation K/V,
/// sampling, masks, and eventually patch overlays) lives on the session
/// instead, so nothing a request does can disturb another's weights.
pub struct PreparedVindex3<B: PlanBackend> {
    plan: ComponentOpPlan,
    store: OperandStore,
    backend: B,
    /// The current lowering authority — see
    /// [`Vindex3Runtime::lowerings`](Vindex3Runtime).
    lowerings: Option<Arc<LoweringRegistry>>,
    operands: PreparedOperands,
    model_name: String,
    family: String,
}

impl<B: PlanBackend> PreparedVindex3<B> {
    /// Hold this image's historical decision against the current
    /// authority, before anything executes on it (LOWERING-PLUGIN-1, L4).
    ///
    /// The image records which lowering provider qualified its pins; the
    /// runtime carries which providers exist now. A provider that has
    /// gone, or that is present only at another revision, invalidates the
    /// preparation by name — another provider being available is not a
    /// fallback, and nothing re-selects.
    ///
    /// A model opened on a directly handed provider named no authority,
    /// and there is nothing to check it against.
    fn ensure_current_lowerings(&self) -> Result<(), InferenceError> {
        match &self.lowerings {
            Some(registry) => Ok(self.operands.ensure_lowerings_in(registry)?),
            None => Ok(()),
        }
    }

    /// Open an incremental session over the resident operands, with the
    /// caller's continuation state. Cheap: no operand touches disk.
    pub fn session_with_kv<'a>(
        &'a self,
        kv: &'a mut dyn KvState,
    ) -> Result<Vindex3Session<'a, B>, InferenceError> {
        self.ensure_current_lowerings()?;
        Vindex3Session::over_prepared(&self.plan, &self.operands, &self.backend, kv)
    }

    /// Batch-prefill `tokens` into the caller's provider over the
    /// resident operands, returning the last position's logits.
    pub fn prefill_into(
        &self,
        tokens: &[u32],
        kv: &mut dyn KvState,
    ) -> Result<Vec<f32>, InferenceError> {
        self.ensure_current_lowerings()?;
        let out = prefill_prepared(&self.plan, &self.operands, tokens, &self.backend, kv)?;
        out.logits.ok_or_else(headless_prefill_error)
    }

    /// [`Vindex3Runtime::select_continuation`] for the prepared model.
    pub fn select_continuation(
        &self,
        registry: &ContinuationRegistry,
        identity: &ContinuationIdentity,
        config: &ContinuationConfig,
    ) -> Result<SelectedContinuation, InferenceError> {
        select_for_plan(&self.plan, registry, identity, config)
    }

    /// The component's executable plan — the model-meaning authority.
    pub fn plan(&self) -> &ComponentOpPlan {
        &self.plan
    }

    /// The container's self-declared model name (`index.model`).
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// The model family the container declares.
    pub fn family(&self) -> &str {
        &self.family
    }

    /// The container's browse view, bound to this model's own plan and
    /// operand store — the same surface an unprepared runtime offers,
    /// so preparing a model does not cost it its queryability.
    pub fn knowledge_view(
        &self,
        tokenizer: &larql_vindex::tokenizers::Tokenizer,
    ) -> Result<larql_vindex::format::vindex3::knowledge::KnowledgeView, InferenceError> {
        Ok(
            larql_vindex::format::vindex3::knowledge::KnowledgeView::from_plan(
                &self.plan,
                &self.store,
                tokenizer,
            )?,
        )
    }

    /// The arithmetic backend these operands were lowered for.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The prepared operands themselves — slice, layer count, whether a
    /// head is present.
    pub fn operands(&self) -> &PreparedOperands {
        &self.operands
    }

    /// The base operands this image was prepared from. A distributed
    /// coordinator selects each remote slice's pins from them to derive
    /// the execution identity a shard must present (RESIDUAL-BUS-2 I3).
    pub fn store(&self) -> &OperandStore {
        &self.store
    }

    /// The lowering authority this model is held against, if it was
    /// opened through one.
    pub fn lowerings(&self) -> Option<&Arc<LoweringRegistry>> {
        self.lowerings.as_ref()
    }

    /// The same model, held against another lowering authority — the
    /// operand store's [`with_registry`](OperandStore::with_registry) for
    /// the other plane (LOWERING-PLUGIN-1, L4).
    ///
    /// Not checked here: re-pointing is not an execution, and the pins
    /// are judged in the one place that matters — before anything runs on
    /// them. A model re-pointed at an authority that no longer holds the
    /// provider its pins were made by refuses at its next use rather than
    /// executing a decision that authority never made.
    pub fn with_lowerings(mut self, lowerings: Arc<LoweringRegistry>) -> Self {
        self.lowerings = Some(lowerings);
        self
    }
}

/// Select a continuation provider against `plan`'s declared geometry.
fn select_for_plan(
    plan: &ComponentOpPlan,
    registry: &ContinuationRegistry,
    identity: &ContinuationIdentity,
    config: &ContinuationConfig,
) -> Result<SelectedContinuation, InferenceError> {
    let geometry = plan_continuation_geometry(plan)
        .map_err(|e| InferenceError::from(larql_vindex::VindexError::Parse(e)))?;
    registry
        .select(identity, config, &geometry)
        .map_err(|e| InferenceError::from(larql_vindex::VindexError::from(e)))
}

/// One streamed traversal: over a fresh provider from `continuation` when
/// the plan keeps state beyond softmax attention, stateless otherwise.
fn stream_over<B: PlanBackend>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    continuation: &SelectedContinuation,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), larql_vindex::VindexError>,
) -> Result<FinalOutput, InferenceError> {
    if !requires_continuation(plan) {
        return Ok(execute_prepared_streaming(
            plan, ops, tokens, backend, None, sink,
        )?);
    }
    Ok(execute_prepared_streaming_in(
        plan,
        ops,
        tokens,
        backend,
        None,
        sink,
        continuation.build(),
    )?)
}
