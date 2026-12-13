/// LQL Abstract Syntax Tree
///
/// Every LQL statement parses into one `Statement` variant.
/// The executor dispatches each variant to the appropriate backend.
mod attention;
mod capture;
mod residual;
mod site;
pub use attention::{
    EdgeEdit, EdgeRuleRef, EdgeSourceRef, EdgeThen, Edit, HeadRef, InferAnalysis, OutputEdit,
    Prompt, PromptSource, ResidualEdit, RowEdit, RowKind, Score, Watch, ZeroEdit,
};
pub use capture::{CaptureContinuation, CaptureLayers, CapturePositions, CaptureSite};
pub use residual::{CarrierSite, LayerSelection, ResidualSite};
pub use site::{SiteEdit, SiteExpr, SitePoint, SiteRef, SiteValue, SublayerName};

#[derive(Debug, Clone)]
pub enum Statement {
    // ── Lifecycle ──
    Extract {
        model: String,
        output: String,
        components: Option<Vec<Component>>,
        layers: Option<Range>,
        extract_level: ExtractLevel,
        /// `FORMAT VINDEX2 | VINDEX3` — which container generation to
        /// write. `None` = no preference; the executor resolves it
        /// through the vindex crate's single extraction-generation
        /// policy, never a parser- or surface-local default.
        format: Option<ExtractFormat>,
    },
    Compile {
        vindex: VindexRef,
        output: String,
        format: Option<OutputFormat>,
        target: CompileTarget,
        /// COMPILE INTO VINDEX only: how to resolve patches that touch the
        /// same (layer, feature) slot. None → default (LastWins).
        on_conflict: Option<CompileConflict>,
    },
    Diff {
        a: VindexRef,
        b: VindexRef,
        layer: Option<u32>,
        relation: Option<String>,
        limit: Option<u32>,
        into_patch: Option<String>,
        /// `DIFF … PHYSICAL` — subordinate segment-level report
        /// (VINDEX3): hashes and linked/rewritten status instead of
        /// the logical model-fact diff.
        physical: bool,
    },
    Use {
        target: UseTarget,
    },

    // ── Query ──
    Walk {
        prompt: String,
        top: Option<u32>,
        layers: Option<Range>,
        mode: Option<WalkMode>,
        compare: bool,
    },
    /// Full inference with attention — requires model weights.
    Infer {
        prompt: Prompt,
        top: Option<u32>,
        compare: bool,
        /// FR1/FR2 KnnStore router selection (`ROUTE VERIFY [FALLBACK] [TOPK n]`).
        /// `None` = inherit the env default (`KnnRouteMode::from_env`).
        route: Option<InferRoute>,
        /// `GENERATE n` — greedy autoregressive continuation through the
        /// bound runtime (VINDEX3 backends; LQL-1). `None` = classic
        /// single-step top-k prediction.
        generate: Option<u32>,
        /// `PROBE`, `WATCH` and `WITH` (VINDEX3): step the prompt through the decode session and report what
        /// they ask for. Empty = the classic statement.
        analysis: InferAnalysis,
    },
    Select {
        source: SelectSource,
        fields: Vec<Field>,
        conditions: Vec<Condition>,
        nearest: Option<NearestClause>,
        order: Option<OrderBy>,
        limit: Option<u32>,
    },
    Describe {
        entity: String,
        band: Option<LayerBand>,
        layer: Option<u32>,
        relations_only: bool,
        mode: DescribeMode,
    },
    Explain {
        prompt: String,
        mode: ExplainMode,
        layers: Option<Range>,
        band: Option<LayerBand>,
        verbose: bool,
        top: Option<u32>,
        relations_only: bool,
        with_attention: bool,
    },

    // ── Mutation ──
    Insert {
        entity: String,
        relation: String,
        target: String,
        layer: Option<u32>,
        confidence: Option<f32>,
        /// Per-layer down-vector multiplier for the install
        /// (`d_ref * alpha_mul`). Default 0.1 — matches the validated
        /// Python `install_compiled_slot` pipeline (exp 14). Larger
        /// values push the inserted fact harder but dilute neighbours;
        /// smaller values reduce neighbour degradation at the cost of
        /// new-fact confidence. Validated range ~0.05–0.30.
        /// Only used when `mode = Compose`.
        alpha: Option<f32>,
        /// Install mode. `Knn` (default) stores an independent residual
        /// key in the KnnStore — scales freely, no cross-fact interference.
        /// `Compose` uses `install_compiled_slot` to write gate/up/down
        /// overlays — features participate in the forward pass and can
        /// chain for multi-hop, but has a Hopfield-style cap at
        /// ~N=5-10 per layer under template-shared prompts.
        mode: InsertMode,
    },
    Delete {
        conditions: Vec<Condition>,
    },
    Update {
        set: Vec<Assignment>,
        conditions: Vec<Condition>,
    },
    /// `UPDATE WEIGHTS SET DELTA = <f> WHERE TENSOR = "<name>" AND ROW = <n>
    /// AND COL = <n> | COL IN (<n>, …)` — stage an edit of stored weights.
    ///
    /// Not a knowledge edit: it names real elements of one stored tensor.
    /// `delta` applies to the value stored in the bound container, rounded
    /// once to bfloat16, so staging twice never accumulates. Compiled by
    /// `COMPILE CURRENT INTO VINDEX` into a new container; see
    /// `larql_vindex::format::vindex3::weight_patch`.
    UpdateWeights {
        tensor: String,
        row: usize,
        cols: Vec<usize>,
        delta: f32,
    },
    /// `REMOVE DIRECTION "<operand file>" FROM "<tensor>" COLUMNS (<n>, …) SCALE <f> NUMERICS "<profile>"`:
    /// stage a structured `remove_direction` on a VINDEX3 container's stored weights, declared by its
    /// operand, columns, scale and numerical profile. Nothing is converted to a delta: the compile writes
    /// the exact BF16 results the profile defines. See `weight_patch::structured_op`.
    RemoveDirection {
        operand: String,
        tensor: String,
        columns: Vec<usize>,
        scale: f64,
        numerics: String,
    },
    Merge {
        source: String,
        target: Option<String>,
        conflict: Option<ConflictStrategy>,
    },
    /// Global rebalance pass — iterates every compose-mode installed
    /// fact in the session, INFERs its canonical, adjusts its
    /// down_vector up or down until its target probability lands in
    /// the `[floor, ceiling]` band. Fixed-point loop capped at
    /// `max_iters`. Used at end of batch install or before COMPILE
    /// to push compose retrieval past the per-INSERT greedy ceiling.
    ///
    /// `REBALANCE [UNTIL CONVERGED] [MAX <n>] [FLOOR <p>] [CEILING <p>]`
    Rebalance {
        max_iters: Option<u32>,
        floor: Option<f32>,
        ceiling: Option<f32>,
    },

    // ── Introspection ──
    ShowRelations {
        layer: Option<u32>,
        with_examples: bool,
        mode: DescribeMode,
    },
    ShowLayers {
        range: Option<Range>,
    },
    ShowFeatures {
        layer: u32,
        conditions: Vec<Condition>,
        limit: Option<u32>,
    },
    ShowEntities {
        layer: Option<u32>,
        limit: Option<u32>,
    },
    ShowModels,
    /// `SHOW COMPONENTS` (VINDEX3): the system graph's components, as
    /// the container declares them — never reconstructed from names.
    ShowComponents,
    /// `SHOW REPRESENTATIONS ["object"]` (VINDEX3): the physically
    /// present representation directory, optionally filtered to entries
    /// whose logical object matches the given substring.
    ShowRepresentations {
        object: Option<String>,
    },
    /// `SHOW TENSORS ["filter"]` (VINDEX3): every tensor of every
    /// representation, canonical and derived, by its qualified name
    /// `<representation>::<tensor>`, with its dtype and shape and whether
    /// its bare name finds it. The optional string keeps representations
    /// whose id or object contains it.
    ShowTensors {
        filter: Option<String>,
    },
    /// `EXPORT WEIGHT "<tensor>" [ROWS (<i>, …)] [COLUMNS (<j>, …)] TO "<file>.npy" [AS BITS]`
    /// (VINDEX3): write the stored values of one tensor, or the rows and
    /// columns selected in the order given, to a NumPy `.npy` file with a
    /// `<file>.npy.json` sidecar. Values are widened exactly to f32; `AS
    /// BITS` writes the stored element bits. It reads the container's stored
    /// bytes, never a staged or applied edit.
    ExportWeight {
        tensor: String,
        rows: Option<Vec<usize>>,
        columns: Option<Vec<usize>>,
        output: String,
        bits: bool,
    },
    /// `CAPTURE <site> [AT LAYER <n> | AT LAYERS (<n>, …)] FOR "<prompt>" [CONTINUE "<text>" | CONTINUE
    /// TOKENS (<id>, …) | GENERATE <n>] [POSITIONS …] TO "<file>.npy"` (VINDEX3): run the session's program
    /// over the prompt (and continuation), as `INFER` runs it, and write the values it computed at one site to a
    /// NumPy `.npy` file with a `<file>.npy.json` sidecar.
    Capture {
        site: CaptureSite,
        layers: Option<CaptureLayers>,
        prompt: String,
        continuation: Option<CaptureContinuation>,
        positions: CapturePositions,
        output: String,
    },
    /// `SHOW PROVENANCE ["object"]` (VINDEX3): hashes and lineage per
    /// directory entry — payload and segment digests, what an entry was
    /// compiled from, what model the container derives from.
    ShowProvenance {
        object: Option<String>,
    },
    /// `SHOW AUTHORITY` (VINDEX3): the container's own authority
    /// declaration and the profiles it declares by name.
    ShowAuthority,
    /// `VERIFY REPRESENTATION "<container>" USING CONTRACT "<id>" AGAINST
    /// "<source>"`: an external verifier's measurement of one container
    /// against a numerical contract. Read-only. LQL never evaluates the
    /// contract itself.
    VerifyRepresentation {
        container: String,
        contract: String,
        source: String,
    },
    /// `VERIFY OPERATOR "<tensor>" USING CONTRACT "<id>" IN WITNESS "<file>" AGAINST "<container>";`
    VerifyOperator {
        operator: String,
        contract: String,
        witness: String,
        container: String,
    },
    /// `ADD LOW RANK "<operand file>" TO "<tensor>" COLUMNS (<n>, …) NUMERICS "<profile>"`: stage a structured
    /// `add_low_rank_columns` (VLP numerics v2) on a VINDEX3 container's stored weights, declared by its
    /// operands `a` and `b` (in the file), its columns and its numerical profile. The compile writes the exact
    /// BF16 results the profile defines. See `weight_patch::low_rank_op`.
    AddLowRank {
        operands: String,
        tensor: String,
        columns: Vec<usize>,
        numerics: String,
    },
    /// `VERIFY PATCH "<patch.vlp>" USING CONTRACT "<id>" FROM "<base>" AGAINST "<container>";`:
    /// an external verifier recomputes what the patch declares of the base from its operands and
    /// compares it with the compiled container. Read-only. LQL never evaluates it.
    VerifyPatch {
        patch: String,
        contract: String,
        base: String,
        container: String,
    },
    /// `VERIFY LEDGER "<container>" USING CONTRACT "<id>" FROM "<base>";`: an external verifier recomputes
    /// what the compiled container's own weight-patch ledger declares of the base, from the ops the ledger
    /// records, and compares it with the container. No patch file is needed. Read-only. LQL never evaluates it.
    VerifyLedger {
        container: String,
        contract: String,
        base: String,
    },
    /// `DISCARD WEIGHT EDITS`: drop every stored-weight op staged directly in the session (`UPDATE WEIGHTS`,
    /// `REMOVE DIRECTION`, `ADD LOW RANK`), and the copies an open `BEGIN PATCH` recording holds. Ops carried by
    /// an applied patch are that patch's: `REMOVE PATCH` removes them. Nothing is written.
    DiscardWeightEdits,
    Stats {
        vindex: Option<String>,
    },
    ShowCompactStatus,
    /// `COMPACT INTO VINDEX "out"` (VINDEX3): semantics-preserving
    /// physical reorganisation — dead files dropped, referenced
    /// segments carried byte-identically. DIFF is its proof
    /// instrument: SemanticDiff(input, output) must be empty.
    CompactInto {
        output: String,
    },
    CompactMinor,
    CompactMajor {
        full: bool,
        lambda: Option<f32>,
    },

    // ── Patch ──
    BeginPatch {
        path: String,
    },
    SavePatch,
    ApplyPatch {
        path: String,
    },
    ShowPatches,
    RemovePatch {
        path: String,
    },

    // ── Trace ──
    /// Residual stream trace — decomposed forward pass.
    Trace {
        prompt: String,
        /// Token to track through the trace (the `FOR <token>` clause).
        answer: Option<String>,
        decompose: bool,
        layers: Option<Range>,
        positions: Option<TracePositionMode>,
        save: Option<String>,
    },

    // ── Attention ──
    /// `LET <name> = "<text>" | TOKENS (<id>, …) | TOKENS FROM "<file>"`: name a prompt for later statements.
    Let {
        name: String,
        source: PromptSource,
    },
    /// `SHOW PROMPTS`: the prompts `LET` named.
    ShowPrompts,
    /// `SHOW CAPTURES`: the cache-row captures the session holds.
    ShowCaptures,
    /// `ATTENTION <prompt> {HEAD <h> | HEADS (…)} [AT POSITION <n>] [TOP <n>] [WITH <edit>, …]`: where each
    /// head looks from one position.
    Attention {
        prompt: Prompt,
        heads: Vec<HeadRef>,
        position: Option<usize>,
        top: Option<u32>,
        edits: Vec<Edit>,
    },
    /// `INDUCTION <prompt> [TOP <n>]`: next-token probability on each pass of a repeated block, and every
    /// head's induction score.
    Induction {
        prompt: Prompt,
        top: Option<u32>,
    },
    /// `CAPTURE {VALUES | KEYS} FROM <prompt> AT … {HEAD … | HEADS (…)} AS <name>`: keep cached rows by name.
    CaptureRows {
        kind: RowKind,
        prompt: Prompt,
        positions: Vec<usize>,
        heads: Vec<HeadRef>,
        name: String,
    },
    /// `CAPTURE HEAD OUTPUT FROM <prompt> AT … {HEAD … | HEADS (…)} AS <name>`: keep query heads' mixed values
    /// (`ctx_h`) by name.
    CaptureHeadOutput {
        prompt: Prompt,
        positions: Vec<usize>,
        heads: Vec<HeadRef>,
        name: String,
    },
    /// `CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> AT POSITION <n> {LAYER <n> | LAYERS (…)} AS <name>`:
    /// keep the residual stream at a position as it leaves a site of each layer, by name.
    CaptureResidual {
        site: CarrierSite,
        prompt: Prompt,
        positions: Vec<usize>,
        layers: Vec<usize>,
        name: String,
    },
    /// `CAPTURE SITE <site>.<point> LAYER <n> FROM (<prompt>, …) MEAN AS <name>`: the point's mean over
    /// each prompt's positions, then over the prompts.
    CaptureSite {
        target: SiteRef,
        prompts: Vec<Prompt>,
        name: String,
    },
    /// `PREVIOUS TOKEN <prompt> [AT POSITION <n>] [TOP <n>]`: every head's previous-token score.
    PreviousToken {
        prompt: Prompt,
        position: Option<usize>,
        top: Option<u32>,
    },
    /// `COMPARE RESIDUAL <a>, <b> [AT POSITION <n> | AT POSITIONS (<p>, <q>)] [LAYERS …] [SITES (…)]`: one
    /// position's residual stream in two runs, site by site and layer by layer.
    CompareResidual {
        a: Prompt,
        b: Prompt,
        /// `(p, q)`: the position in `a` and in `b`; each prompt's last position when `None`.
        positions: Option<(usize, usize)>,
        layers: LayerSelection,
        /// `ResidualSite::DEFAULT` when empty.
        sites: Vec<ResidualSite>,
        /// The heads `attention.head_write` reads; every query head when empty.
        heads: Vec<HeadRef>,
    },
    /// `LENS <prompt> [AT POSITION <n>] [LAYERS …] [PROBE (…)] [TOP <k>]`: the logit lens after every layer
    /// at one position, through the model's own final norm and output head.
    Lens {
        prompt: Prompt,
        /// The prompt's last position when `None`.
        position: Option<usize>,
        layers: LayerSelection,
        probes: Vec<String>,
        top: Option<u32>,
    },
    /// `EXPORT CAPTURE <name> TO "<file>.json"`: the CLI's capture file of the capture's kind.
    ExportCapture {
        name: String,
        output: String,
    },
    /// `IMPORT CAPTURE <name> FROM "<file>.json"`.
    ImportCapture {
        name: String,
        input: String,
    },

    // ── Help ──
    /// `HELP;` prints every statement's syntax; `HELP <topic>;` prints one page of the help catalogue
    /// (`crate::help`). `topic` is the words after `HELP`, as written. Read-only, and it needs no backend.
    Help {
        topic: Option<String>,
    },

    // ── Pipe ──
    Pipe {
        left: Box<Statement>,
        right: Box<Statement>,
    },
}

impl Statement {
    /// The statement's verb, as a user typed it — what a capability
    /// refusal names. Exhaustive so a new variant cannot ship nameless.
    pub fn verb(&self) -> &'static str {
        match self {
            Statement::Extract { .. } => "EXTRACT",
            Statement::Compile { .. } => "COMPILE",
            Statement::Diff { .. } => "DIFF",
            Statement::Use { .. } => "USE",
            Statement::Walk { .. } => "WALK",
            Statement::Infer { .. } => "INFER",
            Statement::Select { .. } => "SELECT",
            Statement::Describe { .. } => "DESCRIBE",
            Statement::Explain { .. } => "EXPLAIN",
            Statement::Insert { .. } => "INSERT",
            Statement::Delete { .. } => "DELETE",
            Statement::Update { .. } => "UPDATE",
            Statement::UpdateWeights { .. } => "UPDATE WEIGHTS",
            Statement::RemoveDirection { .. } => "REMOVE DIRECTION",
            Statement::AddLowRank { .. } => "ADD LOW RANK",
            Statement::Merge { .. } => "MERGE",
            Statement::Rebalance { .. } => "REBALANCE",
            Statement::ShowRelations { .. } => "SHOW RELATIONS",
            Statement::ShowLayers { .. } => "SHOW LAYERS",
            Statement::ShowFeatures { .. } => "SHOW FEATURES",
            Statement::ShowEntities { .. } => "SHOW ENTITIES",
            Statement::ShowModels => "SHOW MODELS",
            Statement::ShowComponents => "SHOW COMPONENTS",
            Statement::ShowRepresentations { .. } => "SHOW REPRESENTATIONS",
            Statement::ShowTensors { .. } => "SHOW TENSORS",
            Statement::ExportWeight { .. } => "EXPORT WEIGHT",
            Statement::Capture { .. } => "CAPTURE",
            Statement::ShowProvenance { .. } => "SHOW PROVENANCE",
            Statement::ShowAuthority => "SHOW AUTHORITY",
            Statement::VerifyRepresentation { .. } => "VERIFY REPRESENTATION",
            Statement::VerifyOperator { .. } => "VERIFY OPERATOR",
            Statement::VerifyPatch { .. } => "VERIFY PATCH",
            Statement::VerifyLedger { .. } => "VERIFY LEDGER",
            Statement::DiscardWeightEdits => "DISCARD WEIGHT EDITS",
            Statement::Stats { .. } => "STATS",
            Statement::ShowCompactStatus => "SHOW COMPACT STATUS",
            Statement::CompactInto { .. } => "COMPACT INTO VINDEX",
            Statement::CompactMinor => "COMPACT MINOR",
            Statement::CompactMajor { .. } => "COMPACT MAJOR",
            Statement::BeginPatch { .. } => "BEGIN PATCH",
            Statement::SavePatch => "SAVE PATCH",
            Statement::ApplyPatch { .. } => "APPLY PATCH",
            Statement::ShowPatches => "SHOW PATCHES",
            Statement::RemovePatch { .. } => "REMOVE PATCH",
            Statement::Trace { .. } => "TRACE",
            Statement::Let { .. } => "LET",
            Statement::ShowPrompts => "SHOW PROMPTS",
            Statement::ShowCaptures => "SHOW CAPTURES",
            Statement::Attention { .. } => "ATTENTION",
            Statement::Induction { .. } => "INDUCTION",
            Statement::CaptureRows {
                kind: RowKind::Values,
                ..
            } => "CAPTURE VALUES",
            Statement::CaptureRows {
                kind: RowKind::Keys,
                ..
            } => "CAPTURE KEYS",
            Statement::CaptureHeadOutput { .. } => "CAPTURE HEAD OUTPUT",
            Statement::CaptureResidual { .. } => "CAPTURE RESIDUAL",
            Statement::CaptureSite { .. } => "CAPTURE SITE",
            Statement::PreviousToken { .. } => "PREVIOUS TOKEN",
            Statement::CompareResidual { .. } => "COMPARE RESIDUAL",
            Statement::Lens { .. } => "LENS",
            Statement::ExportCapture { .. } => "EXPORT CAPTURE",
            Statement::ImportCapture { .. } => "IMPORT CAPTURE",
            Statement::Help { .. } => "HELP",
            Statement::Pipe { .. } => "|> (pipe)",
        }
    }
}

#[derive(Debug, Clone)]
pub enum VindexRef {
    Path(String),
    Current,
}

#[derive(Debug, Clone)]
pub enum UseTarget {
    Vindex(String),
    Model { id: String, auto_extract: bool },
    Remote(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplainMode {
    /// EXPLAIN WALK — pure vindex gate KNN, no attention
    Walk,
    /// EXPLAIN INFER — full inference with feature trace
    Infer,
}

/// INFER `ROUTE` clause — selects the FR1/FR2 KnnStore router for this
/// statement. Presence implies the FR1 verified router (top-k + entity-in-prompt
/// verify + abstain); `fallback` adds the FR2 activation alias fallback.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InferRoute {
    /// `ROUTE VERIFY FALLBACK` → two-tier (verify then activation fallback).
    pub fallback: bool,
    /// `TOPK n` — candidate count the verifier considers (None = default 5).
    pub topk: Option<u32>,
    /// `EXIT` → retrieval-augmented early exit: when the verified router fires,
    /// short-circuit the forward at the resolved layer (skip the remaining
    /// layers + lm_head). Verified-only — ignored when `fallback` is set, since
    /// the FR2 fallback needs the full forward to stay parity-identical.
    pub exit: bool,
}

/// Display mode for DESCRIBE and SHOW RELATIONS output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DescribeMode {
    /// Full detail: relation labels, also-tokens, layer ranges, multi-layer hits.
    Verbose,
    /// Default. Compact: top edges only, primary layer, no also-tokens.
    #[default]
    Brief,
    /// No probe labels — pure model signal.
    Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerBand {
    /// L0-13: morphological, syntactic, code structure
    Syntax,
    /// L14-27: semantic/factual features (default for DESCRIBE)
    Knowledge,
    /// L28-33: formatting/output features
    Output,
    /// All layers: syntax + knowledge + output
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractLevel {
    /// Default: gate + embed + down_meta (~3 GB f16)
    Browse,
    /// + attention weights (~6 GB f16), enables INFER
    Inference,
    /// + up, norms, lm_head (~10 GB f16), enables COMPILE
    All,
}

/// `EXTRACT ... FORMAT <generation>` — an explicit container-generation
/// request. Absence means "no preference", which is NOT the same value:
/// the default lives in one policy site in the vindex crate, not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractFormat {
    Vindex2,
    Vindex3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompileTarget {
    /// COMPILE ... INTO MODEL — produce safetensors/gguf
    Model,
    /// COMPILE ... INTO VINDEX — bake patches into clean vindex
    Vindex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkMode {
    Hybrid,
    Pure,
    Dense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Safetensors,
    Gguf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InsertMode {
    /// Architecture B — residual key stored in KnnStore. Independent
    /// per-fact entry, no cross-fact interference, scales freely.
    /// Default: this is what you want for knowledge databases.
    #[default]
    Knn,
    /// FFN-overlay — gate/up/down installed via install_compiled_slot.
    /// Features participate in the forward pass and chain for multi-hop,
    /// but have a cap at ~N=5-10 per layer under template-shared prompts.
    /// Use for research demos and multi-hop composition.
    Compose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictStrategy {
    KeepSource,
    KeepTarget,
    HighestConfidence,
}

/// Conflict resolution for COMPILE INTO VINDEX when multiple patches touch
/// the same (layer, feature) slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompileConflict {
    /// Last patch in the apply order wins (default).
    LastWins,
    /// The patch with the highest confidence on that slot wins.
    HighestConfidence,
    /// Abort the compile if any slot has conflicting writes.
    Fail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Component {
    FfnGate,
    FfnDown,
    FfnUp,
    Embeddings,
    AttnOv,
    AttnQk,
}

#[derive(Debug, Clone)]
pub struct Range {
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectSource {
    Edges,
    Features,
    Entities,
}

#[derive(Debug, Clone)]
pub enum Field {
    Star,
    Named(String),
}

#[derive(Debug, Clone)]
pub struct Condition {
    pub field: String,
    pub op: CompareOp,
    pub value: Value,
}

#[derive(Debug, Clone)]
pub enum CompareOp {
    Eq,
    Neq,
    Gt,
    Lt,
    Gte,
    Lte,
    Like,
    In,
}

#[derive(Debug, Clone)]
pub enum Value {
    String(String),
    Number(f64),
    Integer(i64),
    List(Vec<Value>),
}

#[derive(Debug, Clone)]
pub struct NearestClause {
    pub entity: String,
    pub layer: u32,
}

#[derive(Debug, Clone)]
pub struct OrderBy {
    pub field: String,
    pub descending: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TracePositionMode {
    Last,
    All,
}

#[derive(Debug, Clone)]
pub struct Assignment {
    pub field: String,
    pub value: Value,
}
