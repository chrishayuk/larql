# LQL — Lazarus Query Language Specification

**Version:** 0.5  
**Date:** 2026-08-30 (0.4 first published 2026-04-11; §4's VINDEX3 backend content tracks the 3.0 Candidate spec)  
**Revised:** 2026-12-13 (language 0.5).

**Versioning.** The LQL language version is independent of the LARQL product version. A product release can ship without changing it. It changes when the statement surface changes. A minor version adds statements, clauses or result fields. Every script valid under the previous minor version parses and means the same thing under the next. An intentional change that refuses or reinterprets previously valid text needs a major version and a migration note. Correctness and security fixes are different. When a script used to produce a wrong result or an unsafe effect, a fix may refuse it, or make it produce the correct result, under any version. An example is a silently incorrect edit, which #907 now refuses. Such a fix is not a language change. Each one is listed in the release notes and named in the refusal message. 0.5 adds the attention, residual, site and edge statements (§3.11), `--json` records, and the FACT-ID-1 fact addressing for DELETE/UPDATE. It shipped in larql v0.6.0. Scripts valid under 0.4 still parse. Correctness fixes made since then are listed in the larql release notes, for example DELETE of a composed slot (#935) and the INSERT refusal for FFNs with biases (#907).  
**Status:** Draft  
**Implementation target:** `larql-lql` crate (Rust)  
**Companion:** `larql-knowledge` spec (data pipeline)

---

## 1. Design Principles

LQL is a query language for neural network weights treated as a graph database. It is not SQL. It is not SPARQL. It borrows from both but serves a different purpose: decompiling, inspecting, editing, and recompiling neural networks

**Principles:**

1. **Weights are rows.** Every W_gate row is a record. Every W_down column is a record. Every embedding vector is a record. The model IS the database.
2. **Two backends, one language.** LQL operates on either a `.vindex` (pre-extracted, fast) or directly on model weights via safetensors (live, no extraction needed). The vindex is preferred for production — sub-millisecond lookups from a pre-built index. Direct weight access is for exploration — point at any model, start querying immediately. Same statements, same results, different performance.
3. **Statements, not scripts.** Each LQL statement is self-contained. No variables that persist across statements, except the `USE` context and two kinds of name: prompts bound with `LET` and cached rows bound with `CAPTURE VALUES / KEYS … AS` (§2.8.1). A name stands for a value, never for a computation, and there is no control flow. Pipe results with `|>`.
4. **Three verbs for the demo.** The video needs exactly: `EXTRACT`, `DESCRIBE`, `INSERT`, `COMPILE`. Everything else is power-user.
5. **Rust-native.** The parser lives in `larql-lql`. No Python dependency. No runtime. One binary.
6. **Labels are external.** Relation labels come from the `larql-knowledge` project (probes, Wikidata triples, WordNet, AST pairs). The engine reads label files. It does not contain ingestion or probing code.

---

## 2. Statement Categories

### 2.1 Model Lifecycle

| Statement | Purpose |
|---|---|
| `EXTRACT` | Decompile model weights → vindex |
| `COMPILE` | Recompile vindex → model weights |
| `DIFF` | Compare two vindexes |
| `USE` | Set active vindex / model context |

### 2.2 Knowledge Browser (pure vindex, no model needed)

| Statement | Purpose |
|---|---|
| `WALK` | Feature scan — what gate features fire for a token's embedding |
| `SELECT` | Query edges by entity, relation, layer |
| `DESCRIBE` | Show all knowledge for an entity, grouped by layer band |
| `EXPLAIN WALK` | Feature trace without attention (pure vindex) |

### 2.3 Inference (requires model weights in vindex)

| Statement | Purpose |
|---|---|
| `INFER` | Full forward pass with attention — actual next-token prediction |
| `EXPLAIN INFER` | Full inference with per-layer feature trace |

### 2.4 Knowledge Mutation

| Statement | Purpose |
|---|---|
| `INSERT` | Add an edge (mode `KNN` default, `COMPOSE` FFN-overlay) |
| `DELETE` | Remove edge(s) from the vindex |
| `UPDATE` | Modify existing edge(s) |
| `MERGE` | Merge edges from another vindex |
| `REBALANCE` | Global fixed-point rebalance over compose installs |
| `COMPACT MINOR` | Promote L0 KNN facts to L1 keyed compose installs, recorded and atomic |
| `COMPACT MAJOR` | Refused: a MEMIT cycle has no ledger representation (Gate B, B6) |

### 2.5 Patches

| Statement | Purpose |
|---|---|
| `BEGIN PATCH` | Start recording edits into a patch file |
| `SAVE PATCH` | Save and close the current patch |
| `APPLY PATCH` | Apply a patch to the current vindex (stacks) |
| `REMOVE PATCH` | Remove a patch from the stack |
| `SHOW PATCHES` | List active patches |
| `DIFF ... INTO PATCH` | Extract diff between two vindexes as a patch |
| `COMPILE ... INTO VINDEX` | Bake patches into a new clean vindex |

### 2.6 Schema Introspection

| Statement | Purpose |
|---|---|
| `SHOW RELATIONS` | List discovered relation types |
| `SHOW LAYERS` | Layer-by-layer summary |
| `SHOW FEATURES` | Feature details at a layer |
| `SHOW ENTITIES` | Distinct named entities across the loaded layers |
| `SHOW MODELS` | List available vindexes |
| `SHOW PATCHES` | List active patches (see §2.5) |
| `SHOW COMPACT STATUS` | Storage-engine status (L0/L1/L2 tiers, epoch) |
| `STATS` | Counts, coverage, size |

### 2.7 Residual Stream Trace (requires model weights in vindex)

| Statement | Purpose |
|---|---|
| `TRACE` | Capture residual stream decomposition for a prompt |
| `TRACE ... FOR <token>` | Track a specific target token's rank/contribution per layer |
| `TRACE ... DECOMPOSE` | Show attention vs FFN delta per layer |
| `TRACE ... SAVE <path>` | Write trace to a file |

> Planned (not yet implemented): `TRACE ... DIFF`, boundary stores, tiered
> context stores. See §11.

### 2.8 Stored-weight edits and verification (VINDEX3)

| Statement | Purpose |
|---|---|
| `UPDATE WEIGHTS` | Stage a delta on named elements of one stored matrix (§3.5.1) |
| `REMOVE DIRECTION` | Stage the removal of a direction from chosen columns (§3.5.2) |
| `ADD LOW RANK` | Stage a low-rank update of chosen columns (§3.5.3) |
| `DISCARD WEIGHT EDITS` | Drop the stored-weight ops staged in the session (§3.5.4) |
| `VERIFY REPRESENTATION / OPERATOR / PATCH / LEDGER` | Ask an external verifier about a container (§3.9) |
| `SHOW TENSORS ["<filter>"]` | List every tensor of every representation by its qualified name `<representation>::<tensor>`, with dtype, shape and whether its bare name is ambiguous |
| `CAPTURE <site> [AT LAYER <n> \| AT LAYERS (…)] FOR "<prompt>" [CONTINUE "<text>" \| CONTINUE TOKENS (…) \| GENERATE <n>] [POSITIONS PROMPT_END \| REPLY \| ALL \| LAST \| (…)] TO "<file>.npy"` | Run the session's program over the prompt (encoded as INFER encodes it) and continuation, and write the f32 values the executor computed at one site (`residual`, `post_attention`, `ffn.input`, `ffn.down_input`, `ffn.down_output`, `final`, `logits`) to `.npy`, `[positions, width]` or `[layers, positions, width]`; a `<file>.npy.json` sidecar (`larql-capture/v1`) records the sequence's token ids, positions, `executes` (stored/patched), the patches in effect with their digests, the execution path and the file's SHA-256. Logits at the last position equal INFER's bit for bit; computes with pending stored-weight ops or is refused, as INFER; never overwrites |
| `EXPORT WEIGHT "<tensor>" [ROWS (…)] [COLUMNS (…)] TO "<file>.npy" [AS BITS]` | Write one stored tensor (or the rows and columns given, in order) to NumPy `.npy` 1.0: exact f32 values, or the stored bits with `AS BITS`; a `<file>.npy.json` sidecar records the container's `index_sha256`, the representation, dtypes, shapes, selection and the file's SHA-256. Reads the stored bytes, never a staged or applied edit; never overwrites |

### 2.8.1 Attention heads and cached-row interventions (VINDEX3)

Design and semantics: [attention-statements.md](attention-statements.md),
[residual-statements.md](residual-statements.md) and [site-interventions.md](site-interventions.md); the grammar is §3.11.
The statements that run the model need a bound VINDEX3 container and are refused on a VINDEX2 vindex and on a
`USE REMOTE` session. `LET`, `SHOW PROMPTS`, `SHOW CAPTURES` and `EXPORT` / `IMPORT CAPTURE` need no model; on a
remote session `LET` and `SHOW PROMPTS` run locally and a named text prompt is sent as its text. `PUBLIC_EXPLORER`
refuses every statement in this table (§4.5). A `<prompt>` is `"<text>"` (encoded as
INFER encodes it), `TOKENS (<id>, ...)`, or a name bound with `LET`. A head is `L<layer>H<head>`: a query head for
`ATTENTION`, `INDUCTION` and `WATCH`, a KV head for `VALUES` and `KEYS`.

| Statement | Purpose |
|---|---|
| `LET <name> = "<text>" \| TOKENS (<id>, ...) \| TOKENS FROM "<file>"` | Name a prompt for the session; kept across `USE` |
| `SHOW PROMPTS` / `SHOW CAPTURES` | The prompts and captures the session holds by name |
| `ATTENTION <prompt> HEAD <head> \| HEADS (…) [AT POSITION <n>] [TOP <k>] [WITH <edit>, ...]` | Where each head looks from a position (default the last): its weights over the positions it can read, largest first |
| `INDUCTION <prompt> [TOP <k>]` | On a prompt ending in a block written twice: p(next token) at chance, the first time through and the second, and every head's induction score (attention from each repeated token to the token after its first occurrence) |
| `CAPTURE VALUES \| KEYS FROM <prompt> AT POSITION <n> \| AT POSITIONS (…) HEAD <head> \| HEADS (…) AS <name>` | Run the prompt and hold the cached V (or K) rows of those KV heads at those positions under a name, each with its SHA-256 |
| `CAPTURE HEAD OUTPUT FROM <prompt> AT POSITION <n> \| AT POSITIONS (…) HEAD <head> \| HEADS (…) AS <name>` | Run the prompt and hold those query heads' mixed values (`ctx_h`, before `o_proj`) at those positions under a name, each with its SHA-256 ([residual-statements.md](residual-statements.md)) |
| `CAPTURE RESIDUAL \| POST_ATTENTION FROM <prompt> AT POSITION <n> \| AT POSITIONS (…) LAYER <n> \| LAYERS (…) AS <name>` | Run the prompt and hold the residual stream at those positions as it leaves each layer (or its attention) under a name, each with its SHA-256; `EXPORT CAPTURE` writes `observe --capture-out`'s file |
| `PREVIOUS TOKEN <prompt> [AT POSITION <n>] [TOP <k>]` | Every head's previous-token score: the mean attention from each position d ≥ 2 to d − 1, or the weight from n to n − 1 |
| `COMPARE RESIDUAL <a>, <b> [AT POSITION <n> \| AT POSITIONS (<p>, <q>)] [LAYERS ALL \| LAYERS (…)] [SITES (…)] [HEAD <h> \| HEADS (…)]` | One position's residual stream in two runs: cosine, both norms and the norm of the difference at `embedding`, `post_attention`, `residual`, `attention.write`, `attention.head_write` (one row per query head) and `ffn.write`, layer by layer; warns when p ≠ q |
| `CAPTURE SITE <site>.<point> LAYER <n> FROM (<prompt>, …) MEAN AS <name>` | Run each prompt and hold the mean of a sublayer's `input` or `write` (each prompt's positions averaged, then the prompts), with its SHA-256, for `WITH SITE … USING` ([site-interventions.md](site-interventions.md)) |
| `LENS <prompt> [AT POSITION <n>] [LAYERS ALL \| LAYERS (…)] [PROBE (…)] [TOP <k>]` | The logit lens at one position after each layer, through the model's own final norm and output head: top tokens, and each probe's probability and rank ([residual-statements.md](residual-statements.md)) |
| `EXPORT CAPTURE <name> TO "<file>.json"` / `IMPORT CAPTURE <name> FROM "<file>.json"` | Write or read the capture file `larql vindex3 observe` writes for the capture's kind (`--capture-values-out`, `--capture-keys-out`, `--capture-heads-out`, `--capture-out`) and `--intervene` reads; import checks every vector's hash; export never overwrites |
| `INFER <prompt> [TOP <k>] [GENERATE <n>] [PROBE ("<token>", ...) \| PROBE TOKENS (<id>, ...)] [WATCH <head> \| WATCH (<head>, ...) [TOP <k>] [SOURCE <n>]] [SCORE [TARGETS (<id>, ...)]] [WITH <edit>, ...]` | INFER stepped token by token through the program, as `vindex3 observe` steps it: the predictions, each probe's probability, where each watched head looks from the last position (or, with `SOURCE <n>`, each head's weight on position n), the greedy continuation, and with `SCORE` the mean log p in bits of each position's next token (or of `TARGETS`). The edits are `VALUES` / `KEYS` (cached rows), `OUTPUT` / `ZERO` / `EDGE` (one head's `ctx_h`), `RESIDUAL` (the stream leaving a layer) and `SITE` (a sublayer's input or write); full grammar and semantics in §3.11 |

### 2.9 Help

| Statement | Purpose |
|---|---|
| `HELP` | Every statement's syntax, grouped in the order an editing loop uses them |
| `HELP <topic>` | One page: a statement, a group of statements, or the process model (§3.10) |

---

## 3. Grammar

### 3.1 Notation

```
UPPERCASE  = keyword (case-insensitive in parser)
<name>     = required parameter
[name]     = optional parameter
{a | b}    = choice
...        = repeatable
```

### 3.2 Model Lifecycle Statements

```
EXTRACT MODEL <model_id> INTO <vindex_path>
    [WITH {INFERENCE | ALL}]

-- Decompile a HuggingFace model (or local path) into a vindex.
-- 
-- Default (no WITH clause): builds the browse-only vindex.
--   Extracts: gate_vectors, embeddings, down_meta, labels
--   Enables: WALK, DESCRIBE, SELECT, EXPLAIN WALK
--   Size: ~3 GB (f16)
--
-- WITH INFERENCE: adds attention weights for INFER.
--   Adds: attn_weights (Q, K, V, O per layer)
--   Enables: + INFER, EXPLAIN INFER
--   Size: ~6 GB (f16)
--
-- WITH ALL: adds all weights for COMPILE.
--   Adds: + up_weights, norms, lm_head
--   Enables: + COMPILE
--   Size: ~10 GB (f16)
--
-- The grammar also takes COMPONENTS <component_list> and LAYERS <range>.
-- No extraction makes a partial vindex, so both are refused by name.
-- No data is duplicated — gate_vectors IS W_gate, embeddings IS W_embed.

EXTRACT MODEL "google/gemma-3-4b-it"
    INTO "gemma3-4b.vindex";
-- Browse-only: ~3 GB

EXTRACT MODEL "google/gemma-3-4b-it"
    INTO "gemma3-4b.vindex"
    WITH INFERENCE;
-- Browse + inference: ~6 GB

EXTRACT MODEL "google/gemma-3-4b-it"
    INTO "gemma3-4b.vindex"
    WITH ALL;
-- Full: ~10 GB, supports COMPILE
```

```
COMPILE {<vindex_path> | CURRENT} INTO MODEL <output_path>
    [FORMAT {safetensors | gguf}]

-- Recompile a vindex back to model weights.
-- Round-trip: EXTRACT then COMPILE should produce identical weights.
--
-- INSERT/DELETE/UPDATE mutations applied to the vindex are baked into
-- the canonical down_weights.bin (column-rewrite at the inserted slots),
-- so the exported safetensors / gguf file already contains the
-- constellation in the standard down_proj tensors. No special loader
-- support is needed — load the output in HuggingFace Transformers, GGUF
-- runtimes, etc. and the inserted facts fire through the standard FFN.

COMPILE CURRENT
    INTO MODEL "gemma3-4b-edited/"
    FORMAT safetensors;
```

```
DIFF <vindex_a> {<vindex_b> | CURRENT}
    [LAYER <n>]
    [RELATION <type>]
    [LIMIT <n>]

-- Show edges that differ between two vindexes.
-- On VINDEX2 a slot differs by its record (token, token id or score), by
-- the vectors a session INSERTed there, or by deletion, and KNN facts are
-- compared too. The weights stored in the two directories are not compared,
-- and the reply says so.
-- RELATION keeps the slots either side labels with that relation (ignoring
-- case) and the KNN facts that state it. It is refused when neither side
-- carries relation labels.

DIFF "gemma3-4b.vindex" CURRENT;

DIFF "gemma3-4b.vindex" "gemma3-4b-edited.vindex"
    RELATION "capital"
    LIMIT 20;
```

```
USE <vindex_path>;
USE MODEL <model_id>;
USE REMOTE <url>;

-- Set the active backend for subsequent statements.
-- USE with a .vindex path: fast, pre-extracted, all statements available.
-- USE MODEL: live weight access, reads safetensors directly. Slower but
--   zero setup — point at any model, start querying immediately.
-- USE REMOTE: HTTP client to a `larql serve` instance. DESCRIBE, WALK,
--   INFER, EXPLAIN, SELECT ... FROM EDGES, STATS, SHOW RELATIONS, INSERT,
--   DELETE, UPDATE and the patch statements are forwarded over the wire;
--   any other statement, and any clause the server's API has no field for,
--   is refused by name before anything is sent (see §3.8). Every request
--   carries this client's session id (`x-session-id`, minted at USE REMOTE). Mutations
--   (INSERT/DELETE/UPDATE) and APPLY/SHOW/REMOVE PATCH act on this
--   session's patch overlay on the server, never on the model other
--   clients share, and the vindex files are not modified. Reads send the
--   same header so the server can answer them against that overlay.
--   Patches the session sends declare the served model (the `model` of
--   /v1/stats) as their `base_model`; if the server names no model,
--   DELETE, UPDATE and APPLY PATCH are refused before anything is sent.
-- USE MODEL ... AUTO_EXTRACT parses and is refused: nothing extracts on
--   first use. Run EXTRACT MODEL, which binds what it builds.
-- A knn_store.bin that cannot be read is an error, and the session keeps the
--   binding it had: without the store, INFER would lose its stored facts.
--
-- Mutation (INSERT/DELETE/UPDATE) and COMPILE require a vindex.
-- INFER requires model weights (either via --include-weights or USE MODEL).

USE "gemma3-4b.vindex";

USE MODEL "google/gemma-3-4b-it";

USE REMOTE "https://models.example.com/larql";
```

**What a VINDEX3 binding executes from.** A session binds a VINDEX3 container under a **representation
source**, and `USE` states it in its reply (`Execution: representation source …`):

| Source | What `INFER` computes with |
|---|---|
| `stored` (default) | The container's stored weights, and for a tensor a pending stored-weight edit covers, the edited bytes (§3.5.1). Nothing is manufactured at load |
| `auto` | Stored weights, except that the CPU loader may quantise at load any matrix whose stored image does not fit the host's cache. Faster on large models; **not the stored arithmetic**, and which matrices are affected depends on the host |
| `transient` | Representations quantised at load, ignoring any compiled pack |

The default is `stored`, the same as `larql vindex3 exec --backend production` and the CPU server, so that
`INFER` in a session computes with the weights the session's edits and `VERIFY` statements are about. There is
no LQL statement for the source: the embedding program sets it (`Session::set_representation_source`) and
`larql lql` takes `--representation-source` or `LARQL_LQL_REPRESENTATION_SOURCE`. It applies to a later `USE`;
a container already bound keeps the source it was bound under. `Session::runtime_quantised_tensors` names the
tensors a binding has quantised at load: the effective representation, as distinct from the one asked for.

**Compatibility.** Sessions used to bind under `auto`. On a model with matrices larger than the host's cache
(every `down_proj` of Gemma 3 4B on a 16 MiB L2), `INFER` under the new default is slower and its logits differ
from what the same session printed before. Neither output is claimed to match the other. `auto` remains
available as an explicit choice.

**Keeping weights between statements.** By default every execution on a VINDEX3 container prepares the model's
weights and drops them afterwards. `larql lql --resident-memory <BYTES>`, `LARQL_LQL_RESIDENT_MEMORY` (for the
REPL too), or `Session::set_resident_memory` lets a container bound by a later `USE` keep one prepared image, in
at most that many bytes.

- Results are the same either way. Before each execution the session works out what preparing now would give:
  the model, the edits in effect and their order, the representation chosen for each tensor, and the arithmetic
  settings. It uses the kept image only if that is what the image holds. No statement has to clear it.
- A model that does not fit the memory allowed is refused when first executed. It is never run in a cheaper
  representation to make it fit.
- One image is kept. Changing the edits in effect drops it and prepares another, so alternating between two sets
  of edits gains nothing. Undoing an edit prepares again too.
- The limit covers prepared images, including one an unfinished execution still holds. It does not cover the
  memory an execution uses itself, such as its K/V rows.
- The container must not be modified on disk while a session has it bound. This holds without residency too.

### 3.3 Knowledge Browser Statements

```
WALK <prompt>
    [TOP <n>]
    [LAYERS {<range> | ALL}]
    [MODE {hybrid | pure | dense}]
    [COMPARE]

-- Feature scan: what gate features fire for the last token's embedding.
-- This is a knowledge browser operation, NOT inference.
-- No attention is used. The query is the raw token embedding.
-- Returns per-layer top features with relation labels and gate scores.
-- One walk exists, the sparse gate KNN: MODE PURE names it, and MODE HYBRID
-- and MODE DENSE are refused.

WALK "France" TOP 10;

WALK "The capital of France is"
    TOP 10
    LAYERS 24-33;
```

```
DESCRIBE <entity>
    [{ALL LAYERS | SYNTAX | KNOWLEDGE | OUTPUT}]
    [AT LAYER <n>]
    [RELATIONS ONLY]
    [{VERBOSE | BRIEF | RAW}]

-- Show all knowledge for an entity. Groups by layer band:
--   SYNTAX:     morphological, syntactic, code structure features
--   KNOWLEDGE:  semantic/factual features (default view)
--   OUTPUT:     formatting/output features
--   ALL LAYERS: show all three bands
--
-- Display modes:
--   BRIEF (default): compact view — top edges only, primary layer, no also-tokens.
--   VERBOSE: relation labels in [brackets], also-tokens,
--            layer ranges, multi-layer hit counts.
--            Labelled features show [relation], unlabelled show [—].
--   RAW:     no probe/cluster labels — pure model signal with also-tokens.
--
-- Layer band boundaries are model-specific, stored in index.json:
--   Gemma 3 4B:  syntax=0-13, knowledge=14-27, output=28-33
--   Llama 3 8B:  syntax=0-15, knowledge=16-28, output=29-31
--   (boundaries discoverable via SHOW LAYERS)
--
-- Labels come from multiple sources (highest priority first):
--   1. Probe-confirmed (model inference verified this feature)
--   2. Wikidata output matching (L14-27 only)
--   3. WordNet output matching (L0-13 only)
--   4. AST output matching (L0-13 only)
--   5. Entity pattern detection (country, language, month, number)
--   6. Morphological detection (short suffixes/prefixes)
--   7. TF-IDF top tokens (fallback)
--
-- Each edge shows: relation label, target token, gate score,
-- layer range, occurrence count, and "also:" variant tokens.

DESCRIBE "France";
-- Brief by default: compact, top edges, primary layer only

DESCRIBE "France" VERBOSE;
-- Full detail: relation labels, also-tokens, layer ranges

DESCRIBE "France" RAW;
-- No labels — pure model signal

DESCRIBE "France" ALL LAYERS;
-- Shows syntax (L0-13) + knowledge (L14-27) + output (L28-33)

DESCRIBE "def" SYNTAX;
-- Shows L0-13 features only — code/linguistic structure

DESCRIBE "France" KNOWLEDGE;
-- Explicit: same as default

DESCRIBE "France" OUTPUT;
-- Shows L28-33 only — output formatting features

DESCRIBE "Mozart" AT LAYER 26;
-- Single layer

DESCRIBE "France" RELATIONS ONLY;
-- Only show edges with a confirmed relation label (probe or matched)
```

```
SELECT [<fields>]
    FROM EDGES
    [NEAREST TO <entity> AT LAYER <n>]
    [WHERE <conditions>]
    [ORDER BY <field> {ASC | DESC}]
    [LIMIT <n>]

-- Query edges in the vindex.
-- Fields: * or a list of layer, feature, target (or token), also, relation,
-- score (or confidence), and entity. A slot stores its target token and no
-- entity, so that column shows the entity the statement names, or "-". Any
-- other field is refused. (Output columns; what WHERE may constrain is listed under
-- "Operators".)
-- ORDER BY takes score (or confidence) and layer; any other key is refused,
-- and so is ORDER BY with NEAREST TO, FROM FEATURES or FROM ENTITIES.
--
-- WHERE relation = "<word>" matches the stored relation label (substring, in
-- either direction, ignoring case). If that finds nothing, FR3 synonym resolution kicks in: the relation word
-- is resolved to a known relation BY MEANING (a trained residual probe — "seat"
-- → capital, "money" → currency) and the query re-runs against the canonical
-- relation, printing a note. Needs a vindex with model weights + relation
-- labels; otherwise exact-only (no change). One-time probe build is cached.

SELECT entity, relation, target, confidence
    FROM EDGES
    WHERE entity = "France"
    ORDER BY confidence DESC
    LIMIT 10;

-- Synonym-robust relation filter (FR3): "seat" resolves to "capital".
SELECT * FROM EDGES WHERE relation = "seat" LIMIT 5;

SELECT entity, target
    FROM EDGES
    WHERE relation = "capital"
    AND confidence > 0.5;

SELECT *
    FROM EDGES
    WHERE layer = 27
    AND feature = 9515;

SELECT entity, target, score
    FROM EDGES
    NEAREST TO "Mozart"
    AT LAYER 26
    LIMIT 20;
```

```
EXPLAIN WALK <prompt>
    [LAYERS <range>]
    [{ALL LAYERS | SYNTAX | KNOWLEDGE | OUTPUT}]
    [VERBOSE]
    [TOP <n>]
    [RELATIONS ONLY]

-- Show the per-layer feature trace from a pure vindex walk.
-- No attention. Each layer shows top-K features that fire,
-- with relation labels, gate scores, and output tokens.
-- TOP is features per layer (default 5, or 10 with VERBOSE). RELATIONS ONLY
-- keeps features with a relation label. WITH ATTENTION is refused: a walk
-- runs no attention.

EXPLAIN WALK "The capital of France is";

EXPLAIN WALK "The capital of France is"
    LAYERS 24-33 TOP 3 VERBOSE;
```

### 3.4 Inference Statements

```
INFER <prompt>
    [ROUTE VERIFY [FALLBACK] [TOPK <n>] [EXIT]]
    [TOP <n>]
    [GENERATE <n>]
    [COMPARE]

-- Full forward pass with attention. Requires attention weights.
-- Vindex must be built with WITH INFERENCE or WITH ALL.
-- Or use USE MODEL for live weight access.
-- Uses walk FFN (gate KNN from vindex) as the FFN backend,
-- but runs real attention for token routing.
-- COMPARE: also run dense inference and show both (refused on a VINDEX3
--   container).
--
-- On a VINDEX3 container ROUTE VERIFY [FALLBACK] [TOPK n] is served, and EXIT
-- and ROUTE with GENERATE are refused. Live weights and a remote backend
-- refuse ROUTE. GENERATE, the stepped forms (§3.11) and `--json` do not
-- consult the KNN store: when the session holds KNN facts, the reply says
-- they were not applied.
--
-- ROUTE selects the KnnStore router (FR1/FR2) for INSERT … MODE KNN facts.
-- Default (no clause): legacy top-1 + fixed 0.75 cosine gate — fires on
--   near-rank-1 collisions and can inject a confident-wrong fact.
-- ROUTE VERIFY (FR1): top-k candidates + a verifier that only overrides with a
--   fact whose entity the PROMPT names, else abstains. Fixes confident-wrong.
--   TOPK <n> sets the candidate count (default 5).
-- ROUTE VERIFY FALLBACK (FR2): adds an activation alias fallback — if no
--   candidate's entity is named (alias/paraphrase, e.g. "Persia"→Iran), route
--   by the top-1 activation key. Recovers aliases exact-string can't, at a
--   fuzzy ~0.7-0.9 rate. WARNING: the fallback has no entity-name guard, so on
--   an open query about a NON-stored entity it confident-wrongs like the legacy
--   gate (measured 0/20 distractor-safe vs VERIFY's 20/20). Use FALLBACK only
--   for queries known to be aliases of stored entities; VERIFY is the safe
--   open default.
-- ROUTE VERIFY EXIT: retrieval-augmented EARLY EXIT. When the verified router
--   fires, the forward short-circuits at the resolved layer (~0.7 depth) — the
--   stored target is emitted and the remaining layers + lm_head are SKIPPED.
--   Parity-exact (the emitted token is byte-identical to the full forward) and
--   ~1.4× faster on fact-lookup answer tokens. Verified-only: EXIT is ignored
--   when FALLBACK is set (the FR2 fallback needs the full forward to stay
--   parity-identical). On a verify-miss the forward completes normally.
-- (The LARQL_KNN_VERIFY / LARQL_KNN_FALLBACK / LARQL_KNN_TOPK / LARQL_KNN_MIN_COS
--  env vars set the default when no ROUTE clause is present;
--  LARQL_KNN_EARLY_EXIT turns on EXIT for the env-default verified path.)

INFER "The capital of France is" TOP 5;

INFER "The capital of France is" TOP 5 COMPARE;

INFER "The capital of Atlantis is" ROUTE VERIFY TOP 3;

INFER "The capital of Persia is" ROUTE VERIFY FALLBACK TOPK 8 TOP 3;

-- Early-exit: emit the stored target the moment the verified hit fires.
INFER "The capital of Atlantis is" ROUTE VERIFY EXIT TOP 3;

-- GENERATE <n>: greedy autoregressive continuation of up to <n> tokens
--   through the bound runtime, stopping before a stop token the container
--   declares (generation_config.json, tokenizer_config.json). A container
--   that declares none runs to <n>, and the reply says so. Currently VINDEX3 bindings only (the
--   proven seam: batch prefill -> caller-owned KV state -> resumed
--   decode); other backends refuse with a clear message. Output is
--   the generated ids, the detokenised text, and timings.
INFER "The capital of France is" GENERATE 16;
```

On a VINDEX3 container `<prompt>` may also be `TOKENS (<id>, ...)` or a name bound with `LET`, and INFER takes
the analysis clauses `PROBE`, `WATCH`, `SCORE` and `WITH <edit>, ...` (§3.11). With any of them, or a token or
named prompt, INFER steps the prompt through the decode session instead of the plain forward pass.

```
EXPLAIN INFER <prompt>
    [LAYERS <range>]
    [VERBOSE]
    [TOP <n>]
    [WITH ATTENTION]

-- Full inference with per-layer feature trace.
-- Shows which features fire WITH attention context.
-- Requires model weights.
--
-- WITH ATTENTION: also print per-layer attention head attributions
--                 alongside the feature trace.
-- VERBOSE lists 10 features per layer unless TOP says otherwise.
-- On a VINDEX3 container (static plan) and on live weights there is no
-- per-feature trace, so LAYERS, a band, VERBOSE, RELATIONS ONLY and WITH
-- ATTENTION are refused.

EXPLAIN INFER "The capital of France is" TOP 5;

EXPLAIN INFER "The capital of France is" TOP 5 WITH ATTENTION;
```

### 3.5 Knowledge Mutation Statements

```
INSERT INTO EDGES
    (entity, relation, target)
    VALUES (<entity>, <relation>, <target>)
    [AT LAYER <n>]
    [CONFIDENCE <float>]
    [ALPHA <float>]
    [MODE {KNN | COMPOSE}]

-- Add an edge to the vindex.
-- The relation should be one of the known types (from probe/cluster labels).
--
-- INSERT has two install modes. Default: KNN.
--
-- MODE KNN (default) — Architecture B retrieval override:
--   Captures the model's residual at the install layer (or the entity
--   embedding if no weights are available) and stores it as a key in
--   the per-layer KnnStore alongside the target token. INFER overrides
--   the model's top-1 when a stored key matches the inference residual
--   at cos > 0.75. Scales freely (validated at 25K edges, 87 edges/s,
--   100% same-prompt retrieval) — independent entries, no cross-fact
--   interference. Doesn't participate in the forward pass.
--
-- MODE COMPOSE — FFN-overlay install:
--   Writes a single-layer slot via the install_compiled_slot pipeline
--   (gate_scale=30, up = gate_dir × u_ref, down = target_embed_unit ×
--   d_ref × alpha). Features participate in the forward pass and can
--   chain for multi-hop. Has a Hopfield-style cap at ~5–10 facts per
--   layer under template-shared prompts — run REBALANCE after a batch
--   install to fixed-point the down magnitudes. Validated 10/10
--   retrieval, 0/4 regression bleed on Gemma 3 4B (exp 14).
--   Refused, before anything is captured or staged, on a layer whose
--   dense FFN declares an up or down bias (GPT-1, GPT-2, GPT-Neo, GPT-NeoX, OPT, BLOOM, GPT-J) or has no
--   gate: a slot edit rewrites the gate/up rows and the down column but
--   not the bias, so the feature would fire with the replaced slot's
--   bias, and on an ungated FFN the gate and up rows land on one matrix.
--   The refusal leaves the session unchanged and opens no recording.
--   APPLY PATCH refuses a patch whose INSERT/UPDATE ops carry vectors
--   for such a layer, whole (#907). MODE KNN is unaffected.
--
-- AT LAYER N: pins the install to a single layer. Default:
--   `knowledge.hi − 1` (L26 on Gemma 4B). Single-layer only —
--   earlier drafts used an 8-layer span but the install_compiled_slot
--   (×30 gate) math makes multi-layer spans hijack unrelated prompts.
-- CONFIDENCE: stored on the inserted features (default: 0.9 for
--   COMPOSE, 1.0 for KNN).
-- ALPHA:      COMPOSE only — per-layer down-vector scale (default:
--   0.10). Validated range ~0.05–0.30 in the Python reference.
--   Larger values push the new fact harder but dilute neighbouring
--   facts; smaller values reduce neighbour degradation.
-- MODE:       KNN (default) or COMPOSE.

INSERT INTO EDGES
    (entity, relation, target)
    VALUES ("John Coyle", "lives-in", "Colchester");

INSERT INTO EDGES
    (entity, relation, target)
    VALUES ("John Coyle", "occupation", "engineer")
    AT LAYER 26 CONFIDENCE 0.8 ALPHA 0.3 MODE COMPOSE;
```

```
REBALANCE
    [UNTIL CONVERGED]
    [MAX <n>]
    [FLOOR <float>]
    [CEILING <float>]

-- Global fixed-point rebalance over compose-mode installs. Iterates
-- every `installed_edges` entry, INFERs its canonical prompt, and
-- scales its `down_col` until its target probability lands in the
-- [FLOOR, CEILING] band. Per-INSERT local balance is greedy and
-- breaks past N ≈ 5 on template-shared prompts; this pass converges
-- the full batch jointly.
--
-- Defaults: MAX 16, FLOOR 0.30, CEILING 0.90.
-- UNTIL CONVERGED is accepted but redundant (the loop always runs
-- until convergence or MAX iters).
-- KNN installs don't need rebalancing.

REBALANCE;
REBALANCE UNTIL CONVERGED MAX 16 FLOOR 0.30 CEILING 0.90;
```

```
DELETE FROM EDGES
    WHERE <conditions>

-- List first, then address the slot the listing shows.
SELECT * FROM EDGES
    WHERE entity = "John Coyle"
    AND relation = "lives-in";
DELETE FROM EDGES
    WHERE layer = 26 AND feature = 8821;
```

`entity = "<e>" AND relation = "<r>"`, with no other condition,
addresses an **asserted fact** — one an `INSERT` in this session or an
applied patch created — by its key (FACT-ID-1, `docs/fact-id-1.md`), and
never a discovered row: a key with no live asserted fact is refused, not
widened. Any other combination of `entity` and `relation` is refused by
DELETE and UPDATE: SELECT resolves it by a ranked gate walk (see
"Operators"), which is too broad to delete or update by. A compose-mode
fact is listed but read-only by identity; `REMOVE PATCH` of the patch
that installed it is its rollback.

What `DELETE` of a feature slot does depends on the binding
([delete-semantics.md](../../../docs/delete-semantics.md) §1):

| | VINDEX2 | VINDEX3 |
|---|---|---|
| `SELECT`, `WALK`, `DESCRIBE` | slot hidden | slot hidden |
| `INFER`, a slot a compose `INSERT` added | removed | removed: its gate, up and down vectors all go (`tests/vindex3_mutation.rs::deleting_a_composed_slot_stops_all_of_it_executing`) |
| `INFER`, a slot stored in the container | removed: the walk gives it zero activation | **still computed**: only the overlay hides it |
| `COMPILE INTO VINDEX` | gate row and down column written as zeros | refused: a tombstone has no clean-container form. A label-only `UPDATE` (a meta-only relabel) is refused the same way (`bake_blockers`) |

The VINDEX3 rows are the behaviour of this release. An approved proposal
(`docs/delete-semantics.md`) changes them with a new patch operation; until
it lands, `DELETE` on VINDEX3 is a browse edit for stored slots. `relation` predicates require relation labels in the active
vindex (`relation_clusters.json` / probe labels). On unlabeled vindexes,
target by `layer` + `feature` or omit the relation predicate.

```
UPDATE EDGES
    SET <field> = <value> [, <field> = <value>]...
    WHERE <conditions>

-- Update by entity (matches the features whose current top token
-- contains the entity). Works on heap-resident and mmap-loaded vindexes.
UPDATE EDGES
    SET target = "London"
    WHERE entity = "John Coyle";

-- Fast path: explicit (layer, feature) bypasses the entity scan and
-- targets the slot directly. Use this when you already know which
-- feature slot you want to overwrite (e.g. from `SHOW FEATURES` output).
UPDATE EDGES
    SET target = "London", confidence = 0.95
    WHERE layer = 26 AND feature = 8821;

-- Settable fields: `target` (also spelled `top_token`), a non-empty
-- string, and `confidence` (also `c_score`), a finite number. The SET
-- clause is checked whole before anything runs: an unknown field, a value
-- of the wrong type or a field set twice refuses the statement, and
-- nothing is updated. `target` changes the record's text and keeps its
-- token id.
```

```
MERGE <source_vindex>
    [INTO <target_vindex>]
    [ON CONFLICT {KEEP_SOURCE | KEEP_TARGET | HIGHEST_CONFIDENCE}]

MERGE "medical-knowledge.vindex"
    INTO "gemma3-4b.vindex"
    ON CONFLICT HIGHEST_CONFIDENCE;

-- A MERGE writes to the patch overlay of the bound vindex, and each record
-- it writes is recorded as an UPDATE, so SAVE PATCH includes it. A saved
-- UPDATE carries the record's token and score, not its top-k list.
-- INTO may name the bound vindex; any other target is refused. A source
-- built from another model, or holding a record at a slot the bound vindex
-- does not have, is refused whole: nothing is merged.
```

```
BEGIN PATCH <patch_path>

-- Start a patch session. All subsequent INSERT/DELETE/UPDATE operations
-- are captured into the patch file. The base vindex is NOT modified.
-- End with SAVE PATCH.

BEGIN PATCH "medical-knowledge.vlp";
```

```
SAVE PATCH

-- Save the current patch session to disk and end patch mode.
-- The base vindex remains unchanged.

SAVE PATCH;
-- Saved: medical-knowledge.vlp (3 operations, 30 KB)
```

`SAVE PATCH` takes no path: the file is the one `BEGIN PATCH` named. It either writes that file or
leaves the session as it was.

- **A refusal keeps the recording.** A mutation with no `BEGIN PATCH` starts an anonymous recording,
  which has no file. `SAVE PATCH` on it is refused and the recorded operations stay pending:
  `BEGIN PATCH "file.vlp"` adopts them, and `SAVE PATCH` then writes them.
- **A failed write keeps the recording.** If the file cannot be written, the session is still the named
  patch session with every operation pending, so `SAVE PATCH` can be run again once the cause is fixed.
  The file itself is not written atomically: a write that fails part-way can leave a truncated file at
  the destination, which the repeated `SAVE PATCH` overwrites.

`BEGIN PATCH ""` is refused: an empty name is how the session marks an anonymous recording, and a
recording with that name could be neither saved nor renamed.

```
APPLY PATCH <patch_path>

-- Apply a patch to the current vindex. Patches stack in order.
-- The base vindex files are not modified — patches are an overlay.

APPLY PATCH "medical-knowledge.vlp";
APPLY PATCH "fix-hallucinations.vlp";
```

`APPLY PATCH` applies every operation in the file or none of them. The whole patch is checked before
anything is applied, on VINDEX2 and VINDEX3 alike, and a patch that fails any check is refused with an
error that names the operation. The overlay, including the patches already stacked, is then exactly as
it was.

| Check | Refused when |
|---|---|
| Model | `base_model` is empty, or is not the name of the bound vindex's model |
| Layer | an operation names a layer the index does not have |
| Feature slot | an `insert`, `update` or `delete` names a slot its layer does not have |
| Vector | a gate, up, down or KNN key vector does not decode, or is not `hidden_size` wide |

The model check compares names. A VINDEX2 vindex is named by its `index.json` `model`; a VINDEX3
container by the name it was encoded under. A patch written on one is accepted on the other only when
the two names are the same string. A matching shape is not evidence of the same model: two models of
one architecture have identical dimensions and unrelated weights.

What this does not yet cover:

- **The name is the only identity.** Nothing binds a patch to the weights it was read from, so two
  different models published under one name are indistinguishable here. A stable model identifier and
  a source-weight fingerprint, carried by both formats, are a separate piece of work.
- **Both ends check a remote patch.** A remote `APPLY PATCH` checks the patch against the model the
  server named at `USE REMOTE`, remote `DELETE` and `UPDATE` send patches declaring that model, and
  `POST /v1/patches/apply` compares `base_model` with the model it serves.

```
REMOVE PATCH <patch_path>

-- Remove a previously applied patch from the stack.

REMOVE PATCH "fix-hallucinations.vlp";
```

On a VINDEX3 binding the remaining patches are replayed over what the container itself carries, so the L0
knowledge in the container's own `knn_store.bin` is kept. Knowledge edits staged directly in the session
(outside any patch) are reset, as on VINDEX2. Stored-weight edits staged directly in the session are kept.

```
SHOW PATCHES

-- List all currently applied patches.

SHOW PATCHES;
-- 1. medical-knowledge.vlp     (3 inserts, 30 KB)
-- 2. company-facts.vlp         (200 inserts, 2 MB)
```

```
DIFF <vindex_a> <vindex_b>
    INTO PATCH <patch_path>

-- Extract the difference between two vindexes as a portable patch file.
-- VINDEX2 sides only. The patch turns the first side into the second: slot
-- records, the gate, up and down vectors a session INSERTed, and KNN facts.
-- It names the model of the first side.
-- Refused, with nothing written, when a patch could not reproduce the
-- difference: sides built from different models; stored weight files that
-- differ (a compiled vindex against its base); a first side that is CURRENT
-- with INSERTed vectors; a slot only the second side has; LAYER or RELATION
-- while the two sides hold different KNN facts.

DIFF "gemma3-4b.vindex" CURRENT
    INTO PATCH "medical-changes.vlp";
```

```
COMPILE {CURRENT | <vindex_path>} INTO VINDEX <output_path>
    [ON CONFLICT {LAST_WINS | HIGHEST_CONFIDENCE | FAIL}]

-- Flatten the current session's applied patches into a new clean vindex.
-- Path form loads that source vindex from disk as-is; use CURRENT when
-- you need to include unsaved or applied session overlays.
-- The result is a fully self-contained vindex with no overlay or sidecar:
-- the inserted features' down/gate/up vectors are written into the
-- canonical weight files (column-rewrite at the inserted slots), and
-- every other weight file is hard-linked from the source (instant, free
-- on APFS — same inode, same bytes).
--
-- INSERT handles bleed defense at install time (batch refine against
-- cached decoy residuals), so no compile-time refine step is needed.
--
-- ON CONFLICT controls how to resolve (layer, feature) slots that are
-- written by more than one applied patch:
--   LAST_WINS (default):  the last applied patch wins.
--   HIGHEST_CONFIDENCE:   accepted for forward compatibility but currently
--                         resolves like LAST_WINS for down vectors —
--                         see implementation note below.
--   FAIL:                 abort if any slot has a conflicting write.
-- Both generations judge the applied patches this way. Stored-weight edits
-- (§3.5.1) apply in order and are not checked for conflicts, so with them
-- only LAST_WINS is accepted.
-- ON CONFLICT is only valid for COMPILE INTO VINDEX, not COMPILE INTO MODEL.
--
-- <output_path> must be a fresh destination. This holds for COMPILE INTO
-- VINDEX, COMPILE INTO MODEL and COMPACT INTO VINDEX, on both generations:
--   - it may be absent (missing parents are created) or an existing EMPTY
--     directory;
--   - a directory that already holds anything is refused and left as it
--     was — a previously compiled vindex included. Nothing is ever
--     replaced; remove the old output yourself, or pick a new path;
--   - the source itself, a directory containing it, a path inside it, and
--     a symbolic link are refused (symlinks in the path are resolved first).
-- The result is built in a hidden sibling directory and renamed into
-- place: a refused or failed statement leaves <output_path> as it was,
-- and removes the parents it created (the stored-weight COMPILE below
-- may leave created parent directories behind).
-- The stored-weight COMPILE (§3.5.1) is stricter about one case: its
-- <output_path> must be ABSENT. An existing empty directory is refused
-- too (`output … already exists; containers are immutable`).
-- EXTRACT … INTO checks its destination by the same rule, before any
-- model bytes move, but writes in place: an EXTRACT that fails part-way
-- leaves a partial directory, which a re-run refuses as non-empty (a
-- VINDEX3 EXTRACT whose result fails closure removes its output).
-- "Renamed into place" is atomic publication, not crash durability: the
-- staged files are not fsync'd, so after a power loss the output may be
-- missing or incomplete (never mixed with older contents — there are
-- none). The destination check and the promotion are separate steps; a
-- path changed by another process in between is not defended against,
-- beyond promotion failing if the destination gained contents.
-- One path is stricter: a VINDEX3 COMPILE that carries stored-weight
-- edits (UPDATE WEIGHTS) also refuses an existing empty directory — its
-- output must not exist.
--
-- A subsequent USE on the compiled vindex needs no special loader code:
-- it loads like any other vindex and INFER produces the inserted facts
-- through the standard dense FFN path. From this point you can also run
-- COMPILE INTO MODEL to export to safetensors / gguf — the constellation
-- is already in the bytes that get exported.

COMPILE CURRENT INTO VINDEX "gemma3-4b-medical.vindex";

COMPILE CURRENT INTO VINDEX "gemma3-4b-medical.vindex"
    ON CONFLICT FAIL;
```

```
COMPILE {CURRENT | <vindex_path>} INTO MODEL <output_path> [FORMAT safetensors|gguf]

-- Compile the current vindex (with patches) or a path-loaded vindex into
-- plain model weights.
-- If the patch overlay contains INSERT operations, MEMIT closed-form
-- weight editing is used to bake the inserted facts into W_down at the
-- install layer(s). The output is a standard safetensors / gguf file
-- with no vindex dependency at inference time.
--
-- Requires model weights in the vindex (EXTRACT ... WITH ALL).

COMPILE CURRENT INTO MODEL "gemma3-4b-edited/" FORMAT safetensors;
```

> **Implementation note (HIGHEST_CONFIDENCE).** Down vectors are
> synthesised at INSERT time and stored on the base index in
> last-wins-collapsed form, so re-resolving them from raw patches at
> compile time would require regenerating the synthesised vectors.
> The compile path currently keeps last-wins semantics for down vectors
> regardless of the strategy chosen, but FAIL fully detects collisions
> and HIGHEST_CONFIDENCE is accepted for forward compatibility.

### 3.5.1 Stored-weight edits (VINDEX3)

```sql
UPDATE WEIGHTS SET DELTA = <number>
  WHERE TENSOR = "<name>" AND ROW = <n> AND COL = <n>;
UPDATE WEIGHTS SET DELTA = <number>
  WHERE TENSOR = "<name>" AND ROW = <n> AND COL IN (<n>, <n>, …);
```

Edits real elements of one stored BF16 matrix in the bound VINDEX3 container. It is **not** a
knowledge edit: no retrieval entry and no feature slot. Nothing is written until
`COMPILE CURRENT INTO VINDEX "<out>"` writes a new container, and the bound container never changes.

**Execution in the session.** From the statement that stages an edit (or the `APPLY PATCH` that carries
it) until it is removed, `INFER`, `INFER … GENERATE` and `TRACE` in that session compute with the edited
tensor. Its whole BF16 bytes are produced once, when the set of pending edits changes, by the path
`COMPILE` writes them with; they are held in memory and loaded in place of the stored tensor. The
session and a fresh binding of the container it compiles therefore execute the same bytes for every
edited tensor. `REMOVE PATCH` withdraws the edits a patch carried and `DISCARD WEIGHT EDITS` (section
3.5.4) the ones staged directly; what is left executes, and with nothing left the stored weights do. The
reply of each staging statement, of `APPLY PATCH`, `REMOVE PATCH`, `DISCARD WEIGHT EDITS` and
`SHOW PATCHES` names the tensors executed this way, each with the SHA-256 of its bytes, or says that
none is. The same holds for the structured edits of sections 3.5.2 and 3.5.3.

`DESCRIBE`, `WALK`, `SELECT` and `DIFF … CURRENT` read the stored weights: a pending weight edit is not
part of what they report.

An edit that cannot be executed exactly is not executed approximately, and the stored weights are not
executed in its place: `INFER` and `TRACE` are refused, with the reason, while it is pending. That is
the case when the session's representation source is not `stored` (the loader could quantise the edited
matrix at load); when knowledge edits are pending as well (`COMPILE` refuses that mix); when the tensor
is not a matrix the execution plan projects through, or is one execution reads past the session's
operand overrides (an expert bank, a shared expert, the projections of a mixer other than softmax
attention); or when `COMPILE` itself would refuse the edits before writing. `INSERT … MODE COMPOSE` is
refused while a weight edit is pending, because a compose install is computed on the stored weights.

- **Tensor** is the name in the container's segment table (for example `26.mlp.down_proj.weight`),
  held by exactly one canonical representation. `ROW` and `COL` index the matrix.
- **Rounding.** A patched element is `RNE_bf16(old + delta)`: the stored bfloat16 and the `f32` delta are
  added as real numbers and rounded **once** to the nearest bfloat16, ties to even. The delta applies to
  the value in the bound container, so staging never accumulates. The delta's exact `f32` bits are what
  is recorded; the lexer reads the number as a double and narrows it.
- **Bounded and restrictive.** One compile takes edits to several tensors, all held by one canonical
  representation, and at most 262,144 (2^18, `MAX_PATCH_ELEMENTS`) listed elements across them. Deltas are
  finite, no element is edited twice, and no edit overflows bfloat16. Anything else is refused by name, at
  staging, and stages nothing. A delta of `0` is not refused: it stages, compiles and changes no bits.
- **The source.** A canonical container with no alternate variants and no weight-patch ledger. A container
  that a stored-weight `COMPILE` wrote carries a ledger and **cannot be edited again**: `UPDATE WEIGHTS` on
  it is refused at staging, and a `REMOVE DIRECTION` or `ADD LOW RANK` staged on it is refused at
  `COMPILE` (`the source already carries a weight-patch ledger`). Stage every op on the unedited base and
  compile once.
- **Staged ops stay staged.** `COMPILE` leaves the session bound to the source with its ops still pending:
  a second `COMPILE` writes the same edit to a second path, and `INFER` after `COMPILE` computes with the
  edit from memory exactly as it did before (see "Execution in the session" above). `USE "<out>"` binds
  the compiled container, which stores the edit. A second `USE` of anything drops every staged op.
- **Conflicts.** Two edits to one element, whether staged directly or carried by applied patches, are
  refused. Edits are not composed.
- **Not combined with knowledge edits.** `COMPILE` refuses to write stored-weight edits and
  `INSERT`/`UPDATE EDGES`/`DELETE` state into one container.
- **Direct or in a patch.** A staged edit is also recorded into a `BEGIN PATCH` recording when one is
  open (a direct edit does not start an anonymous patch). `SAVE PATCH` writes it as a `weight_delta`
  operation and the patch file is version 2.

#### The `weight_delta` patch operation

A `.vlp` operation `{"op": "weight_delta", …}` carries the tensor, every `(row, col, delta, delta_bits)`,
the rounding rule, and a **source binding**: the SHA-256 of the source container's `index.json`, the
canonical representation id, and the SHA-256 of its payload. It also carries a digest over its own
fields. `APPLY PATCH` refuses an op whose digest does not match its contents, whose rounding rule this
build does not implement, or whose binding is not the bound container: the model name alone is not an
identity. A reader that does not know the op refuses the whole patch. The digest detects damage and
casual edits; it is not a signature. A VINDEX2 session refuses a patch that carries the op.

#### What `COMPILE` writes

The edited canonical segment is rewritten; every other segment is hard-linked. Derived representations of
that object (for example the Q8_0 pack) are re-derived from the **edited** weights by the compiler that
made them, so a derived pack never describes weights the container does not hold. The result is
inspected, then renamed into place: complete, or nothing. The output path must not exist: this compile
refuses an existing directory even when it is empty. The `model` identity is unchanged.
`weight_patches.json` (named by the index's `weight_patches` field) records the source, every edit with
its exact old and new bits, the digests of the edited canonical and re-derived representations, and the
digests of the patch operations the edit came from.

The ledger's schema follows the kinds of op compiled:

| Ops in the compile | Schema | How a tensor is recorded |
|---|---|---|
| `UPDATE WEIGHTS` only | `weight-patches/v2` | By element: old and new bits |
| A `REMOVE DIRECTION`, and no `ADD LOW RANK` | `weight-patches/v3` | By element, with the exact result bits |
| Any `ADD LOW RANK` | `weight-patches/v4` | A tensor an `ADD LOW RANK` edits is recorded by its operations (with any `REMOVE DIRECTION` on it); other tensors keep the element form |

A `COMPILE` with no pending edit writes a clean container with no ledger.

`inspect_container` checks the ledger against the catalogue and the stored bytes at the edited elements.
That is **consistency of the description**, not a verdict on the patch. Whether the container implements
the declared edit is a claim for an independent verifier, and a representation contract measured against
the **unedited** upstream checkpoint (for example `Q8_0_T2`) will correctly report the edited elements:
measure the new representation against the edited canonical weights the ledger names.

### 3.5.2 Structured weight edits: `REMOVE DIRECTION` (VINDEX3)

```sql
REMOVE DIRECTION "<operand.json>" FROM "<tensor>" COLUMNS (<n>, <n>, …)
  SCALE <number> NUMERICS "<profile>";
```

Removes a direction `u` from chosen columns of one stored BF16 matrix: `W[:, S] <- W[:, S] - alpha * u * (u^T W[:, S])`.
Unlike `UPDATE WEIGHTS`, the edit is declared by its **operands**, not by the elements it changes, and
`COMPILE` writes the exact BF16 results of the frozen numerics. **No f32 delta is computed anywhere on the
path**, so a result no single f32 delta can reach (a near-cancellation that leaves a tiny nonzero) is written
exactly.

- **Operand file.** JSON `{"bits": ["<16 lowercase hex digits>", …], "origin": "<optional note>"}`: one f64
  bit pattern per row of the tensor. `origin` names where the direction came from (a feature artifact id, a
  file hash). It is covered by the op's digest and read by nothing that computes.
- **Scale** is the literal's exact f64; an integer beyond 2^53 is refused rather than rounded. Negative
  scales are allowed.
- **Numerics** is a profile id, `f64-seq-rne1/v1` or `f64-seq-rne2/v1`. The f32 working profile is refused.
- **Columns** are a non-empty, strictly increasing list of column indices inside the tensor.
- **Conflicts are by declared footprint, not by what changes after rounding.** Two structured ops sharing a
  column are refused. A structured op and an `UPDATE WEIGHTS` delta on one tensor are refused as mixed forms,
  whichever came first. An op that changes nothing (for example `SCALE 0`) is refused at resolve and compile.
- **What staging refuses, and what the compile refuses.** Staging refuses what is wrong with the statement
  alone: the operand file, the profile, the tensor, the columns, an op that changes nothing. A limit that
  depends on the whole set of ops compiled together is enforced by `COMPILE`, so that statements meaning the
  same edit do not differ by the order they were written in. The element limit is such a limit: a tensor
  edited only by removals compiles as a list of elements, at most `MAX_PATCH_ELEMENTS` across the compile,
  while an `ADD LOW RANK` on the same tensor, staged before or after, makes it an operation target that the
  limit does not bound. When the removal alone would exceed the limit, the staging reply says so in a `note:`
  line; it is advice about the set staged so far, never a refusal.
- **Ledger.** A compile with a `REMOVE DIRECTION` and no `ADD LOW RANK` writes `weight-patches/v3` with the
  exact result bits; with any `ADD LOW RANK` it writes `weight-patches/v4` (§3.5.3). A delta-only compile
  writes `weight-patches/v2`. The changed elements count against `MAX_PATCH_ELEMENTS` unless the tensor is
  recorded by its operations.
- **On a container that already carries a ledger** the op stages and `COMPILE` then refuses (§3.5.1).
- **Verification.** The ledger and `check_ledger` establish consistency only. Whether the compiled container
  implements the op is for `VERIFY PATCH` (section 3.9), which recomputes it from the operands.

### 3.5.3 Structured weight edits: `ADD LOW RANK` (VINDEX3)

```sql
ADD LOW RANK "<operands.json>" TO "<tensor>" COLUMNS (<n>, <n>, …) NUMERICS "<profile>";
```

Adds a low-rank update to chosen columns `J` of one stored BF16 matrix: `W[r, J[p]] <- W[r, J[p]] + Σ_k a[r,k]·b[k,p]`,
summed sequentially in `k` from the widened base, one rounding per operation, converted to BF16 once. This is
`add_low_rank_columns` of VLP numerics v2 (`conformance/vlp-numerics/v2/SPEC.md`). Like `REMOVE DIRECTION`, the edit
is declared by its operands and `COMPILE` writes the exact BF16 results; no f32 delta is involved.

- **Axes.** The tensor is the stored `[rows, cols]` (for a linear weight, `[out_features, in_features]`). Rows are the
  output axis and `COLUMNS` index the input axis, so an `o_proj` head slice is that head's block of columns.
- **Operand file.** JSON `{"rank": K, "a": [...], "b": [...], "origin": "<optional note>"}`. `a` is `rows × K` and `b`
  is `K × |COLUMNS|`, both row-major, as bit patterns in the profile's working width: 16 lowercase hex digits for the
  f64 profiles, 8 for `f32-seq-rne1/v1`. `b` is **compact**: a `b` laid out over every column is refused
  (`shape_invalid`). There is no scale: a producer with `α·u·vᵀ` folds `α` into its operands and may record
  `α`, `u`, `v` in `origin`, which the digest covers and nothing computes with.
- **Untouched elements.** An element whose `K` terms all have a zero factor (`−0` counts as zero) keeps its base
  bits and is never computed, so `a = 0` or `b = 0` changes nothing, a base `−0` included. Such a **zero-valued**
  op (for every term, `a`'s column or `b`'s row is all zero) is a declared **sham**: it stages and compiles to a
  container whose tensor bytes are the base's, recorded with `changed_elements: 0`. Any other op that changes no
  element (one whose results all round back to the stored bits) is refused. Elements outside `COLUMNS` are never
  read.
- **Numerics** is any v2 profile: `f64-seq-rne1/v1`, `f64-seq-rne2/v1` or `f32-seq-rne1/v1`.
- **Columns** are a non-empty, strictly increasing list; `b`'s columns follow that order. The rank is at most
  256 (`MAX_STRUCTURED_RANK`).
- **Conflicts** are by declared footprint, the columns over every row, exactly as for `REMOVE DIRECTION`: the two
  kinds of structured op may share a tensor only on disjoint columns, and either kind beside an `UPDATE WEIGHTS`
  delta on one tensor is refused as mixed forms.
- **`.vlp`.** The op is recorded as `"op": "low_rank_columns_weight"`; a reader that does not know it refuses the
  whole patch.
- **Ledger.** A compile with any `ADD LOW RANK` op writes `weight-patches/v4`: that tensor is an **operation target**,
  recorded by its ops (with their exact operands), operand digests, and base and result tensor digests, not by its
  elements, so a whole-matrix edit stays a small record (`docs/verification/weight-patches-v4.md`). `REMOVE DIRECTION`
  ops on the same tensor are recorded with it; other tensors keep their element form. Structured ops are bounded by
  rank, operand size, tensor size and total work (`MAX_STRUCTURED_*`), not by `MAX_PATCH_ELEMENTS`.
- **Verification.** The ledger and `check_ledger` establish consistency only. Whether the compiled container holds
  what the ledger's ops compute is for `VERIFY LEDGER` (section 3.9), which recomputes them from the base.

### 3.5.4 Withdrawing staged weight edits: `DISCARD WEIGHT EDITS` (VINDEX3)

```sql
DISCARD WEIGHT EDITS;
```

Drops every stored-weight op staged directly in the session (`UPDATE WEIGHTS`, `REMOVE DIRECTION`,
`ADD LOW RANK`), so a mis-staged edit can be withdrawn without re-binding the container. Nothing is written.

- **It takes effect at once.** `INFER` and `TRACE` stop computing with the discarded ops (section 3.5.1,
  "Execution in the session"). The reply lists the tensors still executed from edited bytes, which are those of
  an applied patch, or says that none is and the stored weights execute.
- **An open recording forgets them too.** The copies a `BEGIN PATCH` recording holds are removed, so `SAVE PATCH`
  does not write a discarded edit.
- **An applied patch's ops stay with the patch.** `REMOVE PATCH` removes those; the reply says how many remain.
- **The elements and columns are free again.** A discarded op no longer conflicts with a later one.
- With nothing staged it says so and is not an error. It is all or nothing: there is no form that drops one op.

### 3.6 Schema Introspection Statements

```
SHOW RELATIONS
    [AT LAYER <n>]
    [WITH EXAMPLES]
    [{VERBOSE | BRIEF | RAW}]

-- Display modes:
--   BRIEF (default): probe-confirmed relations only.
--   VERBOSE: probe-confirmed relations + raw output tokens with scores/layers.
--   RAW:     raw output tokens only, no probe labels.

SHOW LAYERS
    [RANGE <start>-<end>]
    [{<start>-<end>}]

SHOW FEATURES <layer>
    [WHERE <conditions>]
    [LIMIT <n>]

SHOW ENTITIES
    [AT LAYER <n> | <n>]
    [LIMIT <n>]

-- Scan the loaded layers for distinct named-entity-shaped tokens
-- (uppercase start, alphabetic, length ≥ 3, not a stop word) and
-- report them sorted by feature count. Works on browse-only vindexes
-- — no model weights needed.

SHOW MODELS;

SHOW COMPONENTS;

-- VINDEX3: the system graph's components — id, role, layer count,
-- hidden size, and the per-operator attention census — reconstructed
-- purely from the container. Nothing is inferred from tensor names.

SHOW REPRESENTATIONS ["<object>"];

-- VINDEX3: the physically present representation directory, optionally
-- filtered to entries whose logical object (or entry id) contains the
-- given substring. Presence is physical: a variant listed here exists
-- as bytes; selecting one not listed fails closed (§9.1 of the ABI).

SHOW PROVENANCE ["<object>"];

-- VINDEX3: hashes and lineage per directory entry — payload and
-- segment SHA-256 (printed whole), what an entry was compiled from,
-- and what model the container derives from.

SHOW AUTHORITY;

-- VINDEX3: the container's own authority declaration — canonical
-- (source bytes present; derived representations recompilable) or
-- derived (executable; not re-compilable) — and its declared profiles.

SHOW PATCHES;

SHOW COMPACT STATUS;

-- Report the storage engine's current tier occupancy (L0 WAL/KNN,
-- L1 arch-A compose, L2 MEMIT) and the session epoch. L2 is only
-- reported when hidden_dim ≥ 1024 (MEMIT requirement).

STATS [<vindex_path>];
```

`COMPACT MINOR` and `COMPACT MAJOR` are the two tier-promotion verbs —
they live alongside `REBALANCE` in the mutation family (§3.5) but
read like introspection from the user's perspective:

```
COMPACT MINOR;
-- Promote every live L0 (KNN) fact to a keyed L1 compose install at its
-- layer, in order of layer then fact key. Each promotion is applied and
-- recorded as delete_knn_fact then the keyed compose insert, so a saved
-- patch replays it exactly, and the fact keeps its id. One statement is
-- one transaction: it refuses before any change if a KNN fact is not
-- active, and a failure part-way restores everything. Requires model
-- weights. A no-op when L0 is empty.

COMPACT MAJOR [FULL] [WITH LAMBDA = <float>];
-- Refused before any work, on every binding (Gate B, B6 ruling D2): a
-- MEMIT cycle has no ledger representation, so its result could not be
-- replayed. A memit_store.json a vindex already carries is still read
-- on USE.
```

### 3.7 Residual Stream Trace Statements

```
TRACE <prompt>
    [FOR <token>]
    [DECOMPOSE]
    [LAYERS <start>-<end>]
    [POSITIONS {LAST | ALL}]
    [SAVE <path>]

-- Capture a residual stream trace through the forward pass.
-- Decomposes each layer into attn_delta + ffn_delta against the residual.
-- Requires model weights in the vindex (WITH INFERENCE or WITH ALL).
--
-- FOR <token>:    track this target token's rank, probability, and the
--                 attn/FFN logit contributions per layer.
-- DECOMPOSE:      print the per-layer attn vs FFN attribution table.
-- LAYERS s-e:     restrict the trace to the inclusive layer range.
-- POSITIONS LAST: trace only the last token (default).
-- POSITIONS ALL:  trace every token position in the prompt.
-- SAVE <path>:    write the captured trace to a file.

TRACE "The capital of France is";
-- Default trace, last token only

TRACE "The capital of France is" FOR "Paris";
-- Layer  Rank   Prob    Attn      FFN
-- L22     50   0.002   +22.2    +34.4   BOTH ↑
-- L23     10   0.024   -16.9    +55.9   FFN ↑
-- L24      1   0.714  +105.7    +24.4   BOTH ↑   ← phase transition
-- L25      1   0.997    +4.3    +94.4   FFN ↑

TRACE "The capital of France is"
    DECOMPOSE
    LAYERS 22-27;
-- Per-layer attn vs FFN delta table

TRACE "The capital of France is"
    POSITIONS ALL
    SAVE "france.trace";
-- All token positions, all layers, written to file
```

**VINDEX3 bindings**: plain `TRACE <prompt>` runs the *observational*
trace — subscribers on the canonical executor's operation boundaries
(embed, per-layer attention/FFN completion, output head), followed by
the greedy next token. Observation is subscription, never a second
executor: the observed and unobserved paths are gated bit-identical.
The richer clauses above (`FOR`, `DECOMPOSE`, `LAYERS`, `POSITIONS`,
`SAVE`) are V2 residual-trace features and refuse on a V3 binding
rather than silently no-op; they arrive later as further detail
levels on the same observation seam.

> Planned: `TRACE ... DIFF <prompt_b>` (cross-prompt comparison),
> tiered SAVE formats (`FORMAT boundary | context`, `TIER`, `WINDOW`),
> and `BOUNDARY OPEN` / `BOUNDARY <path> AT <n>` boundary stores.
> See §11. The wire format and capture machinery already exist in
> `larql-inference`; the LQL surface for them has not landed.

### 3.9 Verification Statements

```sql
VERIFY REPRESENTATION "<container>" USING CONTRACT "<id>" AGAINST "<source>";

-- Measure one container against a numerical contract, using an independent
-- verifier, and report the result, the offending tensors and the evidence.
-- <container> and <source> are directories. <source> is the checkpoint the
-- container's weights are measured against.

VERIFY REPRESENTATION "qwen3-0.6b-q8_0.vindex3"
  USING CONTRACT "Q8_0_T2"
  AGAINST "snapshots/c1899de2";
```

**LQL does not evaluate the contract.** A check written in LARQL would be LARQL marking its
own work, so the measurement belongs to a separate program: by default the repository's own
`verifier/`, which has no LARQL code in it. With no verifier installed or configured, the
statement refuses; it never passes by default. Which contracts exist is the verifier's business,
not the grammar's.

The statement is read-only and needs no bound backend. It takes paths, not names, because a
result is about the exact bytes of one container: two containers of the same model can differ.

| Verifier's answer | Statement |
|---|---|
| `satisfied` | returns the report |
| `violated` | returns the report, naming the offending tensors. A violation is an answer, not a failure |
| `could_not_evaluate` | error, with the verifier's reasons |
| the verifier fails, or its answer is malformed, contradicts itself or is about a different question | error |

**A result is a numerical measurement of one container**, not a formal proof, and not a claim
about the encoder that produced it. The output says so, and an answer claiming any other kind
of evidence is refused.

**LQL doesn't authenticate the verifier.** It runs the one it finds, and the identity in the
output is the verifier's report about itself. Replacing the verifier could make a contract appear
satisfied without changing the model, so a result must not gate a release on this basis.

The protocol, `larql-verify-contract/1`, how a verifier is found, and what enforces the
verifier's independence are in `docs/verification/`.

```sql
VERIFY OPERATOR "<tensor>" USING CONTRACT "<id>" IN WITNESS "<witness.json>" AGAINST "<container>";

-- Judge one recorded kernel call against a numerical contract, using an independent
-- verifier. <witness.json> is what `vindex3 exec --gemv-witness` wrote.

VERIFY OPERATOR "0.self_attn.q_proj.weight"
  USING CONTRACT "Q8_0_GEMV_SEQ"
  IN WITNESS "evidence/witness.json"
  AGAINST "qwen3-0.6b-q8_0.vindex3";
```

**The statement never runs the engine.** It reads a witness an earlier run wrote, and the verifier ties that witness to the operator and the container's bytes before judging it. If it can't, the
answer is `could_not_evaluate`, which is an error here as above. `<tensor>` is the name the container uses.

| Contract | Question | What a violation means |
|---|---|---|
| `Q8_0_GEMV_SEQ` | Is the recorded output exactly a declared floating-point program's? | The kernel isn't running that program. It doesn't mean less accurate: a more accurate kernel violates this too |
| `Q8_0_GEMV_B1` | Is it within a stated bound of exact arithmetic? | It's further from the exact result than the bound allows |

**These answer different questions, so ask for each one.** There's no combined result, and neither one means "correct".

- **`Q8_0_GEMV_B1` is experimental:** a measured bound check on one call, not a machine-checked proof. The bound is loose, so satisfying it doesn't rule out small defects.
- **A witness is the engine's own report.** A result says the recorded output is right for the recorded input and the container's bytes. It can't show the production kernel produced it, and the output says the witness isn't authenticated. Together with an unauthenticated verifier, this means a result must not gate a release.

```sql
VERIFY PATCH "<patch.vlp>" USING CONTRACT "<id>" FROM "<base>" AGAINST "<container>";

-- Judge whether <container> implements what the patch declares of <base>, using an independent verifier.

VERIFY PATCH "removal.vlp"
  USING CONTRACT "STRUCTURED_REMOVE_DIRECTION"
  FROM "model.vindex3"
  AGAINST "edited.vindex3";
```

**The verifier recomputes; it does not read the compiler's ledger.** `STRUCTURED_REMOVE_DIRECTION` takes the
patch's operands (bits, alpha, columns, profile), recomputes the expected BF16 of every element on exact
rationals, and compares **every** element of the edited tensor (declared columns against the recomputed bits,
the rest against the base) and every other BF16 tensor against the base. A stale binding, an unimplemented
profile, an operation of another kind, overlapping columns, or a malformed operand is `could_not_evaluate`.
It does not establish the derived (quantised) representations, the op digest, or the operand's origin, and
says so. Everything above about an unauthenticated verifier applies.

```sql
VERIFY LEDGER "<container>" USING CONTRACT "<id>" FROM "<base>";

-- Judge whether <container> is what its own weight-patch ledger declares of <base>, using an independent verifier.

VERIFY LEDGER "edited.vindex3"
  USING CONTRACT "WEIGHT_PATCHES_V4"
  FROM "model.vindex3";
```

**No patch file is needed: a `weight-patches/v4` ledger records every op it applied.** This is how a compile with an
`ADD LOW RANK` op is verified. `WEIGHT_PATCHES_V4` recomputes each recorded op from the base's weights and the
ledger's operands, and gives two verdicts that are kept apart:

- **Numerical satisfaction:** every element of every tensor the ledger names equals the recomputed BF16 bits.
- **Ledger integrity and provenance:** the ledger is bound to this base, every op is intact and within the
  structured-op bounds, every digest and count agrees with the containers, and nothing outside the edit changed.

The statement is satisfied only when both halves are; the output names a half that failed. An answer whose overall
status is not the one its halves make is refused. A ledger of another schema (`v2`, `v3`) is `could_not_evaluate`:
a `REMOVE DIRECTION`-only compile is verified with `VERIFY PATCH`. It judges the canonical BF16 weights only: **the
re-derived (quantised) representations, which inference may execute, are not judged**, and the output says so.

**LQL passes no patch file to the verifier for `VERIFY LEDGER`.** The statement has no patch operand, and the
verifier is invoked as `ledger --contract <id> --base <dir> --container <dir>` and nothing else. If a verifier
can also take a patch for this question, LQL does not offer a way to give it one.

Which statement fits a compiled weight edit follows from the ledger it wrote (§3.5.1):

| Ledger | Compiled from | Verified by |
|---|---|---|
| `weight-patches/v4` | any `ADD LOW RANK` | `VERIFY LEDGER … USING CONTRACT "WEIGHT_PATCHES_V4"` |
| `weight-patches/v3` | a `REMOVE DIRECTION`, no `ADD LOW RANK` | `VERIFY PATCH … USING CONTRACT "STRUCTURED_REMOVE_DIRECTION"`, with the saved `.vlp`, when the patch holds only `REMOVE DIRECTION` ops |
| `weight-patches/v2` | `UPDATE WEIGHTS` only | Neither statement: `VERIFY LEDGER` judges v4 only, and `STRUCTURED_REMOVE_DIRECTION` answers `could_not_evaluate` for a patch that holds a `weight_delta` op |

**`larql lql` exit status:**

| Exit | Meaning |
|---|---|
| 0 | Every statement completed, and every contract requested was satisfied |
| 1 | A statement failed to parse, was refused or failed to execute. This includes a missing verifier, `could_not_evaluate` and a usage error in the command itself |
| 2 | Every statement completed, and a contract was evaluated and violated |

An error outranks a violation, so a script with both exits 1. A script keeps running after a failed
statement, as it always has, and the status reflects all of them. So a contract that could not be
evaluated never reads as satisfied, even when the statement after it succeeds. The REPL is unaffected:
`larql repl` does not report failure through its exit status and exits 0. `larql lql --help` states this
table, and `HELP EXIT CODES;` prints it from inside the language.

**After a failure, a script writes nothing.** Once any statement has failed, every later statement that
would write an artifact (`EXTRACT`, `COMPILE`, `COMPACT INTO`, `COMPACT MAJOR`, which persists the MEMIT
store into the bound vindex, `SAVE PATCH`, `DIFF … INTO PATCH`, `TRACE … SAVE`, or a pipe containing
one) is refused with `Error: refused ...` and counts as a failure. Caches filled as a side effect, such
as a `USE "hf://..."` download, are not artifacts. A violated `VERIFY` contract is a violation, not a
failure, so it does not stop later writes. This applies to `larql lql` / `run_batch_outcome`, not to the
interactive REPL.
Statements that write nothing still run, so every diagnostic is still reported. Without this, a `COMPILE`
after a refused `APPLY PATCH` wrote an unedited container at the path meant for the edited one, and only
the exit status said so.

### 3.8 Comparison Operators

```
=    -- equal
!=   -- not equal
>    -- greater than
<    -- less than
>=   -- greater than or equal
<=   -- less than or equal
LIKE -- pattern match (% wildcard)
IN   -- set membership

```

The lexer and parser accept every operator above on any field. What a
`WHERE` clause on EDGES may actually say is narrower, and it is the same
for `SELECT … FROM EDGES`, `DELETE FROM EDGES` and `UPDATE EDGES`:

```
layer    = <non-negative integer>
feature  = <non-negative integer>
entity   = <string>
relation {= | != | LIKE} <string>
score    {= | != | < | <= | > | >=} <number>     -- alias: confidence

WHERE entity = "France"
WHERE confidence > 0.5
WHERE relation LIKE "capital%"
WHERE layer = 26 AND feature = 8821
```

Conditions are joined with `AND`, at most one per field. A clause is
validated as a whole before the statement reads or changes anything, and
a clause containing **any** condition outside this grammar is refused —
an unknown field, a wrong-typed value, an operator the field does not
support, or the same field twice:

```
WHERE entity LIKE "Fran%"                 -- refused: entity takes = only
WHERE entity IN ("France", "Germany")     -- refused: IN is not evaluated
WHERE layer >= 20 AND layer <= 30         -- refused: ranges are not evaluated
WHERE colour = "red"                      -- refused: not a field of EDGES
```

Nothing is dropped silently: a condition that cannot be evaluated never
widens the statement to the rows the remaining conditions match. A
string operand may not be empty (every value contains `""`). On DELETE
and UPDATE, `layer` and `feature` together name one slot, which must
exist; a refused statement, or one that matches nothing, changes neither
the overlay nor the patch session (it does not start the auto-patch).

The other consumers of a `WHERE` clause take a subset, validated the same
way:

| Statement | Accepted conditions |
|---|---|
| `SELECT … FROM FEATURES` | `layer`, `feature`, `entity` (alias `token`) |
| `SELECT … FROM ENTITIES` | `layer`, `entity` (alias `token`) |
| `SHOW FEATURES <layer> WHERE …` | `entity` (alias `token`), `score` (alias `confidence`) |
| `SELECT … NEAREST TO …` | none — a `WHERE` clause is refused |
| remote `SELECT … FROM EDGES` | `entity =`, `relation =`, `layer =`, `score >=` |
| remote `DELETE` / `UPDATE` | exactly `layer =` and `feature =` |

**Clauses on a remote session.** `SELECT … FROM EDGES` sends its `ORDER BY`, and `INSERT` its `ALPHA`. These have
no field in the server's API and are refused by name before anything is sent: `DESCRIBE` with `AT LAYER` or
`RELATIONS ONLY`; `WALK` with `COMPARE`; `INFER` with `ROUTE VERIFY` or `GENERATE`; `SHOW RELATIONS AT LAYER`;
`SELECT` with a field list, `NEAREST TO`, `FROM FEATURES` or `FROM ENTITIES`; `INSERT … MODE COMPOSE` (the
server picks the mode, and the reply prints it); `EXPLAIN INFER` with `LAYERS` or `VERBOSE`; `EXPLAIN WALK` with
a band, `VERBOSE`, `RELATIONS ONLY` or `WITH ATTENTION`. Remote `UPDATE` needs both `target` and `confidence`: the
server replaces the slot's whole label, and no endpoint returns the current one.

**SELECT is the preview of a mutation.** For the same vindex, clause and
overlay state, `SELECT * FROM EDGES WHERE <clause>` lists exactly the
feature slots `DELETE` or `UPDATE` with that clause targets (SELECT's
ORDER BY and LIMIT only arrange and page the listing). One resolver
serves all three, with these rules:

- Only slots with current metadata are candidates — the overlay's view.
  A tombstoned slot matches nothing; a relabelled slot matches by its new
  token.
- `entity` alone is a case-insensitive **substring of the slot's top
  token**. The other top-k tokens (the "Also" column) are not matched.
- `entity` together with `relation` embeds the entity and walks the gates
  at each layer, keeping hits whose relation label matches; `score` then
  compares the walk's gate score. Otherwise `score` compares the stored
  confidence. A slot without metadata has no score, and a NaN score
  satisfies no score condition.
- `relation =` matches the stored label as a substring in either
  direction, ignoring case; `!=` selects slots labelled something else
  (an unlabelled slot satisfies no relation condition).

Four deliberate differences, each making the mutation the narrower one:

- `entity` together with `relation` is **refused** by DELETE / UPDATE,
  except as the exact pair `entity = … AND relation = …`, which
  addresses an asserted fact by its key (§3.5) and never a discovered
  row. The gate walk SELECT runs for that pair returns the strongest hits
  per layer whose label matches — a ranking to read, not a set to
  destroy. List with SELECT, then address each edge by `layer` and
  `feature`.
- A `layer` + `feature` pair naming a slot that does not exist is refused
  (SELECT lists nothing).
- A `relation` condition without relation labels loaded is refused
  (SELECT lists nothing).
- The FR3 synonym fallback is SELECT's alone: a mutation takes the
  relation as written.

SELECT pages its listing (20 rows by default) and says so when more edges
match than it shows; a mutation is never paged.

Incompatible changes from earlier releases: `c_score` is no longer a
WHERE field (write `score` or `confidence`); DELETE / UPDATE by `entity`
no longer match a slot's non-top tokens or the base vindex's pre-overlay
annotations; DELETE / UPDATE with both `entity` and `relation` is refused unless they
are the whole clause and name an asserted fact;
`SHOW FEATURES … WHERE relation = …` is refused (it filtered on the top
token; write `token = …`); and conditions that used to be ignored are
refused.

### 3.10 Help

```sql
HELP;
HELP <topic>;

HELP REMOVE DIRECTION;     -- one statement
HELP WEIGHTS;              -- one group of statements
HELP BATCH;                -- the process model
HELP "exit codes";         -- a topic may be quoted
```

`HELP;` prints every statement's syntax skeleton, one line each, under eleven groups in the order an editing
loop uses them: bind, inspect, run, attention heads and interventions, edit weights, patches, compile, verify,
abandon, knowledge edits, process model. `HELP <topic>;` prints one page.

- **A statement page** gives the exact syntax of every form, what the statement does, examples, what it
  requires (a bound VINDEX3 container, a tokenizer, an external verifier), when its effect becomes visible,
  the format of any file it reads, and the refusals a caller is likely to hit.
- **A group page** (`BIND`, `INSPECT`, `RUN`, `HEADS`, `WEIGHTS`, `PATCHES`, `COMPILING`, `VERIFY`, `ABANDON`,
  `KNOWLEDGE`, `PROCESS`) gives what the group's statements have in common and lists them.
- **A process page** (`BATCH`, `EXIT CODES`, `VERIFIER`) describes how `larql lql` runs statements, its
  exit status and how a verifier is found.

A topic is a statement's leading keywords (`HELP COMPILE;`, `HELP VERIFY LEDGER;`), a group name or a process
topic. It is case-insensitive. Leading words that only one page's names start with find that page
(`HELP ADD;` is `ADD LOW RANK`). **An unknown topic is an error** that lists the nearest topics; it is never
the overview:

```
larql> HELP REMOVE DIRECTON;
Error: no help topic "REMOVE DIRECTON". Nearest: REMOVE DIRECTION. Run HELP; for every topic.
```

`HELP` reads no session state and writes nothing. It needs no bound backend, is answered locally on a
`USE REMOTE` session, is permitted by every capability profile (§4.5), and runs after an earlier statement
of a batch has failed. In the REPL, `help` without a semicolon prints the same overview.

**The help cannot fall behind the grammar.** `Statement::help_topic` is an exhaustive match, so a new
statement does not compile until it names a topic; the catalogue's lookup is an exhaustive match, so a
topic does not compile until it has a page; and the crate's tests parse every example on every page with
the real parser, check it is the statement the page documents, check every page is listed by `HELP;`, and
run each page's first example on a container to check that what the page says the statement needs is what
the executor refuses without. Two other surfaces are built from the same entries: the `Supported:` line
`USE` prints for a VINDEX3 container, and parse errors.

**Parse errors name what was expected.** Text that begins no statement lists the keywords that do. A wrong
word after a keyword with several continuations names them, guesses the one meant, and points at its page:

```
larql> FOOBAR;
Error: Parse error: expected statement keyword, got FOOBAR. Statements start with: ADD, APPLY, BEGIN,
COMPACT, COMPILE, … Run HELP; for the syntax of each.
larql> REMOVE DIRECTON "u.json" FROM "t";
Error: Parse error: after REMOVE expected DIRECTION or PATCH, got DIRECTON. Did you mean REMOVE DIRECTION?
Run HELP REMOVE DIRECTION; for the syntax.
```

### 3.11 Attention, residual and site statements (VINDEX3)

These statements run the session's program through the decode steps `larql vindex3 observe` uses, and compute
with pending stored-weight ops (or are refused) exactly as `INFER` does. The design notes are
[attention-statements.md](attention-statements.md) (prompts, heads, cached rows),
[residual-statements.md](residual-statements.md) (the residual stream, head outputs, the logit lens, fixed edges,
`--json`) and [site-interventions.md](site-interventions.md) (sublayer points, value expressions, `SCORE`).
`HELP HEADS;` lists them; each has a page.

```
<prompt>  := "<text>" | TOKENS (<id>, ...) | <name>       -- text is encoded as INFER encodes it, no chat template
<head>    := L<layer>H<head>                               -- one word, e.g. L5H5
<heads>   := HEAD <head> | HEADS (<head>, ...)
<at>      := AT POSITION <n> | AT POSITIONS (<n>, ...)     -- positions count from 0 over the encoded prompt
<layers>  := LAYER <n> | LAYERS (<n>, ...)

-- Session names
LET <name> = "<text>" | TOKENS (<id>, ...) | TOKENS FROM "<file>";
SHOW PROMPTS;
SHOW CAPTURES;

-- Reading heads and the stream
ATTENTION <prompt> <heads> [AT POSITION <n>] [TOP <k>] [WITH <edit>, ...];
INDUCTION <prompt> [TOP <k>];
PREVIOUS TOKEN <prompt> [AT POSITION <n>] [TOP <k>];
COMPARE RESIDUAL <prompt>, <prompt> [AT POSITION <n> | AT POSITIONS (<p>, <q>)]
                 [LAYERS ALL | LAYERS (<n>, ...)] [SITES (<site>, ...)] [<heads>];
LENS <prompt> [AT POSITION <n>] [LAYERS ALL | LAYERS (<n>, ...)] [PROBE ("<token>", ...)] [TOP <k>];

-- Named captures
CAPTURE {VALUES | KEYS} FROM <prompt> <at> <heads> AS <name>;
CAPTURE HEAD OUTPUT FROM <prompt> <at> <heads> AS <name>;
CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> <at> <layers> AS <name>;
CAPTURE SITE <site>.<point> LAYER <n> FROM (<prompt>, ...) MEAN AS <name>;
EXPORT CAPTURE <name> TO "<file>.json";
IMPORT CAPTURE <name> FROM "<file>.json";

-- INFER's analysis clauses (§3.4), in any order
INFER <prompt> [TOP <k>] [GENERATE <n>]
      [PROBE ("<token>", ...) | PROBE TOKENS (<id>, ...)]
      [WATCH {<head> | (<head>, ...)} [TOP <k>] [SOURCE <n>]]
      [SCORE [TARGETS (<id>, ...)]]
      [WITH <edit>, ...];

<edit> := VALUES <capture> [<heads>] [<at>]           -- replace cached value rows (a value may move)
        | KEYS <capture> [<heads>] [<at>]             -- replace cached key rows (only where captured)
        | OUTPUT <capture> [<heads>] [<at>]           -- replace query heads' ctx_h
        | ZERO <heads> [<at>]                         -- zero query heads' ctx_h
        | EDGE <heads> <sources> [WHEN TOKEN AT OFFSET <k> IN (<id>, ...) THEN {DENSE | <sources>}]...
        | RESIDUAL <capture> [<layers>] [<at>]        -- replace the stream leaving a layer
        | SITE <site>.<point> LAYER <n> [<at>] {ZERO | FROM <value> | USING <mean>}
<sources> := OFFSET <k> | POSITION <n> | SOURCES ({OFFSET <k> | POSITION <n>} <weight>, ...)
<site>.<point> := {attention | ffn}.{input | write}
<value>   := <term> {+ <term> | - <term>}
<term>    := [<number> *] <atom>
<atom>    := ZERO | EMBEDDING | <site>.<point> LAYER <m> | (<value>)
           | FFN (<value>) | FFN SHARED (<value>) | PROJECT(<value> ONTO <basis>) | <vectors>
```

A name is a prompt or a capture, never both. Prompts survive `USE`; captures belong to the model they came from,
and `USE` drops them. `HEAD`, `HEADS`, `TOKENS`, `AS`, `PROBE`, `WATCH`, `KEYS`, `ZERO` and `SITES` cannot be names.
In `ATTENTION`, `INDUCTION`, `PREVIOUS TOKEN`, `WATCH`, `OUTPUT`, `ZERO`, `EDGE` and `CAPTURE HEAD OUTPUT` a head is a
query head; in `VALUES`, `KEYS` and `CAPTURE VALUES / KEYS` it is the KV head whose cached row is read or replaced.

**Defaults.** `ATTENTION` reads from the prompt's last position and lists 5 sources; `INDUCTION` and `PREVIOUS
TOKEN` list 10 heads; `LENS` lists 5 tokens at the last position over every layer; `COMPARE RESIDUAL` compares each
prompt's last position at every layer at the sites `embedding`, `post_attention` and `residual`; `WATCH` lists 4
sources; an edit without `AT` applies where its capture was taken (`VALUES`, `KEYS`, `OUTPUT`, `RESIDUAL`) or at
every position the run steps, `GENERATE`'s included (`ZERO`, `EDGE`, `SITE`).

**`COMPARE RESIDUAL` sites** are `embedding`, `post_attention`, `residual`, `attention.write`, `ffn.write` and
`attention.head_write` (one row per query head, or per `HEADS` head). `HEAD` or `HEADS` is a parse error unless
`SITES` includes `attention.head_write`. When the two positions differ a warning says so.

**`WITH EDGE`** (GRAPH-EDGE-1) executes each named query head as a fixed positional edge at every position the run
steps: its `ctx_h` is the weighted sum of its own value rows at the declared sources (`OFFSET k` reads `p − k`,
`POSITION n` reads `n`; the single-source forms have weight one). Its query rows and attention scores are not
computed, nor its key rows when every head of its KV group is edged. A source outside the visible span is dropped
and the rest renormalised; with none left the head reads its own position. `WHEN` rules are tried in order at each
position: a rule matches when the token that entered position `p − k` is one of the ids, and the head then reads the
rule's sources there, or runs dense (`DENSE`). An edge with a `DENSE` rule keeps computing its key rows. INFER
reports the edges declared and how many head-positions ran as edges, dense fallbacks counted apart. **An edge is a
different computation, declared as one:** it equals `WITH OUTPUT` of the same value rows bit for bit
(`tests/attention/edges.rs::an_edge_is_the_head_output_replaced_by_its_own_value_rows_at_full_precision`), and it
reproduces the dense head only as well as the head's own attention matched the edge. A `DENSE` rule matching every
position is the plain run bit for bit (`a_dense_rule_on_every_token_is_the_plain_run_and_is_counted`). Refused before
the first token: a head the layer lacks, a layer without softmax heads, two edges on one head, weights that are
empty, non-positive or do not sum to one, attention sinks, a gate fused into the query projection, values derived
from keys, `WATCH` at an edged layer, and a backend that does not serve edges. In this release only the production CPU
backend serves edges; the reference backend, Metal and the other device backends refuse them (PR #924). A `WHEN`
rule is also refused at a position that was entered without a token, such as an external embedding row, because
"no token" is not "a token outside the list" (`edge_rule.rs`).

**Counting.** INFER prints, and `--json` carries, the declared and fired counts of each kind of intervention:
cache-row, head, residual (which includes `SITE`; design-inconsistencies D4) and edge. A run whose fired count is
below its declared count is reported, not refused.

**Refusals common to the family:** a layer, head or position the program or prompt does not have; a prompt name
`LET` never bound; a capture of the wrong kind for the edit; two edits on one head, or one site point, at one
position; a `PROBE` text that is not exactly one token; a carrier that is not a single residual stream (for
`COMPARE RESIDUAL`, `LENS`, `RESIDUAL` and `SITE`). Each statement's page (`HELP <statement>;`) lists the rest.

#### `larql lql --json`

`larql lql --json '<statements>'` prints one JSON line per statement:

```
{"statement": "<text>", "ok": true,  "kind": "<kind>", "data": {...} | null, "lines": ["..."]}
{"statement": "<text>", "ok": false, "error": "<message>"}
```

`INFER` (`infer`), `COMPARE RESIDUAL` (`compare_residual`), `PREVIOUS TOKEN` (`previous_token`) and `LENS` (`lens`)
carry `data`. `USE`, `LET`, the `CAPTURE … AS` forms, `EXPORT` / `IMPORT CAPTURE` and `SHOW PROMPTS` / `SHOW
CAPTURES` carry `data: null` and their text. Every other statement, `HELP` included, is refused with "has no JSON form", and a
measuring statement that produced no record is a failed line, never an empty success (`src/json_batch.rs`). A
batch writes nothing after a failure, as without `--json`.

---

## 4. Backend Architecture

LQL abstracts over three local backends (plus the remote HTTP
forwarder). The backend is decided ONCE, at `USE` time, from the
artifact itself; no statement executor re-detects the format
afterwards.

### 4.1 The Backends

```
┌──────────────────────────────────────────────────────────────┐
│                        LQL Parser                            │
│         (same AST, same statements, same output)             │
└───────────────────────┬──────────────────────────────────────┘
                        │
         ┌──────────────┼──────────────┐
         ▼              ▼              ▼
┌────────────────┐ ┌────────────────┐ ┌────────────────────┐
│  VindexBackend │ │  WeightBackend │ │  Vindex3Backend    │
│                │ │                │ │                    │
│  Pre-extracted │ │ Live           │ │ Executable program │
│  KNN index     │ │ safetensors    │ │ (ComponentOpPlan)  │
│  0.98ms/layer  │ │ Dense matmul   │ │ + operand store    │
│  Read + write  │ │ Read only      │ │ Read + execute     │
│  No model      │ │ Model in       │ │ No ModelWeights,   │
│  needed        │ │ memory         │ │ no VectorIndex, no │
│                │ │                │ │ ModelArchitecture  │
└────────────────┘ └────────────────┘ └────────────────────┘
```

`USE "path"` binds a VINDEX3 container when the container's own
generation marker (`index.json` schema, V3 spanning 3–4) says so — never
by falling back from a failed V2 load. The bound runtime exposes declared facts
(the executable plan) and capabilities; every V3 statement below
consumes those, and nothing reconstructs architecture from weights or
family metadata.

### 4.2 Backend Capabilities

| Statement | Vindex | Direct Weights | VINDEX3 |
|---|---|---|---|
| WALK (feature scan) | ✅ KNN (0.98ms/layer) | ✅ Dense matmul (~6ms/layer) | ✅ role `feature_gate` scan |
| DESCRIBE | ✅ Pre-computed edges + labels | ✅ On-the-fly per entity | ✅ via semantic roles |
| SELECT | ✅ Index lookup | ✅ Live gate×embedding scan | ✅ via semantic roles |
| EXPLAIN WALK | ✅ Walk trace from index | ✅ Walk trace from matmul | ✅ via semantic roles |
| INFER | ✅ With `--include-weights` | ✅ Full forward pass | ✅ Batch-prefill logits, top-k |
| INFER … GENERATE n | ❌ | ❌ | ✅ Greedy continuation (runtime seam) |
| EXPLAIN INFER | ✅ With `--include-weights` | ✅ Full forward pass + trace | ✅ Static plan explanation (§4.4) |
| TRACE | ✅ Residual decomposition | ✅ | ✅ Observational (plain form only) |
| SHOW RELATIONS | ✅ From label cache | ✅ Cluster on-the-fly (slow) | ✅ raw tokens (no labels yet) |
| SHOW LAYERS | ✅ From metadata | ✅ Computed from weights | ✅ Per-layer plan facts |
| SHOW FEATURES | ✅ Index lookup | ✅ Dense scan per layer | ✅ via semantic roles |
| STATS | ✅ Instant | ✅ Computed | ✅ Container's own authority |
| SHOW COMPONENTS | ❌ V3 concept | ❌ V3 concept | ✅ from the system graph |
| SHOW REPRESENTATIONS | ❌ V3 concept | ❌ V3 concept | ✅ the physical directory |
| SHOW PROVENANCE | ❌ V3 concept | ❌ V3 concept | ✅ digests + lineage |
| SHOW AUTHORITY | ❌ V3 concept | ❌ V3 concept | ✅ the index's declaration |
| INSERT (MODE KNN, default) | ✅ | ❌ Error: "requires vindex" | ✅ key from plan taps (§4.4) |
| INSERT MODE COMPOSE | ✅ | ❌ Error: "requires vindex" | ✅ via the operand-source seam¹ |
| DELETE | ✅ | ❌ Error: "requires vindex" | ✅ overlay tombstones (a stored slot is hidden but still computed, §3.5) |
| UPDATE | ✅ | ❌ Error: "requires vindex" | ✅ overlay meta overrides |
| BEGIN/SAVE/APPLY/REMOVE PATCH | ✅ | ❌ Error: "requires vindex" | ✅ vector-free patches (all-or-nothing) |
| SHOW PATCHES | ✅ | ❌ | ✅ overlay's applied list |
| COMPILE INTO VINDEX | ✅ | ❌ Error: "requires vindex" | ✅ bake via the operand-source seam² |
| COMPILE INTO MODEL | ✅ | ❌ Error: "requires vindex" | ❌ container→checkpoint export, later |
| DIFF | ✅ | ⚠️ One side can be weights | ✅ logical-first³ (+ PHYSICAL mode) |
| MERGE | ✅ | ❌ Error: "requires vindex" | ✅ V2 source into the overlay |
| COMPACT MINOR/MAJOR | ✅ MINOR promotes (atomic, recorded); MAJOR refuses | ❌ | ❌ tier model is V2's; later |
| COMPACT INTO VINDEX | — (V3 statement) | ❌ | ✅ physical reorganisation⁴ |
| UPDATE WEIGHTS / REMOVE DIRECTION / ADD LOW RANK | ❌ Error: bound to a VINDEX2 vindex | ❌ | ✅ staged, written by COMPILE (§3.5.1–3.5.3) |
| DISCARD WEIGHT EDITS | ❌ Error: bound to a VINDEX2 vindex | ❌ | ✅ (§3.5.4) |
| VERIFY … | ✅ takes paths; needs no binding | ✅ | ✅ (§3.9) |
| SHOW TENSORS, EXPORT WEIGHT, CAPTURE `<site>` … TO | ❌ V3 statements | ❌ | ✅ (§2.8) |
| ATTENTION, INDUCTION, PREVIOUS TOKEN, COMPARE RESIDUAL, LENS, CAPTURE … AS, INFER … PROBE / WATCH / SCORE / WITH | ❌ | ❌ | ✅ through the decode session (§3.11) |
| LET, SHOW PROMPTS, SHOW CAPTURES, EXPORT / IMPORT CAPTURE | ✅ need no model | ✅ | ✅ (§3.11) |
| HELP | ✅ needs no binding | ✅ | ✅ (§3.10) |

A VINDEX3 refusal is a *capability* statement, not a format apology:
the error names what the binding supports. Since V3-LQL-3A the browse
surface (SELECT / DESCRIBE / WALK / EXPLAIN WALK / SHOW …) executes on
V3 through the container's own semantic roles. Since V3-LQL-3B the
default (KNN) INSERT, DELETE, UPDATE, MERGE, and the patch lifecycle
execute too: the container stays immutable on disk and edits live in a
**knowledge overlay** addressed by semantic identity — entity-keyed
retrieval entries plus feature-slot meta overrides and tombstones
carrying V2's tombstone/resurrection contract — with the KNN key
captured from the plan's own execution taps and the same `.vlp` patch
language V2 speaks: one patch file applies to either format
— vector-bearing compose edits included since the compose rung: the
overlay's gate/up rows and down columns reach execution through the
**operand-source seam** (base representation + overlay override →
effective operand), so a compose install alters what the program
computes, WALK surfaces the slot, TRACE observes the same effective
program, and REMOVE PATCH returns execution bit-for-bit to baseline.
¹ The V3 compose install runs V2's full pipeline — clean-base capture
(normed FFN-input tap), decoy suppression, batch refine from raw
captures, probability-band balance, and the cross-fact regression
check — with V2 as the staged parity oracle (identical scripts emit
equivalent patches; directions within 1e-5, identical balance
decisions).
² `COMPILE CURRENT INTO VINDEX` on V3 materialises the overlay's
effective operands into rewritten segments (untouched segments
hard-linked), carries L0 knowledge as `knn_store.bin`, and the result
binds with a zero-override overlay — behaviour comes from the stored
bytes (equivalence-gated: INFER/GENERATE/TRACE/WALK exact). Refusals
follow the derived-annotation authority: tombstones and meta-only
relabels have no clean-container form and refuse rather than drop.
³ V3 `DIFF` reports **model facts** — knowledge edges, feature-slot
value changes (gate row / up row / down column), representation-level
tensor changes, metadata — comparing EFFECTIVE states (`CURRENT` = the
bound container plus its overlay). Gated as the COMPILE oracle in
reverse: an overlay and its bake diff identically against any third
side and diff each other as equivalent, while `DIFF … PHYSICAL` (the
subordinate segment-hash report) shows the rewrite. Mixed-generation
diffs and `INTO PATCH` are later rungs.
⁴ `COMPACT INTO VINDEX` preserves meaning exactly while reorganising
storage (today: garbage collection — unreferenced files dropped and
named, referenced segments carried byte-identically). The logical
DIFF is its proof instrument (`SemanticDiff(input, output) = ∅`), and
it refuses while the session holds any pending edit, of knowledge or of
stored weights (`UPDATE WEIGHTS`, `REMOVE DIRECTION`, `ADD LOW RANK`,
staged directly or by an applied patch): COMPILE materialises
meaning, COMPACT reorganises it — never a second compiler. Knowledge
the bound container already carries (`knn_store.bin`) is not an edit
and is carried, and so is a weight-patched container's ledger
(`weight_patches.json`).
The whole-language sweep test
(`tests/vindex3_lql.rs::every_statement_is_sensible_on_a_v3_binding`)
pins that every statement either executes or refuses this way — never
a panic, never a misleading "no backend loaded". Two forms that name a
path instead of the binding are outside that sweep and do answer
`No backend loaded` for a VINDEX3 container: `COMPILE "<container>" INTO …`
(the path form reads a VINDEX2 vindex; bind the container with `USE` and
compile `CURRENT`) and `STATS "<path>"` with nothing bound (the path is
parsed and ignored; `STATS` describes the bound session).

The capability list a VINDEX3 binding prints (the `Supported:` line of
`USE`, `Capabilities:` in `STATS`, and the refusal above) is not a list
kept beside the executor. It is every statement of the help catalogue
(§3.10) whose page does not require a VINDEX2 vindex, so it names
`REMOVE DIRECTION`, `ADD LOW RANK`, `DISCARD WEIGHT EDITS`, the `VERIFY`
statements and `HELP` with everything else, and `USE` follows it with
where the syntax is (`HELP;`). On a container without `tokenizer.json`,
`USE` also names the statements that will be refused for that reason.

### 4.3 Promotion: Weights → Vindex

Direct weight access is the on-ramp. When someone hits a mutation, LQL nudges:

```
larql> USE MODEL "google/gemma-3-4b-it";
Using model: google/gemma-3-4b-it (8.1 GB, live weights)

larql> INSERT INTO EDGES (entity, relation, target)
   ...   VALUES ("John Coyle", "lives-in", "Colchester");
Error: INSERT requires a vindex. Run:
  EXTRACT MODEL "google/gemma-3-4b-it" INTO "gemma3-4b.vindex";
  USE "gemma3-4b.vindex";
```

### 4.4 The VINDEX3 Binding

A VINDEX3 container is an **executable model program**: a closed,
operand-verified `ComponentOpPlan` plus the operand bytes it names.
The binding holds the opened runtime and (when the container carries
`tokenizer.json`) the text capability — structurally no
`ModelWeights`, `VectorIndex`, or `ModelArchitecture`, so the V2
paths are unreachable from it, not merely avoided.

Statement semantics on a V3 binding:

- `USE "container"` — binds on the container's generation marker and
  reports the container's self-declared name (`index.model`).
- `STATS` — the program's authority: generation, component, execution
  closure, layer count, sliding/full attention split, plan-derived KV
  geometry, output head, tokenizer capability, supported statements.
- `SHOW LAYERS` — per-layer attention facts off the plan (mode,
  window, Q/KV heads, head dim).
- **Browse (V3-LQL-3A)** — `SELECT` / `DESCRIBE` / `WALK` /
  `EXPLAIN WALK` / `SHOW RELATIONS/FEATURES/ENTITIES` run against the
  container's **query surface**
  (`format::vindex3::knowledge::KnowledgeView`): semantic roles
  (`feature_gate`, `feature_down`, `embedding`) bound to the
  executable plan's operands and loaded through the same operand
  store execution uses. No `VectorIndex` is manufactured and no V2
  loader runs. Annotation semantics match the V2 extractor's
  user-visible contract (`embed · feature_down`, top logit as
  `c_score`), pinned by the **V2→V3 LQL compatibility gate**
  (`tests/vindex3_v2_parity.rs`): one checkpoint realised as both
  formats must report the same logical results for the same script —
  reads (feature space, walks, DESCRIBE), mutations (identical
  INSERT/DELETE/UPDATE/MERGE scripts leave identical logical state),
  and patch stacking (replay order determines visible state). The gate
  is the release criterion: VINDEX3 does not become the default
  binding until every statement family V2 promises is green in it.
- `INFER "…" [TOP n]` — single-step top-k next-token prediction from
  batch-prefill logits. `INFER "…" GENERATE n` — greedy continuation
  through the proven runtime seam (batch prefill into caller-owned
  continuation state, resumed decode). Requires the tokenizer
  capability; a tokenizer-less container binds and answers
  `STATS`/`EXPLAIN` but refuses text inference.
- `EXPLAIN INFER "…"` — static, deterministic rendering of the
  structured `ExplainPlan` (larql-inference): execution-ordered ops
  per layer, attention geometry, FFN kind, continuation geometry, and
  operand provenance (`object → tensor → dtype/shape` — the exact
  coordinates the operand store resolves at execution time). No
  tokens run.
- `TRACE "…"` — the observational trace: subscribers on the canonical
  executor's step boundaries, then the greedy next token. Gated
  bit-identical to untraced execution.

Everything else refuses with the capability list. The refusals are
the seed of a future `ModelCapabilities` surface, deliberately left
as plain declared facts until `WALK`/`PATCH`-class pressure shapes
the type.

### 4.5 Capability Profiles

A **capability profile** constrains what a session may execute. It is
orthogonal to §4.2's backend capabilities: the backend matrix says what
a binding *can* serve, the profile says what this session is *allowed*
to ask of it. Both produce capability statements, never apologies.

```
Session::set_profile(CapabilityProfile::PublicExplorer)
```

The judgement runs at the head of `Session::execute` — after parsing,
before any execution, ahead of the remote-transport fork, over the
whole pipe tree. A statement a profile refuses returns
`LqlError::Refused` (an embedding server maps it to 403: nothing
failed; the profile does not serve this) and never begins: no
auto-patch starts, no backend is consulted, no bytes are read.

Two profiles exist:

- **`FULL`** (default) — the whole language. The REPL's profile.
- **`PUBLIC_EXPLORER`** — the public read surface, designed for a
  hardened endpoint serving an immutable container:

  | Permitted | Refused |
  |---|---|
  | `SHOW COMPONENTS / REPRESENTATIONS / TENSORS / PROVENANCE / AUTHORITY` | `INSERT / DELETE / UPDATE / MERGE / REBALANCE` |
  | `SHOW RELATIONS / LAYERS / FEATURES / ENTITIES / MODELS` | `USE / EXTRACT / COMPILE / DIFF` (filesystem paths) |
  | `DESCRIBE / WALK / SELECT / EXPLAIN / STATS` | `BEGIN / SAVE / APPLY / REMOVE PATCH`, `SHOW PATCHES` |
  | `INFER "<text>" [TOP n]`, `INFER GENERATE ≤ 32` | `COMPACT` family, `SHOW COMPACT STATUS`, `TRACE` |
  | | `INFER` with `PROBE`, `WATCH`, `SCORE`, `WITH`, `COMPARE`, `ROUTE VERIFY`, or a `TOKENS (…)` / named prompt |
  | | `EXPORT WEIGHT`, `CAPTURE <site> … TO` (write files) |
  | | every §3.11 statement: `LET`, `SHOW PROMPTS / CAPTURES`, `ATTENTION`, `INDUCTION`, `PREVIOUS TOKEN`, `COMPARE RESIDUAL`, `LENS`, the `CAPTURE … AS` forms, `EXPORT / IMPORT CAPTURE` |
  | `HELP`, `HELP <topic>` (documentation: reads no session state) | `UPDATE WEIGHTS`, `REMOVE DIRECTION`, `ADD LOW RANK`, `DISCARD WEIGHT EDITS`, `VERIFY …` |

  The binding sequence is the embedding surface's: bind the published
  container under `FULL` (USE is a lifecycle statement the public
  profile refuses precisely because it names filesystem paths), then
  tighten to `PUBLIC_EXPLORER` before the first foreign statement.
  Note `SHOW MODELS` lists the process working directory — a public
  deployment's working directory *is* its published catalogue.

The `PUBLIC_EXPLORER` arm is an exhaustive `match` over `Statement`,
mirroring the plan-capability module's fail-closed rule: a new
statement does not compile until someone decides whether the public
surface serves it. An unlisted statement defaulting to *allowed* is
the one wrong default for a public endpoint.

---

## 5. Label Architecture

Feature labels come from the `larql-knowledge` project and are stored in the vindex as JSON files. The engine reads them; it does not produce them.

### 5.1 Label Sources (Priority Order)

| Priority | Source | Confidence | Layer Band | Description |
|----------|--------|------------|------------|-------------|
| 1 | Probe-confirmed | Highest | Knowledge | Model inference confirmed this feature encodes this relation |
| 2 | Wikidata output matching | High | Knowledge | Cluster outputs match Wikidata objects |
| 3 | WordNet output matching | High | Syntax | Cluster outputs match WordNet pairs |
| 4 | AST output matching | High | Syntax | Cluster outputs match code AST pairs |
| 5 | Entity pattern detection | Medium | Any | Cluster members match known lists (country, language, month, number) |
| 6 | Morphological detection | Medium | Syntax | Cluster members are short suffixes/prefixes |
| 7 | TF-IDF top tokens | Low | Any | Fallback: most distinctive tokens in the cluster |

### 5.2 Vindex File Layout

The vindex IS the model, reorganised for queryability. No data is duplicated — each weight matrix is stored once in its optimal format.

```
gemma3-4b.vindex/

  # ═══ Query Index (the vindex core) ═══
  # These are the model's FFN + embedding weights in a queryable format.
  # WALK, DESCRIBE, SELECT, EXPLAIN WALK use only these files.
  
  gate_vectors.bin            # W_gate rows per layer (KNN index)
                              # ~3.3 GB (f32) or ~1.7 GB (f16)
  
  embeddings.bin              # W_embed matrix (token lookup)
                              # ~2.5 GB (f32) or ~1.3 GB (f16)
  
  down_meta.bin               # W_down decoded: per-feature top token IDs + scores
                              # ~2 MB (binary) — replaces 160 MB JSONL
  
  # ═══ Inference Weights (for INFER, not duplicated) ═══
  # Only the weights NOT already in the query index.
  # INFER loads these in addition to the query index.
  
  attn_weights.bin            # Q, K, V, O attention matrices per layer
                              # ~3 GB (f16)
  
  # ═══ Compile Weights (for COMPILE, not duplicated) ═══
  # Additional weights needed to reconstruct full safetensors.
  
  up_weights.bin              # W_up per layer
                              # ~3.3 GB (f16)
  
  norms.bin                   # LayerNorm parameters per layer
                              # ~1 MB
  
  lm_head.bin                 # Output projection (unembed)
                              # ~1.3 GB (f16) — or shared with embeddings if tied
  
  # ═══ Metadata & Labels ═══
  
  index.json                  # Config: layers, hidden_size, vocab_size,
                              # component manifest, build info
  tokenizer.json              # Tokenizer (~32 MB)
  relation_clusters.json      # Cluster centres, labels, counts
  feature_clusters.jsonl      # Per-feature cluster assignments
  feature_labels.json         # Probe-confirmed labels (from larql-knowledge)
```

**Size by use case:**

| Use Case | Files Loaded | Size (f16) | Size (f32 current) |
|----------|-------------|------------|-------------------|
| Browse only (WALK, DESCRIBE, SELECT) | gate + embed + down_meta + labels | ~3 GB | ~6 GB |
| Browse + Inference (+ INFER) | Above + attn_weights | ~6 GB | ~9 GB |
| Full (+ COMPILE) | All files | ~10 GB | ~16 GB |

**Compared to original model:**

```
Original HuggingFace model (f16):    ~8 GB
Vindex browse-only (f16):            ~3 GB  (62% smaller)
Vindex browse + infer (f16):         ~6 GB  (25% smaller)
Vindex full (f16):                   ~10 GB (25% larger, but queryable + compilable)
```

Each component loads lazily — DESCRIBE never touches attention weights, INFER never touches up_weights. The vindex grows from 3GB to 10GB as you need more capabilities, but the browse-only core is always small.

**Deduplication principle:** gate_vectors.bin IS W_gate. embeddings.bin IS W_embed. They are not copies — they are the canonical storage. COMPILE reads gate_vectors.bin to reconstruct W_gate in safetensors format. No data is stored twice.

### 5.3 Layer-Aware Matching

| Layer Band | Name | Reference Databases | Typical Relations |
|------------|------|--------------------|--------------------|
| Syntax (early layers) | Morphological + Syntactic | Morphological lexicon, WordNet, English grammar, AST pairs | plural, gerund, synonym, determiner→noun, py:function_def |
| Knowledge (middle layers) | Factual + Relational | Wikidata triples, probe labels | capital, language, continent, occupation, genre |
| Output (late layers) | Formatting | None (formatting) | TF-IDF fallback only |

Layer band boundaries are model-specific and stored in `index.json`:

```json
{
  "layer_bands": {
    "syntax": [0, 13],
    "knowledge": [14, 27],
    "output": [28, 33]
  }
}
```

Default boundaries are computed during EXTRACT by analysing feature distributions. Models with more layers have wider bands. The boundaries can be overridden manually.

**Example boundaries by model:**

| Model | Layers | Syntax | Knowledge | Output |
|-------|--------|--------|-----------|--------|
| Gemma 3 4B | 34 | 0-13 | 14-27 | 28-33 |
| Llama 3 8B | 32 | 0-12 | 13-25 | 26-31 |
| Llama 3 70B | 80 | 0-30 | 31-65 | 66-79 |
| Mistral 7B | 32 | 0-12 | 13-25 | 26-31 |
| GPT-2 | 12 | 0-4 | 5-9 | 10-11 |

These are estimates. The actual boundaries are discoverable via `SHOW LAYERS` — the layer where factual features start appearing marks the syntax/knowledge boundary.

### 5.4 DESCRIBE Output Format

**Brief (default):** compact, top edges only.

```
larql> DESCRIBE "France";
France
  Edges (L14-27):
                 → Paris                    9.2  L27
                 → français                14.7  L23
                 → Europe                  14.4  L25
```

**Verbose:** relation labels in brackets, also-tokens, layer ranges.

```
larql> DESCRIBE "France" VERBOSE;
France
  Edges (L14-27):
    [capital]      → Paris                    9.2  L27      1x  also: Francia, París
    [language]     → français                14.7  L23      1x  also: French, oiseaux
    [continent]    → Europe                  14.4  L10-25   4x  also: Belgique, Lesotho
    [—]            → Spain                   13.3  L18      1x  also: España, Germany
    [—]            → Senegal                  9.4  L16      1x  also: Algeria, Moroccan
    [—]            → Channel                  7.2  L26      1x  also: channels, Channels
  Output (L28-33):
    [—]            → French                  35.2  L15-32   8x  also: Conseil
    [—]            → European                11.9  L11-33   7x  also: EUROPE, Euro, German
```

Labelled features show `[relation]` (from probe or cluster). Unlabelled features show `[—]` — model-discovered associations the probes didn't cover. The `also:` column shows what cluster each feature belongs to.

**Raw:** no labels, pure model signal.

```
larql> DESCRIBE "France" RAW;
France
  Edges (L14-27):
                 → Paris                    9.2  L27      1x  also: Francia, París
                 → français                14.7  L23      1x  also: French, oiseaux
                 → Europe                  14.4  L10-25   4x  also: Belgique, Lesotho
```

---

## 6. Pipe Operator

LQL supports `|>` to chain statements. The output of the left statement becomes context for the right.

```sql
WALK "The capital of France is" TOP 5
    |> EXPLAIN WALK "The capital of France is";

DESCRIBE "France"
    |> DIFF WITH "llama3-8b.vindex";
```

---

## 7. The Demo Script

One terminal. One language. The full loop.

```sql
-- ═══════════════════════════════════════════════════════
-- ACT 1: DECOMPILE
-- ═══════════════════════════════════════════════════════

EXTRACT MODEL "google/gemma-3-4b-it"
    INTO "gemma3-4b.vindex"
    WITH ALL;
-- Extracts browse index + inference weights + compile weights (~10 GB)

USE "gemma3-4b.vindex";
STATS;

-- ═══════════════════════════════════════════════════════
-- ACT 2: INSPECT
-- ═══════════════════════════════════════════════════════

SHOW RELATIONS WITH EXAMPLES;

DESCRIBE "France" VERBOSE;
-- France
--   Edges (L14-27):
--     [capital]      → Paris                    9.2  L27      1x  also: Francia, París
--     [language]     → français                14.7  L23      1x  also: French, oiseaux
--     [continent]    → Europe                  14.4  L10-25   4x  also: Belgique, Lesotho
--     [—]            → Spain                   13.3  L18      1x  also: España, Germany

DESCRIBE "Einstein" VERBOSE;
-- Einstein
--   Edges (L14-27):
--     [—]            → phys                     7.1  L27      1x  also: physics, quantum
--     [—]            → astronomy                6.1  L25      1x  also: planets, science

DESCRIBE "def" SYNTAX;
-- def
--   py:function_def → init, forward, main  (ast)

-- ═══════════════════════════════════════════════════════
-- ACT 3: WALK + INFER
-- ═══════════════════════════════════════════════════════

WALK "France" TOP 10;

EXPLAIN WALK "The capital of France is";

INFER "The capital of France is" TOP 5 COMPARE;
-- Walk prediction:  Is (99.88%)  — no attention, wrong
-- Infer prediction: Paris (97.91%) — with attention, correct

-- ═══════════════════════════════════════════════════════
-- ACT 4: EDIT
-- ═══════════════════════════════════════════════════════

DESCRIBE "John Coyle";
-- John Coyle
--   (no edges found)

INSERT INTO EDGES
    (entity, relation, target)
    VALUES ("John Coyle", "lives-in", "Colchester");

DESCRIBE "John Coyle";
-- John Coyle
--   lives-in → Colchester  (inserted)

-- ═══════════════════════════════════════════════════════
-- ACT 5: RECOMPILE
-- ═══════════════════════════════════════════════════════

DIFF "gemma3-4b.vindex" CURRENT;
-- 1 edge added: John Coyle → lives-in → Colchester

COMPILE CURRENT
    INTO MODEL "gemma3-4b-edited/"
    FORMAT safetensors;
-- Compiling 348,161 features across 34 layers...
-- Written: gemma3-4b-edited/model.safetensors
```

---

## 8. Implementation Notes

### 8.1 Parser Architecture

```
Input string
    → Lexer (tokenise keywords, strings, numbers, operators)
    → Parser (recursive descent, one statement at a time)
    → AST (Statement enum with variants per statement type)
    → Executor (dispatches to larql-core / larql-inference / larql-models)
```

The parser and executor live in `larql-lql`, organized as modular
subfiles. Each LQL verb gets its own file; orchestrator modules are
kept tight so the top-down flow reads clearly.

```
src/
  lib.rs                    Module exports
  ast.rs                    AST definitions (Statement enum + support types)
  error.rs                  Error types
  lexer.rs                  Tokenizer (90+ keywords)
  relations.rs              Relation classifier + label loader
  repl.rs                   REPL & batch runner
  help/                     HELP: topics, the catalogue (one file per group), lookup, rendering
  parser/
    mod.rs                  Parser struct, dispatch, parse()
    lifecycle.rs            EXTRACT, COMPILE, DIFF, USE, COMPACT
    query.rs                WALK, INFER, SELECT, DESCRIBE, EXPLAIN
    mutation.rs             INSERT (ALPHA, MODE), DELETE, UPDATE, MERGE, REBALANCE
    patch.rs                BEGIN/SAVE/APPLY/REMOVE PATCH + DIFF INTO PATCH
    trace.rs                TRACE
    introspection.rs        SHOW + STATS (includes COMPACT STATUS, ENTITIES)
    help.rs                 HELP [<topic>]
    attention.rs            LET, ATTENTION, INDUCTION, CAPTURE VALUES/KEYS/HEAD OUTPUT, EXPORT/IMPORT CAPTURE;
                            the prompt, head, PROBE, WATCH, SCORE and WITH <edit> forms INFER shares (incl. EDGE … WHEN)
    residual.rs             PREVIOUS TOKEN, COMPARE RESIDUAL, LENS, CAPTURE RESIDUAL/POST_ATTENTION
    site.rs                 CAPTURE SITE … MEAN, the SITE edit and its value expressions
    capture.rs              CAPTURE: dispatches the named forms, parses CAPTURE <site> … TO "<file>.npy"
    export.rs               EXPORT: EXPORT WEIGHT, or EXPORT CAPTURE
    expected.rs             Parse errors that name what was expected (from the help catalogue)
    helpers.rs              Token utilities, value/field/condition parsers
    tests/                  Parser tests
  executor/
    mod.rs                  Session + execute() dispatch + patch session helpers
    backend.rs              Backend enum (Vindex/Weight/Remote) + require_* accessors
    helpers.rs              format_number/format_bytes/dir_size, content-token filter
    compact.rs              COMPACT MINOR / MAJOR (tier promotion)
    remote.rs               HTTP forwarding for the Remote backend
    trace.rs                TRACE executor
    introspection.rs        SHOW + STATS + SHOW COMPACT STATUS + SHOW ENTITIES
    lifecycle/
      mod.rs                submodule declarations
      use_cmd.rs            USE
      extract.rs            EXTRACT
      stats.rs              STATS
      diff.rs               DIFF [INTO PATCH]
      compile/
        mod.rs              exec_compile dispatch + MEMIT fact collector
        into_model.rs       COMPILE INTO MODEL (MEMIT-gated via LARQL_MEMIT_ENABLE)
        into_vindex.rs      COMPILE INTO VINDEX + collision detection
        bake.rs             patch_{down,gate,up}_weights + apply_memit_deltas + tests
    query/
      mod.rs                shared resolve_bands helper
      walk.rs               WALK
      infer.rs              INFER
      describe.rs           DESCRIBE (MoE path + describe_* helpers)
      select.rs             SELECT {EDGES, FEATURES, ENTITIES} + NEAREST TO
      explain.rs            EXPLAIN WALK
      infer_trace.rs        EXPLAIN INFER (attention + logit lens)
    mutation/
      mod.rs                submodule declarations
      delete.rs             DELETE
      update.rs             UPDATE
      merge.rs              MERGE
      rebalance.rs          REBALANCE
      insert/
        mod.rs              exec_insert orchestrator
        knn.rs              MODE KNN (KnnStore retrieval override)
        plan.rs             Phase 1 — target embed + layer selection
        capture.rs          Phase 1b — canonical + decoy residual capture
        compose.rs          Phase 2 — install_slots + cliff-breaker refine + tests
        balance.rs          Phase 3 — balance + cross-fact regression check
    attention/              The §3.11 statements: names.rs (LET, SHOW PROMPTS/CAPTURES), inspect.rs (ATTENTION),
                            induction.rs, previous.rs, compare.rs, lens.rs, capture.rs (CAPTURE VALUES/KEYS,
                            EXPORT/IMPORT CAPTURE), heads.rs (CAPTURE HEAD OUTPUT, OUTPUT/ZERO/EDGE),
                            carriers.rs (CAPTURE RESIDUAL), sites.rs (CAPTURE SITE, WITH SITE), infer.rs
                            (INFER's stepped path), runner.rs (the shared decode runner)
    vindex3/                VINDEX3-only statements: weights.rs (UPDATE WEIGHTS, REMOVE DIRECTION,
                            DISCARD WEIGHT EDITS), low_rank.rs (ADD LOW RANK), tensors.rs (SHOW TENSORS),
                            export_weight.rs, capture/ (CAPTURE <site> … TO), generate.rs (INFER … GENERATE)
    facts/                  Asserted-fact identity (FACT-ID-1): UPDATE/DELETE by entity + relation
    verify.rs               VERIFY REPRESENTATION/OPERATOR/PATCH/LEDGER
    patch_statements.rs     BEGIN/SAVE/APPLY/REMOVE PATCH, SHOW PATCHES
    tests/                  Executor tests
json_batch.rs               larql lql --json (§3.11)
```

The tree above is a guide; the source directory wins where they differ.

### 8.2 AST

Canonical definition lives in `crates/larql-lql/src/ast.rs`. The shape
below is kept in sync with the real enum — if they diverge, the source
file wins.

```rust
pub enum Statement {
    // ── Lifecycle ──
    Extract { model: String, output: String,
              components: Option<Vec<Component>>, layers: Option<Range>,
              extract_level: ExtractLevel },
    Compile { vindex: VindexRef, output: String,
              format: Option<OutputFormat>, target: CompileTarget,
              on_conflict: Option<CompileConflict> },
    Diff { a: VindexRef, b: VindexRef, layer: Option<u32>,
           relation: Option<String>, limit: Option<u32>,
           into_patch: Option<String> },
    Use { target: UseTarget },

    // ── Query ──
    Walk { prompt: String, top: Option<u32>, layers: Option<Range>,
           mode: Option<WalkMode>, compare: bool },
    Infer { prompt: String, top: Option<u32>, compare: bool },
    Select { source: SelectSource, fields: Vec<Field>,
             conditions: Vec<Condition>, nearest: Option<NearestClause>,
             order: Option<OrderBy>, limit: Option<u32> },
    Describe { entity: String, band: Option<LayerBand>,
               layer: Option<u32>, relations_only: bool,
               mode: DescribeMode },
    Explain { prompt: String, mode: ExplainMode, layers: Option<Range>,
              band: Option<LayerBand>, verbose: bool, top: Option<u32>,
              relations_only: bool, with_attention: bool },

    // ── Mutation ──
    Insert { entity: String, relation: String, target: String,
             layer: Option<u32>, confidence: Option<f32>,
             alpha: Option<f32>, mode: InsertMode },
    Delete { conditions: Vec<Condition> },
    Update { set: Vec<Assignment>, conditions: Vec<Condition> },
    Merge { source: String, target: Option<String>,
            conflict: Option<ConflictStrategy> },
    Rebalance { max_iters: Option<u32>, floor: Option<f32>,
                ceiling: Option<f32> },

    // ── Introspection ──
    ShowRelations { layer: Option<u32>, with_examples: bool,
                    mode: DescribeMode },
    ShowLayers { range: Option<Range> },
    ShowFeatures { layer: u32, conditions: Vec<Condition>,
                   limit: Option<u32> },
    ShowEntities { layer: Option<u32>, limit: Option<u32> },
    ShowModels,
    Stats { vindex: Option<String> },
    ShowCompactStatus,
    CompactMinor,
    CompactMajor { full: bool, lambda: Option<f32> },

    // ── Patch ──
    BeginPatch { path: String },
    SavePatch,
    ApplyPatch { path: String },
    ShowPatches,
    RemovePatch { path: String },

    // ── Trace ──
    Trace { prompt: String, answer: Option<String>, decompose: bool,
            layers: Option<Range>, positions: Option<TracePositionMode>,
            save: Option<String> },

    // ── Pipe ──
    // ── Help ──
    Help { topic: Option<String> },

    Pipe { left: Box<Statement>, right: Box<Statement> },
}

pub enum VindexRef { Path(String), Current }

pub enum UseTarget {
    Vindex(String),
    Model { id: String, auto_extract: bool },
    Remote(String),
}

pub enum LayerBand { Syntax, Knowledge, Output, All }

// DESCRIBE's output default is Brief (compact). Verbose / Raw are
// opt-in via the VERBOSE / RAW keyword on the DESCRIBE statement.
pub enum DescribeMode { Verbose, Brief, Raw }

pub enum ExplainMode { Walk, Infer }
pub enum WalkMode { Hybrid, Pure, Dense }
pub enum OutputFormat { Safetensors, Gguf }
pub enum CompileTarget { Model, Vindex }
pub enum CompileConflict { LastWins, HighestConfidence, Fail }
pub enum ConflictStrategy { KeepSource, KeepTarget, HighestConfidence }
pub enum Component { FfnGate, FfnDown, FfnUp, Embeddings, AttnOv, AttnQk }
pub enum SelectSource { Edges, Features, Entities }
pub enum TracePositionMode { Last, All }

// INSERT install mode. Default is Knn (Architecture B retrieval
// override). Compose is the FFN-overlay install validated in
// ~/chris-source/chris-experiments/compilation/14_vindex_compilation
pub enum InsertMode { Knn, Compose }

pub enum ExtractLevel {
    Browse,     // Default: gate + embed + down_meta (~3 GB)
    Inference,  // + attention weights (~6 GB)
    All,        // + up, norms, lm_head (~10 GB, enables COMPILE)
}
```

> **Note.** `Rebalance`, `ShowEntities`, `ShowCompactStatus`,
> `CompactMinor`, `CompactMajor`, the full patch family, `Trace`, and
> `UseTarget::Remote` were added after the first-cut AST; `InsertMode`,
> `alpha` on `Insert`, `on_conflict` on `Compile`, `into_patch` on
> `Diff`, and `SelectSource` on `Select` are likewise additions. Any
> earlier external doc that lists a smaller enum is stale. Since then the
> VINDEX3 statements (`UpdateWeights`, `RemoveDirection`, `AddLowRank`,
> `DiscardWeightEdits`, `ShowComponents`, `ShowRepresentations`,
> `ShowTensors`, `ShowProvenance`, `ShowAuthority`, `ExportWeight`,
> `Capture`, `CompactInto`, the four `Verify*`) and the §3.11 family
> (`Let`, `ShowPrompts`, `ShowCaptures`, `Attention`, `Induction`,
> `CaptureRows`, `CaptureHeadOutput`, `CaptureResidual`, `CaptureSite`,
> `PreviousToken`, `CompareResidual`, `Lens`, `ExportCapture`,
> `ImportCapture`) and `Help` were added, and `Infer`'s prompt became a
> `Prompt` with an `InferAnalysis`; the enum shown above is abridged.
> `Statement::verb` in `ast.rs` lists every variant.

### 8.3 Crate Mapping

| Statement | Crate | Function |
|---|---|---|
| EXTRACT | `larql-models` | Read safetensors → write vindex |
| COMPILE | `larql-models` | Read vindex → write safetensors |
| WALK | `larql-inference` | Gate KNN on VectorIndex |
| INFER | `larql-inference` | predict_with_ffn (attention + walk FFN) |
| SELECT | `larql-core` | Edge query on graph |
| INSERT/DELETE/UPDATE | `larql-core` | Graph mutation |
| DESCRIBE | `larql-inference` | Multi-layer gate KNN + label lookup |
| EXPLAIN | `larql-inference` | Walk/infer with trace capture |
| MERGE | `larql-core` | Graph union |
| DIFF | `larql-core` | Graph comparison |
| SHOW/STATS | `larql-core` + `larql-models` | Metadata queries |
| USE | `larql-lql` | Session state |

### 8.4 Implementation Status

| Component | Status |
|---|---|
| LQL Parser | ✅ Done — recursive descent, 90+ keywords, modular subfiles |
| REPL | ✅ Done — rustyline, history, multi-line, help |
| HELP / HELP <topic> | ✅ Done — catalogue checked against the parser; drives the `USE` banner and parse errors (§3.10) |
| USE / STATS | ✅ Done — vindex loading, stats display |
| SHOW (RELATIONS, LAYERS, FEATURES, MODELS) | ✅ Done |
| SELECT / DESCRIBE | ✅ Done — vindex edge query, layer band grouping |
| DESCRIBE layer bands (SYNTAX/KNOWLEDGE/OUTPUT/ALL) | ✅ Done — all bands, per-family boundaries from config |
| WALK / EXPLAIN WALK | ✅ Done — gate KNN, per-layer feature trace |
| INFER | ✅ Done — full forward pass with walk FFN (requires `--include-weights`) |
| EXPLAIN INFER | ✅ Done — inference trace with relation labels |
| Label loading (feature_labels.json) | ✅ Done — probe-confirmed labels override cluster labels |
| Cluster-based labels (relation_clusters.json) | ✅ Done — k=512, offset clustering, Wikidata + WordNet + pattern matching |
| EXTRACT | ✅ Done — full pipeline: gate, embed, down_meta, clustering, split weights |
| INSERT | ✅ Done — cluster-centre gate synthesis, auto-layer, patch overlay (base readonly) |
| DELETE | ✅ Done — by layer+feature or entity match, patch overlay |
| UPDATE | ✅ Done — target/confidence update, patch overlay |
| COMPILE INTO VINDEX | ✅ Done — bake_down patches into clean vindex |
| COMPILE INTO MODEL | ✅ Done — reconstructs safetensors from split weight files |
| DIFF | ✅ Done — feature-level comparison, INTO PATCH export |
| MERGE | ✅ Done — graph union with KeepSource/KeepTarget/HighestConfidence strategies |
| BEGIN/SAVE/APPLY/SHOW/REMOVE PATCH | ✅ Done — full patch lifecycle |
| Auto-patch on mutation | ✅ Done — INSERT/DELETE/UPDATE auto-start anonymous patch session |
| INSERT MODE {KNN, COMPOSE} | ✅ Done — KNN default (Architecture B), COMPOSE FFN-overlay validated exp 14 |
| REBALANCE | ✅ Done — global fixed-point rebalance over compose installs |
| COMPACT MINOR / MAJOR | ✅ MINOR: L0 → L1, atomic and recorded; MAJOR refused (B6 D2); `SHOW COMPACT STATUS` |
| SHOW ENTITIES | ✅ Done — named-entity scan across loaded layers |
| TRACE | ✅ Done — residual decomposition with FOR/DECOMPOSE/POSITIONS/SAVE |
| Readonly base | ✅ Done — base vindex files never modified, all edits via PatchedVindex overlay |
| Split weight files | ✅ Done — attn, up, down, norms, lm_head (no gate duplication) |
| f16 storage | ✅ Done — `--f16` flag, halves file sizes |
| Vindexfile | ✅ Done — declarative builds (FROM + PATCH + INSERT), `larql build` CLI |
| USE REMOTE | ✅ Done — HTTP client to larql-server, all queries forwarded with the session id; mutations and patches are per-session on the server |
| `larql serve` | ✅ Done — HTTP/gRPC server, all endpoints, multi-model, per-session patches |
| WeightBackend (USE MODEL) | ✅ Done — direct safetensors, INFER/EXPLAIN INFER/STATS; browse ops guide to EXTRACT |
| GGUF output format | 🔴 Planned — COMPILE INTO MODEL FORMAT gguf |
| MXFP4 browse quality | 🟡 Known limitation — gate KNN noisy for 4-bit quantized MoE; INFER works correctly |
| Gated KNN for MoE | 🔴 Planned — use SiLU(gate)×up instead of raw gate dot product for MXFP4 models |
| Residual-based DESCRIBE | 🔴 Planned — capture actual residuals for accurate MoE knowledge browse |
| Stored-weight edits (UPDATE WEIGHTS, REMOVE DIRECTION, ADD LOW RANK, DISCARD WEIGHT EDITS) | ✅ Done — VINDEX3 (§3.5.1–3.5.4) |
| VERIFY REPRESENTATION / OPERATOR / PATCH / LEDGER | ✅ Done — external verifier (§3.9) |
| Attention, residual and site statements | ✅ Done — VINDEX3 (§3.11); `WITH EDGE` is a declared approximation of the dense head |
| `larql lql --json` | ✅ Done — JSON lines for the measuring statements (§3.11) |
| DELETE removes a stored slot's computation on VINDEX3 | 🔴 Approved, not implemented (`docs/delete-semantics.md`) |

### 8.5 INSERT Semantics — How Edge Becomes Vector

When you `INSERT ("John Coyle", "lives-in", "Colchester")`:

1. **Find the relation direction.** Look up the "lives-in" cluster centre from schema discovery. The probe labels provide the geometric direction for known relations.
2. **Find the entity embedding.** Look up "John" and "Coyle" token embeddings. Combine to get the entity vector.
3. **Find the target embedding.** Look up "Colchester" token embedding.
4. **Synthesise the gate vector.** Gate direction ≈ entity embedding, scaled to match existing gate magnitudes at the target layer.
5. **Synthesise the down vector.** Down direction ≈ target embedding, scaled to match existing down magnitudes.
6. **Synthesise the up vector.** Up direction ≈ gate direction (for simple facts).
7. **Find a free feature slot.** Use an unused feature (low activation across all entities).
8. **Write the vectors.** Update gate_vectors.bin, down metadata, and up vectors in the vindex.

The relation type determines which layer to write to. Probe data shows which layers each relation type occupies (e.g., capital features cluster at L24-27, language features at L22-32).

### 8.6 Priority Order for Implementation

1. ~~LQL Parser + REPL~~ — **done**
2. ~~USE / STATS / SHOW~~ — **done**
3. ~~SELECT / DESCRIBE~~ — **done**
4. ~~WALK / EXPLAIN WALK~~ — **done**
5. ~~INFER / EXPLAIN INFER~~ — **done**
6. ~~Label loading (probe + cluster)~~ — **done**
7. ~~DESCRIBE SYNTAX / ALL LAYERS~~ — **done**
8. ~~EXTRACT~~ — **done**
9. ~~W_up extraction~~ — **done**
10. ~~INSERT~~ — **done**
11. ~~COMPILE~~ — **done**
12. ~~DIFF / DELETE / UPDATE / MERGE~~ — **done**
13. ~~WeightBackend (USE MODEL)~~ — **done**

---

## 9. The REPL

```
$ larql repl

   ╦   ╔═╗ ╦═╗ ╔═╗ ╦
   ║   ╠═╣ ╠╦╝ ║═╬╗║
   ╩═╝ ╩ ╩ ╩╚═ ╚═╝╚╩═╝
   Lazarus Query Language v0.1

larql> USE "output/gemma3-4b-full.vindex";
Using: output/gemma3-4b-full.vindex (34 layers, 348.2K features,
  model: google/gemma-3-4b-it, relations: 512 types, 143 probe-confirmed)

larql> DESCRIBE "France";
France
  Edges (L14-27):
    capital        → Paris           gate=1436.9  L27-27  1x  (probe)
    language       → French          gate=35.2    L24-32  4x  (probe)
    continent      → Europe          gate=14.4    L25-25  1x  (probe)
    borders        → Spain           gate=13.3    L18-18  1x  (probe)
    country        → Australia       gate=25.1    L26-26  1x  also: Italy, Germany, Spain
  Output (L28-33):
                   → German          gate=15.0    L30-30  1x  also: Dutch, Italian
                   → European        gate=11.9    L33-33  1x  also: Europe, Europeans

larql> INFER "The capital of France is" TOP 3;
  1. Paris                (97.91%)
  2. the                  (0.42%)
  3. a                    (0.31%)

larql> INSERT INTO EDGES (entity, relation, target)
   ...   VALUES ("John Coyle", "lives-in", "Colchester");
Inserted 1 edge. Feature F8821@L26 allocated.

larql> COMPILE CURRENT INTO MODEL "edited/" FORMAT safetensors;
Compiling 348,161 features across 34 layers...
Written: edited/model.safetensors (8.1 GB)
```

The session above is illustrative and predates the current refusals: today `COMPILE CURRENT INTO MODEL` refuses a
session holding a KNN-mode `INSERT` (the default), and the export does not currently complete
([the LQL guide](../../../docs/lql-guide.md), "Recompile"). The banner's version is not the language version.

`help` (no semicolon) prints the statement overview `HELP;` prints, followed by the REPL's own commands
(`clear`, `exit`). `HELP <topic>;` is an ordinary statement and works at the prompt (§3.10). The REPL keeps
running after a failed statement, does not refuse writes after one, and exits 0 whatever happened: use
`larql lql` when a script must act on failure (§3.9, exit status).

---

## 10. Integration with larql-knowledge

The `larql-knowledge` project produces all label artifacts. The engine consumes them.

### 10.1 Label Merge Command

```bash
# After running probes in larql-knowledge:
larql label <vindex_path> \
  --probes <path_to_feature_labels.json> \
  --triples <path_to_wikidata_triples.json> \
  --wordnet <path_to_wordnet_relations.json> \
  --ast <path_to_ast_dir>
```

### 10.2 What the Engine Reads

| File | Produced by | Used for |
|------|-------------|----------|
| `feature_labels.json` | `larql-knowledge` probe pipeline | Probe-confirmed per-feature labels |
| `relation_clusters.json` | `larql` vindex build + `larql-knowledge` triples/WordNet | Cluster-based labels |
| `feature_clusters.jsonl` | `larql` vindex build | Per-feature cluster assignments |

### 10.3 Additive Updates

Labels are additive. New probes add new feature labels without removing existing ones. New triples improve cluster labels for unprobed features. The `larql label` command merges incrementally:

```bash
# Add new probe results — keeps existing, adds new
larql label gemma3-4b.vindex \
  --probes probes/batch2/feature_labels.json

# Re-cluster with new triples — improves cluster labels only
larql label gemma3-4b.vindex \
  --triples data/wikidata_triples_v2.json
```

---

## 11. Future Extensions (Not for V1)

### 11.1 Cross-Model DIFF

Compare what one model knows versus another about the same entity or relation. The Procrustes alignment work (0.946 cosine across models) means knowledge coordinates map between architectures.

```sql
-- What does Llama know about France that Gemma doesn't?
DIFF "gemma3-4b.vindex" "llama3-8b.vindex"
    ENTITY "France";
-- Gemma has:  capital→Paris, language→French, continent→Europe
-- Llama adds: population→67M, anthem→La Marseillaise, motto→Liberté

-- Which model has more knowledge about music?
DIFF "gemma3-4b.vindex" "llama3-8b.vindex"
    RELATION "instrument";
-- Gemma: 4 features (guitar, piano, saxophone, drums)
-- Llama: 11 features (+ violin, cello, flute, trumpet, bass, harmonica, banjo)

-- Full knowledge comparison report
DIFF "gemma3-4b.vindex" "llama3-70b.vindex"
    INTO REPORT "model-comparison.md";
```

This answers a question nobody can answer today: "what does this model know that that model doesn't?" The vindex makes it a database query instead of a research project.

### 11.2 Search Across Entities

Reverse DESCRIBE — instead of "what does the model know about France?" ask "which entities have this relation?"

```sql
-- Which entities have a capital?
SELECT entity, target FROM EDGES
    WHERE relation = "capital"
    ORDER BY confidence DESC;
-- France→Paris, Germany→Berlin, Japan→Tokyo, UK→London, ...

-- What does the model think is in Europe?
SELECT entity FROM EDGES
    WHERE relation = "continent"
    AND target = "Europe";
-- France, Germany, Spain, Italy, Poland, ...

-- Find all composers the model knows
SELECT entity, target FROM EDGES
    WHERE relation = "occupation"
    AND target LIKE "%composer%";
-- Mozart→composer, Beethoven→composer, Bach→composer, ...
```

This is full-text search across the model's entire knowledge graph. No inference, no prompting — just index lookups against the gate vectors and labels.

### 11.3 Export to Standard Knowledge Graph Formats

Dump the model's knowledge as standard graph formats, making it queryable by every graph database, SPARQL endpoint, and visualisation tool in the world.

```sql
EXPORT CURRENT
    INTO "gemma3-4b-knowledge.ttl"
    FORMAT turtle;
-- RDF triples: <France> <capital> <Paris> .
--              <France> <language> <French> .

EXPORT CURRENT
    INTO "gemma3-4b-knowledge.csv"
    FORMAT neo4j;
-- CSV import files for Neo4j: nodes.csv, relationships.csv

EXPORT CURRENT
    INTO "gemma3-4b-knowledge.jsonld"
    FORMAT json-ld;
-- JSON-LD linked data format

EXPORT CURRENT
    INTO "gemma3-4b-knowledge.graphml"
    FORMAT graphml;
-- GraphML for visualisation in Gephi, yEd, Cytoscape
```

The export includes only probe-confirmed and high-confidence cluster labels — not raw TF-IDF fallbacks. The resulting knowledge graph is a curated extraction of what the model actually knows, in formats the entire graph database ecosystem can consume.

### 11.4 Temporal Snapshots

Compare vindexes built from different training checkpoints to see what the model learned between runs.

```sql
-- Build vindexes from two checkpoints of the same model
-- (or two different versions: Llama 2 vs Llama 3)

DIFF "llama2-7b.vindex" "llama3-8b.vindex"
    INTO REPORT "llama-evolution.md";
-- New relations in Llama 3: 47 types not in Llama 2
-- Removed relations: 3 types (deprecated knowledge)
-- Strengthened: capital edges +40% confidence
-- New entities: 12,000 entities Llama 3 knows that Llama 2 doesn't

DIFF "gemma2-2b.vindex" "gemma3-4b.vindex"
    RELATION "capital";
-- Gemma 2: 80 countries with capital edges
-- Gemma 3: 180 countries with capital edges (100 new)
```

Model archaeology. Track how knowledge accumulates across training runs, model families, and parameter scales. See which facts are stable across versions and which are volatile.

### 11.5 Streaming Queries

For large models with hundreds of edges per entity, return results progressively:

```sql
-- Stream edges as they're found, layer by layer
DESCRIBE "France" STREAM;
-- L14: (nothing yet)
-- L15: language → French (probe)
-- L18: borders → Spain (probe)
-- ...results appear as each layer is scanned

-- Useful for remote vindexes — start seeing results before the full scan completes
USE REMOTE "https://models.example.com/llama-70b.vindex";
DESCRIBE "Einstein" STREAM LIMIT 20;
```

The layer-level byte offsets in gate_vectors.bin enable this — each layer can be fetched and scanned independently. For remote vindexes, the client sees results from L14 while L15-27 are still downloading.

### 11.6 Planned LQL Surfaces (machinery exists, language doesn't)

These are not aspirational research — the underlying capabilities live in
`larql-inference` and `larql-vindex` today. They are listed here because
the LQL surface for them has not yet landed, and the spec previously
described grammars that did not match the parser.

- **`TRACE ... DIFF <prompt_b> [AT LAYER <n>]`** — cross-prompt comparison
  of two captured traces (cosine, delta_norm, side-by-side top-1).
- **Tiered SAVE formats on TRACE** — `FORMAT {trace | boundary | context}`,
  `TIER {1..4}`, `WINDOW <n>` clauses to drive the existing trace stores
  (see §11.8). The on-disk formats already exist; only the LQL surface
  is missing.
- **`BOUNDARY OPEN <path>` / `BOUNDARY <path> AT <n>`** — open a boundary
  store for querying and read a specific boundary residual.
- **DESCRIBE STREAM** — progressive layer-by-layer DESCRIBE, particularly
  useful with `USE REMOTE`.
- **End-to-end validation of the Rust refine + decoy pipeline on a real
  model.** `COMPILE INTO VINDEX` bakes gate/up/down overlays into a
  standalone vindex (validated 10/10 retrieval, 0/4 bleed on Gemma 3 4B).
  INSERT handles bleed defense at install time via batch refine against
  cached decoy residuals, so no compile-time refine step is needed.
  `COMPILE INTO MODEL` uses MEMIT closed-form weight editing to write
  inserted facts into W_down at the install layer(s), producing plain
  safetensors with no vindex dependency.

### 11.7 Additional Future Work

- **STEER** — relation steering via ±Δ vectors at a layer. Proven (8/8) but complex to expose cleanly.
- **CHAIN** — multi-hop via L24 residual injection. Proven (KL<0.06) but requires model loaded.
- **LIFT** — analogy operation (same edge, different node). Proven but needs model.
- **GRAPH ALGORITHMS** — PageRank, community detection, shortest path across the knowledge graph.
- **INGEST** — document → context graph extraction (Mode 5, the Apollo demo).
- **Training from graph** — compile an edited knowledge graph back to weights, bypassing gradient descent entirely.

### 11.8 Attention Template Cache (Partially Proven)

99% of attention heads produce fixed patterns across entity substitutions for the same query template (confirmed). Within a known entity set, 11D projection replaces attention perfectly (15/15, K=11). However, generalization to unseen entities fails (0/21) — the entity signal is a nonlinear function of the residual stream, not the raw embedding. Full attention replacement remains open research.

**Status:** Template fixedness confirmed. Within-set replacement proven. Generalization blocked by the nonlinear embedding→residual mapping. The residual stream trace (Section 3.7) provides the ground-truth decomposition for continued research.

### 11.9 Tiered Context Store (Proven)

The residual stream trace enables infinite context without KV cache. Boundary residuals (10 KB per 200-token window) carry the complete Markov state. Tiered storage provides accuracy/storage tradeoffs:

- **Tier 1:** 10 KB/window, 3100× compression vs KV cache (boundary residual only)
- **Tier 4 int8:** 58 KB/window, 511× compression (bit-perfect reconstruction, no replay)

370K tokens (Apollo 11 transcript): 55-110 MB vs 56 GB KV cache.

**Status:** Implemented in `trace/` module. File formats: `.bin` (full chains), `.bndx` (boundaries), `.ctxt` (tiered context). Mmap'd, append-only, zero-copy. See `docs/residual-trace.md` and `docs/residual-trace.md`.
