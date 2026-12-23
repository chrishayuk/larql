# Vindex Ecosystem Specification

**Version:** 0.3  
**Date:** 2026-04-01  
**Status:** Implemented (~85%)  
**Companion specs:** [Format](format-spec.md), [Operations](operations-spec.md), [LQL](../../larql-lql/docs/spec.md)

**What's implemented:** Format comparisons (Section 1), distributed hosting with HTTP/gRPC server (Section 2/5), USE REMOTE in REPL (Section 2.3), HuggingFace publish/download (Section 4), remote serving API with all endpoints (Section 5), multi-tenant serving with per-session patches (Section 5.4), Vindexfile parsing and build (Section 6), browse-only and knowledge patching strategies (Section 3).  
**What's planned:** GGUF output format, CI/CD templates.

---

## 1. How Vindex Relates to Other Formats

Vindex serves a different purpose from existing model formats. Where safetensors and GGUF optimise for inference, and SAE features optimise for interpretability, vindex optimises for knowledge access — treating the model's weights as a queryable, editable database.

### Where each format excels

**safetensors** is the standard distribution format. It stores weight tensors efficiently with fast random access and memory mapping. Every inference framework reads it. Vindex doesn't replace safetensors for inference — it's what you produce *from* safetensors when you want to query the knowledge.

**GGUF** is optimised for efficient CPU inference with quantisation. Compresses models to 2-4× smaller than f16 while maintaining quality. Vindex doesn't do quantised inference — it separates knowledge browsing from inference entirely.

**ONNX** targets cross-framework deployment with computation graph optimisation. Vindex isn't a deployment format — it's an inspection and editing format.

**SAE features** (sparse autoencoders) are the closest relative to vindex. Both extract meaningful features from model weights. SAEs learn features post-hoc by training an autoencoder on activations. Vindex extracts features directly from existing weight matrices — no additional training. And vindex features are writable: INSERT adds a fact, COMPILE produces a new model.

### Comparative strengths

| Dimension | safetensors | GGUF | SAE features | Vindex |
|-----------|-------------|------|-------------|--------|
| **Primary purpose** | Model distribution | Efficient CPU inference | Interpretability research | Knowledge access + editing |
| **Query without inference** | No | No | Partially (need forward pass) | Yes (gate KNN, 33ms) |
| **Edit a fact** | Retrain (hours, GPU) | Retrain + requantise | Not supported | INSERT + COMPILE (seconds, CPU) |
| **Browse-only size (4B)** | 8 GB (full model) | 2-4 GB (full model) | 2-10 GB (on top of model) | 3 GB (gate + embed only) |
| **GPU required** | For inference | No | For training SAE | No (browse), optional (infer) |
| **Typed knowledge edges** | No | No | Manual labelling | Yes (probe + Wikidata + WordNet) |
| **Hostable on CDN** | No (needs compute) | No (needs compute) | No (needs compute) | Yes (static files, dot products) |
| **Round-trip to weights** | N/A (is the weights) | Lossy (quantisation) | No | Yes (EXTRACT → edit → COMPILE) |

### Performance comparison

To answer "What does the model know about France?":

| Format | Method | Time | Hardware |
|--------|--------|------|----------|
| safetensors | Full forward pass with probing prompts | ~800ms | GPU |
| GGUF Q4 | Quantised forward pass | ~200ms | CPU |
| SAE features | Forward pass + SAE decode + inspection | ~2s | GPU |
| Vindex browse | Gate KNN across 14 knowledge layers | ~33ms | CPU |
| Vindex infer | Attention + walk FFN (full prediction) | ~200ms | CPU |

### Scaling by model size

| Model | safetensors | GGUF Q4 | Vindex browse | Vindex full |
|-------|-------------|---------|---------------|-------------|
| 4B (Gemma 3) | 8 GB, 1 GPU | 2 GB, CPU | 3 GB, CPU | 10 GB, CPU |
| 8B (Llama 3) | 16 GB, 1 GPU | 4 GB, CPU | 5 GB, CPU | 18 GB, CPU |
| 70B (Llama 3) | 140 GB, multi-GPU | 35 GB, CPU | ~25 GB, CPU | ~80 GB, CPU |
| 405B (Llama 3) | 800 GB, GPU cluster | 200 GB, multi-node | ~120 GB, distributed | ~500 GB, distributed |

---

## 2. Distributed Hosting

The vindex format is designed for distributed access. Each file is independently loadable, serves a specific function, and has a known size.

### 2.1 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Client                                   │
│  Phone / Laptop / Edge device                                    │
│  Runs: larql binary (no ML framework, no GPU)                   │
│                                                                  │
│  USE REMOTE "https://models.example.com/gemma3-4b.vindex";      │
│  DESCRIBE "France";                                              │
└─────────────┬───────────────────────────────────────────────────┘
              │ HTTPS / gRPC
              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Knowledge Server                              │
│  Hosts: gate_vectors.bin + embeddings.bin + down_meta.bin        │
│  Serves: DESCRIBE, WALK, SELECT, EXPLAIN WALK                   │
│  Size: ~3 GB (f16 browse-only)                                  │
│  Hardware: Any CPU, no GPU needed                               │
│  Latency: <50ms per query                                        │
└─────────────┬───────────────────────────────────────────────────┘
              │ (optional, only for INFER)
              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Inference Server                               │
│  Hosts: attn_weights.bin + norms.bin                             │
│  Serves: INFER, EXPLAIN INFER                                   │
│  Size: ~3 GB additional (f16)                                   │
│  Latency: ~200ms per inference                                   │
└─────────────┬───────────────────────────────────────────────────┘
              │ (optional, rare)
              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Compile Server                                 │
│  Hosts: up_weights.bin + down_weights.bin + lm_head.bin         │
│  Serves: COMPILE (batch jobs, not real-time)                    │
│  Size: ~4 GB additional                                         │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Access Patterns

| Operation | Files Needed | Server | Latency | Bandwidth |
|-----------|-------------|--------|---------|-----------|
| DESCRIBE | gate + embed + down_meta + labels | Knowledge | <50ms | ~1 KB response |
| WALK | gate + embed | Knowledge | <50ms | ~1 KB response |
| SELECT | gate + down_meta + labels | Knowledge | <10ms | ~1 KB response |
| SHOW RELATIONS | labels only | Knowledge | <1ms | ~10 KB response |
| STATS | index.json only | Any | <1ms | ~8 KB response |
| INFER | gate + embed + attn_weights | Inference | ~200ms | ~1 KB response |
| COMPILE | All files | Compile | minutes | ~10 GB output |

### 2.3 Remote Protocol

```sql
-- Connect to a remote vindex
USE REMOTE "https://models.example.com/gemma3-4b.vindex";

-- Knowledge queries go to the knowledge server
DESCRIBE "France";
-- → GET /api/v1/describe?entity=France
-- ← JSON: [{relation: "capital", target: "Paris", gate_score: 1436.9}]

WALK "Einstein" TOP 10;
-- → GET /api/v1/walk?prompt=Einstein&top=10

-- Inference goes to the inference server
INFER "The capital of France is" TOP 5;
-- → POST /api/v1/infer {prompt: "...", top: 5}
```

The REPL detects whether the backend is local or remote and routes accordingly. Same LQL statements, same output format.

### 2.4 Layer-Level Access

For constrained clients, individual layers can be fetched on demand:

```
GET /api/v1/layers/27/gate_vectors
← Binary: 10,240 × 2,560 × 2 bytes = ~50 MB (f16)
```

The `index.json` layer offsets enable byte-range requests against a static file server:

```
GET /files/gate_vectors.bin
Range: bytes=5242880000-5347737600
← Layer 27 data
```

### 2.5 Decoupled Models

The distributed architecture enables mixing components from different models:

```sql
-- Use a small model's attention with a large model's knowledge
USE ATTENTION MODEL "google/gemma-3-4b-it";
USE KNOWLEDGE REMOTE "https://models.example.com/llama-70b.vindex";

INFER "The capital of France is" TOP 5;
-- Small model runs attention locally
-- Knowledge query hits the 70B vindex remotely
-- Paris comes out (70B's knowledge, 4B's speed)
```

This works because the cross-model entity×relation coordinates align at 0.946 cosine (proven via Procrustes), attention routing is template-based (99% of heads are fixed), and the gate KNN accepts any residual vector.

### 2.6 Caching

- **gate_vectors.bin, embeddings.bin** — cache indefinitely (immutable after EXTRACT)
- **index.json** — cache indefinitely (versioned)
- **down_meta** — cache indefinitely (immutable unless INSERT)
- **feature_labels.json** — cache with TTL (updates as probes run)

Standard HTTP caching (ETag, Cache-Control: immutable) works perfectly. The checksums in index.json serve as ETags.

---

## 3. Large Models on Small Hardware

### 3.1 The Hardware Problem

| Model | Size (f16) | Minimum Hardware for Inference |
|-------|-----------|-------------------------------|
| Llama 3 8B | 16 GB | 1× GPU (24GB VRAM) or 32GB RAM |
| Llama 3 70B | 140 GB | 2-4× A100 GPUs |
| Llama 3 405B | 800 GB | 8× A100 or 4× H100 |

Most people cannot run a 70B model. The knowledge inside these models is locked behind a hardware wall.

### 3.2 What Vindex Changes

| Model | Full Inference | Vindex Browse | Hardware for Browse |
|-------|---------------|---------------|---------------------|
| Llama 3 8B | 16 GB, GPU | ~5 GB | Any laptop |
| Llama 3 70B | 140 GB, multi-GPU | ~25 GB | Workstation (32GB RAM) |
| Llama 3 405B | 800 GB, GPU cluster | ~120 GB | Server or streamed |

### 3.3 Five Strategies

**Strategy 1: Browse-only.** Load gate vectors and embeddings. DESCRIBE, WALK, SELECT work fully. No generation, but full knowledge access.

```sql
-- On a laptop with 8GB RAM, browse a 4B model's knowledge
larql> USE "gemma3-4b.vindex";  -- loads 3 GB
larql> DESCRIBE "France";       -- 33ms, full knowledge graph
```

**Strategy 2: Layer-on-demand.** Fetch individual layers as needed. Each layer is ~50-100MB (f16). A phone can query one layer at a time.

```sql
larql> USE "gemma3-4b.vindex" LAYERS ON DEMAND;
larql> DESCRIBE "France" AT LAYER 27;  -- fetches ~100 MB, scans 1 layer
```

**Strategy 3: Decoupled inference.** Run a small model's attention locally. Query a large model's knowledge remotely.

```sql
larql> USE ATTENTION MODEL "google/gemma-3-4b-it";
larql> USE KNOWLEDGE REMOTE "https://models.example.com/llama-70b.vindex";
larql> INFER "The mechanism of action of metformin is" TOP 5;
```

**Strategy 4: Knowledge patching.** Start with a small model. Apply patches from a large model to inject domain knowledge.

```sql
larql> USE "gemma3-4b.vindex";
larql> APPLY PATCH "llama70b-medical.vlp";  -- 50 MB
larql> DESCRIBE "metformin";
-- mechanism → biguanide (probe)
-- treats → diabetes (probe)
```

**Strategy 5: Quantised browse.** Store gate vectors at int8 or int4 precision.

```
Gate vectors at f32:  3.32 GB
Gate vectors at f16:  1.66 GB
Gate vectors at int8: 0.83 GB
Gate vectors at int4: 0.42 GB — a 4B model's knowledge in 400 MB
```

### 3.4 What Requires Full Hardware

| Operation | Small Hardware | Full Hardware |
|-----------|--------------|---------------|
| DESCRIBE (knowledge lookup) | Yes | Yes |
| WALK (feature scan) | Yes | Yes |
| SELECT (knowledge query) | Yes | Yes |
| INFER (text generation) | Decoupled only | Yes |
| COMPILE (model editing) | No (needs all weights) | Yes |

Knowledge access works on anything, generation needs compute. Most use cases are knowledge access.

---

## 4. Publishing and Registry

### 4.1 HuggingFace Publishing

Vindexes publish to HuggingFace as dataset repos. The directory maps 1:1 to the repo structure.

```bash
# Build locally
larql extract-index google/gemma-3-4b-it -o gemma3-4b.vindex --level all

# Run probes for labels (optional)
python3 scripts/probe_mlx.py --model google/gemma-3-4b-it --vindex gemma3-4b.vindex

# Publish
larql publish gemma3-4b.vindex --repo chrishayuk/gemma-3-4b-it-vindex

# Anyone can now use it
larql> USE "hf://chrishayuk/gemma-3-4b-it-vindex";
```

**Lazy loading.** `USE` downloads only `index.json` first (~5 KB). Gate vectors download on first DESCRIBE (~3 GB at f16). Attention weights download only if INFER is called. You pay for what you use.

### 4.2 Patch Publishing

Patches publish as HuggingFace repos or any URL:

```bash
larql publish-patch medical-knowledge.vlp \
  --repo medical-ai/drug-interactions \
  --base google/gemma-3-4b-it
```

```sql
larql> USE "hf://chrishayuk/gemma-3-4b-it-vindex";
larql> APPLY PATCH "hf://medical-ai/drug-interactions@2.1.0";
larql> APPLY PATCH "hf://legal-team/uk-case-law-2026@1.0.0";
```

A patch ecosystem on HuggingFace:

```
Base models:
  chrishayuk/gemma-3-4b-it-vindex
  chrishayuk/llama-3-8b-vindex

Knowledge patches:
  medical-ai/drug-interactions           (5K facts, 50 MB)
  legal-team/uk-case-law-2026            (3K facts, 30 MB)
  sports-data/premier-league-2026        (10K facts, 100 MB)
  fix-hallucinations/gemma-3-4b-v1       (200 corrections, 2 MB)
```

Patches are versioned, dependency-tracked, and composable. Like npm packages for model knowledge.

---

## 5. Remote Serving

### 5.1 Vindex Server

A lightweight Rust binary that loads a vindex and serves queries over HTTP. No GPU, no ML framework, no Python.

```bash
# Serve a single model
larql serve gemma3-4b.vindex --port 8080

# Serve multiple models
larql serve --dir ./vindexes/ --port 8080

# Serve from HuggingFace directly
larql serve "hf://chrishayuk/gemma-3-4b-it-vindex" --port 8080
```

### 5.2 API Endpoints

```
Knowledge (browse-only, no GPU):
  GET  /v1/describe?entity=France
  GET  /v1/walk?prompt=Einstein&top=10
  GET  /v1/select?relation=capital&limit=20
  GET  /v1/relations
  GET  /v1/stats

Inference (requires attention weights):
  POST /v1/infer    {"prompt": "The capital of France is", "top": 5}

Management:
  GET  /v1/health
  GET  /v1/models
  POST /v1/patches/apply  {"url": "hf://medical-ai/drug-interactions@2.1.0"}
  GET  /v1/patches
```

### 5.3 Client Patches on Remote Base

The server hosts the base model. The client brings patches, which the
server applies to that client's session only:

```sql
USE REMOTE "https://vindex.larql.dev/gemma-3-4b-it";
APPLY PATCH "medical-knowledge.vlp";      -- sent to this session's overlay
DESCRIBE "aspirin";
-- side_effect → bleeding   (session patch)
-- occupation → drug        (remote base)
```

The patch is uploaded to the server and scoped to the client's session
(`x-session-id`); other clients never see it and the base vindex files
are not modified. Knowledge that must not leave the client should be
queried against a local vindex instead.

### 5.4 Multi-Tenant Serving

Same server, different knowledge per client:

```
Server:   3 GB base vindex (f16), serves all clients
Client A: base + medical.vlp          (doctor)
Client B: base + legal.vlp            (lawyer)
Client C: base + medical + company.vlp (pharma company)
```

No fine-tuning per customer. One base model + patches:

```
Traditional: Fine-tune per customer      $50K each, $500K for 10 customers
Vindex:      One base + patches/customer  $240/year total for all customers
```

---

## 6. Vindexfile — Declarative Model Builds

### 6.1 Format

A `Vindexfile` is a declarative specification for building a custom vindex from a base vindex plus patches and edits. Like a Dockerfile for model knowledge.

```dockerfile
# Vindexfile

# Base vindex (run `larql pull` on it first, see below)
FROM hf://chrishayuk/gemma-3-4b-it-vindex

# Patches, as local .vlp files
PATCH ./patches/drug-interactions.vlp
PATCH ./patches/company-facts.vlp

# Inline edits
INSERT ("Acme Corp", "headquarters", "London")
INSERT ("Acme Corp", "sector", "Software")
DELETE entity = "Acme Corp" AND relation = "competitor" AND target = "WrongCo"
```

| Directive | What a build does with it |
|---|---|
| `FROM` | Names the one base, which is only read. A second `FROM` is refused. |
| `PATCH` | Applies a `.vlp` file, with the checks of LQL `APPLY PATCH`. A patch made for another model is refused. |
| `INSERT` | Stores a retrieval (KNN) fact, as LQL `INSERT ... MODE KNN` does. The base needs embeddings and a tokenizer, and the target must be a single token. |
| `DELETE` | Removes a fact that an earlier `INSERT` or `PATCH` installed, or that the base's retrieval store holds, matched on all three fields exactly. A base feature carries no entity or relation, so a `DELETE` that matches no such fact fails the build; delete a base feature by slot, with a `PATCH`. |
| `LABELS`, `EXPOSE` | Parsed, then refused by name: the output has nowhere to keep a labels file, and it keeps its base's extract level. |
| `STAGE` | Groups directives that apply only under `--stage` (Section 6.5). |

Local paths are relative to the Vindexfile's directory. `http(s)://` references are refused. `FROM hf://` fetches only a VINDEX2 repo's metadata, so its weights must already be in the cache: run `larql pull` on it first. `PATCH hf://` does not work yet: download the `.vlp` and use its local path.

### 6.2 Build Commands

```bash
# Build a custom vindex into ./build/vindex/
larql build .

# Build somewhere else
larql build . --output acme.vindex

# Serve the built vindex
larql serve build/vindex/

# Publish the built vindex
larql publish build/vindex/ --repo acme-corp/acme-medical-model
```

The output directory must be absent or empty, and it cannot be the base or be nested with it. A build never writes over a vindex, so remove an earlier output before building to the same path again.

`larql build` writes a vindex and nothing else. `--compile` is refused before anything is built. To export model weights, open the built vindex in `larql repl` and run `COMPILE CURRENT INTO MODEL ... FORMAT safetensors`. That export refuses a vindex that holds retrieval facts, which includes every `INSERT` in a Vindexfile, because model weights have no place for them.

### 6.3 How a Build Runs

A build runs its steps through an LQL session: `USE` the base, apply each edit in the order written, then `COMPILE CURRENT INTO VINDEX` to the output. The output is one complete vindex with the edits stored in it. It needs neither the Vindexfile nor the patches to load. An edit that the output cannot store refuses the build, and no output is left behind.

Build layers and a build history are not implemented: the output does not record which directive made which edit.

### 6.4 Dependency Resolution

Not implemented. A patch cannot declare dependencies on other patches. List every patch a build needs, in the order it should be applied.

### 6.5 Environment Variants

```dockerfile
# Vindexfile

FROM ./gemma-3-4b-it.vindex

# Shared patches
PATCH ./patches/hallucination-fixes.vlp

# Development: all knowledge
STAGE dev
  PATCH ./patches/experimental-knowledge.vlp

# Production: curated knowledge only
STAGE prod
  PATCH ./patches/drug-interactions.vlp
  PATCH ./patches/company-facts.vlp
```

```bash
larql build . --stage prod --output build/prod
```

A stage's directives are applied after the shared ones. Without `--stage`, only the shared directives apply. To ship less than the base holds, build `FROM` a base of the extract level you want.

### 6.6 CI/CD Integration

A Vindexfile is a text file, so it can be version-controlled and built in CI. These are the steps of such a job, on a runner with `larql` installed (workflow templates are planned):

```bash
larql pull hf://chrishayuk/gemma-3-4b-it-vindex
larql build . --stage prod
larql verify build/vindex/
larql lql 'USE "build/vindex/"; DESCRIBE "Acme Corp";' | grep London
larql publish build/vindex/ --repo acme-corp/acme-model   # needs HF_TOKEN
```

---

## 7. Hosting Economics

```
Traditional inference hosting:
  GPU cluster:     $2-10/hour per A100
  Serving 1 model: ~$50K/year
  Scaling:         More GPUs, linear cost

Vindex knowledge hosting:
  VPS with 8GB RAM: $20/month
  Serving 1 model:  $240/year
  Scaling:          CDN for static files, near-zero marginal cost

  The "inference" is a dot product. No GPU. No framework.
  The files are static. CDN-cacheable.
  10,000 users querying the same vindex = same cost as 1 user.
```

Knowledge hosting scales like a CDN. Inference (when needed) scales like compute. Most queries are knowledge queries.

| Format | Hosting requirement | Annual cost | Marginal cost per user |
|--------|--------------------|-----------------------|-----------------------|
| safetensors | GPU inference cluster | ~$50,000 | Linear (more GPUs) |
| GGUF | CPU compute nodes | ~$5,000 | Linear (more CPUs) |
| Vindex browse | Static file server / CDN | ~$240 | Near-zero (CDN-cacheable) |
| Vindex infer | CPU compute + static files | ~$2,500 | Linear for infer, zero for browse |

---

## License

Apache-2.0
