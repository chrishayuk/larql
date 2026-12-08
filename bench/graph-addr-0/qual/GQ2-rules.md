# GRAPH-ADDR-0 GQ2 — capture smoke test rules (FROZEN 2026-11-21 by owner GO, before the run)

Scope: 20 prompts from `gq2_bank_frozen.json`, run twice in separate processes. Unedited model, natural
inference, exact BF16. No decoder is fitted or scored. Rows are checked for layout and hashes only.

**Bank checks, done without a model (2026-11-21):**
- Entities are the 16 GQ1 construction entities. The 8 countries are GW-V2 training subjects and none is a
  GW-V2 held-out subject (checked by identifier against `country_entities_allowed.json`).
- The builder is seeded and deterministic: two builds give the same file hash.
- 20 prompts, 249 tokens, longest 17. 12 country and 8 people prompts; 10 build and 10 held-out; 10
  statements and 10 questions; 13 subject-late and 7 subject-early; 2 tagged for a relation-unique final
  token; all strata present.

**Captured, per prompt, at every layer and every position:** the FFN input row (primary) and the residual
after the FFN write (secondary); `a(h)` at layers 6, 17 and 28.

**Pass criteria:**
1. Logits with capture on are bit-identical to logits with no observer, on every token step.
2. The two processes give bit-identical captures and logits.
3. Row counts equal positions × layers for each prompt; capture order is position-major, layer-minor.
4. File sizes equal the computed sizes; every file's sha256 is in the manifest; the manifest records the
   build, the bank hash, the tokenizer hash and the environment variables.
5. Prompt token ids in the output equal the bank's.

**Not done by GQ2:** any decoding, any answer scoring, any use of the rows beyond these checks. The rows are
deleted or kept unread until GQ3's rules are registered.
