//! The attention statements (`docs/attention-statements.md`): named prompts and captures, where heads look,
//! induction scores, cached-row captures and the interventions built from them, on a small container; and the
//! GPT-2 investigation they were made for, pinned, on a real one (ignored by default).

mod basis;
mod block_form;
mod edges;
mod gpt2;
mod lens_heads;
mod names;
mod parsing;
mod records;
mod refusals;
mod residual;
mod residual_parsing;
mod residual_patch;
mod runs;
mod sites;
mod support;
mod vectors;
