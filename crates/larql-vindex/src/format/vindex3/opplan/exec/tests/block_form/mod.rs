//! **The two block forms the pre-norm stack is not**: GPT-1's, whose norms
//! act on the residual stream itself, and GPT-NeoX's, whose attention and
//! FFN both read the residual that entered the layer. OPT declares which of
//! the first and the plain pre-norm block it runs.
//!
//! Each family is held to an independent f64 forward over its stored
//! tensors ([`independent`]), which can also be told to make one specific
//! mistake. Every mistake is one a build that ignored a declaration would
//! make, and each must land far outside the tolerance the executors meet —
//! otherwise the fixture could not have told the two apart.

mod bloom;
mod common;
mod contradictions;
mod gemma4_layer_inputs;
mod gemma4_shared;
mod gpt1;
mod gptj;
mod independent;
mod neox;
mod opt;
mod opt_projected;
mod real;
mod records;
mod refusals;
