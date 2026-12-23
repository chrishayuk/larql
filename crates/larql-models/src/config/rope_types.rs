//! HF `rope_scaling.rope_type` selector values.
//!
//! These are protocol strings — they name what a checkpoint's `config.json`
//! says, not an internal concept — so they are matched case-insensitively and
//! declared once here rather than spelled inline at each comparison.

/// No scaling — plain RoPE at the layer's base frequency. HF writes this
/// explicitly in the `sliding_attention` slot of Gemma 3's structured
/// per-layer-type form, which is the one place larql has to *emit* it
/// rather than only recognise it (see `RopeScaling::to_config_json`).
pub const ROPE_TYPE_DEFAULT: &str = "default";

/// The one value `position_embedding_type` may take that means "rotate".
///
/// A different key from `rope_scaling.rope_type` and a different
/// question: `rope_type` says WHICH rotary a rotating model uses, while
/// this says WHETHER it rotates. `granitemoehybrid` documents
/// `[None, "rope"]` and builds no rotary embedding for anything else —
/// so on that family absence is NoPE, not a default rotation.
pub const POSITION_EMBEDDING_TYPE_ROPE: &str = "rope";

/// Divide the position by `factor`. Gemma 3 applies this to global layers only,
/// via the structured per-layer-type form.
pub const ROPE_TYPE_LINEAR: &str = "linear";

/// Wavelength-dependent per-channel frequency scaling. Needs all four
/// `llama3_*` fields populated.
pub const ROPE_TYPE_LLAMA3: &str = "llama3";

/// Ramped interpolation/extrapolation frequency blend **plus** an amplitude on
/// `cos`/`sin`. GPT-OSS and DeepSeek.
pub const ROPE_TYPE_YARN: &str = "yarn";

/// Qwen2-VL's spelling of an unscaled rotary whose axes are split by
/// `mrope_section`.
pub const ROPE_TYPE_MROPE: &str = "mrope";

/// Whether a declared `rope_type` is one this build resolves to a position
/// policy. Everything else (`dynamic`, `longrope`, `su`, …) would run as
/// plain RoPE, so config validation refuses it by name.
pub fn is_supported_rope_type(rope_type: &str) -> bool {
    [
        ROPE_TYPE_DEFAULT,
        ROPE_TYPE_LINEAR,
        ROPE_TYPE_LLAMA3,
        ROPE_TYPE_YARN,
        ROPE_TYPE_PROPORTIONAL,
        ROPE_TYPE_MROPE,
    ]
    .iter()
    .any(|supported| rope_type.eq_ignore_ascii_case(supported))
}

/// Partial rotary whose inverse frequencies are taken over the FULL head
/// width (`base^(2i/head_dim)`, first `partial_rotary_factor · head_dim`
/// dims rotated, the rest at zero frequency) — HF
/// `_compute_proportional_rope_parameters`. Gemma 4 declares it on its
/// full-attention layers, over `global_head_dim`. Distinct from the plain
/// partial rotary (`default` + `partial_rotary_factor`), whose frequencies
/// are taken over the rotary width: same rotated dims, different angles.
pub const ROPE_TYPE_PROPORTIONAL: &str = "proportional";
