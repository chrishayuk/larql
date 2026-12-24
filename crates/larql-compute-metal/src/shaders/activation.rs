//! Standalone activation functions for non-gated FFN (StarCoder2, GPT-2).
//!
//! Unlike GEGLU which multiplies gate*up, these apply activation in-place
//! to a single buffer: out[i] = activation(input[i]).
//!
//! Used when ffn_type == Standard: up → activation → down (no gate).

pub const SHADER: &str = r#"
// SiLU / Swish: out = x / (1 + exp(-x))
kernel void silu(
    device const float* input [[buffer(0)]],
    device float*       out   [[buffer(1)]],
    constant uint&      N     [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= N) return;
    float x = input[tid];
    out[tid] = x / (1.0f + exp(-x));
}

// GELU with tanh approximation: out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
kernel void gelu_tanh(
    device const float* input [[buffer(0)]],
    device float*       out   [[buffer(1)]],
    constant uint&      N     [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= N) return;
    float x = input[tid];
    // Clamp the tanh argument to avoid `exp(2y)` overflow inside Apple
    // Silicon's tanh (see note in `geglu_gelu_tanh`). Mathematically
    // equivalent at f32 precision since tanh saturates by |y|=10.
    float c = 0.7978845608f; // sqrt(2/pi)
    float y = c * (x + 0.044715f * x * x * x);
    y = clamp(y, -15.0f, 15.0f);
    float t = tanh(y);
    out[tid] = 0.5f * x * (1.0f + t);
}

// erfc(z) for z >= 0: the Chebyshev-fitted rational form with fractional
// error below 1.2e-7 for every z (Numerical Recipes, "erfcc"). Fractional,
// not absolute: the negative tail of GELU is x * erfc(|x|/sqrt(2)) / 2, and
// an absolute-error fit (Abramowitz & Stegun 7.1.26) loses it to
// cancellation.
static inline float erfc_nonneg(float z) {
    float t = 1.0f / (1.0f + 0.5f * z);
    float p = -1.26551223f + t * (1.00002368f + t * (0.37409196f
            + t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f
            + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f
            + t * 0.17087277f))))))));
    return t * exp(-z * z + p);
}

// Exact GELU: out = x * Phi(x), Phi the standard normal CDF. A different
// function from `gelu_tanh`, by up to ~1.6e-3.
kernel void gelu_exact(
    device const float* input [[buffer(0)]],
    device float*       out   [[buffer(1)]],
    constant uint&      N     [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= N) return;
    float x = input[tid];
    float tail = 0.5f * erfc_nonneg(fabs(x) * M_SQRT1_2_F);
    out[tid] = x * (x < 0.0f ? tail : 1.0f - tail);
}
"#;

pub struct SiluKernel;
impl crate::kernels::ShaderKernel for SiluKernel {
    const KERNEL_NAME: &'static str = "silu";
}

pub struct GeluTanhKernel;
impl crate::kernels::ShaderKernel for GeluTanhKernel {
    const KERNEL_NAME: &'static str = "gelu_tanh";
}

pub struct GeluExactKernel;
impl crate::kernels::ShaderKernel for GeluExactKernel {
    const KERNEL_NAME: &'static str = "gelu_exact";
}
