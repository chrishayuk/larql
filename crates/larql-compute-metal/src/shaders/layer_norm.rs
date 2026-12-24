//! LayerNorm — standard layer normalization (mean-subtraction + variance normalization).
//!
//! out = (x - mean) / sqrt(var + eps) * weight + bias
//!
//! Used by StarCoder2, GPT-2, BERT. Most modern LLMs use RMSNorm instead.
//! For RMSNorm, see residual_inject.rs (rms_norm kernel).

pub const SHADER: &str = r#"
// LayerNorm: out = (x - mean) / sqrt(var + eps) * weight + bias
// Grid: (len, 1, 1). Each thread handles one element, but reads all elements for mean/var.
kernel void layer_norm(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant uint&      len    [[buffer(4)]],
    constant float&     eps    [[buffer(5)]],
    constant float&     offset [[buffer(6)]],   // norm weight offset (0.0 standard, 1.0 Gemma)
    uint tid [[thread_position_in_grid]])
{
    if (tid >= len) return;

    // Compute mean
    float sum = 0.0f;
    for (uint i = 0; i < len; i++) {
        sum += x[i];
    }
    float mean = sum / float(len);

    // Compute variance
    float var_sum = 0.0f;
    for (uint i = 0; i < len; i++) {
        float diff = x[i] - mean;
        var_sum += diff * diff;
    }
    float inv_std = 1.0f / sqrt(var_sum / float(len) + eps);

    out[tid] = (x[tid] - mean) * inv_std * (weight[tid] + offset) + bias[tid];
}

// LayerNorm without bias: out = (x - mean) / sqrt(var + eps) * weight
kernel void layer_norm_no_bias(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint&      len    [[buffer(3)]],
    constant float&     eps    [[buffer(4)]],
    constant float&     offset [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= len) return;

    float sum = 0.0f;
    for (uint i = 0; i < len; i++) {
        sum += x[i];
    }
    float mean = sum / float(len);

    float var_sum = 0.0f;
    for (uint i = 0; i < len; i++) {
        float diff = x[i] - mean;
        var_sum += diff * diff;
    }
    float inv_std = 1.0f / sqrt(var_sum / float(len) + eps);

    out[tid] = (x[tid] - mean) * inv_std * (weight[tid] + offset);
}

// Cooperative LayerNorm over `[rows, len]`, one threadgroup per row: the
// mean and then the population variance are each ONE reduction shared by the
// row's threads, where the kernels above rescan the row in every thread.
// One position is a one-row dispatch of this same kernel, so a block's row
// and the single position cannot differ in a bit.
kernel void layer_norm_rows(
    device const float* x        [[buffer(0)]],
    device const float* weight   [[buffer(1)]],
    device const float* bias     [[buffer(2)]],   // read only when has_bias
    device float*       out      [[buffer(3)]],
    constant uint&      len      [[buffer(4)]],
    constant float&     eps      [[buffer(5)]],
    constant float&     offset   [[buffer(6)]],
    constant uint&      has_bias [[buffer(7)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tg_sz  [[threads_per_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]])
{
    device const float* xr = x + (ulong)row * len;
    device float* outr = out + (ulong)row * len;
    uint n_sg = (tg_sz + 31) / 32;
    // Two slot arrays, so the second reduction never overwrites a partial
    // another thread is still summing.
    threadgroup float mean_p[8];
    threadgroup float var_p[8];

    float partial = 0.0f;
    for (uint i = tid; i < len; i += tg_sz) partial += xr[i];
    float sg_sum = simd_sum(partial);
    if (lane == 0) mean_p[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = mean_p[0];
    for (uint i = 1; i < n_sg; i++) sum += mean_p[i];
    float mean = sum / float(len);

    partial = 0.0f;
    for (uint i = tid; i < len; i += tg_sz) {
        float diff = xr[i] - mean;
        partial += diff * diff;
    }
    sg_sum = simd_sum(partial);
    if (lane == 0) var_p[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_sq = var_p[0];
    for (uint i = 1; i < n_sg; i++) sum_sq += var_p[i];
    float inv_std = 1.0f / sqrt(sum_sq / float(len) + eps);

    for (uint i = tid; i < len; i += tg_sz) {
        float y = (xr[i] - mean) * inv_std * (weight[i] + offset);
        outr[i] = has_bias != 0u ? y + bias[i] : y;
    }
}
"#;

pub struct RowsKernel;
impl crate::kernels::ShaderKernel for RowsKernel {
    const KERNEL_NAME: &'static str = "layer_norm_rows";
}

pub struct Kernel;
impl crate::kernels::ShaderKernel for Kernel {
    const KERNEL_NAME: &'static str = "layer_norm";
}

pub struct NoBiasKernel;
impl crate::kernels::ShaderKernel for NoBiasKernel {
    const KERNEL_NAME: &'static str = "layer_norm_no_bias";
}
