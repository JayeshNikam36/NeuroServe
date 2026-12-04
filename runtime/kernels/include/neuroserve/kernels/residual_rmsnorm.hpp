#pragma once
// Fused residual add + RMSNorm (Day 62, docs/fused-norm.md): what cuda-llm-engine does with two
// kernels, residual_add then rmsnorm, in one pass over the residual stream.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace neuroserve::kernels {

// The largest hidden size the kernel takes: 256 threads x 4 vectors of 8 halves, each thread
// keeping its part of the row in registers between the sum of squares and the normalisation.
inline constexpr int kResidualRmsnormMaxHidden = 8192;

// True if residual_rmsnorm takes this hidden size: a multiple of 8, at most 8192.
constexpr bool residual_rmsnorm_supported(int hidden) {
    return hidden > 0 && hidden % 8 == 0 && hidden <= kResidualRmsnormMaxHidden;
}

// For each of `rows` rows of `hidden` halves:
//   x[r]   = fp16(float(x[r]) + float(proj[r]))                      (residual_add, in place)
//   out[r] = fp16(w * fp16(x[r] * rsqrt(mean(x[r]^2) + eps)))        (rmsnorm of the new x)
// bit for bit what the engine's residual_add(x, proj, x) followed by rmsnorm(x, w, out) produce:
// the same rounding, the same order of the sum of squares (256 threads, 8 halves per step, the
// same warp and block reduction), the same multiplies. x is read once instead of twice and the
// row stays in registers. `out` must not overlap x or proj. Throws std::invalid_argument for an
// unsupported hidden size (residual_rmsnorm_supported). Asynchronous on `stream`.
void residual_rmsnorm(__half* x, const __half* proj, const __half* w, __half* out, int rows, int hidden, float eps,
                      cudaStream_t stream);

}  // namespace neuroserve::kernels
