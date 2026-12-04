#include "neuroserve/kernels/residual_rmsnorm.hpp"

#include <stdexcept>
#include <string>

namespace neuroserve::kernels {
namespace {

constexpr int kThreads = 256;  // the engine's rmsnorm block: the sum's order depends on it
constexpr int kMaxVecPerThread = kResidualRmsnormMaxHidden / 8 / kThreads;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

// One block per row. Thread t handles vectors t, t + 256, ... (8 halves each), as the engine's
// rmsnorm does, so its partial sum of squares adds the same values in the same order.
__global__ void residual_rmsnorm_kernel(uint4* __restrict__ x, const uint4* __restrict__ proj,
                                        const uint4* __restrict__ w, uint4* __restrict__ out, int vec_per_row,
                                        int hidden, float eps) {
    uint4* xr = x + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(vec_per_row);
    const uint4* pr = proj + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(vec_per_row);
    uint4* orow = out + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(vec_per_row);
    const int t = static_cast<int>(threadIdx.x);

    // Pass 1: the residual add (in FP32, rounded once to FP16, as residual_add), written back; the
    // sum of squares of the rounded values in FP32, as rmsnorm's first pass reads them.
    uint4 nx[kMaxVecPerThread];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxVecPerThread; ++k) {
        const int i = t + k * kThreads;
        if (i < vec_per_row) {
            const uint4 a = xr[i];
            const uint4 b = pr[i];
            const __half2* ha = reinterpret_cast<const __half2*>(&a);
            const __half2* hb = reinterpret_cast<const __half2*>(&b);
            __half2* hn = reinterpret_cast<__half2*>(&nx[k]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __half22float2(ha[j]);
                const float2 fb = __half22float2(hb[j]);
                const float sx = fa.x + fb.x;
                const float sy = fa.y + fb.y;
                hn[j] = __halves2half2(__float2half_rn(sx), __float2half_rn(sy));
            }
            xr[i] = nx[k];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(hn[j]);
                ss += f.x * f.x + f.y * f.y;  // the engine's expression, so it contracts the same way
            }
        }
    }

    // Combine: within each warp, then across warps through shared memory (the engine's reduction).
    ss = warp_sum(ss);
    __shared__ float warp_part[32];
    __shared__ float s_inv;
    const int lane = t & 31, wid = t >> 5;
    if (lane == 0) {
        warp_part[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        float total = (lane < nwarps) ? warp_part[lane] : 0.f;
        total = warp_sum(total);
        if (lane == 0) {
            s_inv = rsqrtf(total / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    const float inv = s_inv;

    // Pass 2: normalise from the registers, round to FP16, then multiply by the weight (rmsnorm's).
#pragma unroll
    for (int k = 0; k < kMaxVecPerThread; ++k) {
        const int i = t + k * kThreads;
        if (i < vec_per_row) {
            const uint4 wv = w[i];
            uint4 o;
            const __half2* hx = reinterpret_cast<const __half2*>(&nx[k]);
            const __half2* hw = reinterpret_cast<const __half2*>(&wv);
            __half2* ho = reinterpret_cast<__half2*>(&o);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx = __half22float2(hx[j]);
                const float2 fw = __half22float2(hw[j]);
                const float a = __half2float(__float2half_rn(fx.x * inv));
                const float b = __half2float(__float2half_rn(fx.y * inv));
                ho[j] = __halves2half2(__float2half_rn(fw.x * a), __float2half_rn(fw.y * b));
            }
            orow[i] = o;
        }
    }
}

}  // namespace

void residual_rmsnorm(__half* x, const __half* proj, const __half* w, __half* out, int rows, int hidden, float eps,
                      cudaStream_t stream) {
    if (!residual_rmsnorm_supported(hidden)) {
        throw std::invalid_argument("residual_rmsnorm: hidden must be a multiple of 8 and at most " +
                                    std::to_string(kResidualRmsnormMaxHidden) + ", got " + std::to_string(hidden));
    }
    if (rows <= 0) {
        return;
    }
    residual_rmsnorm_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
        reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(proj), reinterpret_cast<const uint4*>(w),
        reinterpret_cast<uint4*>(out), hidden / 8, hidden, eps);
}

}  // namespace neuroserve::kernels
