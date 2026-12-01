#include "neuroserve/kernels/argmax.hpp"

#include <cmath>
#include <stdexcept>

namespace neuroserve::kernels {
namespace {

constexpr int kThreads = 1024;

__global__ void argmax_first_rows_kernel(const __half* __restrict__ logits, int vocab, int* __restrict__ out) {
    const __half* row = logits + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(vocab);
    const int t = static_cast<int>(threadIdx.x);
    float best = -INFINITY;
    int best_id = vocab;  // none yet
    for (int v = t; v < vocab; v += kThreads) {
        const float x = __half2float(row[v]);
        if (x > best) {  // each thread's ids ascend: strictly greater keeps the lowest
            best = x;
            best_id = v;
        }
    }
    __shared__ float s_v[kThreads];
    __shared__ int s_i[kThreads];
    s_v[t] = best;
    s_i[t] = best_id;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            const float ov = s_v[t + stride];
            const int oi = s_i[t + stride];
            if (ov > s_v[t] || (ov == s_v[t] && oi < s_i[t])) {
                s_v[t] = ov;
                s_i[t] = oi;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        out[blockIdx.x] = s_i[0] < vocab ? s_i[0] : 0;
    }
}

}  // namespace

void argmax_first_rows(const __half* logits, int rows, int vocab, int* out, cudaStream_t stream) {
    if (rows < 1 || vocab < 1) {
        throw std::invalid_argument("argmax_first_rows: rows and vocab must be positive");
    }
    argmax_first_rows_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(logits, vocab, out);
}

}  // namespace neuroserve::kernels
