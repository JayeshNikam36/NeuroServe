#pragma once
// Fused residual + RMSNorm in the backend's layers (Day 62, docs/fused-norm.md). Internal to the
// CUDA backend.
//
// A layer of the engine runs   norm(x) ... x += attn_out; norm(x) ... x += mlp_out
// and the next layer starts with norm(x). Fused, each "x += ...; norm(x)" is one kernel
// (neuroserve::kernels::residual_rmsnorm): the attention's residual with the MLP's norm, and the
// MLP's residual with the next layer's attention norm, so a layer after the first starts with its
// input already normalised. Bit for bit the engine's results.

#include <cuda_fp16.h>

#include "neuroserve/kernels/residual_rmsnorm.hpp"
#include "paged.h"

namespace neuroserve::backend_detail {

struct NormFusion {
    bool on = false;                     // fuse each residual add with the norm after it
    bool normed_in = false;              // the scratch's norm buffer already holds attn_norm(x)
    const __half* next_norm = nullptr;   // fuse the MLP's residual add with this norm, or none
    __half* next_out = nullptr;          // where that norm goes; null: the scratch's norm buffer
};

// How layer l of m runs its norms. `on` false (or a hidden size the kernel does not take): the
// engine's kernels, unchanged. final_out non-null: the last layer's residual add is fused with the
// final norm, written there (every row is normalised); null: the last layer ends with a plain
// residual add (the caller normalises only the rows it needs).
inline NormFusion norm_fusion(const Model& m, int l, bool on, __half* final_out = nullptr) {
    NormFusion f;
    f.on = on && neuroserve::kernels::residual_rmsnorm_supported(m.cfg.hidden);
    if (!f.on) {
        return f;
    }
    f.normed_in = l > 0;
    if (l + 1 < m.n_layers) {
        f.next_norm = m.layers[static_cast<size_t>(l) + 1].attn_norm;
    } else if (final_out != nullptr) {
        f.next_norm = m.final_norm;
        f.next_out = final_out;
    }
    return f;
}

}  // namespace neuroserve::backend_detail
