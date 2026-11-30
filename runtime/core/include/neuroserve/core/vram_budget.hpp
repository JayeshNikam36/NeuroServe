#pragma once
// The VRAM budget (Day 59, GPU-004; docs/gpu-memory.md): how many KV pages fit the GPU, from the
// free memory measured once the model and every other startup buffer are loaded, minus a
// headroom. No CUDA here: tested on the CPU.

#include <cstddef>
#include <string>

namespace neuroserve::core {

struct KvPoolPlan {
    int pages = 0;               // pages the KV manager hands out
    std::size_t kv_bytes = 0;    // of the pool, the extra pages included
    std::size_t left_bytes = 0;  // free memory expected after the pool (the headroom and the remainder)
};

// The most pages of page_bytes that fit in free_bytes - headroom_bytes, less extra_pages the pool
// also holds (the pad page of CUDA Graph decode). std::runtime_error, saying what would be needed,
// if that is under min_pages (one full sequence).
KvPoolPlan plan_kv_pool(std::size_t free_bytes, std::size_t headroom_bytes, std::size_t page_bytes, int extra_pages,
                        int min_pages);

// What startup measured and decided, in bytes.
struct VramBudget {
    bool auto_sized = false;                // pages from the measured free memory (num_pages 0) or configured
    std::size_t device_total_bytes = 0;
    std::size_t free_at_start_bytes = 0;    // after the CUDA context, before the model
    std::size_t weights_bytes = 0;          // the model's weights (exact)
    std::size_t workspace_bytes = 0;        // the rest the model, batch state and prefill scratch took
    std::size_t free_before_kv_bytes = 0;   // measured once those are loaded
    std::size_t headroom_bytes = 0;         // left free on purpose: graphs, cuBLAS, other processes
    std::size_t page_bytes = 0;             // one KV page, every layer's K and V
    int kv_pages = 0;                       // handed out by the KV manager
    std::size_t kv_bytes = 0;               // the pool, its pad page included
    std::size_t free_after_kv_bytes = 0;    // measured after the pool
    int tokens_per_page = 0;
};

std::string describe(const VramBudget& b);  // the table the server logs at startup, in MiB

}  // namespace neuroserve::core
