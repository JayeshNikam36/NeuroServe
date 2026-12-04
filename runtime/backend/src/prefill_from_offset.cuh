#pragma once
#include <cstdint>
// Prefill from a cached offset (docs/kv-cache.md, "Prefill from a cached offset", Day 34).
// Internal to the CUDA backend: uses cuda-llm-engine's types and kernels, without modifying it.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <vector>

#include "neuroserve/backend/gpu_memory.hpp"
#include "paged.h"

namespace neuroserve::backend_detail {

// Causal attention for T new query tokens over a paged cache: query t sits at position start + t
// and attends to positions 0 .. start + t, all read through the block table (the cached prefix and
// the new tokens' own K/V, which must already be scattered into the pool).
// q, out: [T, n_heads, head_dim]. k_pool, v_pool: [num_pages, page_size, n_kv_heads, head_dim].
// The per-query math is attention_decode_paged's, so a suffix token gets the same attention as the
// decode path would give it.
void attention_prefill_paged(const __half* q, const __half* k_pool, const __half* v_pool,
                             const int* block_table, __half* out, int start, int T, int page_size,
                             int n_heads, int n_kv_heads, int head_dim, cudaStream_t stream = 0);

// Prefills ids[start ..] for a sequence whose first `start` positions are already in its pages
// (reused from the prefix cache): positions and RoPE start at `start`, the new K/V go into the
// sequence's pages, and attention covers the whole prefix. seq.pages must already cover ids.size()
// tokens (the backend gives it the manager's blocks); 0 < start < ids.size(). The sequence's length
// is 0 (a prefix from the cache) or start (the next chunk of a chunked prefill). At most m.max_T new
// tokens. Sets seq.len and returns the last token's logits, like model_prefill_paged.
// Copies page `from`'s K and V, in every layer, into page `to` (copy-on-write: a reused page the
// prefill is about to write into). Stream-ordered before the prefill's kernels.
void copy_page(const Model& m, PagedKVCache& c, int from, int to);

// fused_norm: each residual add fused with the norm after it (Day 62, docs/fused-norm.md); the
// same results either way.
void model_prefill_from(Model& m, PagedKVCache& c, Sequence& seq, const std::vector<int>& ids, int start,
                        std::vector<float>& logits, bool fused_norm);

// ---- Batched prefill (Day 51, docs/prefill-attention.md) ----------------------------------------

// One sequence of a batched prefill: its whole input ids, of which the first `start` positions are
// already in its pages (a prefix-cache hit, or earlier chunks of a chunked prefill; 0 for a fresh
// prompt). seq.pages must cover ids.size() tokens; seq.len is 0, or `start` for a next chunk.
struct PrefillPart {
    Sequence* seq = nullptr;
    const std::vector<int>* ids = nullptr;
    int start = 0;
};

// Device buffers for a batched prefill of up to max_seqs sequences: their block tables, offsets
// and tile map, and the last rows and logits of every sequence.
// What the transfer timing saw (Day 61), summed over the traced passes, in milliseconds.
struct TransferTrace {
    std::uint64_t passes = 0;
    double upload_ms = 0;      // the copy stream's uploads (all but the token ids)
    double overlapped_ms = 0;  // of those, while the compute stream was running layer 0
    double compute_ms = 0;     // the compute stream's ids, embedding and layer 0
};

struct PrefillBatchScratch {
    int max_seqs = 0;
    int max_pages = 0;
    int max_tiles = 0;
    int* d_tables = nullptr;    // [max_seqs, max_pages]
    int* d_cu = nullptr;        // [max_seqs + 1]
    int* d_start = nullptr;     // [max_seqs]
    int* d_tile_map = nullptr;  // [2 * max_tiles]
    __half* d_last = nullptr;   // [max_seqs, hidden]: each sequence's last hidden row
    __half* d_last_norm = nullptr;
    __half* d_logits = nullptr;  // [max_seqs, vocab]
    // Transfers (Day 61, docs/prefill-attention.md): a copy stream of its own and pinned staging.
    // The inputs go up on the copy stream, the token ids first, so the embedding and layer 0's
    // norm and Q/K/V GEMMs run on the compute (legacy) stream while the rest of them lands; the
    // greedy choice is made on the GPU and only the next tokens come back. Events order the two.
    int* d_next = nullptr;         // [max_seqs]
    cudaStream_t copy_stream = nullptr;
    int* h_stage = nullptr;        // pinned: ids, positions, tables, cu, start, tile map, each sequence's table
    int* h_next = nullptr;         // pinned: [max_seqs]
    size_t stage_ints = 0;
    cudaEvent_t ev_entry = nullptr, ev_inputs = nullptr, ev_done = nullptr, ev_out = nullptr;
    // Optional timing of the overlap (set_transfer_trace): timestamps on both streams.
    bool trace = false;
    // Each residual add fused with the norm after it (Day 62, docs/fused-norm.md).
    bool fused_norm = true;
    cudaEvent_t ev_t_copy0 = nullptr, ev_t_compute0 = nullptr, ev_t_layer0 = nullptr;
    TransferTrace totals;
};

// Through the GPU memory manager (Day 58), as workspace.
PrefillBatchScratch alloc_prefill_batch_scratch(const Model& m, int max_seqs, int max_pages,
                                                neuroserve::GpuMemoryManager& memory);
void free_prefill_batch_scratch(PrefillBatchScratch& s, neuroserve::GpuMemoryManager& memory);

// Prefills several sequences in one forward pass: their new tokens are packed (at most m.max_T in
// all), every projection and the MLP run once on the pack, each sequence's K/V go into its own
// pages, and attention is the varlen tiled kernel over the pack. Sets every seq.len and returns
// each sequence's next token (the argmax of its last position's logits, ties to the lowest id).
std::vector<int> model_prefill_batch(Model& m, PagedKVCache& c, const std::vector<PrefillPart>& parts,
                                     PrefillBatchScratch& s);

// ---- Mixed steps (Day 53) -----------------------------------------------------------------------

// One decode row of a mixed step: a prefilled sequence and the token it was fed back (its newest),
// to be cached at position seq.len. seq.pages must already cover seq.len + 1 tokens.
struct DecodeRow {
    Sequence* seq = nullptr;
    int token = 0;
};

// One forward pass over prefill parts and decode rows together: the decode rows are packed after
// the prefill tokens (at most m.max_T rows, at most s.max_seqs sequences in all), the projections,
// RoPE and the MLP run once on every row, and attention is dispatched per segment (the varlen
// tiled kernel for the prefill parts, a row-per-sequence kernel for the decode rows). Returns the
// next token of every part, then of every decode row; sets each part's seq.len and adds one to each
// decode row's.
std::vector<int> model_mixed_batch(Model& m, PagedKVCache& c, const std::vector<PrefillPart>& parts,
                                   const std::vector<DecodeRow>& decodes, PrefillBatchScratch& s);

}  // namespace neuroserve::backend_detail
