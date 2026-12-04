#include "prefill_from_offset.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "neuroserve/kernels/argmax.hpp"
#include "neuroserve/kernels/attention_varlen.hpp"

#include "embedding.cuh"
#include "fused_norm.cuh"
#include "kv_scatter.cuh"
#include "linear.cuh"
#include "residual_add.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"
#include "swiglu.cuh"
#include "util.h"

namespace neuroserve::backend_detail {
namespace {

// Row of the pool where position j is stored: page block_table[j / page_size], slot j % page_size.
__device__ __forceinline__ size_t paged_row(const int* __restrict__ block_table, int j, int page_size) {
    return static_cast<size_t>(block_table[j / page_size]) * page_size + (j % page_size);
}

// One block per (query head, new token). The math, step by step, is attention_decode_paged's:
// float dot products, softmax with the max subtracted, one thread summing in order, then the value
// blend in position order. Only the length differs per query: S = start + t + 1 (causal).
// One query row `t` of q/out, head h, over the S positions in block_table.
__device__ __forceinline__ void attend_row(const __half* __restrict__ q, const __half* __restrict__ k_pool,
                                           const __half* __restrict__ v_pool, const int* __restrict__ block_table,
                                           __half* __restrict__ out, int t, int h, int S, int page_size, int n_heads,
                                           int n_kv_heads, int head_dim) {
    extern __shared__ float scores[];  // S floats
    __shared__ float s_max, s_sum;

    const int g = h / (n_heads / n_kv_heads);  // grouped-query sharing
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const __half* qv = q + (static_cast<size_t>(t) * n_heads + h) * head_dim;

    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        const __half* kv = k_pool + (paged_row(block_table, j, page_size) * n_kv_heads + g) * head_dim;
        float dot = 0.f;
        for (int d = 0; d < head_dim; d++) dot += __half2float(qv[d]) * __half2float(kv[d]);
        scores[j] = dot * scale;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < S; j++) mx = fmaxf(mx, scores[j]);
        s_max = mx;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < S; j += blockDim.x) scores[j] = expf(scores[j] - s_max);
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (int j = 0; j < S; j++) sum += scores[j];
        s_sum = sum;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < S; j += blockDim.x) scores[j] /= s_sum;
    __syncthreads();

    __half* o = out + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < S; j++)
            acc += scores[j] * __half2float(v_pool[(paged_row(block_table, j, page_size) * n_kv_heads + g) * head_dim + d]);
        o[d] = __float2half_rn(acc);
    }
}

__global__ void attention_prefill_paged_kernel(const __half* __restrict__ q, const __half* __restrict__ k_pool,
                                               const __half* __restrict__ v_pool,
                                               const int* __restrict__ block_table, __half* __restrict__ out,
                                               int start, int page_size, int n_heads, int n_kv_heads, int head_dim) {
    const int t = blockIdx.y;
    attend_row(q, k_pool, v_pool, block_table, out, t, blockIdx.x, start + t + 1, page_size, n_heads, n_kv_heads,
               head_dim);
}

// Mixed steps (Day 53): one block per (query head, decode row). Row b is one sequence's newest
// token: it attends to lens[b] cached positions and itself, through its own table (tables + b *
// max_pages). The same math as a prefill query.
__global__ void attention_decode_rows_kernel(const __half* __restrict__ q, const __half* __restrict__ k_pool,
                                             const __half* __restrict__ v_pool, const int* __restrict__ tables,
                                             const int* __restrict__ lens, __half* __restrict__ out, int max_pages,
                                             int page_size, int n_heads, int n_kv_heads, int head_dim) {
    const int b = blockIdx.y;
    attend_row(q, k_pool, v_pool, tables + static_cast<size_t>(b) * max_pages, out, b, blockIdx.x, lens[b] + 1,
               page_size, n_heads, n_kv_heads, head_dim);
}

// The engine's layer_forward_paged (engine/paged.cu, static there), with the new tokens at
// positions start .. start + T - 1 and attention over the whole cached prefix.
void layer_forward_from(cublasHandle_t handle, const LayerConfig& c, const LayerWeights& w, LayerScratch& s,
                        __half* x, const int* d_positions, const float* d_inv_freq, int T, int start,
                        __half* k_pool, __half* v_pool, const int* d_table, int page_size, const NormFusion& nf) {
    const int qdim = c.n_heads * c.head_dim, kvdim = c.n_kv_heads * c.head_dim;
    const size_t n_hidden = static_cast<size_t>(T) * c.hidden;

    if (!nf.normed_in) {
        rmsnorm(x, w.attn_norm, s.norm, T, c.hidden, c.eps);
    }
    linear(handle, s.norm, w.wq, s.q, T, c.hidden, qdim);
    linear(handle, s.norm, w.wk, s.k, T, c.hidden, kvdim);
    linear(handle, s.norm, w.wv, s.v, T, c.hidden, kvdim);
    rope_apply(s.q, s.k, d_positions, d_inv_freq, T, c.n_heads, c.n_kv_heads, c.head_dim);

    kv_scatter(s.k, k_pool, d_table, start, T, page_size, kvdim);  // the new tokens' K/V first:
    kv_scatter(s.v, v_pool, d_table, start, T, page_size, kvdim);  // each query also attends to itself
    attention_prefill_paged(s.q, k_pool, v_pool, d_table, s.attn, start, T, page_size, c.n_heads, c.n_kv_heads,
                            c.head_dim);

    linear(handle, s.attn, w.wo, s.proj, T, qdim, c.hidden);
    if (nf.on) {
        neuroserve::kernels::residual_rmsnorm(x, s.proj, w.mlp_norm, s.norm, T, c.hidden, c.eps, nullptr);
    } else {
        residual_add(x, s.proj, x, n_hidden);
        rmsnorm(x, w.mlp_norm, s.norm, T, c.hidden, c.eps);
    }
    linear(handle, s.norm, w.w_gate, s.gate, T, c.hidden, c.inter);
    linear(handle, s.norm, w.w_up, s.up, T, c.hidden, c.inter);
    swiglu(s.gate, s.up, s.act, static_cast<size_t>(T) * c.inter);
    linear(handle, s.act, w.w_down, s.proj, T, c.inter, c.hidden);
    if (nf.next_norm != nullptr) {  // the next layer's attention norm (or the final norm), fused
        neuroserve::kernels::residual_rmsnorm(x, s.proj, nf.next_norm, nf.next_out ? nf.next_out : s.norm, T,
                                              c.hidden, c.eps, nullptr);
    } else {
        residual_add(x, s.proj, x, n_hidden);
    }
}

// layer_forward_from for a pack of sequences: the projections, RoPE (packed positions) and the MLP
// run once on all T packed tokens; K/V are scattered into each sequence's own pages; attention is
// the varlen tiled kernel (`a` describes the pack; its q and out are the scratch's).
void layer_forward_batch(cublasHandle_t handle, const LayerConfig& c, const LayerWeights& w, LayerScratch& s,
                         __half* x, const int* d_positions, const float* d_inv_freq, int T, __half* k_pool,
                         __half* v_pool, const std::vector<PrefillPart>& parts, const std::vector<int>& cu,
                         int page_size, neuroserve::kernels::VarlenAttentionArgs a, const int* d_tile_map,
                         int num_tiles, const std::vector<DecodeRow>& decodes, const int* d_decode_tables,
                         const int* d_decode_lens, int max_decode_keys, cudaEvent_t inputs_ready,
                         const NormFusion& nf) {
    const int qdim = c.n_heads * c.head_dim, kvdim = c.n_kv_heads * c.head_dim;
    const size_t n_hidden = static_cast<size_t>(T) * c.hidden;

    if (!nf.normed_in) {
        rmsnorm(x, w.attn_norm, s.norm, T, c.hidden, c.eps);
    }
    linear(handle, s.norm, w.wq, s.q, T, c.hidden, qdim);
    linear(handle, s.norm, w.wk, s.k, T, c.hidden, kvdim);
    linear(handle, s.norm, w.wv, s.v, T, c.hidden, kvdim);
    if (inputs_ready != nullptr) {  // layer 0: the positions, tables and tile map must have landed
        CUDA_CHECK(cudaStreamWaitEvent(nullptr, inputs_ready, 0));
    }
    rope_apply(s.q, s.k, d_positions, d_inv_freq, T, c.n_heads, c.n_kv_heads, c.head_dim);

    for (size_t b = 0; b < parts.size(); ++b) {  // each sequence's new K/V into its own pages, first
        const PrefillPart& p = parts[b];
        const size_t row = static_cast<size_t>(cu[b]) * kvdim;
        const int Tb = cu[b + 1] - cu[b];
        kv_scatter(s.k + row, k_pool, p.seq->d_table, p.start, Tb, page_size, kvdim);
        kv_scatter(s.v + row, v_pool, p.seq->d_table, p.start, Tb, page_size, kvdim);
    }
    const int Tp = cu.back();  // the prefill rows; decode rows follow them
    for (size_t i = 0; i < decodes.size(); ++i) {  // each decode row's K/V at its sequence's next position
        const size_t row = static_cast<size_t>(Tp) + i;
        kv_scatter(s.k + row * kvdim, k_pool, decodes[i].seq->d_table, decodes[i].seq->len, 1, page_size, kvdim);
        kv_scatter(s.v + row * kvdim, v_pool, decodes[i].seq->d_table, decodes[i].seq->len, 1, page_size, kvdim);
    }
    // Attention, dispatched per segment: the prefill segments through the varlen tiled kernel, the
    // decode rows through one row-per-sequence kernel.
    if (!parts.empty()) {
        a.q = s.q;
        a.out = s.attn;
        a.k_pool = k_pool;
        a.v_pool = v_pool;
        neuroserve::kernels::attention_prefill_varlen_tiled(a, d_tile_map, num_tiles,
                                                            neuroserve::kernels::TileShape::k64x32);
    }
    if (!decodes.empty()) {
        const size_t off = static_cast<size_t>(Tp) * qdim;
        const dim3 grid(static_cast<unsigned>(c.n_heads), static_cast<unsigned>(decodes.size()));
        attention_decode_rows_kernel<<<grid, 128, static_cast<size_t>(max_decode_keys) * sizeof(float)>>>(
            s.q + off, k_pool, v_pool, d_decode_tables, d_decode_lens, s.attn + off, a.max_pages, page_size,
            c.n_heads, c.n_kv_heads, c.head_dim);
    }

    linear(handle, s.attn, w.wo, s.proj, T, qdim, c.hidden);
    if (nf.on) {
        neuroserve::kernels::residual_rmsnorm(x, s.proj, w.mlp_norm, s.norm, T, c.hidden, c.eps, nullptr);
    } else {
        residual_add(x, s.proj, x, n_hidden);
        rmsnorm(x, w.mlp_norm, s.norm, T, c.hidden, c.eps);
    }
    linear(handle, s.norm, w.w_gate, s.gate, T, c.hidden, c.inter);
    linear(handle, s.norm, w.w_up, s.up, T, c.hidden, c.inter);
    swiglu(s.gate, s.up, s.act, static_cast<size_t>(T) * c.inter);
    linear(handle, s.act, w.w_down, s.proj, T, c.inter, c.hidden);
    if (nf.next_norm != nullptr) {  // the next layer's attention norm (or the final norm), fused
        neuroserve::kernels::residual_rmsnorm(x, s.proj, nf.next_norm, nf.next_out ? nf.next_out : s.norm, T,
                                              c.hidden, c.eps, nullptr);
    } else {
        residual_add(x, s.proj, x, n_hidden);
    }
}

// The engine's head_logits (engine/paged.cu, static there).
void head_logits(Model& m, int T, std::vector<float>& logits) {
    const int H = m.cfg.hidden;
    const __half* last = m.d_x + static_cast<size_t>(T - 1) * H;
    rmsnorm(last, m.final_norm, m.d_normed, 1, H, m.cfg.eps);
    linear(m.handle, m.d_normed, m.embed, m.d_logits, 1, H, m.vocab);
    CUDA_CHECK(cudaGetLastError());
    std::vector<__half> host(static_cast<size_t>(m.vocab));
    CUDA_CHECK(cudaMemcpy(host.data(), m.d_logits, static_cast<size_t>(m.vocab) * sizeof(__half), cudaMemcpyDeviceToHost));
    logits.resize(static_cast<size_t>(m.vocab));
    for (int v = 0; v < m.vocab; v++) logits[static_cast<size_t>(v)] = __half2float(host[static_cast<size_t>(v)]);
}

}  // namespace

void attention_prefill_paged(const __half* q, const __half* k_pool, const __half* v_pool, const int* block_table,
                             __half* out, int start, int T, int page_size, int n_heads, int n_kv_heads, int head_dim,
                             cudaStream_t stream) {
    const size_t shmem = static_cast<size_t>(start + T) * sizeof(float);  // the longest query's scores
    if (shmem > 48 * 1024) {
        fprintf(stderr, "attention_prefill_paged: %d positions need %zu bytes of shared memory (limit 48 KB)\n",
                start + T, shmem);
        exit(1);
    }
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(T));
    attention_prefill_paged_kernel<<<grid, 128, shmem, stream>>>(q, k_pool, v_pool, block_table, out, start,
                                                                 page_size, n_heads, n_kv_heads, head_dim);
}

void copy_page(const Model& m, PagedKVCache& c, int from, int to) {
    const size_t bytes = static_cast<size_t>(c.page_size) * m.cfg.n_kv_heads * m.cfg.head_dim * sizeof(__half);
    const size_t offset_from = static_cast<size_t>(from) * bytes;
    const size_t offset_to = static_cast<size_t>(to) * bytes;
    for (size_t l = 0; l < c.k_pool.size(); ++l) {
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(c.k_pool[l]) + offset_to,
                                   reinterpret_cast<const char*>(c.k_pool[l]) + offset_from, bytes,
                                   cudaMemcpyDeviceToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(c.v_pool[l]) + offset_to,
                                   reinterpret_cast<const char*>(c.v_pool[l]) + offset_from, bytes,
                                   cudaMemcpyDeviceToDevice, 0));
    }
}

void model_prefill_from(Model& m, PagedKVCache& c, Sequence& seq, const std::vector<int>& ids, int start,
                        std::vector<float>& logits, bool fused_norm) {
    const int total = static_cast<int>(ids.size());
    const int T = total - start;  // the uncached tokens
    if ((seq.len != 0 && seq.len != start) || start <= 0 || T <= 0) {  // cached prefix, or the next chunk
        fprintf(stderr, "model_prefill_from: needs 0 < start < %d and the sequence at 0 or start, got start %d, len %d\n",
                total, start, seq.len);
        exit(1);
    }
    if (T > m.max_T || static_cast<int>(seq.pages.size()) * c.page_size < total ||
        static_cast<int>(seq.pages.size()) > seq.max_pages) {
        fprintf(stderr, "model_prefill_from: %d tokens do not fit (%zu pages, scratch %d)\n", total, seq.pages.size(),
                m.max_T);
        exit(1);
    }
    CUDA_CHECK(cudaMemcpy(seq.d_table, seq.pages.data(), seq.pages.size() * sizeof(int), cudaMemcpyHostToDevice));
    std::vector<int> pos(static_cast<size_t>(T));
    for (int t = 0; t < T; t++) pos[static_cast<size_t>(t)] = start + t;  // position ids continue the prefix
    CUDA_CHECK(cudaMemcpy(m.d_ids, ids.data() + start, static_cast<size_t>(T) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.d_pos, pos.data(), static_cast<size_t>(T) * sizeof(int), cudaMemcpyHostToDevice));
    embedding_lookup(m.embed, m.d_ids, m.d_x, T, m.cfg.hidden);
    for (int l = 0; l < m.n_layers; l++) {
        layer_forward_from(m.handle, m.cfg, m.layers[static_cast<size_t>(l)], m.scratch, m.d_x, m.d_pos,
                           m.d_inv_freq, T, start, c.k_pool[static_cast<size_t>(l)], c.v_pool[static_cast<size_t>(l)],
                           seq.d_table, c.page_size, norm_fusion(m, l, fused_norm));
    }
    head_logits(m, T, logits);
    seq.len = total;
}

PrefillBatchScratch alloc_prefill_batch_scratch(const Model& m, int max_seqs, int max_pages,
                                                neuroserve::GpuMemoryManager& memory) {
    PrefillBatchScratch s;
    s.max_seqs = max_seqs;
    s.max_pages = max_pages;
    s.max_tiles = m.max_T / 64 + max_seqs;  // ceil(T_b / 64) summed over at most max_seqs sequences
    const auto get = [&memory](size_t bytes) {
        return memory.allocate(neuroserve::core::MemoryOwner::kWorkspace, bytes, "batched prefill scratch");
    };
    s.d_tables = static_cast<int*>(get(sizeof(int) * static_cast<size_t>(max_seqs) * static_cast<size_t>(max_pages)));
    s.d_cu = static_cast<int*>(get(sizeof(int) * static_cast<size_t>(max_seqs + 1)));
    s.d_start = static_cast<int*>(get(sizeof(int) * static_cast<size_t>(max_seqs)));
    s.d_tile_map = static_cast<int*>(get(sizeof(int) * 2 * static_cast<size_t>(s.max_tiles)));
    const size_t rows = static_cast<size_t>(max_seqs) * static_cast<size_t>(m.cfg.hidden);
    s.d_last = static_cast<__half*>(get(sizeof(__half) * rows));
    s.d_last_norm = static_cast<__half*>(get(sizeof(__half) * rows));
    s.d_logits = static_cast<__half*>(get(sizeof(__half) * static_cast<size_t>(max_seqs) * static_cast<size_t>(m.vocab)));
    s.d_next = static_cast<int*>(get(sizeof(int) * static_cast<size_t>(max_seqs)));
    // Transfers (Day 61): a non-blocking copy stream (it must not wait for the legacy stream by
    // itself, or nothing would overlap), pinned staging, events for the order.
    const size_t table_ints = static_cast<size_t>(max_seqs) * static_cast<size_t>(max_pages);
    s.stage_ints = 2 * static_cast<size_t>(m.max_T) + 2 * table_ints + static_cast<size_t>(2 * max_seqs + 1) +
                   2 * static_cast<size_t>(s.max_tiles);
    CUDA_CHECK(cudaStreamCreateWithFlags(&s.copy_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMallocHost(&s.h_stage, s.stage_ints * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&s.h_next, static_cast<size_t>(max_seqs) * sizeof(int)));
    for (cudaEvent_t* e : {&s.ev_entry, &s.ev_done, &s.ev_out}) {
        CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    }
    for (cudaEvent_t* e : {&s.ev_inputs, &s.ev_t_copy0, &s.ev_t_compute0, &s.ev_t_layer0}) {
        CUDA_CHECK(cudaEventCreate(e));  // timed: the trace reads them
    }
    return s;
}

void free_prefill_batch_scratch(PrefillBatchScratch& s, neuroserve::GpuMemoryManager& memory) {
    for (void* p : {static_cast<void*>(s.d_tables), static_cast<void*>(s.d_cu), static_cast<void*>(s.d_start),
                    static_cast<void*>(s.d_tile_map), static_cast<void*>(s.d_last), static_cast<void*>(s.d_last_norm),
                    static_cast<void*>(s.d_logits), static_cast<void*>(s.d_next)}) {
        memory.free(p);
    }
    if (s.copy_stream != nullptr) {
        cudaStreamSynchronize(s.copy_stream);
        cudaStreamDestroy(s.copy_stream);
    }
    cudaFreeHost(s.h_stage);
    cudaFreeHost(s.h_next);
    for (cudaEvent_t e : {s.ev_entry, s.ev_inputs, s.ev_done, s.ev_out, s.ev_t_copy0, s.ev_t_compute0,
                          s.ev_t_layer0}) {
        if (e != nullptr) cudaEventDestroy(e);
    }
    s = PrefillBatchScratch{};
}

std::vector<int> model_prefill_batch(Model& m, PagedKVCache& c, const std::vector<PrefillPart>& parts,
                                     PrefillBatchScratch& s) {
    if (parts.empty()) {
        throw std::logic_error("model_prefill_batch: no sequences");
    }
    return model_mixed_batch(m, c, parts, {}, s);
}

std::vector<int> model_mixed_batch(Model& m, PagedKVCache& c, const std::vector<PrefillPart>& parts,
                                   const std::vector<DecodeRow>& decodes, PrefillBatchScratch& s) {
    const int Bp = static_cast<int>(parts.size());
    const int Bd = static_cast<int>(decodes.size());
    const int B = Bp + Bd;
    if (B < 1 || B > s.max_seqs) {
        throw std::logic_error("model_prefill_batch: " + std::to_string(B) + " sequences, scratch for " +
                               std::to_string(s.max_seqs));
    }
    std::vector<int> cu{0}, start, ids, pos, tables(static_cast<size_t>(B) * static_cast<size_t>(s.max_pages), 0);
    std::vector<Sequence*> own_tables;
    int max_keys = 1;
    for (int b = 0; b < Bp; ++b) {
        const PrefillPart& p = parts[static_cast<size_t>(b)];
        const int total = static_cast<int>(p.ids->size());
        const int T = total - p.start;
        // A new prefill (length 0, a cached prefix or none) or the next chunk of one (length = start).
        if ((p.seq->len != 0 && p.seq->len != p.start) || p.start < 0 || T <= 0 ||
            static_cast<int>(p.seq->pages.size()) * c.page_size < total ||
            static_cast<int>(p.seq->pages.size()) > s.max_pages) {
            throw std::logic_error("model_prefill_batch: sequence " + std::to_string(b) + " does not fit (" +
                                   std::to_string(total) + " tokens from " + std::to_string(p.start) + ", " +
                                   std::to_string(p.seq->pages.size()) + " pages, length " +
                                   std::to_string(p.seq->len) + ")");
        }
        cu.push_back(cu.back() + T);
        start.push_back(p.start);
        max_keys = std::max(max_keys, total);
        for (int t = p.start; t < total; ++t) {
            ids.push_back((*p.ids)[static_cast<size_t>(t)]);
            pos.push_back(t);  // position ids continue each sequence's cached prefix
        }
        std::copy(p.seq->pages.begin(), p.seq->pages.end(), tables.begin() + static_cast<long>(b) * s.max_pages);
        own_tables.push_back(p.seq);  // its own table too: for kv_scatter, and later the decode path
    }
    const int Tp = cu.back();
    int max_decode_keys = 1;
    for (int i = 0; i < Bd; ++i) {  // a decode row: its sequence's next token, after everything it holds
        const DecodeRow& d = decodes[static_cast<size_t>(i)];
        const int len = d.seq->len;
        if (len < 1 || static_cast<int>(d.seq->pages.size()) * c.page_size < len + 1 ||
            static_cast<int>(d.seq->pages.size()) > s.max_pages) {
            throw std::logic_error("model_mixed_batch: decode row " + std::to_string(i) + " does not fit (length " +
                                   std::to_string(len) + ", " + std::to_string(d.seq->pages.size()) + " pages)");
        }
        ids.push_back(d.token);
        pos.push_back(len);
        start.push_back(len);  // after the prefill parts' starts: the decode rows' lengths
        max_decode_keys = std::max(max_decode_keys, len + 1);
        std::copy(d.seq->pages.begin(), d.seq->pages.end(),
                  tables.begin() + static_cast<long>(Bp + i) * s.max_pages);
        own_tables.push_back(d.seq);
    }
    if (static_cast<size_t>(max_decode_keys) * sizeof(float) > 48 * 1024) {
        throw std::logic_error("model_mixed_batch: a decode row's " + std::to_string(max_decode_keys) +
                               " positions exceed the attention kernel's shared memory");
    }
    const int T = Tp + Bd;
    if (T > m.max_T) {
        throw std::logic_error("model_prefill_batch: " + std::to_string(T) + " tokens exceed the scratch (" +
                               std::to_string(m.max_T) + ")");
    }
    const std::vector<int> prefill_start(start.begin(), start.begin() + Bp);
    const std::vector<int> tile_map =
        Bp > 0 ? neuroserve::kernels::varlen_tile_map(cu, prefill_start, 64) : std::vector<int>{};  // 64 x 32 rows
    if (static_cast<int>(tile_map.size() / 2) > s.max_tiles) {
        throw std::logic_error("model_prefill_batch: more tiles than the scratch holds");
    }
    // The inputs, staged in pinned memory and sent on the copy stream (Day 61): the token ids first,
    // then the rest, each in one asynchronous copy. The copy stream first waits for whatever the
    // compute stream had queued (it may still read these buffers).
    int* h = s.h_stage;
    struct Upload {
        void* dst;
        const int* src;
        size_t n;
    };
    std::vector<Upload> rest;
    const auto stage = [&h](const int* src, size_t n) {
        std::copy(src, src + n, h);
        const int* at = h;
        h += n;
        return at;
    };
    const int* h_ids = stage(ids.data(), ids.size());
    rest.push_back({m.d_pos, stage(pos.data(), pos.size()), pos.size()});
    rest.push_back({s.d_tables, stage(tables.data(), tables.size()), tables.size()});
    rest.push_back({s.d_cu, stage(cu.data(), cu.size()), cu.size()});
    rest.push_back({s.d_start, stage(start.data(), start.size()), start.size()});
    if (!tile_map.empty()) {
        rest.push_back({s.d_tile_map, stage(tile_map.data(), tile_map.size()), tile_map.size()});
    }
    for (Sequence* seq : own_tables) {
        rest.push_back({seq->d_table, stage(seq->pages.data(), seq->pages.size()), seq->pages.size()});
    }
    if (h > s.h_stage + s.stage_ints) {
        throw std::logic_error("model_mixed_batch: the inputs exceed the pinned staging");
    }
    // The ids go up on the compute stream itself, so the embedding starts without a cross-stream
    // handoff (on WSL2 that handoff outlasted all the other uploads: nothing overlapped); the rest
    // goes up on the copy stream meanwhile, and layer 0 waits for it just before RoPE.
    CUDA_CHECK(cudaEventRecord(s.ev_entry, nullptr));
    CUDA_CHECK(cudaStreamWaitEvent(s.copy_stream, s.ev_entry, 0));
    if (s.trace) {
        CUDA_CHECK(cudaEventRecord(s.ev_t_compute0, nullptr));
    }
    CUDA_CHECK(cudaMemcpyAsync(m.d_ids, h_ids, sizeof(int) * static_cast<size_t>(T), cudaMemcpyHostToDevice,
                               nullptr));
    if (s.trace) {
        CUDA_CHECK(cudaEventRecord(s.ev_t_copy0, s.copy_stream));
    }
    for (const Upload& u : rest) {
        CUDA_CHECK(cudaMemcpyAsync(u.dst, u.src, sizeof(int) * u.n, cudaMemcpyHostToDevice, s.copy_stream));
    }
    CUDA_CHECK(cudaEventRecord(s.ev_inputs, s.copy_stream));

    neuroserve::kernels::VarlenAttentionArgs a;
    a.cu_seqlens_q = s.d_cu;
    a.start = s.d_start;
    a.block_tables = s.d_tables;
    a.num_seqs = Bp;  // the varlen kernel sees the prefill segments only
    a.total_q = Tp;
    a.max_keys = max_keys;
    a.max_pages = s.max_pages;
    a.n_heads = m.cfg.n_heads;
    a.n_kv_heads = m.cfg.n_kv_heads;
    a.head_dim = m.cfg.head_dim;
    a.page_size = c.page_size;
    a.scale = 1.f / std::sqrt(static_cast<float>(m.cfg.head_dim));  // = rsqrtf(head_dim), the engine's

    embedding_lookup(m.embed, m.d_ids, m.d_x, T, m.cfg.hidden);
    for (int l = 0; l < m.n_layers; l++) {
        layer_forward_batch(m.handle, m.cfg, m.layers[static_cast<size_t>(l)], m.scratch, m.d_x, m.d_pos,
                            m.d_inv_freq, T, c.k_pool[static_cast<size_t>(l)], c.v_pool[static_cast<size_t>(l)], parts,
                            cu, c.page_size, a, s.d_tile_map, static_cast<int>(tile_map.size() / 2), decodes,
                            s.d_tables + static_cast<size_t>(Bp) * s.max_pages, s.d_start + Bp, max_decode_keys,
                            l == 0 ? s.ev_inputs : nullptr, norm_fusion(m, l, s.fused_norm));
        if (l == 0 && s.trace) {
            CUDA_CHECK(cudaEventRecord(s.ev_t_layer0, nullptr));
        }
    }

    // Each sequence's last row: the final norm and the head, once for all of them.
    const int H = m.cfg.hidden;
    for (int b = 0; b < B; ++b) {  // a prefill part's last row, or a decode row
        const int row = b < Bp ? cu[static_cast<size_t>(b) + 1] - 1 : Tp + (b - Bp);
        CUDA_CHECK(cudaMemcpyAsync(s.d_last + static_cast<size_t>(b) * H, m.d_x + static_cast<size_t>(row) * H,
                                   sizeof(__half) * static_cast<size_t>(H), cudaMemcpyDeviceToDevice, 0));
    }
    rmsnorm(s.d_last, m.final_norm, s.d_last_norm, B, H, m.cfg.eps);
    linear(m.handle, s.d_last_norm, m.embed, s.d_logits, B, H, m.vocab);
    // The greedy choice on the GPU (Day 61; the host loop's rule, ties to the lowest id): B tokens
    // come back on the copy stream instead of B rows of logits.
    neuroserve::kernels::argmax_first_rows(s.d_logits, B, m.vocab, s.d_next, nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(s.ev_done, nullptr));
    CUDA_CHECK(cudaStreamWaitEvent(s.copy_stream, s.ev_done, 0));
    CUDA_CHECK(cudaMemcpyAsync(s.h_next, s.d_next, sizeof(int) * static_cast<size_t>(B), cudaMemcpyDeviceToHost,
                               s.copy_stream));
    CUDA_CHECK(cudaEventRecord(s.ev_out, s.copy_stream));
    CUDA_CHECK(cudaEventSynchronize(s.ev_out));
    if (s.trace) {  // times from the compute stream's start: the copy stream's uploads against layer 0
        float copy0 = 0, inputs = 0, layer0 = 0;
        CUDA_CHECK(cudaEventElapsedTime(&copy0, s.ev_t_compute0, s.ev_t_copy0));
        CUDA_CHECK(cudaEventElapsedTime(&inputs, s.ev_t_compute0, s.ev_inputs));
        CUDA_CHECK(cudaEventElapsedTime(&layer0, s.ev_t_compute0, s.ev_t_layer0));
        ++s.totals.passes;
        s.totals.upload_ms += std::max(0.f, inputs - copy0);
        s.totals.overlapped_ms += std::max(0.f, std::min(inputs, layer0) - std::max(copy0, 0.f));
        s.totals.compute_ms += std::max(0.f, layer0);
    }
    std::vector<int> next(s.h_next, s.h_next + B);
    for (int b = 0; b < B; ++b) {
        if (b < Bp) {
            parts[static_cast<size_t>(b)].seq->len = static_cast<int>(parts[static_cast<size_t>(b)].ids->size());
        } else {
            ++decodes[static_cast<size_t>(b - Bp)].seq->len;  // its token is now cached
        }
    }
    return next;
}

}  // namespace neuroserve::backend_detail
