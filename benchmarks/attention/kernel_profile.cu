// Attention kernels under Nsight Compute (Day 63, docs/profiles/README.md).
//
//   bash scripts/dev.sh bash scripts/ncu_profile.sh          (runs this once per case under ncu)
//   ./build/dev-cuda/benchmarks/attention/ns_kernel_profile --case decode-b16-c512
//
// Launches one case's attention once, on Llama 3.2 1B's shapes (32 query heads, 8 KV heads, head
// dimension 64, 16-token pages) with random data, so `ncu` captures exactly that launch:
//   decode-b<B>-c<C>   cuda-llm-engine's attention_decode_fast, what every decode step runs (graph
//                      or eager): B sequences of C keys each, split-K as choose_num_splits picks
//   prefill-b<B>-t<T>  neuroserve's attention_prefill_varlen_tiled at 64 x 32 (the default), what
//                      batched and mixed prefill run: B fresh prompts of T tokens in one launch
// Pages are a shuffled permutation of the pool, as in a cache that has served many requests, so
// the block-table reads are scattered as in a real step. Nothing else launches a kernel.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "attention_decode_fast.cuh"
#include "neuroserve/kernels/attention_varlen.hpp"

namespace {

namespace nk = neuroserve::kernels;
constexpr int kHeads = 32, kKvHeads = 8, kDim = 64, kPage = 16;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    check(cudaMalloc(&d, h.size() * sizeof(T)), "cudaMalloc");
    check(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

std::vector<__half> random_halves(std::size_t n, std::mt19937& rng) {
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(d(rng));
    return v;
}

// A K or V pool of `pages` pages and B block tables of `per_seq` pages each, the pages shuffled.
struct Pool {
    __half *k = nullptr, *v = nullptr;
    std::int32_t* tables = nullptr;
};

Pool make_pool(int batch, int per_seq, std::mt19937& rng) {
    const int pages = batch * per_seq;
    const std::size_t elems = static_cast<std::size_t>(pages) * kPage * kKvHeads * kDim;
    Pool p;
    p.k = upload(random_halves(elems, rng));
    p.v = upload(random_halves(elems, rng));
    std::vector<std::int32_t> perm(static_cast<std::size_t>(pages));
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    p.tables = upload(perm);  // row b is perm[b * per_seq ...]
    return p;
}

void decode(int batch, int context, std::mt19937& rng) {
    const int per_seq = (context + kPage - 1) / kPage;
    const Pool pool = make_pool(batch, per_seq, rng);
    __half* q = upload(random_halves(static_cast<std::size_t>(batch) * kHeads * kDim, rng));
    __half* out = upload(std::vector<__half>(static_cast<std::size_t>(batch) * kHeads * kDim));
    int* lens = upload(std::vector<int>(static_cast<std::size_t>(batch), context));
    const int splits = choose_num_splits(batch, kKvHeads, context);
    float* ws = upload(std::vector<float>(attention_decode_fast_workspace_floats(batch, kHeads, splits)));
    std::printf("decode: %d sequences x %d keys, %d splits\n", batch, context, splits);
    attention_decode_fast(q, pool.k, pool.v, pool.tables, lens, out, ws, batch, per_seq, kPage, kHeads, kKvHeads,
                          kDim, splits, nullptr);
    check(cudaGetLastError(), "attention_decode_fast");
    check(cudaDeviceSynchronize(), "decode");
}

void prefill(int batch, int tokens, std::mt19937& rng) {
    const int per_seq = (tokens + kPage - 1) / kPage;
    const Pool pool = make_pool(batch, per_seq, rng);
    const int total = batch * tokens;
    std::vector<std::int32_t> cu(static_cast<std::size_t>(batch) + 1), start(static_cast<std::size_t>(batch), 0);
    for (int b = 0; b <= batch; ++b) cu[static_cast<std::size_t>(b)] = b * tokens;
    const std::vector<std::int32_t> map = nk::varlen_tile_map(cu, start, nk::tile_rows(nk::TileShape::k64x32));
    nk::VarlenAttentionArgs a;
    a.q = upload(random_halves(static_cast<std::size_t>(total) * kHeads * kDim, rng));
    a.k_pool = pool.k;
    a.v_pool = pool.v;
    a.cu_seqlens_q = upload(cu);
    a.start = upload(start);
    a.block_tables = pool.tables;
    a.out = upload(std::vector<__half>(static_cast<std::size_t>(total) * kHeads * kDim));
    a.num_seqs = batch;
    a.total_q = total;
    a.max_keys = tokens;
    a.max_pages = per_seq;
    a.n_heads = kHeads;
    a.n_kv_heads = kKvHeads;
    a.head_dim = kDim;
    a.page_size = kPage;
    a.scale = 1.f / std::sqrt(static_cast<float>(kDim));
    const int tiles = static_cast<int>(map.size() / 2);
    std::printf("prefill: %d prompts x %d tokens, %d tiles of 64 x 32, %d blocks\n", batch, tokens, tiles,
                tiles * kHeads);
    nk::attention_prefill_varlen_tiled(a, upload(map), tiles, nk::TileShape::k64x32);
    check(cudaGetLastError(), "attention_prefill_varlen_tiled");
    check(cudaDeviceSynchronize(), "prefill");
}

}  // namespace

int main(int argc, char** argv) {
    std::string name;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--case" && i + 1 < argc) name = argv[++i];
    }
    int b = 0, n = 0;
    std::mt19937 rng(63);
    if (std::sscanf(name.c_str(), "decode-b%d-c%d", &b, &n) == 2 && b >= 1 && b <= 64 && n >= 1 && n <= 8192) {
        decode(b, n, rng);
    } else if (std::sscanf(name.c_str(), "prefill-b%d-t%d", &b, &n) == 2 && b >= 1 && b <= 64 && n >= 1 &&
               n <= 8192) {
        prefill(b, n, rng);
    } else {
        std::fprintf(stderr, "usage: %s --case decode-b<B>-c<C> | prefill-b<B>-t<T>   (B 1-64, C/T 1-8192)\n",
                     argv[0]);
        return 2;
    }
    return 0;
}
