// The GPU's greedy choice (Day 61) against the host loop it replaces, bit for bit: random rows,
// ties, the extremes, NaN. GPU, no model.

#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "neuroserve/kernels/argmax.hpp"

namespace {

// The loop model_mixed_batch ran on the host before Day 61.
int host_argmax(const std::vector<__half>& row) {
    int best = 0;
    float best_v = __half2float(row[0]);
    for (std::size_t v = 1; v < row.size(); ++v) {
        const float x = __half2float(row[v]);
        if (x > best_v) {
            best_v = x;
            best = static_cast<int>(v);
        }
    }
    return best;
}

std::vector<int> device_argmax(const std::vector<std::vector<__half>>& rows) {
    const int n = static_cast<int>(rows.size()), vocab = static_cast<int>(rows[0].size());
    std::vector<__half> flat;
    for (const auto& r : rows) flat.insert(flat.end(), r.begin(), r.end());
    __half* d_logits = nullptr;
    int* d_out = nullptr;
    EXPECT_EQ(cudaMalloc(&d_logits, flat.size() * sizeof(__half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_out, static_cast<std::size_t>(n) * sizeof(int)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_logits, flat.data(), flat.size() * sizeof(__half), cudaMemcpyHostToDevice), cudaSuccess);
    neuroserve::kernels::argmax_first_rows(d_logits, n, vocab, d_out, nullptr);
    std::vector<int> out(static_cast<std::size_t>(n));
    EXPECT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(d_logits);
    cudaFree(d_out);
    return out;
}

TEST(ArgmaxFirstRows, MatchesTheHostLoopOnRandomRowsAndTies) {
    constexpr int kVocab = 128256;  // Llama 3's
    std::mt19937 rng(7);
    std::normal_distribution<float> logit(0.f, 3.f);
    std::uniform_int_distribution<int> id(0, kVocab - 1);
    std::vector<std::vector<__half>> rows;
    for (int r = 0; r < 64; ++r) {
        std::vector<__half> row(kVocab);
        for (auto& x : row) x = __float2half(logit(rng));
        if (r % 4 == 1) {  // a tie for the maximum: the lowest id must win
            const int a = id(rng), b = id(rng);
            row[static_cast<std::size_t>(a)] = row[static_cast<std::size_t>(b)] = __float2half(40.f);
        }
        if (r % 4 == 2) {  // the maximum at the very ends
            row[r % 8 == 2 ? 0 : kVocab - 1] = __float2half(50.f);
        }
        if (r % 4 == 3) {  // coarse FP16 values: many ties everywhere
            for (auto& x : row) x = __float2half(std::round(__half2float(x)));
        }
        rows.push_back(std::move(row));
    }
    const std::vector<int> got = device_argmax(rows);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        EXPECT_EQ(got[r], host_argmax(rows[r])) << "row " << r;
    }
}

TEST(ArgmaxFirstRows, NeverChoosesNaN) {
    std::vector<__half> row(1000, __float2half(1.f));
    row[10] = __float2half(2.f);
    row[500] = __float2half(std::numeric_limits<float>::quiet_NaN());
    std::vector<__half> all_nan(1000, __float2half(std::numeric_limits<float>::quiet_NaN()));
    const std::vector<int> got = device_argmax({row, all_nan});
    EXPECT_EQ(got[0], 10);
    EXPECT_EQ(got[1], 0);
}

}  // namespace
