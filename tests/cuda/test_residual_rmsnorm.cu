// The fused residual add + RMSNorm (Day 62) against cuda-llm-engine's two kernels it replaces,
// residual_add then rmsnorm, bit for bit: the new residual stream and the normalised rows, for
// Llama 3.2 1B's hidden size at every batch shape the backend runs, other hidden sizes (one and
// several vectors per thread), large magnitudes, overflow to infinity and NaN. GPU, no model.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "neuroserve/kernels/residual_rmsnorm.hpp"
#include "residual_add.cuh"
#include "rmsnorm.cuh"

namespace {

namespace k = neuroserve::kernels;
constexpr float kEps = 1e-5f;  // Llama 3.2's rms_norm_eps

struct Inputs {
    int rows = 0, hidden = 0;
    std::vector<__half> x, proj, w;
};

Inputs random_inputs(int rows, int hidden, unsigned seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.f, scale), wn(1.f, 0.25f);
    Inputs in;
    in.rows = rows;
    in.hidden = hidden;
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden);
    for (std::size_t i = 0; i < total; ++i) {
        in.x.push_back(__float2half(n(rng)));
        in.proj.push_back(__float2half(n(rng) * 0.5f));
    }
    for (int i = 0; i < hidden; ++i) {
        in.w.push_back(__float2half(wn(rng)));
    }
    return in;
}

std::vector<std::uint16_t> bits(const std::vector<__half>& v) {
    std::vector<std::uint16_t> b(v.size());
    std::memcpy(b.data(), v.data(), v.size() * sizeof(__half));
    return b;
}

struct Outputs {
    std::vector<__half> x, out;
};

// fused: neuroserve's kernel; otherwise the engine's residual_add(x, proj, x) and rmsnorm(x, w, out).
Outputs run(const Inputs& in, bool fused) {
    const std::size_t n = in.x.size();
    __half *d_x = nullptr, *d_p = nullptr, *d_w = nullptr, *d_o = nullptr;
    EXPECT_EQ(cudaMalloc(&d_x, n * sizeof(__half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_p, n * sizeof(__half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_w, in.w.size() * sizeof(__half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_o, n * sizeof(__half)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_x, in.x.data(), n * sizeof(__half), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_p, in.proj.data(), n * sizeof(__half), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_w, in.w.data(), in.w.size() * sizeof(__half), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemset(d_o, 0x7F, n * sizeof(__half)), cudaSuccess);  // NaN: a row not written shows
    if (fused) {
        k::residual_rmsnorm(d_x, d_p, d_w, d_o, in.rows, in.hidden, kEps, nullptr);
    } else {
        residual_add(d_x, d_p, d_x, n, nullptr);
        rmsnorm(d_x, d_w, d_o, in.rows, in.hidden, kEps, nullptr);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Outputs o;
    o.x.resize(n);
    o.out.resize(n);
    EXPECT_EQ(cudaMemcpy(o.x.data(), d_x, n * sizeof(__half), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(o.out.data(), d_o, n * sizeof(__half), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(d_x);
    cudaFree(d_p);
    cudaFree(d_w);
    cudaFree(d_o);
    return o;
}

// The index of the first differing half, or -1.
long first_difference(const std::vector<__half>& a, const std::vector<__half>& b) {
    const auto ba = bits(a), bb = bits(b);
    for (std::size_t i = 0; i < ba.size(); ++i) {
        if (ba[i] != bb[i]) return static_cast<long>(i);
    }
    return -1;
}

void expect_identical(const Inputs& in, const char* what) {
    const Outputs engine = run(in, false);
    const Outputs fused = run(in, true);
    const long dx = first_difference(engine.x, fused.x);
    const long dout = first_difference(engine.out, fused.out);
    EXPECT_EQ(dx, -1) << what << ": the residual stream differs at row " << dx / in.hidden << ", column "
                      << dx % in.hidden << " (rows " << in.rows << ", hidden " << in.hidden << ")";
    EXPECT_EQ(dout, -1) << what << ": the normalised rows differ at row " << dout / in.hidden << ", column "
                        << dout % in.hidden << ": engine " << __half2float(engine.out[static_cast<std::size_t>(
                                                                 dout < 0 ? 0 : dout)])
                        << ", fused " << __half2float(fused.out[static_cast<std::size_t>(dout < 0 ? 0 : dout)])
                        << " (rows " << in.rows << ", hidden " << in.hidden << ")";
}

TEST(ResidualRmsnorm, MatchesTheEngineBitForBitAtLlamaHiddenSize) {
    // 1, 2, 4, 8, 16: decode buckets; 3: a padded batch; 128, 512: prefill packs.
    for (const int rows : {1, 2, 3, 4, 8, 16, 128, 512}) {
        expect_identical(random_inputs(rows, 2048, 1000u + static_cast<unsigned>(rows), 1.f), "hidden 2048");
    }
}

TEST(ResidualRmsnorm, MatchesTheEngineBitForBitAtOtherHiddenSizes) {
    // Fewer vectors than threads, exactly one per thread, one and a bit, and four (the most).
    for (const int hidden : {8, 64, 1000, 2056, 3072, 4096, 8192}) {
        expect_identical(random_inputs(5, hidden, 2000u + static_cast<unsigned>(hidden), 1.f), "other hidden");
    }
}

TEST(ResidualRmsnorm, MatchesTheEngineBitForBitAtLargeMagnitudes) {
    // The residual stream of a late layer runs into the hundreds; the squares into the millions.
    expect_identical(random_inputs(16, 2048, 7u, 300.f), "scale 300");
    expect_identical(random_inputs(16, 2048, 8u, 1e-3f), "scale 1e-3");
}

TEST(ResidualRmsnorm, MatchesTheEngineOnOverflowAndNaN) {
    Inputs in = random_inputs(4, 2048, 9u, 1.f);
    const __half big = __float2half(65504.f);  // the largest FP16: big + big overflows to inf
    in.x[5] = big;
    in.proj[5] = big;  // row 0: inf in the stream, so the whole row normalises to 0 or NaN
    in.x[2048 + 17] = __float2half(std::numeric_limits<float>::quiet_NaN());  // row 1: NaN
    in.proj[2 * 2048 + 3] = __float2half(-std::numeric_limits<float>::infinity());  // row 2: -inf
    expect_identical(in, "overflow and NaN");
}

TEST(ResidualRmsnorm, RejectsUnsupportedHiddenSizes) {
    EXPECT_TRUE(k::residual_rmsnorm_supported(2048));
    EXPECT_TRUE(k::residual_rmsnorm_supported(8192));
    EXPECT_FALSE(k::residual_rmsnorm_supported(8200));
    EXPECT_FALSE(k::residual_rmsnorm_supported(12));
    EXPECT_FALSE(k::residual_rmsnorm_supported(0));
    EXPECT_THROW(k::residual_rmsnorm(nullptr, nullptr, nullptr, nullptr, 1, 12, kEps, nullptr),
                 std::invalid_argument);
}

}  // namespace
