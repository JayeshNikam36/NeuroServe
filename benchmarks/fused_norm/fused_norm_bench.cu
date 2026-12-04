// Fused residual + RMSNorm, A/B (Day 62, docs/fused-norm.md).
//
//   ./build/dev-cuda/benchmarks/fused_norm/ns_fused_norm_bench --out benchmarks/results/day62-fused-norm.md
//
// 1. The kernels: cuda-llm-engine's residual_add + rmsnorm against neuroserve::kernels::
//    residual_rmsnorm, hidden 2048 (Llama 3.2 1B), for 1 .. 1,024 rows (decode buckets to prefill
//    packs). Each timing: --iters back-to-back calls between two CUDA events, per call; the
//    buffers stay in L2 as a layer's activations do (the GEMM before wrote them). Bytes moved are
//    counted from the code: unfused reads x and proj, writes x, reads x twice and w, writes out;
//    fused reads x, proj and w, writes x and out.
// 2. End to end, through the backend with fused_norm off and on: a graph decode step (P50 wall
//    time of decode_step(), batches of 1, 8 and 16 prefilled to --context tokens) and a batched
//    prefill pass (4 prompts of --context tokens in one prefill_batch() call).
// Interleaved: every round runs both variants of every case, the order alternating from round to
// round; round 1 is discarded (warm-up). SM clock and clock-event reasons through NVML.
// Model: $NS_MODEL_DIR (default /models/llama-3.2-1b-fp16).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nvml.h>

#include "neuroserve/backend/cuda_llm_engine_backend.hpp"
#include "neuroserve/kernels/residual_rmsnorm.hpp"
#include "residual_add.cuh"
#include "rmsnorm.cuh"

namespace {

namespace ns = neuroserve;
using Backend = ns::CudaLlmEngineBackend;
using Clock = std::chrono::steady_clock;

#define CHECK(call)                                                                                     \
    do {                                                                                                \
        const cudaError_t e_ = (call);                                                                  \
        if (e_ != cudaSuccess) {                                                                        \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));            \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

constexpr int kHidden = 2048;
constexpr float kEps = 1e-5f;

struct GpuSample {
    unsigned sm_mhz = 0;
    unsigned long long reasons = 0;
};

class Nvml {
public:
    Nvml() { ok_ = nvmlInit_v2() == NVML_SUCCESS && nvmlDeviceGetHandleByIndex_v2(0, &dev_) == NVML_SUCCESS; }
    ~Nvml() {
        if (ok_) nvmlShutdown();
    }
    GpuSample sample() const {
        GpuSample s;
        if (!ok_) return s;
        nvmlDeviceGetClockInfo(dev_, NVML_CLOCK_SM, &s.sm_mhz);
        nvmlDeviceGetCurrentClocksEventReasons(dev_, &s.reasons);
        return s;
    }

private:
    bool ok_ = false;
    nvmlDevice_t dev_{};
};
constexpr unsigned long long kCapReasons = 0x4ULL | 0x80ULL | 0x20ULL | 0x40ULL | 0x8ULL;  // power, thermal

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const auto i = static_cast<std::size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
    return v[std::min(i, v.size() - 1)];
}
double median(std::vector<double> v) { return percentile(std::move(v), 0.5); }

std::string fmt(double v, int digits = 2) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f", digits, v);
    return buf;
}
std::string pct(double ratio) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%+.1f%%", (ratio - 1.0) * 100.0);
    return buf;
}

// ---- 1. The kernels ------------------------------------------------------------------------------

struct KernelBuffers {
    __half *x = nullptr, *proj = nullptr, *w = nullptr, *out = nullptr;
};

KernelBuffers make_buffers(int max_rows) {
    const std::size_t n = static_cast<std::size_t>(max_rows) * kHidden;
    std::mt19937 rng(62);
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<__half> x(n), proj(n), w(kHidden);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = __float2half(d(rng));
        proj[i] = __float2half(d(rng) * 1e-4f);  // small: x stays bounded over thousands of calls
    }
    for (auto& v : w) v = __float2half(1.f + 0.1f * d(rng));
    KernelBuffers b;
    CHECK(cudaMalloc(&b.x, n * sizeof(__half)));
    CHECK(cudaMalloc(&b.proj, n * sizeof(__half)));
    CHECK(cudaMalloc(&b.w, kHidden * sizeof(__half)));
    CHECK(cudaMalloc(&b.out, n * sizeof(__half)));
    CHECK(cudaMemcpy(b.x, x.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b.proj, proj.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b.w, w.data(), kHidden * sizeof(__half), cudaMemcpyHostToDevice));
    return b;
}

// Microseconds per call, `iters` calls between two events.
double time_kernel(const KernelBuffers& b, int rows, bool fused, int iters, cudaEvent_t e0, cudaEvent_t e1) {
    const std::size_t n = static_cast<std::size_t>(rows) * kHidden;
    auto once = [&] {
        if (fused) {
            ns::kernels::residual_rmsnorm(b.x, b.proj, b.w, b.out, rows, kHidden, kEps, nullptr);
        } else {
            residual_add(b.x, b.proj, b.x, n, nullptr);
            rmsnorm(b.x, b.w, b.out, rows, kHidden, kEps, nullptr);
        }
    };
    for (int i = 0; i < 10; ++i) once();
    CHECK(cudaEventRecord(e0, nullptr));
    for (int i = 0; i < iters; ++i) once();
    CHECK(cudaEventRecord(e1, nullptr));
    CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return 1000.0 * static_cast<double>(ms) / iters;
}

// ---- 2. End to end -------------------------------------------------------------------------------

std::vector<ns::TokenId> prompt_for(int context, int s) {
    std::vector<ns::TokenId> p(static_cast<std::size_t>(context));
    for (int t = 0; t < context; ++t) p[static_cast<std::size_t>(t)] = 100 + (t * 7 + s * 131) % 5000;
    return p;
}

// P50 wall time of a graph decode step, `batch` sequences at `context` tokens.
double decode_ms(Backend& b, int batch, int context, int warmup, int steps) {
    std::vector<ns::SeqId> ids;
    std::vector<ns::TokenId> last;
    for (int s = 0; s < batch; ++s) {
        ids.push_back(b.create_sequence());
        last.push_back(b.prefill(ids.back(), prompt_for(context, s)));
    }
    for (int i = 0; i < warmup; ++i) last = b.decode_step(ids, last);
    std::vector<double> wall;
    for (int i = 0; i < steps; ++i) {
        const auto t0 = Clock::now();
        last = b.decode_step(ids, last);
        wall.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    for (const ns::SeqId id : ids) b.free_sequence(id);
    return median(wall);
}

// P50 wall time of one prefill_batch() call: 4 fresh prompts of `context` tokens in one pack.
double prefill_ms(Backend& b, int context, int reps) {
    std::vector<std::vector<ns::TokenId>> prompts;
    for (int s = 0; s < 4; ++s) prompts.push_back(prompt_for(context, 40 + s));
    std::vector<double> wall;
    for (int r = 0; r < reps; ++r) {
        std::vector<ns::PrefillItem> items(prompts.size());
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            items[i].seq = b.create_sequence();
            items[i].prompt = prompts[i];
        }
        const auto t0 = Clock::now();
        b.prefill_batch(items);
        wall.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        for (const auto& it : items) {
            if (it.error) std::rethrow_exception(it.error);
            b.free_sequence(it.seq);
        }
    }
    return median(wall);
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_path;
    int rounds = 6, iters = 500, context = 512, warmup = 8, steps = 48, reps = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](int& v) {
            if (i + 1 < argc) v = std::atoi(argv[++i]);
        };
        if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--rounds") next(rounds);
        else if (a == "--iters") next(iters);
        else if (a == "--context") next(context);
        else if (a == "--steps") next(steps);
        else if (a == "--reps") next(reps);
        else {
            std::fprintf(stderr, "usage: %s [--out FILE] [--rounds 6] [--iters 500] [--context 512] [--steps 48] "
                                 "[--reps 5]\n", argv[0]);
            return 2;
        }
    }
    if (rounds < 2 || iters < 1 || context < 16 || context > 512 || steps < 1 || reps < 1) {
        std::fprintf(stderr, "rounds >= 2 (the first is discarded), iters, steps, reps >= 1, 16 <= context <= 512\n");
        return 2;
    }
    Nvml nvml;
    unsigned sm_min = ~0u, sm_max = 0;
    int capped = 0, samples = 0;
    auto sample = [&](int round) {
        if (round == 1) return;
        const GpuSample g = nvml.sample();
        sm_min = std::min(sm_min, g.sm_mhz);
        sm_max = std::max(sm_max, g.sm_mhz);
        capped += (g.reasons & kCapReasons) != 0;
        ++samples;
    };

    // ---- 1. The kernels
    const std::vector<int> row_counts = {1, 4, 8, 16, 64, 256, 512, 1024};
    const KernelBuffers kb = make_buffers(row_counts.back());
    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0));
    CHECK(cudaEventCreate(&e1));
    std::vector<std::vector<double>> k_unfused(row_counts.size()), k_fused(row_counts.size());
    for (int round = 1; round <= rounds; ++round) {
        for (std::size_t r = 0; r < row_counts.size(); ++r) {
            for (int k = 0; k < 2; ++k) {
                const bool fused = (k + round) % 2 == 0;  // the order alternates each round
                const double us = time_kernel(kb, row_counts[r], fused, iters, e0, e1);
                if (round > 1) (fused ? k_fused : k_unfused)[r].push_back(us);
            }
            sample(round);
        }
        std::printf("kernels: round %d%s done\n", round, round == 1 ? " (warm-up)" : "");
        std::fflush(stdout);
    }

    // ---- 2. End to end
    const char* env = std::getenv("NS_MODEL_DIR");
    ns::CudaLlmEngineConfig config;
    config.model_dir = env ? env : "/models/llama-3.2-1b-fp16";
    config.max_batch = 16;
    config.max_prompt_tokens = 4 * context;  // the 4 prompts in one pack
    // A sequence must be able to hold max_prompt_tokens; the pool is sized from free VRAM (Day 59).
    config.max_pages_per_sequence = std::max((context + warmup + steps + 1 + 15) / 16 + 1, (4 * context + 15) / 16);
    config.num_pages = 0;
    Backend backend(config);
    backend.set_decode_path(Backend::DecodePath::kGraph);
    const std::vector<int> batches = {1, 8, 16};
    std::vector<std::vector<double>> d_unfused(batches.size()), d_fused(batches.size());
    std::vector<double> p_unfused, p_fused;
    for (int round = 1; round <= rounds; ++round) {
        for (int k = 0; k < 2; ++k) {
            const bool fused = (k + round) % 2 == 0;
            backend.set_fused_norm(fused);
            for (std::size_t i = 0; i < batches.size(); ++i) {
                const double ms = decode_ms(backend, batches[i], context, warmup, steps);
                if (round > 1) (fused ? d_fused : d_unfused)[i].push_back(ms);
            }
            const double pms = prefill_ms(backend, context, reps);
            if (round > 1) (fused ? p_fused : p_unfused).push_back(pms);
            sample(round);
            std::printf("end to end: round %d%s %s: decode %s ms (batch 16), prefill %s ms\n", round,
                        round == 1 ? " (warm-up)" : "", fused ? "fused  " : "unfused",
                        fmt(round > 1 ? (fused ? d_fused : d_unfused)[2].back() : 0).c_str(), fmt(pms).c_str());
            std::fflush(stdout);
        }
    }
    backend.set_fused_norm(true);

    // Paired per round: median of fused / unfused, and the rounds the fused was faster.
    auto paired = [](const std::vector<double>& fused, const std::vector<double>& unfused) {
        std::vector<double> ratios;
        int wins = 0;
        for (std::size_t i = 0; i < fused.size() && i < unfused.size(); ++i) {
            ratios.push_back(fused[i] / unfused[i]);
            wins += fused[i] < unfused[i];
        }
        return std::pair<double, int>{median(ratios), wins};
    };
    const int measured = rounds - 1;
    std::ostringstream md;
    md << "# Fused residual + RMSNorm: A/B\n\n"
       << "- **Unfused:** cuda-llm-engine's `residual_add` then `rmsnorm` (two kernels). **Fused:** "
          "`neuroserve::kernels::residual_rmsnorm` (one), bit for bit the same output.\n"
       << "- Median over " << measured << " measured rounds (round 1 discarded), the order alternating each round; "
          "the change is paired with the same round.\n"
       << "- **GPU:** SM clock " << sm_min << "-" << sm_max << " MHz; power- or thermally capped in " << capped
       << " of " << samples << " samples.\n\n"
       << "## The kernels (hidden 2048, buffers in L2)\n\n"
       << "| rows | unfused (us) | fused (us) | change | fused faster | unfused bytes | fused bytes |\n"
       << "| --- | --- | --- | --- | --- | --- | --- |\n";
    for (std::size_t r = 0; r < row_counts.size(); ++r) {
        const auto [ratio, wins] = paired(k_fused[r], k_unfused[r]);
        const double n = static_cast<double>(row_counts[r]) * kHidden * 2.0;  // bytes of one [rows, hidden]
        const double w = kHidden * 2.0;
        md << "| " << row_counts[r] << " | " << fmt(median(k_unfused[r])) << " | " << fmt(median(k_fused[r])) << " | "
           << pct(ratio) << " | " << wins << "/" << measured << " | " << fmt((6 * n + w) / 1024.0, 0) << " KiB | "
           << fmt((4 * n + w) / 1024.0, 0) << " KiB |\n";
    }
    md << "\nPer call: " << iters << " back-to-back calls between two CUDA events. Bytes: unfused = read x and proj, "
          "write x (residual_add), read x twice, read w, write out (rmsnorm); fused = read x, proj and w, write x "
          "and out.\n\n"
       << "## End to end (Llama 3.2 1B, " << context << "-token contexts)\n\n"
       << "| case | unfused (ms) | fused (ms) | change | fused faster |\n"
       << "| --- | --- | --- | --- | --- |\n";
    for (std::size_t i = 0; i < batches.size(); ++i) {
        const auto [ratio, wins] = paired(d_fused[i], d_unfused[i]);
        md << "| graph decode step, batch " << batches[i] << " | " << fmt(median(d_unfused[i])) << " | "
           << fmt(median(d_fused[i])) << " | " << pct(ratio) << " | " << wins << "/" << measured << " |\n";
    }
    {
        const auto [ratio, wins] = paired(p_fused, p_unfused);
        md << "| batched prefill, 4 x " << context << " tokens | " << fmt(median(p_unfused)) << " | "
           << fmt(median(p_fused)) << " | " << pct(ratio) << " | " << wins << "/" << measured << " |\n";
    }
    md << "\nDecode: P50 wall time of `decode_step()` over " << steps << " steps (graph replays, after " << warmup
       << " warm-up steps). Prefill: P50 of " << reps << " `prefill_batch()` calls. Fused, a forward pass of 16 "
          "layers launches 33 norm and residual kernels instead of 64 (65 with the decode's final norm, which the "
          "graph fuses into the last layer).\n";
    const std::string report = md.str();
    std::printf("\n%s", report.c_str());
    if (!out_path.empty()) {
        const std::filesystem::path dir = std::filesystem::path(out_path).parent_path();
        if (!dir.empty()) std::filesystem::create_directories(dir);
        std::ofstream(out_path) << report;
        std::printf("wrote %s\n", out_path.c_str());
    }
    return 0;
}
