// Telemetry on against off (Day 66, docs/telemetry.md).
//
//   ./build/dev-cuda/benchmarks/telemetry/ns_telemetry_bench --out benchmarks/results/day66-telemetry.md
//
// 1. The cost of one emit(): a producer thread writing events into its ring while the collector
//    thread drains it every millisecond, nanoseconds per event (CPU only).
// 2. Throughput end to end: the engine loop on the CUDA backend at saturation (requests submitted
//    all at once, more than max_batch of them), output tokens per second from the first submit to
//    the last completion, with telemetry off and on. Interleaved: every round runs both, the order
//    alternating from round to round; round 1 is discarded. The target: under 2% apart. Telemetry
//    on also reports what it drained and dropped.
// Configured as the server is (max_batch 8, 512 tokens per step, CUDA graphs, mixed steps).
// Model: $NS_MODEL_DIR (default /models/llama-3.2-1b-fp16).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nvml.h>

#include "neuroserve/backend/cuda_llm_engine_backend.hpp"
#include "neuroserve/core/engine_loop.hpp"
#include "neuroserve/core/telemetry.hpp"

namespace {

namespace ns = neuroserve;
namespace core = neuroserve::core;
using Clock = std::chrono::steady_clock;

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

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

std::string fmt(double v, int digits = 1) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f", digits, v);
    return buf;
}

// ---- 1. emit() -----------------------------------------------------------------------------------

double emit_ns(std::uint64_t events) {
    core::TelemetryOptions o;
    o.interval_ms = 1;  // the collector drains every millisecond: the producer rarely finds it full
    o.ring_capacity = 16384;
    core::Telemetry t(o);
    auto p = t.make_producer("bench");
    core::TelemetryEvent e;
    e.kind = core::TelemetryEvent::Kind::kTokenGap;
    const auto t0 = Clock::now();
    for (std::uint64_t i = 0; i < events; ++i) {
        e.d0 = static_cast<double>(i & 1023);
        p->emit(e);
    }
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    t.stop();
    return ns / static_cast<double>(events);
}

// ---- 2. End to end -------------------------------------------------------------------------------

struct Run {
    double tokens_per_s = 0;
    double wall_s = 0;
    std::uint64_t tokens = 0;
    std::uint64_t events = 0, dropped = 0, intervals = 0;
    GpuSample gpu;
};

Run run_one(ns::CudaLlmEngineBackend& backend, bool telemetry, int requests, int prompt_tokens, int new_tokens,
            const Nvml& nvml) {
    core::EngineLoopOptions options;
    options.max_batch = 8;
    options.max_batch_tokens = 512;
    options.telemetry.enabled = telemetry;
    core::EngineLoop loop(backend, options);
    std::vector<core::RequestHandle> handles;
    const auto t0 = Clock::now();
    for (int r = 0; r < requests; ++r) {
        core::GenerationParams p;
        for (int t = 0; t < prompt_tokens; ++t) p.prompt.push_back(100 + (t * 7 + r * 131) % 5000);
        p.max_new_tokens = new_tokens;  // no stop tokens: every request generates exactly this many
        handles.push_back(loop.submit(std::move(p)));
    }
    Run run;
    for (const auto& h : handles) run.tokens += h.wait().tokens.size();
    run.wall_s = std::chrono::duration<double>(Clock::now() - t0).count();
    run.tokens_per_s = static_cast<double>(run.tokens) / run.wall_s;
    run.gpu = nvml.sample();
    if (telemetry) {
        const core::TelemetrySnapshot s = loop.telemetry(/*collect_now=*/true);
        run.events = s.events;
        run.dropped = s.dropped;
        run.intervals = s.intervals;
    }
    loop.stop();
    return run;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_path;
    int rounds = 7, requests = 48, prompt_tokens = 128, new_tokens = 128;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](int& v) {
            if (i + 1 < argc) v = std::atoi(argv[++i]);
        };
        if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--rounds") next(rounds);
        else if (a == "--requests") next(requests);
        else if (a == "--prompt-tokens") next(prompt_tokens);
        else if (a == "--new-tokens") next(new_tokens);
        else {
            std::fprintf(stderr, "usage: %s [--out FILE] [--rounds 7] [--requests 48] [--prompt-tokens 128] "
                                 "[--new-tokens 128]\n", argv[0]);
            return 2;
        }
    }
    if (rounds < 2 || requests < 1 || prompt_tokens < 1 || prompt_tokens > 512 || new_tokens < 1 ||
        prompt_tokens + new_tokens > 1024) {
        std::fprintf(stderr, "rounds >= 2; 1 <= prompt tokens <= 512; prompt + new tokens <= 1024\n");
        return 2;
    }

    const double ns_per_emit = emit_ns(20'000'000);
    std::printf("emit(): %.1f ns per event\n", ns_per_emit);
    std::fflush(stdout);

    const char* env = std::getenv("NS_MODEL_DIR");
    ns::CudaLlmEngineConfig config;
    config.model_dir = env ? env : "/models/llama-3.2-1b-fp16";
    config.max_batch = 8;
    config.cuda_graphs = true;  // as the server runs
    ns::CudaLlmEngineBackend backend(config);
    Nvml nvml;

    std::vector<double> off, on, ratios;
    int on_faster = 0;
    std::uint64_t events = 0, dropped = 0;
    unsigned sm_min = ~0u, sm_max = 0;
    int capped = 0;
    for (int round = 1; round <= rounds; ++round) {
        Run r_off, r_on;
        for (int k = 0; k < 2; ++k) {
            const bool tel = (k + round) % 2 == 0;  // the order alternates each round
            (tel ? r_on : r_off) = run_one(backend, tel, requests, prompt_tokens, new_tokens, nvml);
        }
        std::printf("round %d%s: off %.1f tok/s, on %.1f tok/s (%+.2f%%); on drained %llu events, dropped %llu\n",
                    round, round == 1 ? " (warm-up)" : "", r_off.tokens_per_s, r_on.tokens_per_s,
                    (r_on.tokens_per_s / r_off.tokens_per_s - 1.0) * 100.0,
                    static_cast<unsigned long long>(r_on.events), static_cast<unsigned long long>(r_on.dropped));
        std::fflush(stdout);
        if (round == 1) continue;
        off.push_back(r_off.tokens_per_s);
        on.push_back(r_on.tokens_per_s);
        ratios.push_back(r_on.tokens_per_s / r_off.tokens_per_s);
        on_faster += r_on.tokens_per_s > r_off.tokens_per_s;
        events += r_on.events;
        dropped += r_on.dropped;
        for (const GpuSample& g : {r_off.gpu, r_on.gpu}) {
            sm_min = std::min(sm_min, g.sm_mhz);
            sm_max = std::max(sm_max, g.sm_mhz);
            capped += (g.reasons & kCapReasons) != 0;
        }
    }

    const int measured = rounds - 1;
    const double change = (median(ratios) - 1.0) * 100.0;
    const double worst = (*std::min_element(ratios.begin(), ratios.end()) - 1.0) * 100.0;
    std::ostringstream md;
    md << "# Telemetry on against off\n\n"
       << "- **Workload:** " << requests << " requests submitted at once, " << prompt_tokens << "-token prompts, "
       << new_tokens << " new tokens each (no stop tokens), through the engine loop on the CUDA backend: "
          "max_batch 8, 512 tokens per step, CUDA graphs, mixed steps. Throughput = generated tokens / wall time "
          "from the first submit to the last completion.\n"
       << "- **Rounds:** " << measured << " measured (round 1 discarded), both variants in each, the order "
          "alternating; the change is the median of per-round ratios.\n"
       << "- **GPU:** SM clock " << sm_min << "-" << sm_max << " MHz at the end of the runs; power- or thermally "
          "capped in " << capped << " of " << 2 * measured << " samples.\n\n"
       << "| | telemetry off | telemetry on |\n| --- | --- | --- |\n"
       << "| output tokens/s (median) | " << fmt(median(off)) << " | " << fmt(median(on)) << " |\n\n"
       << "**Change with telemetry on: " << (change >= 0 ? "+" : "") << fmt(change, 2) << "%** (median of paired "
          "rounds; worst round " << (worst >= 0 ? "+" : "") << fmt(worst, 2) << "%); on faster in " << on_faster
       << " of " << measured << " rounds. Target: under 2% apart.\n\n"
       << "Telemetry on drained " << events << " events over the measured runs and dropped " << dropped
       << ". One emit() costs " << fmt(ns_per_emit) << " ns (a producer writing while the collector drains every "
          "millisecond).\n";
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
