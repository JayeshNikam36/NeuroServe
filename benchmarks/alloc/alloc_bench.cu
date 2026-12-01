// GPU allocation latency: pool against cudaMalloc/cudaFree (Day 60, docs/gpu-memory.md).
//
//   ./build/dev-cuda/benchmarks/alloc/ns_alloc_bench --out benchmarks/results/day60-alloc-latency.md
//
// The host time of each allocation and each free, as the backend would see it, for four paths:
//   - cudaMalloc / cudaFree: what the engine's new_sequence()/free_sequence() did per request
//   - raw pool:    cudaMallocFromPoolAsync / cudaFreeAsync on a pool of our own (64 MiB threshold)
//   - manager:     GpuMemoryManager::allocate / free (the same pool calls, plus the ledger)
//   - manager, threshold 0: the same, freed memory above 0 bytes returned at every synchronization
// in three workloads with realistic sizes and lifetimes:
//   - block tables: 256 B (64 ints), 32 live, one finishing and one starting per operation
//   - scratch:      64 KiB to 4 MiB, 4 live, replaced one at a time
//   - large:        64 MiB (a layer's K or V), 1 live
// each with the GPU idle and with the GPU busy (a ~100 us kernel launched on another stream right
// before every operation: cudaFree waits for the device, the stream-ordered calls should not).
// Interleaved: every round runs every (workload, GPU state, path), the path order rotating; round 1
// is discarded, the samples of the others pooled. Each operation is synchronised before the next
// (cudaStreamSynchronize of the legacy stream), as the backend's steps are.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "neuroserve/backend/gpu_memory.hpp"

namespace {

using Clock = std::chrono::steady_clock;
namespace ns = neuroserve;

#define CHECK(x)                                                                              \
    do {                                                                                      \
        const cudaError_t err_ = (x);                                                         \
        if (err_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(err_)); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

__global__ void spin(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

enum class Path { kCudaMalloc, kRawPool, kManager, kManagerNoKeep };
const char* path_name(Path p) {
    switch (p) {
        case Path::kCudaMalloc: return "cudaMalloc / cudaFree";
        case Path::kRawPool: return "raw pool (64 MiB kept)";
        case Path::kManager: return "GpuMemoryManager (64 MiB kept)";
        case Path::kManagerNoKeep: return "GpuMemoryManager (0 kept)";
    }
    return "?";
}

struct Workload {
    const char* name;
    std::vector<std::size_t> sizes;  // drawn uniformly per allocation
    int live;
    int ops;
};

struct Samples {
    std::vector<double> alloc_us, free_us;
};

double pct(std::vector<double>& v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const auto i = static_cast<std::size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
    return v[std::min(i, v.size() - 1)];
}

class Allocator {
public:
    Allocator(Path path, cudaMemPool_t raw_pool) : path_(path), raw_(raw_pool) {
        if (path == Path::kManager) mgr_ = std::make_unique<ns::GpuMemoryManager>(0, std::size_t{64} << 20);
        if (path == Path::kManagerNoKeep) mgr_ = std::make_unique<ns::GpuMemoryManager>(0, 0);
    }
    void* alloc(std::size_t bytes) {
        void* p = nullptr;
        switch (path_) {
            case Path::kCudaMalloc: CHECK(cudaMalloc(&p, bytes)); break;
            case Path::kRawPool: CHECK(cudaMallocFromPoolAsync(&p, bytes, raw_, nullptr)); break;
            default: p = mgr_->allocate(ns::core::MemoryOwner::kKv, bytes, "bench"); break;
        }
        return p;
    }
    void free(void* p) {
        switch (path_) {
            case Path::kCudaMalloc: CHECK(cudaFree(p)); break;
            case Path::kRawPool: CHECK(cudaFreeAsync(p, nullptr)); break;
            default: mgr_->free(p); break;
        }
    }

private:
    Path path_;
    cudaMemPool_t raw_;
    std::unique_ptr<ns::GpuMemoryManager> mgr_;
};

void run(const Workload& w, Path path, bool busy, cudaMemPool_t raw_pool, cudaStream_t spin_stream,
         long long spin_cycles, unsigned seed, Samples& out) {
    Allocator a(path, raw_pool);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> pick_size(0, w.sizes.size() - 1);
    std::uniform_int_distribution<int> pick_live(0, w.live - 1);
    std::vector<void*> live;
    for (int i = 0; i < w.live; ++i) live.push_back(a.alloc(w.sizes[pick_size(rng)]));
    CHECK(cudaStreamSynchronize(nullptr));
    for (int op = 0; op < w.ops; ++op) {
        if (busy) spin<<<1, 1, 0, spin_stream>>>(spin_cycles);
        const int k = pick_live(rng);
        const std::size_t bytes = w.sizes[pick_size(rng)];
        auto t0 = Clock::now();
        a.free(live[static_cast<std::size_t>(k)]);
        auto t1 = Clock::now();
        live[static_cast<std::size_t>(k)] = a.alloc(bytes);
        auto t2 = Clock::now();
        out.free_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        out.alloc_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
        CHECK(cudaStreamSynchronize(nullptr));  // the step boundary
        if (busy) CHECK(cudaStreamSynchronize(spin_stream));
    }
    for (void* p : live) a.free(p);
    CHECK(cudaDeviceSynchronize());
}

std::string fmt(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, v < 10 ? "%.2f" : v < 1000 ? "%.1f" : "%.0f", v);
    return buf;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_path;
    int rounds = 4;
    double scale = 1.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (a == "--scale" && i + 1 < argc) scale = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s [--out FILE] [--rounds 4] [--scale 1.0 (operations per run)]\n", argv[0]);
            return 2;
        }
    }
    if (rounds < 2 || scale <= 0) {
        std::fprintf(stderr, "rounds >= 2 (the first is discarded), scale > 0\n");
        return 2;
    }
    const auto ops = [scale](int n) { return std::max(10, static_cast<int>(n * scale)); };
    const std::vector<Workload> workloads = {
        {"block tables: 256 B, 32 live", {256}, 32, ops(5000)},
        {"scratch: 64 KiB-4 MiB, 4 live", {64 << 10, 256 << 10, 1 << 20, 4 << 20}, 4, ops(2000)},
        {"large: 64 MiB, 1 live", {std::size_t{64} << 20}, 1, ops(200)},
    };
    const Path paths[] = {Path::kCudaMalloc, Path::kRawPool, Path::kManager, Path::kManagerNoKeep};

    CHECK(cudaSetDevice(0));
    CHECK(cudaFree(nullptr));  // the context, before anything is timed
    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    const long long spin_cycles = static_cast<long long>(clock_khz) * 100 / 1000;  // ~100 us
    cudaStream_t spin_stream;
    CHECK(cudaStreamCreateWithFlags(&spin_stream, cudaStreamNonBlocking));
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = 0;
    cudaMemPool_t raw_pool;
    CHECK(cudaMemPoolCreate(&raw_pool, &props));
    std::uint64_t keep = std::uint64_t{64} << 20;
    CHECK(cudaMemPoolSetAttribute(raw_pool, cudaMemPoolAttrReleaseThreshold, &keep));
    spin<<<1, 1, 0, spin_stream>>>(spin_cycles);  // load the kernel
    CHECK(cudaDeviceSynchronize());

    // samples[workload][busy][path]
    std::vector<std::vector<std::vector<Samples>>> samples(
        workloads.size(), std::vector<std::vector<Samples>>(2, std::vector<Samples>(4)));
    std::printf("%d rounds (first discarded) x %zu workloads x 2 GPU states x 4 paths\n", rounds, workloads.size());
    for (int round = 1; round <= rounds; ++round) {
        for (std::size_t w = 0; w < workloads.size(); ++w) {
            for (int busy = 0; busy < 2; ++busy) {
                for (int k = 0; k < 4; ++k) {
                    const int p = (k + round - 1) % 4;
                    Samples s;
                    run(workloads[w], paths[p], busy == 1, raw_pool, spin_stream, spin_cycles,
                        static_cast<unsigned>(round * 100 + static_cast<int>(w) * 10 + busy), s);
                    std::printf("round %d%s %-32s %-5s %-31s alloc p50 %7s us p99 %8s us | free p50 %7s us p99 %8s us\n",
                                round, round == 1 ? " (warm-up)" : "", workloads[w].name, busy ? "busy" : "idle",
                                path_name(paths[p]), fmt(pct(s.alloc_us, 0.5)).c_str(), fmt(pct(s.alloc_us, 0.99)).c_str(),
                                fmt(pct(s.free_us, 0.5)).c_str(), fmt(pct(s.free_us, 0.99)).c_str());
                    std::fflush(stdout);
                    if (round > 1) {
                        auto& dst = samples[w][static_cast<std::size_t>(busy)][static_cast<std::size_t>(p)];
                        dst.alloc_us.insert(dst.alloc_us.end(), s.alloc_us.begin(), s.alloc_us.end());
                        dst.free_us.insert(dst.free_us.end(), s.free_us.begin(), s.free_us.end());
                    }
                }
            }
        }
    }

    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::ostringstream md;
    md << "# GPU allocation latency: pool against cudaMalloc/cudaFree\n\n"
       << "- **GPU:** " << prop.name << ". **What:** the host time of one allocation and one free (microseconds), "
       << "every operation followed by a synchronization of the legacy stream, as a step boundary.\n"
       << "- **Busy:** a ~100 us kernel launched on another (non-blocking) stream right before every operation.\n"
       << "- **Design:** " << rounds - 1 << " measured rounds after 1 discarded, the path order rotating; the "
       << "measured rounds' samples pooled. Percentiles are of every operation.\n\n";
    for (std::size_t w = 0; w < workloads.size(); ++w) {
        for (int busy = 0; busy < 2; ++busy) {
            md << "## " << workloads[w].name << ", GPU " << (busy ? "busy" : "idle") << "\n\n"
               << "| path | ops | alloc P50 | P90 | P99 | P99.9 | max | free P50 | P90 | P99 | P99.9 | max |\n"
               << "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n";
            for (int p = 0; p < 4; ++p) {
                Samples& s = samples[w][static_cast<std::size_t>(busy)][static_cast<std::size_t>(p)];
                md << "| " << path_name(paths[p]) << " | " << s.alloc_us.size();
                for (auto* v : {&s.alloc_us, &s.free_us}) {
                    for (const double q : {0.5, 0.9, 0.99, 0.999, 1.0}) md << " | " << fmt(pct(*v, q));
                }
                md << " |\n";
            }
            md << "\n";
        }
    }
    md << "Times in microseconds, measured on the host around each call.\n";
    const std::string report = md.str();
    std::printf("\n%s", report.c_str());
    if (!out_path.empty()) {
        const std::filesystem::path dir = std::filesystem::path(out_path).parent_path();
        if (!dir.empty()) std::filesystem::create_directories(dir);
        std::ofstream(out_path) << report;
        std::printf("wrote %s\n", out_path.c_str());
    }
    cudaMemPoolDestroy(raw_pool);
    cudaStreamDestroy(spin_stream);
    return 0;
}
