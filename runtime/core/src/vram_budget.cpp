#include "neuroserve/core/vram_budget.hpp"

#include <cstdio>
#include <stdexcept>

namespace neuroserve::core {

namespace {
constexpr double kMiB = 1024.0 * 1024.0;
std::string mib(std::size_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.0f MiB", static_cast<double>(bytes) / kMiB);
    return buf;
}
}  // namespace

KvPoolPlan plan_kv_pool(std::size_t free_bytes, std::size_t headroom_bytes, std::size_t page_bytes, int extra_pages,
                        int min_pages) {
    if (page_bytes == 0 || extra_pages < 0 || min_pages < 1) {
        throw std::invalid_argument("plan_kv_pool: page_bytes > 0, extra_pages >= 0, min_pages >= 1");
    }
    const std::size_t usable = free_bytes > headroom_bytes ? free_bytes - headroom_bytes : 0;
    const long long fit = static_cast<long long>(usable / page_bytes) - extra_pages;
    if (fit < min_pages) {
        const std::size_t need = headroom_bytes + static_cast<std::size_t>(min_pages + extra_pages) * page_bytes;
        throw std::runtime_error("not enough free GPU memory for the KV cache: " + mib(free_bytes) +
                                 " free after the model, " + mib(need) + " needed for " + std::to_string(min_pages) +
                                 " pages (one full sequence) and " + mib(headroom_bytes) +
                                 " of headroom; lower the headroom or max_pages_per_sequence");
    }
    KvPoolPlan p;
    p.pages = static_cast<int>(fit);
    p.kv_bytes = static_cast<std::size_t>(fit + extra_pages) * page_bytes;
    p.left_bytes = free_bytes - p.kv_bytes;
    return p;
}

std::string describe(const VramBudget& b) {
    std::string s;
    const auto row = [&s](const char* what, const std::string& value) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "  %-30s %s\n", what, value.c_str());
        s += buf;
    };
    s += "VRAM budget (" + std::string(b.auto_sized ? "KV pool sized from the free memory" : "KV pool as configured") +
         ")\n";
    row("device total", mib(b.device_total_bytes));
    row("free at start", mib(b.free_at_start_bytes));
    row("weights", mib(b.weights_bytes));
    row("model and engine workspace", mib(b.workspace_bytes));
    row("free before the KV pool", mib(b.free_before_kv_bytes));
    row("headroom", mib(b.headroom_bytes));
    row("KV pool", mib(b.kv_bytes) + " (" + std::to_string(b.kv_pages) + " pages of " +
                       std::to_string(b.tokens_per_page) + " tokens = " +
                       std::to_string(static_cast<long long>(b.kv_pages) * b.tokens_per_page) + " tokens)");
    row("free after the KV pool", mib(b.free_after_kv_bytes));
    return s;
}

}  // namespace neuroserve::core
