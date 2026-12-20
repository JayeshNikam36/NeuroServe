#include "neuroserve/core/telemetry.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace neuroserve::core {

namespace {

using Kind = TelemetryEvent::Kind;
using Outcome = TelemetryEvent::Outcome;

}  // namespace

Telemetry::Telemetry(TelemetryOptions options, GaugeFn gauges) : options_(options), gauges_(std::move(gauges)) {
    if (options_.interval_ms < 1) {
        throw std::invalid_argument("telemetry interval_ms must be at least 1");
    }
    if (options_.ring_capacity < 2) {
        throw std::invalid_argument("telemetry ring_capacity must be at least 2");
    }
    if (options_.history_windows < 1) {
        throw std::invalid_argument("telemetry history_windows must be at least 1");
    }
    totals_.enabled = options_.enabled;
    totals_.interval_ms = options_.interval_ms;
    if (options_.enabled) {
        thread_ = std::thread([this] { run(); });
    }
}

Telemetry::~Telemetry() { stop(); }

std::shared_ptr<TelemetryProducer> Telemetry::make_producer(std::string name) {
    if (!options_.enabled) {
        return nullptr;
    }
    auto producer =
        std::make_shared<TelemetryProducer>(std::move(name), static_cast<std::size_t>(options_.ring_capacity));
    std::lock_guard lock(producers_mu_);
    producers_.push_back(producer);
    return producer;
}

double Telemetry::now_ms() const noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - origin_).count();
}

void Telemetry::run() {
    std::unique_lock lock(stop_mu_);
    for (;;) {
        // Sleep one interval, or until stop(); collect either way (a last window on the way out).
        const bool stopping =
            stop_cv_.wait_for(lock, std::chrono::milliseconds(options_.interval_ms), [this] { return stop_; });
        lock.unlock();
        collect();
        lock.lock();
        if (stopping) {
            return;
        }
    }
}

void Telemetry::stop() {
    {
        std::lock_guard lock(stop_mu_);
        stop_ = true;
    }
    stop_cv_.notify_all();
    if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id()) {
        thread_.join();
    }
}

void Telemetry::collect() {
    if (!options_.enabled) {
        return;
    }
    std::lock_guard lock(collect_mu_);
    collect_locked();
}

void Telemetry::add(const TelemetryEvent& e) {
    switch (e.kind) {
        case Kind::kStep: {
            ++current_.steps;
            current_.prefill_tokens += static_cast<std::uint64_t>(std::max(0, e.i0));
            current_.decode_tokens += static_cast<std::uint64_t>(std::max(0, e.i1));
            current_.busy_ms += e.d0;
            w_step_.record(e.d0);
            c_step_.record(e.d0);
            break;
        }
        case Kind::kTokenGap:
            w_itl_.record(e.d0);
            c_itl_.record(e.d0);
            break;
        case Kind::kRequestDone:
            switch (e.outcome) {
                case Outcome::kCompleted:
                    ++current_.completed;
                    w_queue_.record(e.d0);
                    w_ttft_.record(e.d1);
                    w_e2e_.record(e.d2);
                    c_queue_.record(e.d0);
                    c_ttft_.record(e.d1);
                    c_e2e_.record(e.d2);
                    break;
                case Outcome::kFailed: ++current_.failed; break;
                case Outcome::kCancelled: ++current_.cancelled; break;
                case Outcome::kRejected: ++current_.rejected; break;
            }
            break;
    }
}

void Telemetry::collect_locked() {
    std::vector<std::shared_ptr<TelemetryProducer>> producers;
    {
        std::lock_guard lock(producers_mu_);
        producers = producers_;
    }
    std::uint64_t drained = 0;
    for (const auto& p : producers) {
        drained += p->ring_.drain([this](const TelemetryEvent& e) { add(e); });
    }
    TelemetryWindow w = current_;
    w.start_ms = history_.empty() ? 0.0 : history_.back().end_ms;
    w.end_ms = now_ms();
    if (gauges_) {
        w.gauges = gauges_();
    }
    const double seconds = (w.end_ms - w.start_ms) / 1000.0;
    w.decode_tokens_per_s = seconds > 0.0 ? static_cast<double>(w.decode_tokens) / seconds : 0.0;
    w.step_ms = summarize(w_step_);
    w.itl_ms = summarize(w_itl_);
    w.ttft_ms = summarize(w_ttft_);
    w.queue_ms = summarize(w_queue_);
    w.e2e_ms = summarize(w_e2e_);

    totals_.events += drained;
    totals_.steps += w.steps;
    totals_.prefill_tokens += w.prefill_tokens;
    totals_.decode_tokens += w.decode_tokens;
    totals_.completed += w.completed;
    totals_.failed += w.failed;
    totals_.cancelled += w.cancelled;
    totals_.rejected += w.rejected;
    totals_.step_ms = summarize(c_step_);
    totals_.itl_ms = summarize(c_itl_);
    totals_.ttft_ms = summarize(c_ttft_);
    totals_.queue_ms = summarize(c_queue_);
    totals_.e2e_ms = summarize(c_e2e_);
    totals_.producers.clear();
    totals_.dropped = 0;
    for (const auto& p : producers) {
        totals_.producers.push_back({p->name(), p->emitted(), p->dropped(), p->capacity()});
        totals_.dropped += p->dropped();
    }
    ++totals_.intervals;
    totals_.uptime_ms = w.end_ms;

    history_.push_back(std::move(w));
    while (history_.size() > static_cast<std::size_t>(options_.history_windows)) {
        history_.pop_front();
        ++totals_.windows_dropped;
    }
    current_ = TelemetryWindow{};
    for (LatencyHistogram* h : {&w_step_, &w_itl_, &w_ttft_, &w_queue_, &w_e2e_}) {
        *h = LatencyHistogram{};
    }
}

TelemetrySnapshot Telemetry::snapshot() const {
    std::lock_guard lock(collect_mu_);
    TelemetrySnapshot s = totals_;
    s.windows.assign(history_.begin(), history_.end());
    return s;
}

}  // namespace neuroserve::core
