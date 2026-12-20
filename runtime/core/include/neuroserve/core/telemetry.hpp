#pragma once
// Telemetry (Day 66, docs/telemetry.md): what the engine did, second by second, collected off the
// engine thread.
//
//   producer thread ── emit() ──► SpscRing (lock-free, one per producer) ─┐
//   producer thread ── emit() ──► SpscRing ───────────────────────────────┤
//                                                   collector thread, once per interval:
//                                                   drain every ring, poll the gauges, close a window
//   any thread ── snapshot() ◄── windows (the last history_windows) + cumulative totals
//
// A producer never blocks and never allocates: emit() is one bounded copy into its own ring, and
// when the ring is full the event is dropped and counted (ProducerStats::dropped), so telemetry
// can cost the engine time but never stall it.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "neuroserve/core/latency_histogram.hpp"

namespace neuroserve::core {

// ---- Lock-free single-producer, single-consumer ring -------------------------------------------

// A bounded queue for exactly one producer thread and one consumer thread. The capacity is rounded
// up to a power of two. try_push() and drain() are wait-free: each side owns one index, publishes
// it with a release store and reads the other's with an acquire load, and caches the other's last
// value so that most calls touch no shared cache line but the slot itself.
template <typename T>
class SpscRing {
public:
    explicit SpscRing(std::size_t capacity) : buf_(round_up(capacity)), mask_(buf_.size() - 1) {}

    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;

    std::size_t capacity() const noexcept { return buf_.size(); }

    // Producer thread only. False (nothing written) when the ring is full.
    bool try_push(const T& value) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head - tail_cache_ == buf_.size()) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (head - tail_cache_ == buf_.size()) {
                return false;
            }
        }
        buf_[head & mask_] = value;
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    // Consumer thread only. Calls fn(const T&) for every element pushed before the call, oldest
    // first, and frees their slots; returns how many.
    template <typename Fn>
    std::size_t drain(Fn&& fn) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t head = head_.load(std::memory_order_acquire);
        for (std::size_t i = tail; i != head; ++i) {
            fn(static_cast<const T&>(buf_[i & mask_]));
        }
        tail_.store(head, std::memory_order_release);
        return head - tail;
    }

private:
    static std::size_t round_up(std::size_t n) {
        std::size_t c = 2;
        while (c < n) {
            c <<= 1;
        }
        return c;
    }

    static constexpr std::size_t kLine = 64;  // keep the two indices on separate cache lines
    std::vector<T> buf_;
    const std::size_t mask_;
    alignas(kLine) std::atomic<std::size_t> head_{0};  // written by the producer
    std::size_t tail_cache_ = 0;                         // the producer's last view of tail_
    alignas(kLine) std::atomic<std::size_t> tail_{0};  // written by the consumer
};

// ---- Events --------------------------------------------------------------------------------------

// One thing that happened, as a producer reports it. Plain data, 48 bytes: copied into the ring.
struct TelemetryEvent {
    enum class Kind : std::uint8_t {
        kStep,          // an engine step that did work: d0 total ms, d1 prefill ms, d2 decode ms;
                        //   i0 prefill tokens, i1 decode batch, i2 prefill requests
        kTokenGap,      // the time between two new tokens of one request: d0 ms
        kRequestDone,   // a request finished: d0 queue ms, d1 TTFT ms, d2 e2e ms; i0 prompt tokens,
                        //   i1 generated tokens; outcome
    };
    enum class Outcome : std::uint8_t { kCompleted, kFailed, kCancelled, kRejected };

    Kind kind = Kind::kStep;
    Outcome outcome = Outcome::kCompleted;
    std::int32_t i0 = 0, i1 = 0, i2 = 0;
    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    double at_ms = 0.0;  // when, on the telemetry's clock (Telemetry::now_ms)
};

// What the collector reads from its owner once per interval, on the collector thread.
struct TelemetryGauges {
    std::int64_t pending = 0;          // requests waiting in the queue
    std::int64_t active = 0;           // requests admitted and generating
    std::int64_t kv_used_pages = 0;
    std::int64_t kv_total_pages = 0;
};

// ---- What is collected ---------------------------------------------------------------------------

// One interval: everything drained at its end, and the gauges read then.
struct TelemetryWindow {
    double start_ms = 0.0, end_ms = 0.0;  // on the telemetry's clock
    std::uint64_t steps = 0;               // engine steps that did work
    std::uint64_t prefill_tokens = 0, decode_tokens = 0;
    std::uint64_t completed = 0, failed = 0, cancelled = 0, rejected = 0;
    double busy_ms = 0.0;                  // the steps' total time
    double decode_tokens_per_s = 0.0;      // decode_tokens over the window's length
    LatencySummary step_ms, itl_ms, ttft_ms, queue_ms, e2e_ms;  // this window's samples only
    TelemetryGauges gauges;
};

struct TelemetryProducerStats {
    std::string name;
    std::uint64_t emitted = 0;   // events written into the ring
    std::uint64_t dropped = 0;   // events lost because the ring was full
    std::size_t capacity = 0;    // events the ring holds
};

struct TelemetrySnapshot {
    bool enabled = false;
    int interval_ms = 0;
    double uptime_ms = 0.0;
    std::uint64_t intervals = 0;          // windows closed so far
    std::uint64_t windows_dropped = 0;    // closed windows older than the history kept
    std::uint64_t events = 0;             // drained so far, every producer
    std::uint64_t dropped = 0;            // lost so far, every producer
    std::vector<TelemetryProducerStats> producers;
    // Cumulative since the start, from the drained events.
    std::uint64_t steps = 0, prefill_tokens = 0, decode_tokens = 0;
    std::uint64_t completed = 0, failed = 0, cancelled = 0, rejected = 0;
    LatencySummary step_ms, itl_ms, ttft_ms, queue_ms, e2e_ms;
    std::vector<TelemetryWindow> windows;  // the newest history_windows, oldest first
};

struct TelemetryOptions {
    bool enabled = true;
    int interval_ms = 1000;        // how often the collector drains and closes a window
    int ring_capacity = 16384;     // events per producer ring (rounded up to a power of two)
    int history_windows = 600;     // windows kept: 10 minutes at the default interval
};

// ---- Producer and collector ----------------------------------------------------------------------

class Telemetry;

// One producer thread's handle: its own ring. emit() from that thread only.
class TelemetryProducer {
public:
    TelemetryProducer(std::string name, std::size_t capacity) : name_(std::move(name)), ring_(capacity) {}

    // Producer thread only; never blocks. False when the ring was full (the event is counted as dropped).
    bool emit(const TelemetryEvent& event) noexcept {
        if (ring_.try_push(event)) {
            emitted_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const std::string& name() const noexcept { return name_; }
    std::uint64_t emitted() const noexcept { return emitted_.load(std::memory_order_relaxed); }
    std::uint64_t dropped() const noexcept { return dropped_.load(std::memory_order_relaxed); }
    std::size_t capacity() const noexcept { return ring_.capacity(); }

private:
    friend class Telemetry;
    std::string name_;
    SpscRing<TelemetryEvent> ring_;
    std::atomic<std::uint64_t> emitted_{0};
    std::atomic<std::uint64_t> dropped_{0};
};

// The collector: owns the producers' rings and a thread that drains them once per interval.
class Telemetry {
public:
    using GaugeFn = std::function<TelemetryGauges()>;

    // Starts the collector thread (unless options.enabled is false: then nothing runs and
    // snapshot() reports enabled = false). Throws std::invalid_argument for a bad option.
    explicit Telemetry(TelemetryOptions options = {}, GaugeFn gauges = {});
    ~Telemetry();  // stop()

    Telemetry(const Telemetry&) = delete;
    Telemetry& operator=(const Telemetry&) = delete;

    bool enabled() const noexcept { return options_.enabled; }
    const TelemetryOptions& options() const noexcept { return options_; }

    // Thread-safe. A new producer with its own ring; give it to exactly one thread. Null when disabled.
    std::shared_ptr<TelemetryProducer> make_producer(std::string name);

    // Milliseconds since this telemetry started (steady clock), for TelemetryEvent::at_ms.
    double now_ms() const noexcept;

    // Thread-safe. The windows kept and the totals, as of the last interval (or collect()).
    TelemetrySnapshot snapshot() const;

    // Thread-safe. Drains and closes a window now instead of waiting for the interval (tests, and a
    // last window before shutdown).
    void collect();

    // Thread-safe, idempotent. Joins the collector after a last collect().
    void stop();

private:
    void run();
    void collect_locked();  // caller holds collect_mu_
    void add(const TelemetryEvent& event);  // collector state: caller holds collect_mu_

    const TelemetryOptions options_;
    const GaugeFn gauges_;
    const std::chrono::steady_clock::time_point origin_ = std::chrono::steady_clock::now();

    mutable std::mutex producers_mu_;  // guards producers_ (registration is rare)
    std::vector<std::shared_ptr<TelemetryProducer>> producers_;

    mutable std::mutex collect_mu_;  // guards everything below: one collector at a time
    TelemetryWindow current_;        // the window being filled
    LatencyHistogram w_step_, w_itl_, w_ttft_, w_queue_, w_e2e_;  // this window's samples
    LatencyHistogram c_step_, c_itl_, c_ttft_, c_queue_, c_e2e_;  // cumulative
    TelemetrySnapshot totals_;       // counters and cumulative summaries; windows live in history_
    std::deque<TelemetryWindow> history_;

    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool stop_ = false;
    std::thread thread_;  // last: started after everything above
};

}  // namespace neuroserve::core
