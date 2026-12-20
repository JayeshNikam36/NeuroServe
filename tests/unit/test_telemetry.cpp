// Telemetry (Day 66, docs/telemetry.md): the lock-free ring, the collector's windows and totals,
// dropped events, and the engine loop reporting into it (FakeBackend, no GPU). The two-thread
// tests are what the ThreadSanitizer build checks.

#include <chrono>
#include <cstdint>
#include <cstddef>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "fake_backend.hpp"
#include "neuroserve/core/engine_loop.hpp"
#include "neuroserve/core/telemetry.hpp"

namespace {

using neuroserve::TokenId;
using neuroserve::core::EngineLoop;
using neuroserve::core::EngineLoopOptions;
using neuroserve::core::GenerationParams;
using neuroserve::core::RequestHandle;
using neuroserve::core::SpscRing;
using neuroserve::core::Telemetry;
using neuroserve::core::TelemetryEvent;
using neuroserve::core::TelemetryGauges;
using neuroserve::core::TelemetryOptions;
using neuroserve::core::TelemetrySnapshot;
using neuroserve::test_support::FakeBackend;
using namespace std::chrono_literals;

// ---- The ring -------------------------------------------------------------------------------------

TEST(SpscRing, KeepsOrderAcrossWrapAroundAndRefusesWhenFull) {
    SpscRing<int> ring(5);
    ASSERT_EQ(ring.capacity(), 8u);  // rounded up to a power of two
    std::vector<int> out;
    int next = 0;
    for (int round = 0; round < 5; ++round) {  // 5 x 6 pushes: the indices wrap several times
        for (int i = 0; i < 6; ++i) {
            ASSERT_TRUE(ring.try_push(next++));
        }
        EXPECT_EQ(ring.drain([&](int v) { out.push_back(v); }), 6u);
    }
    for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(ring.try_push(100 + i));
    }
    EXPECT_FALSE(ring.try_push(999)) << "full: nothing is overwritten";
    EXPECT_EQ(ring.drain([&](int v) { out.push_back(v); }), 8u);
    EXPECT_EQ(ring.drain([&](int v) { out.push_back(v); }), 0u);
    ASSERT_EQ(out.size(), 38u);
    for (int i = 0; i < 30; ++i) {
        EXPECT_EQ(out[static_cast<std::size_t>(i)], i);
    }
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(out[static_cast<std::size_t>(30 + i)], 100 + i);
    }
}

TEST(SpscRing, OneProducerAndOneConsumerThreadLoseAndReorderNothing) {
    SpscRing<std::uint64_t> ring(64);  // small: the producer catches up with the consumer often
    constexpr std::uint64_t kCount = 200'000;
    std::thread producer([&] {
        for (std::uint64_t i = 0; i < kCount; ++i) {
            while (!ring.try_push(i)) {
                std::this_thread::yield();
            }
        }
    });
    std::uint64_t expected = 0;
    bool in_order = true;
    while (expected < kCount) {
        ring.drain([&](std::uint64_t v) {
            in_order = in_order && v == expected;
            ++expected;
        });
    }
    producer.join();
    EXPECT_TRUE(in_order);
    EXPECT_EQ(expected, kCount);
}

// ---- The collector --------------------------------------------------------------------------------

TelemetryOptions manual(int ring = 1024, int history = 600) {
    TelemetryOptions o;
    o.interval_ms = 60'000;  // the tests close windows themselves with collect()
    o.ring_capacity = ring;
    o.history_windows = history;
    return o;
}

TelemetryEvent step(double total_ms, int prefill_tokens, int decode_batch) {
    TelemetryEvent e;
    e.kind = TelemetryEvent::Kind::kStep;
    e.d0 = total_ms;
    e.i0 = prefill_tokens;
    e.i1 = decode_batch;
    return e;
}

TelemetryEvent done(TelemetryEvent::Outcome outcome, double ttft_ms) {
    TelemetryEvent e;
    e.kind = TelemetryEvent::Kind::kRequestDone;
    e.outcome = outcome;
    e.d0 = 1.0;
    e.d1 = ttft_ms;
    e.d2 = ttft_ms + 100.0;
    return e;
}

TEST(Telemetry, AggregatesEachIntervalIntoAWindowAndKeepsCumulativeTotals) {
    int polls = 0;
    Telemetry t(manual(), [&] {
        ++polls;
        TelemetryGauges g;
        g.pending = 3;
        g.kv_used_pages = 10 * polls;
        g.kv_total_pages = 64;
        return g;
    });
    auto p = t.make_producer("engine");
    ASSERT_TRUE(p);
    p->emit(step(10.0, 100, 0));
    p->emit(step(20.0, 0, 4));
    TelemetryEvent gap;
    gap.kind = TelemetryEvent::Kind::kTokenGap;
    gap.d0 = 15.0;
    p->emit(gap);
    p->emit(done(TelemetryEvent::Outcome::kCompleted, 50.0));
    p->emit(done(TelemetryEvent::Outcome::kCancelled, 0.0));
    t.collect();
    p->emit(step(30.0, 0, 8));
    t.collect();

    const TelemetrySnapshot s = t.snapshot();
    EXPECT_TRUE(s.enabled);
    ASSERT_EQ(s.windows.size(), 2u);
    const auto& w0 = s.windows[0];
    EXPECT_EQ(w0.steps, 2u);
    EXPECT_EQ(w0.prefill_tokens, 100u);
    EXPECT_EQ(w0.decode_tokens, 4u);
    EXPECT_DOUBLE_EQ(w0.busy_ms, 30.0);
    EXPECT_EQ(w0.completed, 1u);
    EXPECT_EQ(w0.cancelled, 1u);
    EXPECT_EQ(w0.ttft_ms.count, 1u);  // only completed requests have latencies
    EXPECT_EQ(w0.itl_ms.count, 1u);
    EXPECT_EQ(w0.gauges.pending, 3);
    EXPECT_EQ(w0.gauges.kv_used_pages, 10);
    EXPECT_LE(w0.start_ms, w0.end_ms);
    const auto& w1 = s.windows[1];
    EXPECT_EQ(w1.steps, 1u);
    EXPECT_EQ(w1.decode_tokens, 8u);
    EXPECT_EQ(w1.completed, 0u);
    EXPECT_EQ(w1.ttft_ms.count, 0u) << "a window holds only its own samples";
    EXPECT_EQ(w1.gauges.kv_used_pages, 20);
    EXPECT_DOUBLE_EQ(w1.start_ms, w0.end_ms) << "windows tile the time";
    // Cumulative.
    EXPECT_EQ(s.steps, 3u);
    EXPECT_EQ(s.decode_tokens, 12u);
    EXPECT_EQ(s.completed, 1u);
    EXPECT_EQ(s.step_ms.count, 3u);
    EXPECT_EQ(s.events, 6u);
    EXPECT_EQ(s.dropped, 0u);
    ASSERT_EQ(s.producers.size(), 1u);
    EXPECT_EQ(s.producers[0].name, "engine");
    EXPECT_EQ(s.producers[0].emitted, 6u);
    EXPECT_EQ(s.intervals, 2u);
}

TEST(Telemetry, AFullRingDropsAndCountsInsteadOfBlocking) {
    Telemetry t(manual(/*ring=*/8));
    auto p = t.make_producer("engine");
    int accepted = 0;
    for (int i = 0; i < 20; ++i) {
        accepted += p->emit(step(1.0, 0, 1)) ? 1 : 0;
    }
    EXPECT_EQ(accepted, 8);
    EXPECT_EQ(p->dropped(), 12u);
    t.collect();
    const TelemetrySnapshot s = t.snapshot();
    EXPECT_EQ(s.steps, 8u);
    EXPECT_EQ(s.dropped, 12u);
    EXPECT_EQ(s.producers[0].dropped, 12u);
    EXPECT_TRUE(p->emit(step(1.0, 0, 1))) << "drained: room again";
}

TEST(Telemetry, KeepsOnlyTheNewestWindows) {
    Telemetry t(manual(1024, /*history=*/3));
    for (int i = 0; i < 5; ++i) {
        t.collect();
    }
    const TelemetrySnapshot s = t.snapshot();
    EXPECT_EQ(s.windows.size(), 3u);
    EXPECT_EQ(s.windows_dropped, 2u);
    EXPECT_EQ(s.intervals, 5u);
}

TEST(Telemetry, CollectsOnItsOwnThreadOncePerInterval) {
    TelemetryOptions o;
    o.interval_ms = 20;
    Telemetry t(o);
    auto p = t.make_producer("engine");
    std::thread producer([&] {  // a second thread, as the engine thread is
        for (int i = 0; i < 2000; ++i) {
            p->emit(step(1.0, 0, 1));
            if (i % 100 == 0) {
                std::this_thread::sleep_for(1ms);
            }
        }
    });
    producer.join();
    TelemetrySnapshot s;
    for (int i = 0; i < 200 && s.steps < 2000; ++i) {
        std::this_thread::sleep_for(10ms);
        s = t.snapshot();
    }
    EXPECT_EQ(s.steps + s.dropped, 2000u);
    EXPECT_GE(s.intervals, 2u);
    t.stop();
    t.stop();  // idempotent
}

TEST(Telemetry, DisabledRunsNothingAndHandsOutNoProducer) {
    TelemetryOptions o;
    o.enabled = false;
    Telemetry t(o);
    EXPECT_EQ(t.make_producer("engine"), nullptr);
    t.collect();
    const TelemetrySnapshot s = t.snapshot();
    EXPECT_FALSE(s.enabled);
    EXPECT_EQ(s.intervals, 0u);
    EXPECT_TRUE(s.windows.empty());
}

TEST(Telemetry, RejectsBadOptions) {
    TelemetryOptions o;
    o.interval_ms = 0;
    EXPECT_THROW(Telemetry{o}, std::invalid_argument);
    o = TelemetryOptions{};
    o.ring_capacity = 1;
    EXPECT_THROW(Telemetry{o}, std::invalid_argument);
    o = TelemetryOptions{};
    o.history_windows = 0;
    EXPECT_THROW(Telemetry{o}, std::invalid_argument);
}

// ---- The engine loop ------------------------------------------------------------------------------

GenerationParams params(std::vector<TokenId> prompt, int max_new_tokens) {
    GenerationParams p;
    p.prompt = std::move(prompt);
    p.max_new_tokens = max_new_tokens;
    return p;
}

TEST(EngineTelemetry, ReportsEveryStepTokenAndRequestTheLoopCounts) {
    FakeBackend backend;
    EngineLoopOptions options;
    options.max_batch = 4;
    options.telemetry.interval_ms = 60'000;  // collected by the test
    EngineLoop loop(backend, options);
    std::vector<RequestHandle> handles;
    for (int i = 0; i < 6; ++i) {
        handles.push_back(loop.submit(params({1, 2, 3, static_cast<TokenId>(10 + i)}, 5)));
    }
    for (const auto& h : handles) {
        ASSERT_TRUE(h.wait_for(10s));
        h.wait();
    }
    for (int i = 0; i < 5000 && loop.stats().active != 0; ++i) {  // the last step is recorded after it
        std::this_thread::sleep_for(1ms);
    }
    std::this_thread::sleep_for(5ms);
    const TelemetrySnapshot s = loop.telemetry(/*collect_now=*/true);
    const auto stats = loop.stats();
    EXPECT_TRUE(s.enabled);
    EXPECT_EQ(s.completed, 6u);
    EXPECT_EQ(s.decode_tokens, stats.decode_tokens);
    EXPECT_EQ(s.prefill_tokens, stats.prefill_tokens);
    EXPECT_EQ(s.ttft_ms.count, 6u);
    EXPECT_EQ(s.itl_ms.count, 6u * 4u) << "5 tokens per request: 4 gaps";
    EXPECT_EQ(s.dropped, 0u);
    ASSERT_EQ(s.producers.size(), 1u);
    EXPECT_EQ(s.producers[0].name, "engine");
    ASSERT_FALSE(s.windows.empty());
    EXPECT_EQ(s.windows.back().gauges.kv_total_pages, 64);
}

TEST(EngineTelemetry, OffMeansNoEventsAndTheSameResults) {
    FakeBackend backend;
    EngineLoopOptions options;
    options.telemetry.enabled = false;
    EngineLoop loop(backend, options);
    auto h = loop.submit(params({1, 2, 3}, 4));
    ASSERT_TRUE(h.wait_for(10s));
    EXPECT_EQ(h.wait().tokens.size(), 4u);
    const TelemetrySnapshot s = loop.telemetry(true);
    EXPECT_FALSE(s.enabled);
    EXPECT_EQ(s.events, 0u);
    EXPECT_TRUE(s.producers.empty());
}

TEST(EngineTelemetry, CancelledRequestsAreCounted) {
    FakeBackend backend;
    EngineLoopOptions options;
    options.telemetry.interval_ms = 60'000;
    EngineLoop loop(backend, options);
    auto running = loop.submit(params({1, 2, 3}, 400));
    ASSERT_TRUE(loop.cancel_request(running.id()));
    ASSERT_TRUE(running.wait_for(10s));
    EXPECT_ANY_THROW(running.wait());  // RequestCancelled
    for (int i = 0; i < 5000 && loop.stats().cancelled == 0; ++i) {
        std::this_thread::sleep_for(1ms);
    }
    const TelemetrySnapshot s = loop.telemetry(true);
    EXPECT_EQ(s.cancelled, 1u);
    EXPECT_EQ(s.completed, 0u);
}

}  // namespace
