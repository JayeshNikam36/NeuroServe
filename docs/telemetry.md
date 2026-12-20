# Telemetry (Day 66)

What the engine did, second by second, collected without slowing it down: the source of Day 67's
`/metrics` and `/v1/runtime/state`, and of the Phase 5 dashboard.

```
engine thread ── emit() ──► SpscRing (lock-free, its own)  ─┐
other producer ─ emit() ──► SpscRing                        ─┤   collector thread, once per interval:
                                                             └─► drain every ring, read the gauges,
                                                                 close a window
any thread ── snapshot() ◄── the last 600 windows + cumulative totals
```

`runtime/core/include/neuroserve/core/telemetry.hpp`:

- **`SpscRing<T>`**: a bounded single-producer, single-consumer queue. Each side owns one index,
  publishes it with a release store and reads the other's with an acquire load, and caches the
  other's last value, so a push usually touches no shared cache line but its slot. No locks, no
  allocation after construction.
- **`TelemetryProducer`**: one thread's ring. `emit()` copies a 48-byte `TelemetryEvent` into it
  and never blocks: when the ring is full the event is **dropped and counted**
  (`TelemetryProducerStats::dropped`), so a stalled collector costs data, never engine time.
- **`Telemetry`**: owns the producers and the collector thread. Once per `interval_ms` (1 s by
  default) it drains every ring, reads the gauges from its owner, and closes a
  **`TelemetryWindow`**: steps, prefill and decode tokens, finished requests by outcome, busy time,
  decode tokens/s, and that window's step, ITL, TTFT, queue and e2e percentiles. It keeps the newest
  `history_windows` (600: ten minutes) and cumulative totals. `snapshot()` returns both.

## What the engine reports

`EngineLoop` owns a `Telemetry` (`EngineLoopOptions::telemetry`, on by default) and is its one
producer, `engine`. Every emit is on the engine thread:

| event | when | carries |
| --- | --- | --- |
| `kStep` | after every step that prefilled or decoded | total, prefill and decode ms; prefill tokens, decode batch, prefill requests |
| `kTokenGap` | each new token after a request's first | the gap in ms (the ITL sample) |
| `kRequestDone` | a request completes, fails, is cancelled or times out in the queue | queue, TTFT and e2e ms (completed); prompt and generated tokens; the outcome |

The gauges, read by the collector under the loop's lock once per interval: requests queued and
active, KV pages in use and in total.

`EngineLoop::telemetry(collect_now)` returns the snapshot; `collect_now` drains and closes a window
first. The existing `stats()`, `latency()` and `step_profile()` are unchanged: telemetry adds the
time series, it does not replace them.

Windows close when the collector drains, so an event emitted just before an interval ends can land
in the next window; counts are exact, their placement in time is to within one interval.

## Cost

`ns_telemetry_bench` (`benchmarks/telemetry`) measures it twice: the cost of one `emit()` on the
CPU, and output tokens/s at saturation through the engine loop on the CUDA backend with telemetry
off and on, interleaved rounds, paired by round. The target: under 2% apart.
Results: `benchmarks/results/day66-telemetry.md`.

Measured on the RTX 4050 Laptop (48 requests at once, 128-token prompts, 128 new tokens each,
6 measured rounds, the SM clock at 2,640 MHz throughout, never capped):

| | telemetry off | telemetry on |
| --- | --- | --- |
| output tokens/s (median) | 518.0 | 518.0 |

- **Change with telemetry on: -0.06%** (median of paired rounds; worst round -0.15%; on was the
  faster in 2 of 6 rounds): no measurable cost, well inside the 2% target.
- **Nothing dropped:** 41,484 events drained over the measured runs (6,914 per run: one per step,
  one per token gap, one per request), 0 dropped with a 16,384-event ring and a 1 s interval.
- **One `emit()` costs 6.3 ns**: about 20 events per 15 ms decode step, some 0.1 µs a step.

## Verification

`ns_unit_tests` (`test_telemetry.cpp`): the ring keeps order across wrap-around and refuses when
full; 200,000 values through it between two threads arrive complete and in order; windows hold
only their own samples and tile the time; a full ring drops and counts; the history is bounded;
the collector runs on its own thread; disabled telemetry runs nothing; and the engine loop's
telemetry agrees with its own counters (every decode and prefill token, every completed request,
every ITL gap, cancellations). The ThreadSanitizer build runs them clean.
