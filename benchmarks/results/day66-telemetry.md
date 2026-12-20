# Telemetry on against off

- **Workload:** 48 requests submitted at once, 128-token prompts, 128 new tokens each (no stop tokens), through the engine loop on the CUDA backend: max_batch 8, 512 tokens per step, CUDA graphs, mixed steps. Throughput = generated tokens / wall time from the first submit to the last completion.
- **Rounds:** 6 measured (round 1 discarded), both variants in each, the order alternating; the change is the median of per-round ratios.
- **GPU:** SM clock 2640-2640 MHz at the end of the runs; power- or thermally capped in 0 of 12 samples.

| | telemetry off | telemetry on |
| --- | --- | --- |
| output tokens/s (median) | 518.0 | 518.0 |

**Change with telemetry on: -0.06%** (median of paired rounds; worst round -0.15%); on faster in 2 of 6 rounds. Target: under 2% apart.

Telemetry on drained 41484 events over the measured runs and dropped 0. One emit() costs 6.3 ns (a producer writing while the collector drains every millisecond).
