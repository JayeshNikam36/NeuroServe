# Fused residual + RMSNorm: A/B

- **Unfused:** cuda-llm-engine's `residual_add` then `rmsnorm` (two kernels). **Fused:** `neuroserve::kernels::residual_rmsnorm` (one), bit for bit the same output.
- Median over 5 measured rounds (round 1 discarded), the order alternating each round; the change is paired with the same round.
- **GPU:** SM clock 2055-2520 MHz; power- or thermally capped in 19 of 50 samples.

## The kernels (hidden 2048, buffers in L2)

| rows | unfused (us) | fused (us) | change | fused faster | unfused bytes | fused bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12.24 | 5.81 | -49.2% | 5/5 | 28 KiB | 20 KiB |
| 4 | 16.39 | 8.02 | -46.6% | 5/5 | 100 KiB | 68 KiB |
| 8 | 11.72 | 5.86 | -50.0% | 5/5 | 196 KiB | 132 KiB |
| 16 | 23.01 | 11.04 | -49.8% | 5/5 | 388 KiB | 260 KiB |
| 64 | 23.57 | 6.99 | -65.2% | 5/5 | 1540 KiB | 1028 KiB |
| 256 | 17.85 | 8.98 | -48.9% | 5/5 | 6148 KiB | 4100 KiB |
| 512 | 22.09 | 9.25 | -50.9% | 5/5 | 12292 KiB | 8196 KiB |
| 1024 | 38.88 | 18.52 | -51.4% | 5/5 | 24580 KiB | 16388 KiB |

Per call: 500 back-to-back calls between two CUDA events. Bytes: unfused = read x and proj, write x (residual_add), read x twice, read w, write out (rmsnorm); fused = read x, proj and w, write x and out.

## End to end (Llama 3.2 1B, 512-token contexts)

| case | unfused (ms) | fused (ms) | change | fused faster |
| --- | --- | --- | --- | --- |
| graph decode step, batch 1 | 14.16 | 14.32 | +1.3% | 1/5 |
| graph decode step, batch 8 | 15.06 | 15.04 | -0.1% | 4/5 |
| graph decode step, batch 16 | 16.07 | 16.04 | -0.2% | 3/5 |
| batched prefill, 4 x 512 tokens | 189.52 | 188.97 | -0.2% | 4/5 |

Decode: P50 wall time of `decode_step()` over 48 steps (graph replays, after 8 warm-up steps). Prefill: P50 of 5 `prefill_batch()` calls. Fused, a forward pass of 16 layers launches 33 norm and residual kernels instead of 64 (65 with the decode's final norm, which the graph fuses into the last layer).
