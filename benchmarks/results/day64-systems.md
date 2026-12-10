# NeuroServe against its earlier versions and vLLM

- Servers, one at a time on one GPU: `v0.1.0`, `v0.1.5-kv`, `main`, `main-no-cuda-graphs`, `main-no-mixed-steps`, `main-chunked-256`, `vllm-matched`, `vllm-defaults`. Reference: `main`.
- 3 rounds; in each, every server was started, warmed up (16 requests, discarded), ran every profile with the round's seed, and was stopped; the server order is balanced across rounds. Medians over rounds; the change against the reference is the median of per-round ratios (paired). ✓ / ✗: better / worse by 3% or more.
- Measured on the client, identically for every server: TTFT (sent -> first text), TPOT ((e2e - TTFT) / (output tokens - 1), per request), e2e, output tokens/s.
- Dataset prompts-v1; every request asks for exactly max_tokens tokens (ignore_eos).

## short

short chat questions from prompts-v1, 64 output tokens each, 4 requests/s

| server | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | e2e P95 | tok/s | TTFT P95 vs ref | TPOT P50 vs ref | e2e P95 vs ref | tok/s vs ref | failed | SM MHz | swapped in (MiB, max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0.1.0` | 63 | 320 | 16.4 | 17.4 | 1,378 | 227.8 | +77% ✗ | +12% ✗ | +25% ✗ | -0% | 0 | 2655 | 0 |
| `v0.1.5-kv` | 68 | 518 | 16.5 | 18.8 | 1,588 | 230.6 | +187% ✗ | +12% ✗ | +44% ✗ | -0% | 0 | 2640 | 1 |
| `main` | 61 | 181 | 14.7 | 15.3 | 1,100 | 231.2 |  |  |  |  | 0 | 2640 | 2 |
| `main-no-cuda-graphs` | 42 | 196 | 15.3 | 15.8 | 1,184 | 231.2 | +8% ✗ | +4% ✗ | +5% ✗ | +0% | 0 | 2640 | 6 |
| `main-no-mixed-steps` | 50 | 128 | 15.4 | 16.5 | 1,121 | 231.5 | +22% ✗ | +5% ✗ | +14% ✗ | +0% | 0 | 2640 | 16 |
| `main-chunked-256` | 51 | 186 | 14.6 | 15.7 | 1,124 | 231.5 | +21% ✗ | -0% | +4% ✗ | +0% | 0 | 2640 | 4 |
| `vllm-matched` | 78 | 303 | 14.2 | 15.1 | 1,270 | 231.7 | +128% ✗ | -4% ✓ | +15% ✗ | -0% | 0 | 2655 | 15 |
| `vllm-defaults` | 81 | 391 | 14.1 | 17.9 | 1,374 | 231.1 | +116% ✗ | -4% ✓ | +25% ✗ | -0% | 0 | 2655 | 20 |

## mixed

synthetic prompts of 32/128/480 tokens with 32/128/384 output tokens, 2 requests/s

| server | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | e2e P95 | tok/s | TTFT P95 vs ref | TPOT P50 vs ref | e2e P95 vs ref | tok/s vs ref | failed | SM MHz | swapped in (MiB, max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0.1.0` | 154 | 1,003 | 16.7 | 20.8 | 7,021 | 255.2 | +135% ✗ | +10% ✗ | +18% ✗ | -0% | 0 | 2640 | 1 |
| `v0.1.5-kv` | 147 | 965 | 16.8 | 20.9 | 6,783 | 254.8 | +114% ✗ | +11% ✗ | +13% ✗ | -0% | 0 | 2640 | 0 |
| `main` | 76 | 417 | 15.1 | 16.1 | 5,969 | 256.2 |  |  |  |  | 0 | 2640 | 10 |
| `main-no-cuda-graphs` | 66 | 591 | 15.7 | 16.7 | 6,215 | 255.3 | +11% ✗ | +4% ✗ | +4% ✗ | -0% | 0 | 2640 | 8 |
| `main-no-mixed-steps` | 95 | 832 | 16.1 | 19.8 | 6,593 | 251.8 | +63% ✗ | +6% ✗ | +10% ✗ | -0% | 0 | 2640 | 25 |
| `main-chunked-256` | 86 | 468 | 15.1 | 16.0 | 5,934 | 256.1 | -7% ✓ | -0% | -1% | +0% | 0 | 2640 | 1 |
| `vllm-matched` | 101 | 554 | 14.5 | 16.0 | 5,823 | 254.9 | +33% ✗ | -4% ✓ | -2% | +0% | 0 | 2640 | 6 |
| `vllm-defaults` | 94 | 281 | 14.5 | 16.1 | 5,762 | 256.7 | -33% ✓ | -5% ✓ | -4% ✓ | +0% | 0 | 2640 | 27 |

## long_prompt

synthetic prompts, 7 in 10 of 32 tokens and 3 in 10 of 480, 128 output tokens each, 3 requests/s

| server | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | e2e P95 | tok/s | TTFT P95 vs ref | TPOT P50 vs ref | e2e P95 vs ref | tok/s vs ref | failed | SM MHz | swapped in (MiB, max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0.1.0` | 376 | 1,689 | 18.2 | 20.0 | 4,266 | 334.9 | +112% ✗ | +16% ✗ | +45% ✗ | -1% | 0 | 2640 | 1 |
| `v0.1.5-kv` | 396 | 1,708 | 18.4 | 20.2 | 4,287 | 334.1 | +174% ✗ | +17% ✗ | +54% ✗ | -1% | 0 | 2640 | 0 |
| `main` | 111 | 796 | 15.7 | 16.2 | 2,776 | 338.2 |  |  |  |  | 0 | 2640 | 1 |
| `main-no-cuda-graphs` | 88 | 750 | 16.4 | 16.9 | 2,894 | 337.0 | +4% ✗ | +4% ✗ | +4% ✗ | -0% | 0 | 2640 | 26 |
| `main-no-mixed-steps` | 444 | 1,604 | 17.6 | 19.4 | 4,063 | 335.6 | +102% ✗ | +11% ✗ | +28% ✗ | -1% | 0 | 2640 | 1 |
| `main-chunked-256` | 114 | 681 | 15.6 | 16.1 | 2,703 | 338.1 | -1% | -0% | -0% | -0% | 0 | 2640 | 86 |
| `vllm-matched` | 138 | 864 | 14.9 | 15.8 | 2,760 | 338.2 | +9% ✗ | -5% ✓ | -1% | +0% | 0 | 2640 | 3 |
| `vllm-defaults` | 122 | 511 | 14.9 | 15.9 | 2,393 | 338.7 | -29% ✓ | -5% ✓ | -14% ✓ | +0% | 0 | 2640 | 2 |

Times in ms. TPOT: time per output token after the first. Swapped in: the most the host paged back from swap during one of the server's runs (a run that swapped is slowed by the host, not the server).

## Startup (s, to /v1/models answering)

| server | median | max |
| --- | --- | --- |
| `v0.1.0` | 6.1 | 63.5 |
| `v0.1.5-kv` | 5.1 | 8.1 |
| `vllm-defaults` | 46.3 | 55.3 |
| `main` | 6.0 | 8.1 |
| `vllm-matched` | 32.3 | 37.3 |
| `main-no-cuda-graphs` | 6.0 | 7.1 |
| `main-chunked-256` | 6.0 | 7.1 |
| `main-no-mixed-steps` | 5.1 | 6.0 |
