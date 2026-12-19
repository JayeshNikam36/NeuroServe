# Optimization log

Every change made to make NeuroServe faster, what it was measured against, how, what it changed,
and what was decided. One laptop GPU throughout: RTX 4050 Laptop (sm_89, 6 GB, 192 GB/s),
Llama 3.2 1B Instruct in FP16. The protocol for every A/B (docs/benchmarking.md): the same seeded
workload for both sides, interleaved or order-balanced rounds, the first round discarded, GPU
clocks and clock-event reasons recorded, changes paired by round.

## Phase 4 (v0.2.0)

| Day | change | A/B: against what, how | result | decision | evidence |
| --- | --- | --- | --- | --- | --- |
| 47 | Step profile and NVTX ranges | tooling: where a step's time goes | the cost of every phase of a step, per step (e.g. on `mixed` today: decode 92% of busy time, the host loop 1.7%) | basis for the rest of the phase | `day46-step-profile.md`, docs/profiling.md |
| 48 | Varlen prefill attention v0 (own kernel) | correctness first: FP32 reference, lengths 1–2,048 | bit-identical alone or packed | replaced by the tiled kernel | `day48-attention-v0.md` |
| 49–50 | Tiled varlen prefill attention (tensor cores, online softmax) | engine's prefill attention, per layer, CUDA events, L2 flushed | **25.5x faster at 480 tokens** (0.23 ms per layer), 35x at 2,048 | default for batched and mixed prefill | `day49-attention-tiled.md`, `day50-prefill-kernel.md` |
| 51 | Batched prefill (one forward pass per step's admissions) | one prefill per request, burst of 64-token prompts | prefill throughput **1.86x** (3,314 -> 6,165 tokens/s); 24/24 equal to Hugging Face | on | `day51-step-profile.md` |
| 52 | Chunked prefill | unchunked, steps next to 480-token prompts | step P99 150 -> 69 ms, at about a third more TTFT | kept, off by default (see Day 54) | `day52-chunked-prefill.md` |
| 53 | Mixed steps (prefill and decode in one pass) | separate passes, same workload | **TTFT P50 560 -> 73 ms** next to 480-token prompts; step P99 150 -> 57 ms | on | `day53-mixed-steps.md` |
| 54 | Chunked prefill, end to end | unchunked, through the server, balanced rounds | P99 time between tokens -43% with long prompts arriving, for +41% TTFT on them; no better tail on `mixed` | **stays off by default** | `day54-chunked-ab.md` |
| 56–57 | CUDA Graph decode | eager decode, interleaved rounds, every batch size 1–8 | **2.3–4.5% faster per decode step** (4/4 rounds each); host issue 2.0–2.3 -> 0.15–0.19 ms | on | `day57-cuda-graphs.md`, docs/cuda-graphs.md |
| 58, 60 | GPU memory manager (stream-ordered pool) | cudaMalloc/cudaFree, host latency, GPU idle and busy | freeing a block table on a busy GPU: **97.5 -> 0.95 µs** (median); allocating 1.59 -> 0.32 µs | on | `day60-alloc-latency.md`, docs/gpu-memory.md |
| 59 | VRAM budget (KV pool sized at startup) | the fixed 2,048-page pool | **4,109 pages (65,744 tokens)**, 2.0x the fixed pool, 519 MiB left free | `auto` by default; `dev.yaml` keeps 2,048 for comparable benchmarks | docs/gpu-memory.md |
| 61 | Copy stream, pinned buffers, argmax on the GPU | event trace on both streams | uploads 0.213 ms, **100% overlapped** with layer 0; 8 ints back per pass instead of 2 MiB of logits | on; **no end-to-end A/B** (no switch): inside the Phase 4 total only | docs/prefill-attention.md |
| 62 | Fused residual + RMSNorm | the engine's two kernels; then decode and prefill end to end | kernel **-47 to -65%** (5.8 vs 12.2 µs at 1 row); end to end **no measurable change** (within ±1.3%) | on (identical output, no cost) | `day62-fused-norm.md`, docs/fused-norm.md |
| 63 | Nsight Compute analysis | — | decode attention at 88–93% of DRAM peak (bandwidth-bound); prefill attention latency-bound at 17% occupancy | next kernel work: prefill attention | docs/profiles/README.md |
| 64 | All of it, end to end | v0.1.0, v0.1.5-kv, one switch off at a time, vLLM 0.32.0; 3 balanced rounds, 72 runs | time per output token **-11 to -15%**, TTFT P95 **-53 to -65%**, e2e P95 -12 to -35% vs v0.1.5-kv | v0.2.0 | `day64-systems.md`, docs/comparison.md |

Evidence files are in `benchmarks/results/` unless they name a doc.

## What each switch is worth end to end (Day 64)

Today's build with one optimization switched off (or chunked prefill on), against the default,
the median of per-round ratios over 3 rounds:

| switch | time per output token | TTFT P95 | e2e P95 |
| --- | --- | --- | --- |
| mixed steps off | +5 to +11% | +22% `short`, +63% `mixed`, **+102% `long_prompt`** | +10 to +28% |
| CUDA graphs off | +4% | +4 to +11% | +4 to +5% |
| chunked prefill on (256) | 0% | -7% `mixed`, -1% `long_prompt`, noise on `short` | 0 to -1% |

## Losses and null results

- **Phase 3 worsened the `short` TTFT tail** (P95 320 -> 518 ms, v0.1.0 -> v0.1.5-kv, prefix
  caching off); Phase 4 more than recovered it (181 ms).
- **The fused residual + RMSNorm** halves its kernels' time but changes nothing measurable end to
  end: the norms were never the bottleneck.
- **Chunked prefill** helps the time between tokens only when long prompts keep arriving, costs
  their TTFT, and does nothing measurable on `mixed`: off by default.
- **The first copy-stream design overlapped nothing**: on WSL2 the cross-stream handoff for the
  token ids took longer than every other upload together; the ids now go up on the compute stream.
- **vLLM 0.32.0 decodes 4–5% faster per token** than NeuroServe at every load, and at its own
  defaults (no batch cap of 8) has the shorter TTFT tail under the heavier profiles.

## Not measured

- The copy stream (Day 61) has no switch, so no end-to-end A/B of its own: only the overlap trace.
- No saturation test: at the protocol's arrival rates every server keeps up, so throughput is equal
  everywhere and the differences are in latency.
