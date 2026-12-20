# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/);
before 1.0, minor versions may change the API.

## [Unreleased] — Phase 5: dashboard

### Added

- Telemetry (docs/telemetry.md): `neuroserve::core::Telemetry`, a lock-free single-producer ring
  per producer (`SpscRing`, `TelemetryProducer`: `emit()` never blocks, a full ring drops and
  counts) and a collector thread that drains them once per interval into windows (steps, tokens,
  finished requests, per-window latency percentiles, gauges) and cumulative totals. The engine
  loop reports every step, token gap and finished request (`EngineLoopOptions::telemetry`, on;
  `EngineLoop::telemetry()`). `ns_telemetry_bench` measures emit() and throughput on against off:
  -0.06% throughput with telemetry on (worst round -0.15%; target under 2%), 0 of 41,484 events
  dropped, 6.3 ns per emit().

## [0.2.0] — Phase 4: GPU optimization (tag `v0.2.0`)

Every optimization A/B-measured under the benchmark protocol: docs/optimization_log.md. Release
notes: docs/releases/v0.2.0.md; phase note: docs/phases/phase-4.md.

### Added
- Step profile: the engine thread times every step's phases (housekeeping, scheduling,
  preemption, the backend's prefill and decode calls, the rest of the host work, invariant checks)
  and its idle time; `GET /v1/runtime/profile` (`?records=true` for each of the newest 8,192
  steps), `DELETE /v1/runtime/profile` to reset; `neuroserve.Engine.step_profile()`.
- NVTX ranges for the step's phases in CUDA builds, so Nsight Systems shows them next to the
  kernels; `scripts/nsys_profile.sh`.
- `neuroserve.bench.step_profile`: decode, prefill and mixed scenarios; the time split, decode cost
  by batch size, prefill cost per token, and a Chrome / Perfetto trace per scenario.
- `neuroserve::kernels` (`runtime/kernels`): NeuroServe's own CUDA kernels, tested without a model.
  First: variable-length prefill attention v0 (`attention_prefill_varlen_v0`), causal attention
  for a pack of sequences with cached prefixes, paged K/V (docs/prefill-attention.md); tested
  against a per-sequence FP32 reference for lengths 1–2,048, bit-identical alone or packed.
- `ns_attention_bench`: prefill attention per layer (CUDA events), today's kernel against v0.
- Tiled varlen prefill attention (`attention_prefill_varlen_tiled`, FlashAttention-2 style): Q tile
  in shared memory, K/V streamed tile by tile with 128-bit loads, online softmax in FP32, Q K^T and
  P V on tensor cores (WMMA); four tile shapes (64 x 32 default); `varlen_tile_map` (longest tiles
  first). Matches v0 within tolerance at every tested length; deterministic and batch-invariant.
  25.5x faster than today's kernel at 480 tokens (0.23 ms per layer), 35x at 2,048.
- Batched prefill: the engine prefills the requests admitted in a step with one
  `InferenceBackend::prefill_batch` call (each request succeeds or fails on its own); the CUDA
  backend packs them into one forward pass, with each sequence's K/V scattered into its own pages
  and the varlen tiled attention over the pack (prefix hits included). The 8 reference prompts,
  packed three ways, match Hugging Face 24/24. Prefill throughput for a burst of 64-token prompts
  1.86x (3,314 -> 6,165 tokens/s).
  `CudaLlmEngineBackend::batched_prefills()` / `batched_prefill_sequences()` count it.
- Copy stream and pinned host buffers for batched-prefill and mixed passes (docs/prefill-attention.md):
  the inputs go up from pinned staging, the token ids on the compute stream and the rest on a
  non-blocking copy stream, overlapping the embedding and layer 0's GEMMs; the greedy choice is made on the GPU
  (`neuroserve::kernels::argmax_first_rows`), so B tokens come back instead of B rows of logits
  (2 MiB for 8 sequences). `set_transfer_trace()` / `transfer_trace()` measure the overlap with
  CUDA events on both streams.
- Fused residual + RMSNorm (docs/fused-norm.md): `neuroserve::kernels::residual_rmsnorm` adds a
  block's output to the residual stream and normalises it in one kernel, bit for bit the engine's
  `residual_add` + `rmsnorm`; each layer's two residual adds are fused with the MLP norm and the
  next layer's attention norm (the final norm in graph decode), in batched and mixed prefill,
  prefill from a cached offset and graph decode. `CudaLlmEngineConfig::fused_norm` (on),
  `set_fused_norm()`; `ns_fused_norm_bench` for the A/B: the kernel takes about half the time of
  the engine's two (5.8 against 12.2 us at one row, 18.5 against 38.9 at 1,024); end to end no
  measurable change (decode steps and a 4 x 512 batched prefill within ±1.3%, noise).
- Nsight Compute reports of the attention kernels (docs/profiles/README.md):
  `scripts/ncu_profile.sh` profiles decode attention (`attention_decode_fast`) and prefill
  attention (`attention_prefill_varlen_tiled`) at six shapes with `ncu --set full` through
  `ns_kernel_profile`, keeps each report and its details page in `docs/profiles`, and
  `scripts/ncu_summary.py` tabulates throughput, occupancy and warp stalls. Findings: decode
  attention runs at 88-93% of peak DRAM bandwidth (bandwidth-bound; only a smaller KV format would
  help); prefill attention is latency-bound at 17% occupancy (shared memory) with the tensor pipe
  10% busy and DRAM idle (room for a register-resident softmax and asynchronous K/V loads).
- Servers comparison (docs/comparison.md): `python/neuroserve/bench/systems.py` starts and stops
  whole servers one at a time (NeuroServe tags in git worktrees, today's build with one
  optimization off at a time, vLLM) and runs the same seeded schedules against each, measured on
  the client (TTFT, TPOT, e2e, tokens/s), in a balanced order over rounds;
  `benchmarks/systems/day64.yaml` is the Day 64 plan. `scripts/export_safetensors.py` writes the
  engine's weights as a safetensors checkpoint, so vLLM serves the same bytes. Results
  (benchmarks/results/day64-systems.md): Phase 4 cut time per output token 11-15% and the TTFT
  tail 53-65% against v0.1.5-kv, mixed steps the largest single win; vLLM 0.32.0 decodes 4-5%
  faster per token, has a longer TTFT tail at NeuroServe's limits and a shorter one at its own
  defaults (no batch cap of 8); throughput equal everywhere at these loads.
- `ns_alloc_bench` (benchmarks/alloc): host latency of GPU allocations and frees through
  cudaMalloc/cudaFree, a raw memory pool and `GpuMemoryManager`, for block tables, scratch and large
  buffers, with the GPU idle and busy; interleaved rounds, latency distributions. Measured: freeing a
  block table while the GPU is busy takes 97.5 us at the median with cudaFree and 0.95 us from the
  pool; allocating one, 1.59 against 0.32 us on an idle GPU.
- VRAM budget at startup (docs/gpu-memory.md): with `engine.num_pages: auto` (the default;
  `num_pages=0` in `Engine`) the KV pool takes the free memory measured once the model and the
  other startup buffers are loaded, less `engine.vram_headroom_mib` (default 512), at least one
  full sequence, allowing for the driver's 2 MiB rounding of each of the pool's 32 allocations. On
  the 6 GB RTX 4050 Laptop GPU: 4,109 pages (65,744 tokens), 519 MiB left free. The budget is
  logged as a table at startup and reported as `vram_budget` in `GET /v1/runtime/state` and by
  `Engine.vram_budget()`. `configs/dev.yaml` keeps a fixed pool; benchmarks scale from 2,048 pages.
- GPU memory manager with pools and owner tags (docs/gpu-memory.md): NeuroServe's own GPU
  allocations (batched-prefill scratch, CUDA Graph buffers, every sequence's block table) come from
  a stream-ordered pool with a release threshold; cuda-llm-engine's (weights, KV pool, activations,
  batch state) are recorded with their owners. Block tables no longer cost a cudaMalloc and a
  cudaFree per request. `CudaLlmEngineBackend::memory_report()`, `Engine.memory()`, and
  `gpu_memory` in `GET /v1/runtime/state`.
- `ns_decode_graph_bench` (benchmarks/decode_graph): decode step time through the eager,
  graph-eager and graph paths for every batch size, interleaved over rounds, with host time per
  step and the cost of padding. `cuda_graphs` in the server config and `Engine(cuda_graphs=...)`;
  `stats()["cuda_graph_replays"]`; `neuroserve.bench.step_profile --no-cuda-graphs`. Measured:
  the graph is 2.3-4.5% faster per decode step at every batch size 1-8 (4/4 rounds each), and
  issuing a step costs the host 0.15-0.19 ms instead of 2.0-2.3 ms; padding costs nothing
  measurable. **CUDA Graphs are on by default** in the server and the Python `Engine`.
- CUDA Graphs for decode (`CudaLlmEngineConfig::cuda_graphs`, off until the Day 57 A/B): a
  decode-only step of up to 16 sequences replays a graph captured per (batch bucket 1/2/4/8/16,
  split count) on first use; padding rows write only to a reserved pad page. Replays equal eager
  execution token for token for every bucket and split count, and Hugging Face.
  `set_decode_path()`, `cuda_graphs_captured()`, `cuda_graph_replays()`.
- Design: CUDA Graphs for decode (docs/cuda-graphs.md): the capture blockers in today's decode
  step (synchronous pageable copies, the legacy default stream, no cuBLAS workspace, the host-side
  split choice), graphs per (bucket, splits) for buckets 1/2/4/8/16, a reserved pad page for
  padding rows, static pinned and device buffers, one host sync per step.
- `neuroserve.bench.chunked_ab`: chunked prefill against unchunked (and, opt-in, the two-pass
  engine), a fresh server per run, the same seeded schedule per round, the order balanced across
  rounds; TTFT split by prompt length, the time between tokens over every streamed token
  (`RequestResult.token_gaps_ms`, client-side). New `long_prompt` workload profile.
  The time between tokens is taken from the engine (per token, and each request's longest gap):
  the client's gaps between text chunks can span many tokens. Measured: with long prompts
  arriving, chunked prefill cuts the P99 time between tokens 43% (4/4 rounds) for 41% more TTFT
  on long prompts; on `mixed` it changes neither tail for the better.
- Mixed steps (`mixed_steps`, on by default): a step's prefills and decode go to the backend in
  one `InferenceBackend::mixed_step()` call; the CUDA backend runs them as one forward pass over
  the prefill tokens and decode rows, attention dispatched per segment (varlen tiled kernel for
  prefill segments, a row-per-sequence kernel for decode rows). Outputs equal Hugging Face with
  prefills and decodes mixed. `EngineLoopStats::mixed_steps`, `CudaLlmEngineBackend::mixed_passes()`;
  `neuroserve.bench.step_profile --no-mixed-steps`. Next to 480-token prompts: TTFT P50 560 -> 73 ms,
  step P99 150 -> 57 ms.
- Chunked prefill (`prefill_chunk_tokens`, off by default): a prompt is prefilled at most that
  many tokens per step, each chunk resumed from the sequence's cached offset and packed with the
  step's other prefills, while the other requests keep decoding; prompts may be longer than the
  step budget. `InferenceBackend::prefill_more()` / `supports_chunked_prefill()`; the CUDA backend
  supports it. Outputs equal Hugging Face for chunk sizes 64, 128, 256 and 512. With 128-token
  chunks and a 256-token budget, the step P99 next to 480-token prompts falls from 150 to 69 ms,
  at about a third more time to first token.
  `neuroserve.bench.step_profile`: `--prefill-chunk-tokens`, `--max-batch-tokens`, the
  `interference` scenario and a latency table.
- `ns_prefill_kernel_bench`: prefill attention by length (64–2,048) and batch (1, 8), naive against
  tiled; L2 flushed before every timed run, NVML clocks, temperature, power and clock-event reasons
  per run, achieved TFLOPS.

## [0.1.5] — Phase 3: KV-cache depth (tag `v0.1.5-kv`)

### Added
- KV-cache manager owned by NeuroServe (`KVCacheManager`): fixed 16-token blocks, per-sequence
  block tables, an ordered free set; the CUDA backend takes every block from it. A CPU reference
  implementation (`ReferenceBlockManager`) is the oracle for 10,000 seeded property-test programs.
- Invariant checker: the manager's and the engine loop's invariants (I1–I12) after every engine
  step when built with `NS_CHECK_INVARIANTS` (on by default; `neuroserve._core.check_invariants`
  says which), with fault injection for each.
- Reference-counted sharing of KV blocks between requests.
- Exact-prefix caching: chained XXH64 hashes over full blocks (rooted in the model id, a weights
  fingerprint, dtype, block size and RoPE), a prefix index whose every hit is verified before use,
  prefill from the cached offset (`attention_prefill_paged`, `model_prefill_from`), and
  copy-on-write of the block holding the last prompt token. `engine.prefix_caching` in the server
  config, `neuroserve.Engine(prefix_caching=...)`.
- `CACHED` blocks: released blocks stay reusable until needed; LRU eviction, leaves first.
- Memory-aware admission from the model's `config.json` (KV bytes per token and per block):
  `engine.kv_admission` `on-demand` or `worst-case`.
- `GET /v1/runtime/state`: KV occupancy, used / cached / free / shared pages, prefix lookups,
  hits, misses, hit rate, reused tokens, evictions, preemptions, admission mode.
- Benchmarks: `ns_block_size_sweep` (8 / 16 / 32-token blocks), `neuroserve.bench.prefix_ab`
  (prefix caching on vs off, a fresh server per run), `neuroserve.bench.stress` (sustained mixed
  load with checks for leaks, invariant failures and drift); the `shared_prefix` and
  `memory_pressure` load profiles.
- Compute Sanitizer runs (`scripts/compute_sanitizer.sh`, target `compute_sanitizer`).

### Changed
- Preemption keeps a request's tokens: it resumes by prefilling prompt + generated tokens, reusing
  its own cached blocks, so nothing is generated twice and what it streamed stays valid. Inputs
  longer than the prefill scratch are prefilled in chunks.

### Results (RTX 4050 Laptop GPU, Llama 3.2 1B FP16)
- Prefix caching on `shared_prefix`: TTFT P50 −93% at 4 requests/s, throughput +45% at saturation,
  hit rate 82.9% (the no-eviction bound); on `memory_pressure` with a quarter of the pool TTFT P50
  −63%, throughput +17%, LRU at about 87% of the possible reuse
  ([day43](benchmarks/results/day43-prefix-caching.md)).
- 30-minute stress run: 3,725 requests and 95,752 evictions, no failure, no invariant violation,
  no block held after the drain, GPU and host memory flat, latency within 2% from start to end
  ([day44](benchmarks/results/day44-stress.md)).
- Block size 16 kept: 2.6% waste; 8 gains 1.4% capacity, 32 loses 2.8%, attention time equal
  ([day42](benchmarks/results/day42-block-size.md)).
- Compute Sanitizer memcheck and racecheck: 0 errors on the CUDA and GPU integration suites
  ([tests/logs/compute-sanitizer.md](tests/logs/compute-sanitizer.md)).

### Known limitations
- Prefix caching is off by default in `configs/dev.yaml` (`engine.prefix_caching: true` turns it
  on); a hit can change a greedy choice at a near-tie, like batching (ADR-0006).
- Only full 16-token blocks are shared; a prompt's partial last block is always recomputed.
- New prompts are still prefilled in one step under the token budget; chunked prefill of new
  prompts and mixed prefill/decode steps come in Phase 4.
- The stress run did not force preemption (running requests never filled the pool); preemption is
  covered by unit and GPU tests.

## [0.1.0] — Phase 2: Scheduling and serving

### Added
- Engine loop on a dedicated C++ thread: continuous batching with batched decode, per-step stop,
  per-step token budget (`engine.max_batch_tokens`), thread-safe submit queue.
- Request lifecycle state machine with per-state timestamps.
- Pluggable scheduling policies (`fcfs`, `token-budget`, `decode-first`, `priority` with aging),
  checked decisions, golden-trace tests; `GET`/`PUT /v1/runtime/policy` to switch while serving.
- On-demand KV pages with preemption by recompute (ADR-0004).
- Streaming (`"stream": true`): server-sent events in OpenAI's chunk format, usage chunk,
  per-request timings in the last chunk.
- Cancellation: `DELETE /v1/requests/{X-Request-ID}` and client disconnects.
- Overload protection: `engine.max_queue` (429 `queue_full`, `Retry-After`) and
  `engine.queue_timeout_ms` (503 `queue_timeout`).
- Latency instrumentation: queue / TTFT / ITL / e2e per request; P50/P95/P99 in `/health`.
- Explainable scheduling decision log: `GET /v1/runtime/decisions`.
- C++ JSON logging.
- Benchmarking: `neuroserve.bench.loadgen` (seeded open-loop Poisson load, versioned prompt
  dataset), `neuroserve.bench.compare` (paired, order-balanced policy comparison), NVML GPU sampler.
- First published results: [benchmarks/results/day24-policy-comparison.md](benchmarks/results/day24-policy-comparison.md).
- `scripts/release_check.sh`: the release gate (every test, then the live server through the
  official openai client).

### Changed
- Every request is served through the engine loop (Phase 1 ran one blocking generation per
  request); response and error formats are unchanged.

### Known limitations
- Greedy decoding only, `n=1`.
- A prompt is prefilled in one step (at most `engine.max_batch_tokens` tokens); `decode-first`
  starves long prompts under load until chunked prefill (Phase 4).
- No prefix caching yet (Phase 3).
- Deterministic, not batch-invariant: at a near-tie the batch can change a greedy choice
  ([ADR-0006](docs/adr/0006-determinism-not-batch-invariance.md)).

## [0.0.1] — Phase 1: Foundation

### Added
- OpenAI-compatible HTTP server: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`.
- Greedy generation on the GPU through cuda-llm-engine v1.0.2 (FP16 Llama, paged KV cache).
- Hugging Face-exact chat templating, stop tokens, and detokenization.
- Python package `neuroserve` with pybind11 bindings to the C++ runtime.
- Structured JSON logging with request ids; prompts not logged by default.
- OpenAI-format errors ([docs/errors.md](docs/errors.md)); unhealthy state after GPU errors.
- Docker dev environment, CMake presets, CI, and tests (C++, CUDA, integration, Python).

### Known limitations
- Greedy decoding only, `n=1`, no streaming, no batching across requests.
