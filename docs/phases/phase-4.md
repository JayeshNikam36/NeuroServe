# Phase 4 — GPU optimization (Days 47–65)

From a server that works to one that is measurably faster, one A/B-tested change at a time:
NeuroServe's own CUDA kernels, batched and mixed forward passes, CUDA Graph decode, GPU memory
pools and a VRAM budget, with every result in docs/optimization_log.md.

## Built

- **Profiling:** a per-step profile of the engine loop with NVTX ranges (Day 47); Nsight Compute
  reports of the attention kernels (Day 63, docs/profiles/).
- **Kernels (`runtime/kernels`):** varlen prefill attention, first a reference-checked v0 (Day 48),
  then a tiled tensor-core version with an online softmax (Days 49–50); argmax on the GPU (Day 61);
  a fused residual + RMSNorm bit for bit equal to the engine's two kernels (Day 62).
- **Forward passes:** batched prefill, a step's admissions in one pass (Day 51); chunked prefill,
  resumed from the cached offset (Day 52); mixed steps, prefill and decode in one pass (Day 53).
- **CUDA Graphs for decode** (Days 55–57): graphs per (batch bucket, split count), a pad page for
  padding rows, pinned staging, one host sync per step; on by default.
- **GPU memory** (Days 58–60): a stream-ordered pool with owner tags for NeuroServe's own buffers and
  block tables, a memory report, and a KV pool sized at startup from free VRAM.
- **Transfers** (Day 61): pinned staging and a copy stream for batched and mixed passes; tokens
  instead of logits come back.
- **Measurement:** `chunked_ab`, `ns_decode_graph_bench`, `ns_alloc_bench`, `ns_fused_norm_bench`,
  `ns_kernel_profile`, and the servers comparison against v0.1.0, v0.1.5-kv and vLLM 0.32.0
  (Day 64, docs/comparison.md).

## Verified

- Every new forward path equals Hugging Face greedy output token for token: batched prefill
  (24/24 packings), chunked prefill at 64–512, mixed steps, graph decode for every bucket and split
  count, fused norm on and off, the copy stream and the GPU argmax.
- Kernels against references without a model: prefill attention against an FP32 reference for
  lengths 1–2,048 (bit-identical alone or packed for v0, within tolerance for the tiled kernel),
  argmax bit for bit against the host loop, the fused norm bit for bit against the engine.
- 330 C++/CUDA tests pass (`ns_tests`, `ns_cuda_tests`, `ns_integration_tests`); the Python suite
  and `scripts/release_check.sh` pass.
- End to end (Day 64, 72 runs, every request returned exactly its tokens): against v0.1.5-kv, time
  per output token -11 to -15%, TTFT P95 -53 to -65%, e2e P95 -12 to -35%.

## Changed from the plan

- **The vLLM baseline came forward** from Days 94–95 to Day 64, on the same laptop GPU and weights
  (exported byte for byte to safetensors).
- **The fused residual + RMSNorm (a stretch goal) was built**, and is a null result end to end.
- **Chunked prefill stays off by default**: it trades TTFT for smoother decoding only while long
  prompts keep arriving (Day 54).
- **Nsight Systems shows no kernels under WSL2**: transfers were traced with CUDA events instead
  (Day 61), and kernels analysed with Nsight Compute, which works once the GPU's performance
  counters are allowed on Windows (Day 63).
- **The first copy-stream design overlapped nothing** on WSL2 (the cross-stream handoff outlasted
  the uploads); the token ids now go up on the compute stream.

## Found and carried forward

- **vLLM decodes 4–5% faster per token.** Decode attention is already at 88–93% of DRAM bandwidth
  (Day 63), so the gap is in the GEMMs, the remaining element-wise kernels or the host work.
- **The batch cap of 8 in `configs/dev.yaml`** is what the TTFT tail under load is made of; vLLM at
  its own defaults has the shorter tail on `mixed` and `long_prompt`. The KV pool has room for
  more (1 GiB is 32,768 tokens).
- **Prefill attention is latency-bound** at 17% occupancy (40.8 KiB of shared memory per block),
  tensor pipe 10% busy: S and P in registers and asynchronous K/V loads are the next kernel step.
- **No saturation test:** at the protocol's rates every server keeps up, so throughput is equal.
- **A lone prefill** (a pack of one) still takes the engine's path, without the copy stream or the
  GPU argmax (Day 53).
- **The release smoke check** of identical requests can split them across batches, whose numerics
  differ slightly (Day 59); it should compare against a batch of the same size.
- **Under WSL2 the host matters:** with 7.8 GiB of RAM, a vLLM server pushed the next servers into
  swap; the servers comparison now records swap per run (Day 64).

## Lessons

- A step-level win shrinks end to end: CUDA graphs save 2.3–4.5% of a decode step and 4% of the
  time per output token; the fused norm halves its kernels and changes nothing measurable.
- The scheduling of work (mixed steps, batching) moved latency far more than any single kernel:
  mixed steps alone halve the TTFT tail on long prompts.
- Bit-exact optimizations make A/B tests cheap to trust: when the output cannot change, only the
  time is being compared.
- Measure the machine too: clocks, power caps, swap. A comparison run on a host that is swapping
  measures the host.
