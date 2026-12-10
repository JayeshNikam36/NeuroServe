# NeuroServe against its earlier versions and vLLM (Day 64)

What the work since v0.1 changed end to end, one optimization at a time, and where NeuroServe
stands against vLLM on the same laptop GPU (RTX 4050 Laptop, 6 GB), the same weights and the same
requests.

## The servers

| server | what it is |
| --- | --- |
| `v0.1.0` | end of Phase 2: the scheduler and streaming server, before the KV-cache work |
| `v0.1.5-kv` | end of Phase 3: paged KV cache with prefix caching, before the GPU optimizations |
| `main` | today, every Phase 4 optimization at its default (the reference) |
| `main-no-cuda-graphs` | today with CUDA Graph decode off (Days 56-57) |
| `main-no-mixed-steps` | today with mixed prefill + decode steps off (Day 53) |
| `main-chunked-256` | today with chunked prefill on, 256 tokens at a time (Day 52; off by default) |
| `vllm-matched` | vLLM 0.32.0 with NeuroServe's limits: 8 sequences, 512 tokens per step, 1 GiB of KV cache, 1,024-token context, prefix caching off |
| `vllm-defaults` | vLLM 0.32.0 as it ships (its own batch size, KV cache from 78% of the GPU, prefix caching on), 1,024-token context |

Every NeuroServe server runs its own tree's `configs/dev.yaml`: the KV cache fixed at 2,048 pages
(1 GiB), 8 sequences, 512 tokens per step, FCFS, prefix caching off. The optimizations with no
switch are measured by their own day's A/B instead: the tiled prefill attention kernel (Days
48-50), batched prefill (Day 51), the copy stream (Day 61), the fused residual + RMSNorm (Day 62).

Both vLLM servers run with `--gpu-memory-utilization 0.78`: vLLM refuses to start when that share
of the GPU (0.92 by default) is not free, and under Windows about 1 GiB of the 6 GiB is taken
(4.95 GiB free). For `vllm-matched` it is only that check, since its KV cache is fixed at 1 GiB.

vLLM serves the same FP16 weights: `scripts/export_safetensors.py` copies the engine's
`weights.bin` byte for byte into a `model.safetensors` beside the Instruct model's config and
tokenizer, and vLLM runs it with `--dtype float16`.

## Protocol

`python/neuroserve/bench/systems.py` with `benchmarks/systems/day64.yaml`, from the WSL host:

- One server at a time on the GPU. For every round, each server is started, warmed up (16
  requests, discarded), runs every profile with the round's seed, and is stopped. The server
  order follows a balanced (Williams) design across rounds; 3 rounds.
- The same seeded schedules for every server (`workload.py`: Poisson arrivals, prompts, lengths),
  sent by the same open-loop client (`loadgen.py`). Every request asks for exactly `max_tokens`
  tokens (`ignore_eos`), so every server generates the same number of tokens; a request that
  comes back with another number is counted. NeuroServe decodes greedily; vLLM's requests add
  `temperature: 0` so it does the same (with the OpenAI default of 1 it would sample), and run
  with `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer's sampler compiles CUDA on first use, which
  needs a CUDA toolkit WSL does not have).
- Everything is measured on the client, so every server is measured the same way: TTFT (sent ->
  first text), TPOT ((e2e - TTFT) / (output tokens - 1), per request), e2e, output tokens/s.
  NeuroServe's own server-side timings are not used here, since vLLM does not report them.
- GPU clocks, temperature and power are sampled through NVML during every run, and the host's
  swap activity (pages swapped in and out, from /proc/vmstat): WSL has 7.8 GiB of RAM, vLLM takes
  several GB of it, and a first attempt showed servers started after a vLLM server crawling while
  the host paged memory back in (the client saw time to first token seconds above the server's
  own). Between servers the runner kills whatever is left of the last one's process group and
  waits for the GPU's memory to be free. A run still going 10 minutes after its last request is
  due is cut off (`run_timeout`); `--resume` keeps the runs already saved.
- Profiles: `short` (chat questions, 64 output tokens, 4 requests/s), `mixed` (32-480-token
  prompts, 32-384 output tokens, 2 requests/s), `long_prompt` (3 in 10 prompts of 480 tokens, 128
  output tokens, 3 requests/s).

## Reproducing

```
# the two tags, as worktrees beside the repository, built in the dev container
git worktree add ../NeuroServe-v0.1.0 v0.1.0
git worktree add ../NeuroServe-v0.1.5-kv v0.1.5-kv
for t in v0.1.0 v0.1.5-kv; do
  (cd ../NeuroServe-$t && git submodule update --init --recursive &&
   bash scripts/dev.sh bash scripts/build.sh dev-cuda)
done
# vLLM 0.32.0 in its own venv, and the engine's weights as a Hugging Face checkpoint
uv venv ~/venvs/vllm-0.32 --python 3.12
uv pip install --python ~/venvs/vllm-0.32/bin/python "vllm==0.32.0" --torch-backend=auto
python3 scripts/export_safetensors.py ~/models/llama-3.2-1b-instruct-fp16 \
    ~/models/llama-3.2-1b-instruct ~/models/llama-3.2-1b-instruct-fp16-hf
# the comparison (about 75 minutes; nothing else on the GPU, as little else in RAM as possible)
uv run --no-project --python 3.12 --with httpx --with nvidia-ml-py --with pyyaml \
    python python/neuroserve/bench/systems.py --plan benchmarks/systems/day64.yaml \
    --out-dir benchmarks/results/raw/systems-day64
```

`--only main,vllm-matched --rounds 1 --requests 20` runs a quick smoke test of two servers;
`--rerender DIR` rebuilds a report from its saved runs.

## Results

Full tables: `benchmarks/results/day64-systems.md` (3 rounds, 72 runs, every request succeeded with
exactly its max_tokens tokens; the SM clock held at 2,640-2,655 MHz; at most 86 MiB paged back from
swap in any run). Medians over rounds; "vs main" is the median of the per-round ratios.

### What each step changed

| change | TPOT (time per output token) | TTFT P95 | e2e P95 |
| --- | --- | --- | --- |
| v0.1.0 -> v0.1.5-kv (Phase 3: paged KV cache, prefix caching off here) | about the same (16.4-18.4 ms) | worse on `short` (320 -> 518 ms), the same on `mixed` and `long_prompt` | about the same, slightly worse on `short` |
| v0.1.5-kv -> main (Phase 4, everything) | **11-15% faster** (16.5-18.4 -> 14.7-15.7 ms) | **53-65% lower** (518 -> 181, 965 -> 417, 1,708 -> 796 ms) | **12-35% lower** |
| mixed steps (Day 53), measured by switching them off | 5-11% faster | the largest single win: 2x on `long_prompt` (1,604 -> 796 ms; P50 444 -> 111 ms), 63% on `mixed` | 10-28% lower |
| CUDA Graph decode (Days 56-57), switched off | 4% faster on every profile | 4-11% lower | 4-5% lower |
| chunked prefill at 256 (Day 52), switched on | no change | no clear change (-7% on `mixed`, -1% on `long_prompt`, noise on `short`) | no change |

The optimizations with no switch were measured by their own day's A/B and are inside the Phase 4
row: the tiled prefill attention kernel (Days 48-50), batched prefill (Day 51), the copy stream
(Day 61), the fused residual + RMSNorm (Day 62, no measurable end-to-end change).

**Throughput (output tokens/s) is the same for every server, within 1%.** At these arrival rates
every server keeps up with the load, so tokens/s only says that none fell behind; the differences
are in latency. A saturation test (arrival rates past what the servers sustain) is what would
separate them on throughput; it is not part of this protocol.

### Against vLLM 0.32.0

| | TPOT vs main | TTFT P95 vs main | e2e P95 vs main |
| --- | --- | --- | --- |
| `vllm-matched` (NeuroServe's limits) | **4-5% faster** | worse: +128% `short`, +33% `mixed`, +9% `long_prompt` | +15% `short`, -1 to -2% otherwise |
| `vllm-defaults` (its own batch size and KV cache) | **4-5% faster** | better on `mixed` (-33%) and `long_prompt` (-29%), worse on `short` (+116%) | -4% `mixed`, -14% `long_prompt`, +25% `short` |

- **Per token, vLLM is 4-5% faster** than NeuroServe at every load (14.1-14.9 against 14.7-15.7 ms).
  Day 63 found NeuroServe's decode attention at 88-93% of the GPU's DRAM bandwidth, so the gap is
  outside attention: the GEMMs, the remaining unfused element-wise kernels, or the host work per
  step (vLLM compiles the model with torch.compile and captures full graphs).
- **With the same limits, NeuroServe gets the first token out sooner.** At NeuroServe's batch of 8
  and 512 tokens per step, vLLM's TTFT tail is longer on every profile.
- **At its own defaults, vLLM's tail is better under the heavier loads.** It is not capped at 8
  sequences, so a burst of long prompts does not queue; NeuroServe's `dev.yaml` caps the batch at
  8, and that cap, not a slower step, is what its `mixed` and `long_prompt` tails are. Raising
  `max_batch` (the KV cache has room: 1 GiB is 32,768 tokens) is the experiment this suggests.
- **Startup:** NeuroServe answers in 5-6 s; vLLM in 32-46 s (torch.compile and graph capture).

### Losses, recorded

- Phase 3 made the `short` TTFT tail worse (320 -> 518 ms at P95) with prefix caching off; Phase 4
  more than recovered it.
- vLLM decodes 4-5% faster per token than NeuroServe.
- vLLM at its defaults beats NeuroServe's TTFT tail on `mixed` and `long_prompt`, because of
  NeuroServe's batch cap of 8.
- Chunked prefill at 256 tokens brings nothing measurable at these loads; it stays off by default.
- A first attempt was invalid: with Docker's other stacks running, WSL (7.8 GiB) swapped after
  each vLLM server, and the NeuroServe servers started next crawled (one stalled for hours). The
  runner now records swap per run, stops servers completely and times runs out; the results above
  are from the rerun with those stacks stopped.
