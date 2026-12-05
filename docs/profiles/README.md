# Nsight Compute: the attention kernels (Day 63)

Reports of the two attention kernels a step spends its attention time in, at Llama 3.2 1B's
shapes (32 query heads, 8 KV heads, head dimension 64, 16-token pages):

- **Decode:** cuda-llm-engine's `attention_decode_fast`, what every decode step runs (graph or
  eager): split-K over the keys, as many splits as `choose_num_splits` picks, then a combine.
- **Prefill:** NeuroServe's `attention_prefill_varlen_tiled` at 64 x 32 (Day 49-50), what batched
  and mixed prefill run: one block per (64-token tile, query head), tensor cores for Q K^T and P V.

| case | what |
| --- | --- |
| `decode-b1-c512` | 1 sequence, 512 keys |
| `decode-b16-c512` | 16 sequences, 512 keys each |
| `decode-b16-c2048` | 16 sequences, 2,048 keys each |
| `prefill-b1-t512` | 1 fresh prompt of 512 tokens |
| `prefill-b8-t512` | 8 prompts of 512 tokens in one launch |
| `prefill-b1-t2048` | 1 prompt of 2,048 tokens |

## Reproducing

```
bash scripts/dev.sh bash scripts/ncu_profile.sh
```

`ns_kernel_profile` (`benchmarks/attention/kernel_profile.cu`) launches one case's kernel once with
random data, the pages a shuffled permutation of the pool (scattered, as in a cache that has
served many requests); `ncu --set full` profiles that launch. Per case, this directory keeps the
report (`<case>.ncu-rep`, opens in the Nsight Compute GUI) and its details page as text
(`<case>.txt`); `summary.md` is one table across them (`scripts/ncu_summary.py`).

Two things to know when reading them:

- **ncu locks the SM clock at base** (about 1.4 GHz on the RTX 4050 Laptop against 2.6 GHz in
  normal runs) and flushes the caches before each kernel, so the counters repeat from run to run
  but durations are longer than in a real step. The percentages of peak are what tell the limiter.
- **The counters must be allowed.** On Windows (and so WSL2 and the dev container) that is NVIDIA
  Control Panel -> Desktop -> Enable Developer Settings, then Developer -> Manage GPU Performance
  Counters -> "Allow access to the GPU performance counters to all users". Without it ncu stops
  with `ERR_NVGPUCTRPERM`; adding `SYS_ADMIN` to the container does not help.

## What limits each kernel

Measured on the RTX 4050 Laptop (20 SMs, 192 GB/s of GDDR6; `summary.md` has every number).

| kernel | case | time at base clock | DRAM | SM | tensor pipe | occupancy (theoretical / achieved) | largest stall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| decode split | 1 seq x 512 keys | 12.8 us | 52% | 27% | - | 33% / 23% | long scoreboard 60% |
| decode split | 16 x 512 | 101 us | 88% (169 GB/s) | 34% | - | 33% / 28% | long scoreboard 77% |
| decode split | 16 x 2,048 | 378 us | **93% (179 GB/s)** | 34% | - | 33% / 29% | long scoreboard 79% |
| decode merge | 16 x 512 | 4.4 us | 24% | 20% | - | 100% / 58% | long scoreboard 46%, constant cache miss 19% |
| prefill tiled | 1 x 512 | 360 us | 7% | 38% | 10% | 17% / 17% | wait 39%, short scoreboard 25% |
| prefill tiled | 8 x 512 | 2.79 ms | 8% | 39% | 10% | 17% / 17% | wait 40%, short scoreboard 26% |
| prefill tiled | 1 x 2,048 | 4.75 ms | 2% | 41% | 11% | 17% / 17% | wait 40%, short scoreboard 27% |

**Decode attention (`decode_split_kernel`): DRAM bandwidth.** At a real batch it moves the KV
cache at 88-93% of the GPU's peak DRAM bandwidth (179 of 192 GB/s at 16 x 2,048), with almost no
reuse (L2 hit rate 1%: every K and V byte is read once), and 77-79% of its warps' stall cycles are
long scoreboard, waiting on those loads. Its occupancy is low (119 registers per thread allow 4
blocks of 128 threads per SM, 33% of the warps), but that no longer matters when the bus is
saturated. The only lever left is fewer bytes: a smaller KV format (FP8 or INT8) or reading K/V
for several query heads at once (already done: one block serves the 4 query heads of a KV head).
At batch 1 it is latency-bound instead, at 52% of DRAM peak: 8 splits x 8 KV heads is 64 blocks
for 20 SMs, too few loads in flight to fill the bus; more splits for one sequence would help, at
12.8 us per layer (at base clock) there is little to win.

**Decode merge (`decode_merge_kernel`): launch and latency.** It combines the splits' partial
results in 3.5-4.4 us, reading a few KiB: too little work to load anything (DRAM 12-24%, SM 4-22%).
Its stalls are the first touches of a short kernel: long scoreboard on the partials and
constant-cache misses on its arguments (19-26%). At 16 layers that is about 64 us of a 14-16 ms
decode step; folding it into the split kernel (the last block of each head merging) would save
the launch, not bandwidth. With one split (16 x 2,048) it still runs, as a copy.

**Prefill attention (`attention_prefill_varlen_tiled_kernel`): latency at low occupancy, not
bandwidth or tensor cores.** DRAM is idle (2-8%: L2 serves 81-93% of K/V reads, since the 4 query
heads of a KV head and each next query tile re-read the same keys), the tensor pipe is busy 10% of
the time and the SM 38-41%, so neither memory nor math is the limit. Shared memory allows 2 blocks
of 4 warps per SM (17% occupancy, 8 warps), and those warps mostly wait on each other's results:
"wait" (fixed-latency dependencies, the WMMA and conversion chains) and short scoreboard (shared
memory reads: S and P go through shared memory between Q K^T, the softmax and P V) are 65% of the
stalls, with nothing else resident to hide them. The way forward is FlashAttention-2's: keep S and
P in registers (mma fragments) instead of a shared-memory round trip, which frees shared memory
for more blocks per SM and removes the short-scoreboard stalls, and load the next K/V tile
asynchronously (cp.async) while the current one is computed. It is the same at every shape (1 or
8 prompts, 512 or 2,048 tokens): the profile is the kernel's, not the workload's.

### What this changes in the plan

- Decode is at the hardware's bandwidth limit; further decode-attention work only pays with a
  smaller KV cache, not with a faster kernel.
- Prefill attention has room: about 10% tensor-core use and 17% occupancy. A register-resident
  softmax and asynchronous K/V loads are the next kernel step for it; how much a prefill step
  gains depends on attention's share of it next to the GEMMs (`ns_attention_bench`, Days 48-50).
