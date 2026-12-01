# GPU memory: pools and owners (Day 58)

Every byte NeuroServe knows of on the GPU has an owner: **weights**, **workspace**, **kv** or
**other**. `GET /v1/runtime/state` reports them under `gpu_memory` (MiB), `Engine.memory()` in
bytes, and `CudaLlmEngineBackend::memory_report()` in C++.

## Two ways memory is counted

- **Through the pool.** Everything NeuroServe allocates itself goes through
  `GpuMemoryManager::allocate(owner, bytes, label)` (`runtime/backend/include/neuroserve/backend/gpu_memory.hpp`):
  a stream-ordered memory pool (`cudaMemPoolCreate`, `cudaMallocFromPoolAsync` / `cudaFreeAsync`
  on the legacy default stream) with a **release threshold** (`CudaLlmEngineConfig::memory_release_threshold_bytes`,
  64 MiB): freed memory up to the threshold stays in the pool for the next allocation, the rest
  goes back to the driver at the next synchronization. A device without memory pools falls back
  to `cudaMalloc` (`pool.supported` false).
- **Recorded from the engine.** cuda-llm-engine allocates its weights, KV pool, activations and
  decode batch state inside its own calls, with `cudaMalloc`. Routing those through the pool would
  mean changing the engine, which stays at v1.0.2; the backend records them with
  `record_external(owner, bytes, label)` instead, sized from the shapes (exact) or, where the
  engine's buffers are not all known, from the device's free memory before and after the call
  (measured).

| owner | through the pool (NeuroServe) | recorded (cuda-llm-engine) |
| --- | --- | --- |
| weights | | the model's FP16 weights (exact, from the shapes; the output head is tied to the embedding) |
| workspace | batched-prefill scratch; CUDA Graph decode buffers and their cuBLAS workspace | load_model's activations, scratch and cuBLAS handle (measured); the decode batch state (exact) |
| kv | **each sequence's block table** | the KV pool: K and V of every layer, `num_pages + 1` pages (exact; the extra page is the pad page of CUDA Graph decode) |
| other | | |

`items` lists what each owner's bytes are made of, by label.

## Block tables from the pool

The engine's `new_sequence()` called `cudaMalloc` for every request's block table, and
`free_sequence()` called `cudaFree` when it finished. `cudaFree` can wait for the device. The
backend now builds and frees sequences itself the same way (`engine/paged.cu` does nothing else
in them), with the block table from the pool: an allocation per request is a pool lookup, and
freeing returns it to the pool in stream order without waiting.

## What the report says

- `owners`: per owner, the live bytes, how many came through the pool and how many were recorded,
  the peak, and the live allocations.
- `pool`: the release threshold, what the pool holds from the driver now (`reserved`: in use plus
  kept for reuse), what is in use, and the peak.
- `device`: total and used memory (`cudaMemGetInfo`: every process), and **unattributed**: used
  memory that is neither recorded nor in the pool. That is the CUDA context, cuBLAS's own
  allocations, allocations the measured part missed, and other processes on the GPU.

## Measured (Day 58)

The GPU test's report (RTX 4050 Laptop, 6,140 MiB; Llama 3.2 1B FP16, 512 KV pages, max batch 8):

| | MiB |
| --- | --- |
| weights | 2,357 (1.24 billion FP16 parameters) |
| kv | 256 (513 pages of 16 tokens x 32 KiB) |
| workspace | 52.9, of which 2.0 through the pool |
| other | 0 |
| pool reserved | 32 (threshold 64): the pool takes memory from the driver in large blocks |
| device used | 3,830 |
| **unattributed** | **1,133** |

More than a gigabyte of the device's used memory is nobody's in the ledger: the CUDA context,
the cuBLAS and kernel libraries loaded on the device, and whatever other processes (on Windows,
the display) hold. That is the figure a VRAM budget (Day 59) has to leave as headroom rather than
assume; it is measured here, not estimated.

## The VRAM budget (Day 59)

At startup the backend loads everything else first (the model, the decode batch state, the
batched-prefill scratch), then measures the free memory and sizes the KV pool from it:

    pages = (free memory before the pool - headroom - rounding) / page bytes - 1     (the pad page)

where `rounding` is 2 MiB for each of the pool's 32 allocations (K and V of 16 layers): the driver
rounds each `cudaMalloc` up to 2 MiB, and without the allowance 57 MiB less than the headroom was
left (measured on Day 59).

- **`engine.num_pages: auto`** (the server's default; `num_pages=0` in `Engine` and
  `CudaLlmEngineConfig`) uses that. A number keeps a fixed pool, as `configs/dev.yaml` does so
  benchmarks compare from day to day; for the same reason the A/B and stress benchmarks scale from
  a fixed 2,048-page pool when their base config leaves `auto` (`prefix_ab.base_pool_pages`).
- **`engine.vram_headroom_mib`** (default 512) is left free on purpose: the CUDA Graph buffers and
  cuBLAS workspace made on the first decode (about 10 MiB), cuBLAS's other lazy allocations, the
  memory pool's growth, and other processes on the GPU. It is checked in both modes: a fixed pool
  that would not leave it is refused before the engine is called, and so is an automatic pool that
  could not hold one full sequence (`max_pages_per_sequence` pages).
- **What startup measured and chose** is `vram_budget` in `GET /v1/runtime/state` (MiB),
  `Engine.vram_budget()` (bytes, and the table), `CudaLlmEngineBackend::vram_budget()`; the server
  logs it as a table. Measured on the RTX 4050 Laptop GPU (6 GB), Llama 3.2 1B FP16:

      VRAM budget (KV pool sized from the free memory)
        device total                   6140 MiB
        free at start                  5073 MiB
        weights                        2357 MiB
        model and engine workspace     85 MiB
        free before the KV pool        2631 MiB
        headroom                       512 MiB
        KV pool                        2055 MiB (4109 pages of 16 tokens = 65744 tokens)
        free after the KV pool         519 MiB

  `auto` gives this GPU 4,109 pages, twice `configs/dev.yaml`'s fixed 2,048, and leaves the
  headroom free (519 MiB). "Free at start" is already 1,067 MiB under the device total: the CUDA
  context and other processes, before the model.

The headroom matters because the device's used memory includes more than a gigabyte that is
nobody's in the ledger (Day 58): it is already gone when the free memory is measured, so the
headroom only has to cover what is allocated after startup.

## Allocation latency, measured (Day 60)

`ns_alloc_bench` (benchmarks/alloc) times every allocation and free on the host, through
`cudaMalloc`/`cudaFree`, a raw pool, and `GpuMemoryManager` (keeping 64 MiB, or nothing), in three
workloads (block tables: 256 B, 32 live; scratch: 64 KiB-4 MiB, 4 live; large: 64 MiB, 1 live),
with the GPU idle and busy (a ~100 us kernel on another stream before each operation); 3 measured
rounds after 1 discarded, path order rotating, samples pooled. RTX 4050 Laptop GPU. Full report:
[benchmarks/results/day60-alloc-latency.md](../benchmarks/results/day60-alloc-latency.md).

| workload, GPU | cudaMalloc / cudaFree P50 (P99) | GpuMemoryManager P50 (P99) |
| --- | --- | --- |
| block table, idle: alloc / free | 1.59 (3.27) / 1.27 (2.57) us | **0.32 (0.50) / 0.43 (0.65) us** |
| block table, busy: alloc / free | 2.63 (15.5) / **97.5 (181)** us | **0.63 (4.37) / 0.95 (8.76) us** |
| scratch, idle: alloc / free | 3.71 (400) / 2.96 (246) us | 0.45 (1.50) / 0.42 (0.95) us |
| scratch, busy: alloc / free | 5.07 (494) / 119 (440) us | 0.94 (7.80) / 0.97 (12.8) us |
| 64 MiB, idle: alloc / free | 326 (5,107) / 1,757 (2,736) us | 0.32 (0.56) / 0.46 (0.69) us |
| 64 MiB, busy: alloc / free | 310 (1,956) / 1,978 (2,430) us | 0.55 (5.73) / 0.82 (27.1) us |

- **`cudaFree` waits for the GPU.** With a kernel running on another stream, freeing a 256-byte
  block table takes 97.5 us at the median, the rest of that kernel; the pool's `cudaFreeAsync`
  returns in under 1 us. That is the cost Day 58 removed from every request's completion; it
  grows with whatever is running when the request finishes.
- **The pool is 4-5x faster even on an idle GPU** for block tables (0.32 against 1.59 us to
  allocate), and its tail is flat: P99.9 under 1.4 us idle, where `cudaMalloc`/`cudaFree` reach
  7-12 us, and milliseconds for scratch and large buffers (`cudaFree` of 64 MiB: 1.8 ms at the
  median, idle).
- **The ledger costs about 0.05-0.1 us** per call (the manager against the raw pool).
- **The release threshold made no measurable difference here**: with 0 kept, the pool still served
  64 MiB in 0.26 us after every synchronization, so the driver did not return the memory between
  these operations. The 64 MiB default stays; the benchmark cannot tell it apart from 0.
- **Not the explanation of the 18-20 ms host steps of Day 54:** the worst `cudaFree` seen is 2.9 ms.

## Tests

`tests/unit/test_memory_ledger.cpp` (the counting, on the CPU: owners, sources, items by label,
peaks, a release that matches no record, many threads); on the stand-in engine, every owner is
recorded, block tables come from the pool and go back, the CUDA Graph buffers are workspace from
the pool; on the GPU (`CudaLlmEngineBackendTest`), the weights recorded match `weights.bin`, the
KV pool its exact size, 8 sequences' block tables come from the pool and return, and a manager on
its own counts, frees and refuses a pointer it did not allocate.
