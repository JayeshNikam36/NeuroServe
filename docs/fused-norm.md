# Fused residual + RMSNorm (Day 62)

Each of Llama's 16 layers ends its attention and its MLP the same way: add the block's output
to the residual stream, then normalise the stream for what comes next. cuda-llm-engine runs
that as two kernels:

```
residual_add(x, proj, x)       read x, read proj, write x
rmsnorm(x, w, norm)            read x (sum of squares), read x and w again, write norm
```

so the residual stream is read twice after it is written. `neuroserve::kernels::residual_rmsnorm`
does both in one pass: each thread adds its part of the row, writes it back, keeps it in
registers for the sum of squares and the normalisation, and writes the normalised row. Per
layer that is two fused kernels instead of four:

| in a layer | engine | fused |
| --- | --- | --- |
| before attention | `rmsnorm(x, attn_norm)` | already done by the previous layer's last kernel (layer 0: unchanged) |
| after attention | `residual_add` + `rmsnorm(x, mlp_norm)` | `residual_rmsnorm(x, proj, mlp_norm)` |
| after the MLP | `residual_add` | `residual_rmsnorm(x, proj, next layer's attn_norm)` |

The last layer's MLP residual is fused with the final norm in a graph decode step, which
normalises every row; in a prefill or mixed pass it stays a plain residual add, because only each
sequence's last row is normalised. A forward pass launches 33 norm and residual kernels instead of
64 (65 with the decode's final norm).

## Bit for bit, not within a tolerance

The kernel reproduces the engine's arithmetic exactly (`runtime/kernels/src/residual_rmsnorm.cu`):

- the add in FP32, rounded once to FP16, as `residual_add`;
- the sum of squares over the **rounded** values in FP32, with the engine's block of 256 threads,
  each thread taking vectors t, t + 256, ... of 8 halves, the same expression
  (`ss += x*x + y*y`, so the compiler contracts it the same way), the same warp shuffle and
  shared-memory reduction, and `rsqrtf(sum / hidden + eps)`;
- the normalisation rounded to FP16 before the weight multiply, as Hugging Face does.

So the switch changes no output. `ns_cuda_tests` (`ResidualRmsnorm.*`) compares it with the
engine's two kernels, both the new residual stream and the normalised rows, bit for bit: hidden
2048 at 1-512 rows, hidden sizes from 8 to 8,192 (fewer vectors than threads, one, one and a bit,
four), magnitudes from 1e-3 to 300, overflow to infinity and NaN. The kernel takes hidden sizes
that are a multiple of 8 up to 8,192 (each thread holds at most 4 vectors); the backend falls back
to the engine's kernels for any other.

## Where it runs

NeuroServe's own forward passes: batched and mixed prefill (`model_mixed_batch`), prefill from a
cached offset (`model_prefill_from`, chunked prefill), and the CUDA Graph decode step
(`DecodeGraphs`). The engine's own calls (a lone fresh prefill, eager decode) are unchanged: the
engine is not modified.

`CudaLlmEngineConfig::fused_norm` (on by default) and `CudaLlmEngineBackend::set_fused_norm()`
switch it; switching drops the captured decode graphs, which are captured again on their next use.
`CudaPrefixCacheTest.FusedNormMatchesTheEngineKernelsInEveryPath` runs packed and mixed passes,
chunked prefill and graph decode with it off and on: both equal Hugging Face.

## A/B

`ns_fused_norm_bench` (`benchmarks/fused_norm`) times the kernels alone (hidden 2048, 1 to 1,024
rows) and end to end (graph decode steps at batch 1, 8 and 16; a batched prefill of 4 x 512
tokens), interleaved rounds, paired per round. Results:
`benchmarks/results/day62-fused-norm.md` (RTX 4050 Laptop, 5 measured rounds; the clock was capped
in 19 of 50 samples).

**The kernel: about 2x.** One fused call takes 5.8-18.5 us against the engine's two at 11.7-38.9
us, 47-65% less at every row count from 1 to 1,024, faster in every round. The time hardly moves
from 1 to 512 rows (6-11 us fused) while the bytes grow 400 times: at these sizes the buffers sit
in L2 and the cost is a kernel's fixed latency, not bandwidth. Halving the kernels is what halves
the time; the third fewer bytes matter only at the largest pack.

**End to end: no measurable change.**

| case | unfused | fused | change | fused faster |
| --- | --- | --- | --- | --- |
| graph decode step, batch 1 | 14.16 ms | 14.32 ms | +1.3% | 1/5 |
| graph decode step, batch 8 | 15.06 ms | 15.04 ms | -0.1% | 4/5 |
| graph decode step, batch 16 | 16.07 ms | 16.04 ms | -0.2% | 3/5 |
| batched prefill, 4 x 512 tokens | 189.52 ms | 188.97 ms | -0.2% | 4/5 |

All four are within the noise of a capped laptop GPU (batch 1 is the only one that goes the other
way, in 4 of 5 rounds by under 0.2 ms). The arithmetic says why: 31-32 fewer kernels at a few
microseconds each is about 0.2-0.4 ms of GPU time per pass, against 14-16 ms decode steps (whose
launches the CUDA Graph already removed, Day 57) and a 190 ms prefill dominated by the GEMMs. The
norms were never the bottleneck.

It stays on by default: the output is the same bit for bit, it costs nothing measurable, it is two
kernels fewer per layer in every trace, and it removes one full read of the residual stream, which
would count on a GPU or model where these kernels are bandwidth-bound (a larger hidden size, rows
that no longer fit in L2). Larger end-to-end wins are in the GEMMs and attention; Day 63 profiles
those kernels with Nsight Compute.
