# Fused residual + RMSNorm, A/B (Day 62, docs/fused-norm.md): the kernels against the engine's two,
# and end to end (graph decode, batched prefill) with fused_norm off and on.
#   ./build/dev-cuda/benchmarks/fused_norm/ns_fused_norm_bench --out benchmarks/results/day62-fused-norm.md
add_executable(ns_fused_norm_bench fused_norm_bench.cu)
target_link_libraries(ns_fused_norm_bench PRIVATE neuroserve::kernels neuroserve::backend cuda_engine::core CUDA::nvml)
