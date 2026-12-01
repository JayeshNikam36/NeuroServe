# GPU allocation latency (Day 60, docs/gpu-memory.md): pool against cudaMalloc/cudaFree, realistic
# sizes and lifetimes, GPU idle and busy, latency distributions.
#   ./build/dev-cuda/benchmarks/alloc/ns_alloc_bench --out benchmarks/results/day60-alloc-latency.md
add_executable(ns_alloc_bench alloc_bench.cu)
target_link_libraries(ns_alloc_bench PRIVATE neuroserve::backend CUDA::cudart)
