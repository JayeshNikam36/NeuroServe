# Prefill attention kernels (Day 48 on, docs/prefill-attention.md): time per layer with CUDA events.
#   ./build/dev-cuda/benchmarks/attention/ns_attention_bench --out benchmarks/results/day49-attention-tiled.md
add_executable(ns_attention_bench attention_bench.cu)
target_include_directories(ns_attention_bench PRIVATE ${PROJECT_SOURCE_DIR}/runtime/backend/src)
target_link_libraries(ns_attention_bench PRIVATE neuroserve::kernels neuroserve::backend cuda_engine::core)

# Prefill attention kernel by length and batch (Day 50): L2 flushed, clocks logged through NVML.
#   ./build/dev-cuda/benchmarks/attention/ns_prefill_kernel_bench --out benchmarks/results/day50-prefill-kernel.md
add_executable(ns_prefill_kernel_bench prefill_kernel_bench.cu)
target_include_directories(ns_prefill_kernel_bench PRIVATE ${PROJECT_SOURCE_DIR}/runtime/backend/src)
target_link_libraries(ns_prefill_kernel_bench PRIVATE neuroserve::kernels neuroserve::backend cuda_engine::core CUDA::nvml)

# The attention kernels under Nsight Compute (Day 63, docs/profiles/README.md): one launch per case.
#   bash scripts/dev.sh bash scripts/ncu_profile.sh
add_executable(ns_kernel_profile kernel_profile.cu)
target_link_libraries(ns_kernel_profile PRIVATE neuroserve::kernels cuda_engine::core)
