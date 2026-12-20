# Telemetry on against off (Day 66, docs/telemetry.md): the cost of one emit(), and throughput at
# saturation through the engine loop on the CUDA backend, interleaved.
#   ./build/dev-cuda/benchmarks/telemetry/ns_telemetry_bench --out benchmarks/results/day66-telemetry.md
add_executable(ns_telemetry_bench telemetry_bench.cpp)
target_link_libraries(ns_telemetry_bench PRIVATE neuroserve::backend neuroserve::core CUDA::nvml)
