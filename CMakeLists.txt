cmake_minimum_required(VERSION 3.28)

project(NeuroServe
    VERSION 0.2.0
    DESCRIPTION "GPU-aware LLM inference runtime"
    LANGUAGES CXX)

# ---- Options -------------------------------------------------------------
option(NS_ENABLE_CUDA         "Build CUDA components and GPU tests"            ON)
option(NS_BUILD_TESTS         "Build unit tests"                               ON)
option(NS_BUILD_PYTHON        "Build the Python extension module (needs CUDA)" OFF)
option(NS_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors"              OFF)
option(NS_CHECK_INVARIANTS    "Check KV invariants after every engine step by default (off for release builds)" ON)

# ---- Language standards --------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # lets VS Code IntelliSense see real flags

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# ---- CUDA ------------------------------------------------------------------
if(NS_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 89)  # Ada Lovelace (RTX 4050 Laptop)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
endif()

# ---- Python ----------------------------------------------------------------
if(NS_BUILD_PYTHON)
    if(NOT NS_ENABLE_CUDA)
        message(FATAL_ERROR "NS_BUILD_PYTHON requires NS_ENABLE_CUDA=ON")
    endif()
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
endif()

# ---- Shared warning settings --------------------------------------------
add_library(ns_warnings INTERFACE)
target_compile_options(ns_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow>)
if(NS_WARNINGS_AS_ERRORS)
    target_compile_options(ns_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
endif()

# ---- Sanitizers (CPU-only presets) ------------------------------------------
# Applies to every C++ target defined below, GoogleTest included, so the whole test binary is instrumented.
set(NS_SANITIZER "" CACHE STRING "Sanitizer for all C++ code: thread, address, or empty for none")
if(NS_SANITIZER)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=${NS_SANITIZER}>
                        $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
    add_link_options(-fsanitize=${NS_SANITIZER})
endif()

# ---- Components ------------------------------------------------------------
add_subdirectory(runtime)

if(NS_ENABLE_CUDA)
    # Execution engine (git submodule). EXCLUDE_FROM_ALL: build only what NeuroServe links.
    # SYSTEM: its headers don't trigger NeuroServe's strict warnings.
    add_subdirectory(third_party/cuda-llm-engine EXCLUDE_FROM_ALL SYSTEM)

    add_subdirectory(cuda)
    add_subdirectory(tools)
    add_subdirectory(benchmarks/block_size)
    add_subdirectory(benchmarks/attention)
    add_subdirectory(benchmarks/decode_graph)
    add_subdirectory(benchmarks/alloc)
    add_subdirectory(benchmarks/fused_norm)
    add_subdirectory(benchmarks/telemetry)

    if(NS_BUILD_PYTHON)
        add_subdirectory(bindings)
    endif()
endif()

if(NS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(STATUS "NeuroServe ${PROJECT_VERSION} | build=${CMAKE_BUILD_TYPE} | CUDA=${NS_ENABLE_CUDA} | Python=${NS_BUILD_PYTHON} | sanitizer=${NS_SANITIZER} | archs=${CMAKE_CUDA_ARCHITECTURES}")