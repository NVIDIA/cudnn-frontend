# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.18)

find_package(Catch2 QUIET)

if(NOT Catch2_FOUND)
    Include(FetchContent)

    # Fetch and build catch2
    FetchContent_Declare(
      Catch2
      URL https://codeload.github.com/catchorg/Catch2/tar.gz/refs/tags/v3.3.2
      URL_HASH SHA256=8361907f4d9bff3ae7c1edb027f813659f793053c99b67837a0c0375f065bae2
    )
    FetchContent_MakeAvailable(Catch2)
endif()

# Find cudnn
include(${PROJECT_SOURCE_DIR}/cmake/cuDNN.cmake)

add_executable(
    tests

    custom_reduction.cpp
    custom_reduction_backend.cpp
    custom_reduction_boundary.cpp
    custom_reduction_xla_hlo.cpp
    pointwise_tests.cpp
    plans.cpp
    serialize.cpp
    validate.cpp
    sdpa_alignment.cpp
    version.cpp
    numerical_notes.cpp
    tensor.cpp
    autotune.cpp
    autotune_workspace.cpp
    get_engine_and_knobs.cpp
    kernel_cache.cpp
    plan_selection.cpp
    legacy_slice.cpp
    cuda_graph_lifetime.cpp
    shared_memory_limit.cpp
    disable_cooperative.cpp
)

if (MSVC)
    target_compile_options(
        tests PRIVATE
        /W4 /WX # warning level 3 and all warnings as errors
        /wd4100 # allow unused parameters
        /wd4458 # local hides class member (currently a problem for all inline setters)
        /wd4505 # unreferenced function with internal linkage has been removed
        /wd4101 /wd4189 # unreferenced local
        /bigobj # increase number of sections in .Obj file
    )
else()
    target_compile_options(
        tests PRIVATE
        -Wall
        -Wextra
        -Werror
        -Wno-unused-function
    )
endif()

target_link_libraries(
    tests
    cudnn_frontend
    _cudnn_frontend_pch
    Catch2::Catch2WithMain

    CUDNN::cudnn

    CUDA::cublasLt
    CUDA::cudart
    CUDA::nvrtc
)

# cuDNN dlopen's its libraries
# Add all libraries in link line as NEEDED
set_target_properties(
    tests
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
)
