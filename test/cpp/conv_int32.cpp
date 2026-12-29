/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cuda_runtime_api.h>

#include <cudnn_frontend.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fe = cudnn_frontend;

namespace {

using Tensor = std::shared_ptr<fe::graph::Tensor_attributes>;

constexpr int64_t N = 2, C = 16, S = 8, K = 4, IMAGE = S * S * C;

struct Buffer {
    void *ptr = nullptr;
    explicit Buffer(size_t bytes) { REQUIRE(cudaMalloc(&ptr, bytes > 0 ? bytes : 1) == cudaSuccess); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(Buffer const &) = delete;
    Buffer &
    operator=(Buffer const &) = delete;
};

std::vector<int8_t>
small_integers(size_t count, unsigned seed) {
    std::vector<int8_t> values(count);
    for (auto &value : values) {
        seed  = seed * 1664525u + 1013904223u;
        value = static_cast<int8_t>(static_cast<int>((seed >> 8) % 9) - 4);
    }
    return values;
}

// An int8 NHWC input of N + 1 images, 3x3 filters, and the exact INT32 result of images [first, first + N).
struct Data {
    std::vector<int8_t> x = small_integers((N + 1) * IMAGE, 1), w = small_integers(K * 9 * C, 2);
    Buffer dx{x.size()}, dw{w.size()};
    cudnnHandle_t handle = nullptr;

    Data() {
        REQUIRE(cudaMemcpy(dx.ptr, x.data(), x.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(dw.ptr, w.data(), w.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS);
    }
    ~Data() { cudnnDestroy(handle); }

    std::vector<int32_t>
    reference(int64_t first, int32_t scale = 1) const {
        std::vector<int32_t> y(N * S * S * K);
        for (int64_t i = 0; i < N * S * S * K; ++i) {
            int64_t const k = i % K, col = i / K % S, row = i / (K * S) % S, n = i / (K * S * S);
            for (int64_t f = 0; f < 9 * C; ++f) {
                int64_t const c = f % C, r = row + f / (3 * C) - 1, q = col + f / C % 3 - 1;
                if (r < 0 || r >= S || q < 0 || q >= S) continue;
                y[i] += scale * x[(((first + n) * S + r) * S + q) * C + c] * w[k * 9 * C + f];
            }
        }
        return y;
    }
};

void
skip_without_gpu() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) SKIP("needs a CUDA GPU");
}

bool
compute_capability_8() {
    int major = 0;
    REQUIRE(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess);
    return major == 8;
}

void
skip_without_kernel_cache() {
#if (CUDNN_VERSION < 90500)
    SKIP("a kernel cache for an operation graph requires cuDNN >= 9.5 headers");
#else
    if (fe::detail::get_backend_version() < 90500) SKIP("a kernel cache for an operation graph requires cuDNN >= 9.5");
#endif
}

bool
native_slice() {
    return fe::detail::get_backend_version() >= 92200 && fe::detail::get_compiled_version() >= 92200;
}

Tensor
image(fe::graph::Graph &graph, int64_t batch) {
    return graph.tensor(
        fe::graph::Tensor_attributes().set_name("X").set_dim({batch, C, S, S}).set_stride({IMAGE, 1, S * C, C}));
}

// Y = conv(X, W), an INT32 output of the graph.
std::pair<Tensor, Tensor>
convolution(fe::graph::Graph &graph, Tensor X) {
    auto W = graph.tensor(
        fe::graph::Tensor_attributes().set_name("W").set_dim({K, C, 3, 3}).set_stride({9 * C, 1, 3 * C, C}));
    auto Y = graph.conv_fprop(
        X, W, fe::graph::Conv_fprop_attributes().set_padding({1, 1}).set_stride({1, 1}).set_dilation({1, 1}));
    Y->set_output(true).set_data_type(fe::DataType_t::INT32);
    return {W, Y};
}

void
set_types(fe::graph::Graph &graph) {
    graph.set_io_data_type(fe::DataType_t::INT8)
        .set_intermediate_data_type(fe::DataType_t::INT32)
        .set_compute_data_type(fe::DataType_t::INT32);
}

void
lower(fe::graph::Graph &graph, cudnnHandle_t handle) {
    auto status = graph.validate();
    if (status.is_good()) status = graph.build_operation_graph(handle);
    INFO(status.get_message());
    REQUIRE(status.is_good());
}

// Runs each queued plan that builds and compares its outputs exactly. Returns the number of plans that ran.
int
check_plans(fe::graph::Graph &graph,
            cudnnHandle_t handle,
            std::unordered_map<int64_t, void *> inputs,
            std::vector<std::pair<Tensor, std::vector<int32_t>>> const &expected) {
    int ran = 0;
    for (int64_t plan = 0; plan < graph.get_execution_plan_count(); ++plan) {
        if (graph.build_plan_at_index(plan).is_bad()) continue;
        std::string name;
        REQUIRE(graph.get_plan_name_at_index(plan, name).is_good());
        int64_t workspace_size = 0;
        REQUIRE(graph.get_workspace_size_plan_at_index(plan, workspace_size).is_good());
        Buffer workspace(workspace_size);
        std::vector<std::unique_ptr<Buffer>> results;
        for (auto const &[tensor, values] : expected) {
            results.push_back(std::make_unique<Buffer>(values.size() * sizeof(int32_t)));
            REQUIRE(cudaMemset(results.back()->ptr, 0x55, values.size() * sizeof(int32_t)) == cudaSuccess);
            inputs[tensor->get_uid()] = results.back()->ptr;
        }
        REQUIRE(graph.execute_plan_at_index(handle, inputs, workspace.ptr, plan).is_good());
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        for (size_t i = 0; i < expected.size(); ++i) {
            std::vector<int32_t> actual(expected[i].second.size());
            REQUIRE(
                cudaMemcpy(actual.data(), results[i]->ptr, actual.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) ==
                cudaSuccess);
            INFO("plan " << name << ", output " << i);
            CHECK(actual == expected[i].second);
        }
        ++ran;
    }
    return ran;
}

int
check_heuristics(fe::graph::Graph &graph,
                 cudnnHandle_t handle,
                 std::unordered_map<int64_t, void *> const &inputs,
                 std::vector<std::pair<Tensor, std::vector<int32_t>>> const &expected) {
    if (graph.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}).is_bad()) return 0;
    return check_plans(graph, handle, inputs, expected);
}

}  // namespace

TEST_CASE("int8 convolution with an INT32 output is exact on every plan", "[conv][int32]") {
    skip_without_gpu();
    Data data;
    fe::graph::Graph graph;
    set_types(graph);
    auto X      = image(graph, N);
    auto [W, Y] = convolution(graph, X);
    lower(graph, data.handle);
    std::unordered_map<int64_t, void *> const inputs{{X->get_uid(), data.dx.ptr}, {W->get_uid(), data.dw.ptr}};
    CHECK(check_heuristics(graph, data.handle, inputs, {{Y, data.reference(0)}}) > 0);
}

// Before cuDNN 9.22 a Slice is pointer arithmetic: the graph has two nodes, and cuDNN sees one convolution.
TEST_CASE("int8 convolution of a sliced batch with an INT32 output is exact on every plan", "[conv][int32][slice]") {
    skip_without_gpu();
    if (!native_slice() && fe::detail::get_compiled_version() >= 92200) {
        SKIP("headers of cuDNN 9.22 or later cannot lower a Slice for an older library");
    }
    Data data;
    fe::graph::Graph graph;
    set_types(graph);
    auto X_full = image(graph, N + 1);
    std::vector<std::pair<int64_t, int64_t>> const slices{{1, N + 1}, {0, C}, {0, S}, {0, S}};
    auto X = graph.slice(X_full, fe::graph::Slice_attributes().set_slices(slices));
    X->set_data_type(fe::DataType_t::INT8);
    auto [W, Y] = convolution(graph, X);
    lower(graph, data.handle);
    std::unordered_map<int64_t, void *> const inputs{{X_full->get_uid(), data.dx.ptr}, {W->get_uid(), data.dw.ptr}};
    int const ran = check_heuristics(graph, data.handle, inputs, {{Y, data.reference(1)}});
    if (ran == 0 && native_slice()) SKIP("no plan serves a native Slice in front of this convolution");
    CHECK(ran > 0);
}

TEST_CASE("Graph copies that share an INT32 convolution lower independently", "[conv][int32]") {
    skip_without_gpu();
    bool const lone_first = GENERATE(true, false);
    CAPTURE(lone_first);
    Data data;
    fe::graph::Graph lone;
    set_types(lone);
    auto X      = image(lone, N);
    auto [W, Y] = convolution(lone, X);

    fe::graph::Graph fused = lone;
    auto Z = fused.pointwise(Y, Y, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ADD));
    Z->set_output(true).set_data_type(fe::DataType_t::INT32);

    lower(lone_first ? lone : fused, data.handle);
    lower(lone_first ? fused : lone, data.handle);
    std::unordered_map<int64_t, void *> const inputs{{X->get_uid(), data.dx.ptr}, {W->get_uid(), data.dw.ptr}};
    CHECK(check_heuristics(lone, data.handle, inputs, {{Y, data.reference(0)}}) > 0);
    int const ran = check_heuristics(fused, data.handle, inputs, {{Y, data.reference(0)}, {Z, data.reference(0, 2)}});
    if (ran == 0 && fe::detail::get_backend_version() < 90100) SKIP("cuDNN 9.0 has no plan for the second graph");
    CHECK(ran > 0);
}

// Engine 71 refuses integer scalars, engines 0 and 28 misread float ones.
TEST_CASE("An INT32 convolution is exact on every engine created by id", "[conv][int32]") {
    skip_without_gpu();
    Data data;
    fe::graph::Graph graph;
    set_types(graph);
    auto X      = image(graph, N);
    auto [W, Y] = convolution(graph, X);
    lower(graph, data.handle);
    int64_t engines = 0;
    REQUIRE(graph.get_engine_count(engines).is_good());
    bool engine_71 = false;
    for (int64_t engine = 0; engine < engines; ++engine) {
        bool const created = graph.create_execution_plan(engine, {}).is_good();
        if (created && engine == 71) {
            engine_71 = graph.build_plan_at_index(graph.get_execution_plan_count() - 1).is_good();
        }
    }
    std::unordered_map<int64_t, void *> const inputs{{X->get_uid(), data.dx.ptr}, {W->get_uid(), data.dw.ptr}};
    CHECK(check_plans(graph, data.handle, inputs, {{Y, data.reference(0)}}) > 0);
    if (compute_capability_8() && fe::detail::get_backend_version() >= 90300) CHECK(engine_71);
}

// Engine 71 can be the only one that accepts this graph, and it needs float scalars.
TEST_CASE("INT32 convolution with dynamic shapes is exact on every plan", "[conv][int32]") {
    skip_without_gpu();
    skip_without_kernel_cache();
    if (fe::detail::get_backend_version() < 91000) SKIP("cuDNN before 9.10 has no correct plan for this graph");
    if (!compute_capability_8()) SKIP("dynamic shapes were tried on compute capability 8.x only");
    Data data;
    fe::graph::Graph graph;
    set_types(graph);
    graph.set_dynamic_shape_enabled(true).set_kernel_cache(std::make_shared<fe::KernelCache>());
    auto X      = image(graph, N);
    auto [W, Y] = convolution(graph, X);
    lower(graph, data.handle);
    std::unordered_map<int64_t, void *> const inputs{{X->get_uid(), data.dx.ptr}, {W->get_uid(), data.dw.ptr}};
    CHECK(check_heuristics(graph, data.handle, inputs, {{Y, data.reference(0)}}) > 0);
}

// deserialize() restores the setting for dynamic shapes in the context only, so cuDNN gets a graph with fixed shapes.
TEST_CASE("INT32 convolution reloaded from a graph with dynamic shapes is exact on every plan", "[conv][int32]") {
    skip_without_gpu();
    skip_without_kernel_cache();
    Data data;
    fe::graph::Graph graph;
    set_types(graph);
    graph.set_dynamic_shape_enabled(true).set_kernel_cache(std::make_shared<fe::KernelCache>());
    auto X      = image(graph, N);
    auto [W, Y] = convolution(graph, X);
    lower(graph, data.handle);
    nlohmann::json const structure = graph;
    fe::graph::Graph reloaded;
    REQUIRE(reloaded.deserialize(structure).is_good());
    lower(reloaded, data.handle);
    std::unordered_map<int64_t, void *> const inputs{{X->get_uid(), data.dx.ptr}, {W->get_uid(), data.dw.ptr}};
    CHECK(check_heuristics(reloaded, data.handle, inputs, {{Y, data.reference(0)}}) > 0);
}
