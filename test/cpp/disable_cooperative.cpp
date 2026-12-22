/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>

#include <cudnn_frontend.h>

namespace {
namespace fe = cudnn_frontend;

using EngineAndKnobs = std::pair<int64_t, std::unordered_map<fe::KnobType_t, int64_t>>;

// The TransformerEngine MXFP8 RMSNorm training graph: bf16 input, row- and column-wise MXFP8 outputs.
// With a hidden size of 16384 the persistent norm engine can split a row across more CTAs than a cluster
// holds, which needs every CTA of the grid resident at once.
std::shared_ptr<fe::graph::Graph>
make_mxfp8_rmsnorm_graph(cudnnHandle_t handle, bool disable_cooperative) {
    int64_t const rows   = 8192;
    int64_t const hidden = 16384;

    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(fe::DataType_t::BFLOAT16)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT)
        .set_disable_cooperative(disable_cooperative);

    auto x       = graph->tensor(fe::graph::Tensor_attributes()
                               .set_name("x")
                               .set_dim({rows, hidden, 1, 1})
                               .set_stride({hidden, 1, hidden, hidden}));
    auto gamma   = graph->tensor(fe::graph::Tensor_attributes()
                                   .set_name("gamma")
                                   .set_dim({1, hidden, 1, 1})
                                   .set_stride({hidden, 1, hidden, hidden}));
    auto epsilon = graph->tensor(1e-5f);

    auto [z, rsigma] = graph->rmsnorm(
        x, gamma, fe::graph::Rmsnorm_attributes().set_forward_phase(fe::NormFwdPhase_t::TRAINING).set_epsilon(epsilon));
    rsigma->set_output(true).set_data_type(fe::DataType_t::FLOAT);
    z->set_data_type(fe::DataType_t::FLOAT);

    auto z_2d = graph->reshape(z, fe::graph::Reshape_attributes());
    z_2d->set_dim({rows, hidden});
    for (int64_t axis : {1, 0}) {
        auto [z_mx, scale] = graph->block_scale_quantize(
            z_2d, fe::graph::Block_scale_quantize_attributes().set_block_size(32).set_axis(axis).set_transpose(false));
        z_mx->set_output(true).set_data_type(fe::DataType_t::FP8_E4M3);
        scale->set_output(true).set_data_type(fe::DataType_t::FP8_E8M0);
    }

    REQUIRE(graph->validate().is_good());
    REQUIRE(graph->build_operation_graph(handle).is_good());
    return graph;
}

int
device_cc_major() {
    int device = 0;
    int major  = 0;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess);
    REQUIRE(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess);
    return major;
}

// Whether both the headers this test was built with and the loaded backend are cuDNN 9.31.0 or later.
bool
disable_cooperative_supported() {
#if (CUDNN_VERSION >= 93100)
    return fe::detail::get_backend_version() >= 93100;
#else
    return false;
#endif
}

}  // namespace

TEST_CASE("disable_cooperative reaches the heuristics and the engine-id path", "[graph][disable_cooperative]") {
    if (device_cc_major() != 10) {
        SKIP("The MXFP8 persistent norm engines run on compute capability 10.x");
    }

    cudnnHandle_t handle;
    REQUIRE(cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS);
    std::unique_ptr<cudnnContext, decltype(&cudnnDestroy)> handle_guard(handle, cudnnDestroy);

    std::vector<fe::HeurMode_t> const modes = {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK};

    if (!disable_cooperative_supported()) {
        // Declined up front on both paths, never silently ignored.
        auto flagged = make_mxfp8_rmsnorm_graph(handle, true);
        auto status  = flagged->create_execution_plans(modes);
        REQUIRE(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
        REQUIRE(flagged->create_execution_plan(0, {}).get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
        return;
    }

    // The (engine, knobs) the heuristics offer, queried the way TransformerEngine queries them.
    auto heuristics_configs = [&](fe::graph::Graph &graph) {
        REQUIRE(graph.create_execution_plans(modes).is_good());
        std::vector<EngineAndKnobs> configs(static_cast<size_t>(graph.get_execution_plan_count()));
        for (size_t i = 0; i < configs.size(); ++i) {
            REQUIRE(graph.get_engine_and_knobs_at_index(i, configs[i].first, configs[i].second).is_good());
        }
        return configs;
    };
    auto plain         = make_mxfp8_rmsnorm_graph(handle, false);
    auto flagged       = make_mxfp8_rmsnorm_graph(handle, true);
    auto const offered = heuristics_configs(*plain);
    auto const kept    = heuristics_configs(*flagged);
    REQUIRE_FALSE(kept.empty());

    // Every config the flagged heuristics offer is one the flagged engine-id path accepts. A heuristics query that
    // lost the flag offers configs that path refuses.
    for (auto const &config : kept) {
        CAPTURE(config.first);
        auto pinned_flagged = make_mxfp8_rmsnorm_graph(handle, true);
        REQUIRE(pinned_flagged->create_execution_plan(config.first, config.second).is_good());
    }

    // Every config the flag drops is one the flagged engine-id path refuses and the plain one accepts.
    std::vector<EngineAndKnobs> dropped;
    for (auto const &config : offered) {
        if (std::find(kept.begin(), kept.end(), config) == kept.end()) {
            dropped.push_back(config);
        }
    }
    INFO(offered.size() << " configs without the flag, " << kept.size() << " with it");
    if (dropped.empty()) {
        WARN("The heuristics offer no config the flag drops on this GPU, so the engine-id refusal is not exercised");
    }
    for (auto const &config : dropped) {
        CAPTURE(config.first);
        auto pinned = make_mxfp8_rmsnorm_graph(handle, false);
        REQUIRE(pinned->create_execution_plan(config.first, config.second).is_good());
        auto pinned_flagged = make_mxfp8_rmsnorm_graph(handle, true);
        REQUIRE(pinned_flagged->create_execution_plan(config.first, config.second).is_bad());
    }

    // What the flagged heuristics offer builds.
    REQUIRE(flagged->check_support().is_good());
    REQUIRE(flagged->build_plans().is_good());
}

TEST_CASE("disable_cooperative declines a restored plan saved without it", "[graph][disable_cooperative]") {
    if (!disable_cooperative_supported()) {
        SKIP("set_disable_cooperative requires cuDNN 9.31.0 headers and backend");
    }
    if (device_cc_major() != 10) {
        SKIP("The MXFP8 persistent norm engines run on compute capability 10.x");
    }

    cudnnHandle_t handle;
    REQUIRE(cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS);
    std::unique_ptr<cudnnContext, decltype(&cudnnDestroy)> handle_guard(handle, cudnnDestroy);

    auto saved_plan = [&](bool disable_cooperative) {
        auto graph = make_mxfp8_rmsnorm_graph(handle, disable_cooperative);
        REQUIRE(graph->create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}).is_good());
        REQUIRE(graph->check_support().is_good());
        REQUIRE(graph->build_plans().is_good());
        std::vector<uint8_t> blob;
        REQUIRE(graph->serialize(blob).is_good());
        return blob;
    };
    auto restore = [&](std::vector<uint8_t> const &blob, bool disable_cooperative) {
        fe::graph::Graph restored;
        restored.set_disable_cooperative(disable_cooperative);
        return restored.deserialize(handle, blob, false, false);
    };

    auto const plain_blob   = saved_plan(false);
    auto const flagged_blob = saved_plan(true);
    REQUIRE(restore(plain_blob, false).is_good());
    REQUIRE(restore(plain_blob, true).get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(restore(flagged_blob, true).is_good());
    REQUIRE(restore(flagged_blob, false).is_good());

    // Restored without the flag and flagged afterwards, a plan saved without it is declined rather than run; one
    // saved with it still runs (here it stops at the missing buffers instead).
    auto execute_after_late_flag = [&](std::vector<uint8_t> const &blob) {
        fe::graph::Graph restored;
        REQUIRE(restored.deserialize(handle, blob, false, false).is_good());
        restored.set_disable_cooperative(true);
        std::unordered_map<int64_t, void *> no_buffers;
        return restored.execute(handle, no_buffers, nullptr).get_code();
    };
    REQUIRE(execute_after_late_flag(plain_blob) == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(execute_after_late_flag(flagged_blob) == fe::error_code_t::INVALID_VARIANT_PACK);
}

TEST_CASE("disable_cooperative keeps the open-source RmsNorm+SiLU engine out", "[graph][disable_cooperative]") {
    if (!disable_cooperative_supported()) {
        SKIP("set_disable_cooperative requires cuDNN 9.31.0 headers and backend");
    }
    if (device_cc_major() < 8) {
        SKIP("The open-source RmsNorm+SiLU engine runs on compute capability 8.0 and later");
    }

    cudnnHandle_t handle;
    REQUIRE(cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS);
    std::unique_ptr<cudnnContext, decltype(&cudnnDestroy)> handle_guard(handle, cudnnDestroy);

    // The shape of the engine's own smoke test, which it serves without the flag. The flag skips the engine for
    // every shape, whether or not its knobs split a row across CTAs.
    int64_t const tokens = 24960;
    int64_t const c      = 512;
    auto make_graph      = [&](bool disable_cooperative) {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_intermediate_data_type(fe::DataType_t::FLOAT)
            .set_compute_data_type(fe::DataType_t::FLOAT)
            .set_disable_cooperative(disable_cooperative);
        auto x            = graph->tensor(fe::graph::Tensor_attributes()
                                   .set_name("x")
                                   .set_dim({tokens, c, 1, 1})
                                   .set_stride({c, 1, 1, 1})
                                   .set_data_type(fe::DataType_t::BFLOAT16));
        auto gamma        = graph->tensor(fe::graph::Tensor_attributes()
                                       .set_name("gamma")
                                       .set_dim({1, c, 1, 1})
                                       .set_stride({c, 1, 1, 1})
                                       .set_data_type(fe::DataType_t::BFLOAT16));
        auto eps          = graph->tensor(fe::graph::Tensor_attributes()
                                     .set_name("epsilon")
                                     .set_dim({1, 1, 1, 1})
                                     .set_stride({1, 1, 1, 1})
                                     .set_data_type(fe::DataType_t::FLOAT)
                                     .set_is_pass_by_value(true));
        auto [y, inv_rms] = graph->rmsnorm(
            x,
            gamma,
            fe::graph::Rmsnorm_attributes().set_forward_phase(fe::NormFwdPhase_t::INFERENCE).set_epsilon(eps));
        (void)inv_rms;
        y->set_dim({tokens, c, 1, 1}).set_stride({c, 1, 1, 1}).set_data_type(fe::DataType_t::BFLOAT16);
        auto z = graph->pointwise(
            y, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::SWISH_FWD).set_swish_beta(1.0f));
        z->set_output(true).set_data_type(fe::DataType_t::BFLOAT16);
        REQUIRE(graph->validate().is_good());
        REQUIRE(graph->build_operation_graph(handle).is_good());
        return graph;
    };

    // Control: without the flag the engine takes the graph.
    auto plain = make_graph(false);
    REQUIRE(plain->create_execution_plans({fe::HeurMode_t::OPENSOURCE}).is_good());
    REQUIRE(plain->check_support().is_good());
    // Registered without the flag and flagged afterwards, the engine is declined rather than built.
    auto late = make_graph(false);
    REQUIRE(late->create_execution_plans({fe::HeurMode_t::OPENSOURCE}).is_good());
    REQUIRE(late->check_support().is_good());
    late->set_disable_cooperative(true);
    REQUIRE(late->check_support().get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(late->build_plans().get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    // With the flag it is skipped, and OPENSOURCE alone would leave nothing to build, so the query declines.
    REQUIRE(make_graph(true)->create_execution_plans({fe::HeurMode_t::OPENSOURCE}).get_code() ==
            fe::error_code_t::GRAPH_NOT_SUPPORTED);
}

TEST_CASE("disable_cooperative set after the plans were created is declined", "[graph][disable_cooperative]") {
    if (!disable_cooperative_supported()) {
        SKIP("set_disable_cooperative requires cuDNN 9.31.0 headers and backend");
    }
    if (device_cc_major() != 10) {
        SKIP("The MXFP8 persistent norm engines run on compute capability 10.x");
    }

    cudnnHandle_t handle;
    REQUIRE(cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS);
    std::unique_ptr<cudnnContext, decltype(&cudnnDestroy)> handle_guard(handle, cudnnDestroy);
    std::vector<fe::HeurMode_t> const modes = {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK};

    // Plans queued without the flag may need every CTA resident; setting it afterwards declines them on every path
    // that builds or selects a plan.
    // check_support() runs before the flag is set, so the builds below would otherwise go ahead.
    auto late = make_mxfp8_rmsnorm_graph(handle, false);
    REQUIRE(late->create_execution_plans(modes).is_good());
    REQUIRE(late->check_support().is_good());
    late->set_disable_cooperative(true);
    REQUIRE(late->check_support().get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(late->build_plans().get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(late->build_plan_at_index(0).get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);

    // The same holds for a config queued through the engine-id path.
    EngineAndKnobs config;
    REQUIRE(late->get_engine_and_knobs_at_index(0, config.first, config.second).is_good());
    auto late_pinned = make_mxfp8_rmsnorm_graph(handle, false);
    REQUIRE(late_pinned->create_execution_plan(config.first, config.second).is_good());
    late_pinned->set_disable_cooperative(true);
    REQUIRE(late_pinned->check_support().get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);

    // Plans queued with the flag are honored even if it is later cleared: they only got more conservative.
    auto cleared = make_mxfp8_rmsnorm_graph(handle, true);
    REQUIRE(cleared->create_execution_plans(modes).is_good());
    cleared->set_disable_cooperative(false);
    REQUIRE(cleared->check_support().is_good());
    REQUIRE(cleared->build_plans().is_good());

    // Plans already built when the flag is set are not run either. Every call that launches or records a plan
    // declines before looking at the buffers.
    auto built = make_mxfp8_rmsnorm_graph(handle, false);
    REQUIRE(built->create_execution_plans(modes).is_good());
    REQUIRE(built->check_support().is_good());
    REQUIRE(built->build_plans().is_good());
    built->set_disable_cooperative(true);
    std::unordered_map<int64_t, void *> no_buffers;
    REQUIRE(built->execute(handle, no_buffers, nullptr).get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(built->execute(handle, nullptr, 0, nullptr).get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(built->autotune(handle, no_buffers, nullptr).get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
    cudaGraph_t cuda_graph = nullptr;
    REQUIRE(cudaGraphCreate(&cuda_graph, 0) == cudaSuccess);
    std::unique_ptr<CUgraph_st, decltype(&cudaGraphDestroy)> cuda_graph_guard(cuda_graph, cudaGraphDestroy);
    REQUIRE(built->populate_cuda_graph(handle, no_buffers, nullptr, cuda_graph).get_code() ==
            fe::error_code_t::GRAPH_NOT_SUPPORTED);
    REQUIRE(built->update_cuda_graph(handle, no_buffers, nullptr, cuda_graph).get_code() ==
            fe::error_code_t::GRAPH_NOT_SUPPORTED);
    // Cleared again, execution gets past the check and stops at the missing buffers.
    built->set_disable_cooperative(false);
    REQUIRE(built->execute(handle, no_buffers, nullptr).get_code() == fe::error_code_t::INVALID_VARIANT_PACK);
}
