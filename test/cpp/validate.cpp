/*
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_message.hpp>

#include <cuda_runtime_api.h>
#include <cudnn_frontend.h>

TEST_CASE("Validate conv node", "[graph][conv][validate]") {
    namespace fe = cudnn_frontend;
    fe::graph::Graph graph;

    graph.set_io_data_type(fe::DataType_t::HALF)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);

    auto X = graph.tensor(fe::graph::Tensor_attributes().set_name("image").set_stride({32 * 16 * 16, 1, 32 * 16, 32}));
    auto W = graph.tensor(fe::graph::Tensor_attributes()
                              .set_name("filter")
                              .set_dim({64, 32, 3, 3})
                              .set_stride({32 * 3 * 3, 1, 32 * 3, 32}));

    auto conv_options = fe::graph::Conv_fprop_attributes().set_padding({1, 1}).set_stride({1, 1}).set_dilation({1, 1});
    auto Y            = graph.conv_fprop(X, W, conv_options);
    Y->set_output(true);

    auto status = graph.validate();

    // Check that error is attribute not set
    REQUIRE(status.get_code() == fe::error_code_t::ATTRIBUTE_NOT_SET);

    // Check that error message contains name of tensor
    REQUIRE(status.get_message().find(X->get_name()) != std::string::npos);
}

TEST_CASE("Move", "[move][graph]") {
    namespace fe   = cudnn_frontend;
    auto validate  = [](fe::graph::Graph graph) { REQUIRE(graph.validate().is_good()); };
    auto construct = []() {
        fe::graph::Graph graph;
        REQUIRE(graph.validate().is_good());
        return graph;
    };
    fe::graph::Graph graph = construct();
    REQUIRE(graph.validate().is_good());
    validate(std::move(graph));
}

TEST_CASE("Same uid assignment Error", "[graph][validate]") {
    namespace fe = cudnn_frontend;
    fe::graph::Graph graph;

    graph.set_io_data_type(fe::DataType_t::HALF)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);

    auto X = graph.tensor(fe::graph::Tensor_attributes()
                              .set_name("image")
                              .set_dim({8, 32, 16, 16})
                              .set_stride({32 * 16 * 16, 1, 32 * 16, 32})
                              .set_uid(1));
    auto W = graph.tensor(fe::graph::Tensor_attributes()
                              .set_name("filter")
                              .set_dim({64, 32, 3, 3})
                              .set_stride({32 * 3 * 3, 1, 32 * 3, 32}));

    auto conv_options = fe::graph::Conv_fprop_attributes().set_padding({1, 1}).set_stride({1, 1}).set_dilation({1, 1});
    auto Y            = graph.conv_fprop(X, W, conv_options);
    Y->set_output(true).set_uid(1).set_name("response");

    auto status = graph.validate();

    // Check that error is attribute not set
    REQUIRE(status.get_code() == fe::error_code_t::INVALID_VALUE);

    // Check that error message contains name of tensor
    REQUIRE(status.get_message().find(Y->get_name()) != std::string::npos);
}

TEST_CASE("Multiple validation", "[graph][validate]") {
    namespace fe = cudnn_frontend;
    fe::graph::Graph graph;

    graph.set_io_data_type(fe::DataType_t::HALF)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);

    auto X = graph.tensor(fe::graph::Tensor_attributes()
                              .set_name("image")
                              .set_dim({8, 32, 16, 16})
                              .set_stride({32 * 16 * 16, 1, 32 * 16, 32})
                              .set_uid(1));
    auto W = graph.tensor(fe::graph::Tensor_attributes()
                              .set_name("filter")
                              .set_dim({64, 32, 3, 3})
                              .set_stride({32 * 3 * 3, 1, 32 * 3, 32})
                              .set_uid(2));

    auto conv_options = fe::graph::Conv_fprop_attributes().set_padding({1, 1}).set_stride({1, 1}).set_dilation({1, 1});
    auto Y            = graph.conv_fprop(X, W, conv_options);
    Y->set_output(true).set_uid(3).set_name("response");

    REQUIRE(graph.validate().is_good());
    REQUIRE(graph.validate().is_good());
}

// ---- validation order for a derived output attribute (#703) ----------------
//
// The SDPA forward graph factory creates O with output_tensor(), i.e. as a virtual output that
// carries no layout, and the node materializes a packed BHSD layout for it during inference.
// Checking that layout in pre_validate_node() -- which runs before inference -- read "not yet
// derived" as "invalid" and rejected every graph that left O unset. The node-author rule this
// pins down lives next to INode::pre_validate_node() in include/cudnn_frontend/node_interface.h.
namespace {
namespace fe = cudnn_frontend;

int64_t const kSdpaB = 3;
int64_t const kSdpaH = 4;
int64_t const kSdpaS = 128;
int64_t const kSdpaD = 64;

enum class ODecl {
    kUndeclared,  // both dim and stride left to inference
    kDeclared,    // equivalent explicit declaration
    kDimOnly,     // partial declaration
    kStrideOnly,  // partial declaration
    kBadLayout,   // explicit, but the last dimension is strided
};

struct SdpaCase {
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<fe::graph::Tensor_attributes> O;
};

// One graph factory for every case, so that the cases differ only in what the caller declares.
SdpaCase
make_sdpa_forward_graph(ODecl o_decl, bool bad_k_stride = false, bool unset_max = false) {
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(fe::DataType_t::HALF)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);

    std::vector<int64_t> const bhsd          = {kSdpaB, kSdpaH, kSdpaS, kSdpaD};
    std::vector<int64_t> const packed_stride = {kSdpaH * kSdpaS * kSdpaD, kSdpaS * kSdpaD, kSdpaD, 1};
    std::vector<int64_t> const sample_stride = {kSdpaH * kSdpaD, kSdpaD, kSdpaB * kSdpaH * kSdpaD, 1};
    std::vector<int64_t> const bad_stride    = {kSdpaH * kSdpaS * kSdpaD, kSdpaS * kSdpaD, 1, kSdpaS};

    auto Q = graph->tensor(fe::graph::Tensor_attributes().set_name("Q").set_dim(bhsd).set_stride(packed_stride));
    auto K = graph->tensor(fe::graph::Tensor_attributes().set_name("K").set_dim(bhsd).set_stride(
        bad_k_stride ? bad_stride : packed_stride));
    auto V = graph->tensor(fe::graph::Tensor_attributes().set_name("V").set_dim(bhsd).set_stride(packed_stride));

    auto sdpa_options = fe::graph::SDPA_attributes().set_name("sdpa");
    if (unset_max) {
        sdpa_options.set_logit_max(graph->tensor(fe::graph::Tensor_attributes().set_name("Max")));
    }

    auto results = graph->sdpa(Q, K, V, sdpa_options);
    auto O       = results[0];

    switch (o_decl) {
        case ODecl::kUndeclared:
            break;
        case ODecl::kDeclared:
            O->set_dim(bhsd).set_stride(sample_stride);
            break;
        case ODecl::kDimOnly:
            O->set_dim(bhsd);
            break;
        case ODecl::kStrideOnly:
            O->set_stride(sample_stride);
            break;
        case ODecl::kBadLayout:
            O->set_dim(bhsd).set_stride(bad_stride);
            break;
    }

    return {graph, O};
}
}  // namespace

TEST_CASE("SDPA forward validates a derived output layout after inference",
          "[graph][sdpa][validate][validation_order]") {
    SECTION("an undeclared O layout is inferred, so validate() succeeds") {
        auto c = make_sdpa_forward_graph(ODecl::kUndeclared);
        REQUIRE(c.O->get_dim().empty());
        REQUIRE(c.O->get_stride().empty());

        REQUIRE(c.graph->validate().is_good());

        // Inference materialized the packed BHSD layout.
        REQUIRE(c.O->get_dim() == std::vector<int64_t>{kSdpaB, kSdpaH, kSdpaS, kSdpaD});
        REQUIRE(c.O->get_stride() == std::vector<int64_t>{kSdpaH * kSdpaS * kSdpaD, kSdpaS * kSdpaD, kSdpaD, 1});
    }

    SECTION("an explicitly declared O layout is not rewritten") {
        auto c = make_sdpa_forward_graph(ODecl::kDeclared);
        REQUIRE(c.graph->validate().is_good());
        REQUIRE(c.O->get_dim() == std::vector<int64_t>{kSdpaB, kSdpaH, kSdpaS, kSdpaD});
        REQUIRE(c.O->get_stride() == std::vector<int64_t>{kSdpaH * kSdpaD, kSdpaD, kSdpaB * kSdpaH * kSdpaD, 1});
    }

    SECTION("a partial O declaration is still rejected") {
        auto dim_only   = make_sdpa_forward_graph(ODecl::kDimOnly);
        auto dim_status = dim_only.graph->validate();
        REQUIRE(dim_status.get_code() == fe::error_code_t::ATTRIBUTE_NOT_SET);
        REQUIRE(dim_status.get_message().find("output_names::O") != std::string::npos);

        auto stride_only   = make_sdpa_forward_graph(ODecl::kStrideOnly);
        auto stride_status = stride_only.graph->validate();
        REQUIRE(stride_status.get_code() == fe::error_code_t::ATTRIBUTE_NOT_SET);
        REQUIRE(stride_status.get_message().find("output_names::O") != std::string::npos);
    }

    SECTION("an explicitly declared unsupported O layout is still rejected") {
        auto c      = make_sdpa_forward_graph(ODecl::kBadLayout);
        auto status = c.graph->validate();
        REQUIRE(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
        REQUIRE(status.get_message().find("output_names::O") != std::string::npos);
    }

    SECTION("a required input with an unsupported layout is still rejected") {
        auto c      = make_sdpa_forward_graph(ODecl::kUndeclared, true);
        auto status = c.graph->validate();
        REQUIRE(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
        REQUIRE(status.get_message().find("input_names::K") != std::string::npos);
    }

    SECTION("repeated validate() stays green and keeps the inferred layout") {
        auto c = make_sdpa_forward_graph(ODecl::kUndeclared);
        REQUIRE(c.graph->validate().is_good());
        auto const once_dim    = c.O->get_dim();
        auto const once_stride = c.O->get_stride();
        REQUIRE(c.graph->validate().is_good());
        REQUIRE(c.graph->validate().is_good());
        REQUIRE(c.O->get_dim() == once_dim);
        REQUIRE(c.O->get_stride() == once_stride);
    }

    SECTION("an optional output the caller left unset is still an error") {
        auto c      = make_sdpa_forward_graph(ODecl::kDeclared, false, true);
        auto status = c.graph->validate();
        REQUIRE(status.get_code() == fe::error_code_t::ATTRIBUTE_NOT_SET);
        REQUIRE(status.get_message().find("Max") != std::string::npos);
    }
}

TEST_CASE("SDPA forward derived output layout survives the expand path", "[graph][sdpa][validate][validation_order]") {
    cudnnHandle_t handle;
    cudnnCreate(&handle);

    auto c = make_sdpa_forward_graph(ODecl::kUndeclared);
    REQUIRE(c.graph->validate().is_good());
    auto const inferred_dim    = c.O->get_dim();
    auto const inferred_stride = c.O->get_stride();

    // expand_subtree(): pre -> infer -> expand -> children -> post. The expansion must keep the
    // layout inference materialized, not replace or re-derive it.
    REQUIRE(c.graph->build_operation_graph(handle).is_good());
    REQUIRE(c.O->get_dim() == inferred_dim);
    REQUIRE(c.O->get_stride() == inferred_stride);

    cudnnDestroy(handle);
}

TEST_CASE("SDPA block-mask backend support boundary", "[graph][sdpa][validate]") {
    namespace fe       = cudnn_frontend;
    using Impl         = fe::AttentionImplementation_t;
    using Attr         = fe::graph::SDPA_attributes;
    auto const version = fe::detail::get_backend_version();
    if (std::min(version, fe::detail::get_compiled_version()) < 91400) {
        SKIP("Unified block-mask descriptors require cuDNN 9.14+ headers and library");
    }

    // Descriptor-only checks: the explicit target SM avoids querying a device.
    // Passing this FE surface is not a claim that a backend engine serves it.
    for (int const sm : {90, 100, 103, 107, 120}) {
        for (auto const impl : {Impl::AUTO, Impl::UNIFIED, Impl::COMPOSITE}) {
            for (bool const masked : {false, true}) {
                CAPTURE(version, sm, impl, masked);
                fe::detail::Context context;
                context.set_sm_version(sm).set_intermediate_data_type(fe::DataType_t::FLOAT);
                auto tensor = [](int64_t heads) {
                    return std::make_shared<fe::graph::Tensor_attributes>(
                        fe::graph::Tensor_attributes()
                            .set_data_type(fe::DataType_t::BFLOAT16)
                            .set_dim({1, heads, 256, 128})
                            .set_stride({heads * 256 * 128, 256 * 128, 128, 1}));
                };
                Attr attrs;
                attrs.set_implementation(impl).set_generate_stats(false)._set_mma_core_mode(fe::DataType_t::HALF);
                attrs.inputs[Attr::input_names::Q]   = tensor(6);
                attrs.inputs[Attr::input_names::K]   = tensor(3);
                attrs.inputs[Attr::input_names::V]   = tensor(3);
                attrs.outputs[Attr::output_names::O] = tensor(6);
                // A null optional input is also absence, not a masked graph.
                auto mask =
                    masked ? std::make_shared<fe::graph::Tensor_attributes>(fe::graph::Tensor_attributes()
                                                                                .set_data_type(fe::DataType_t::UINT8)
                                                                                .set_dim({1, 6, 2, 1})
                                                                                .set_stride({12, 2, 1, 1}))
                           : nullptr;
                attrs.set_block_mask(mask);
                if (impl == Impl::AUTO) {
                    attrs._auto_select_implementation(context);
                }
                auto status = attrs.validate_sdpa_support_surface(context, 256, false, false);
                INFO(status.get_message());
                if (masked && impl == Impl::COMPOSITE) {
                    REQUIRE(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
                    REQUIRE(status.get_message().find("Composite SDPA node doesn't support Block_mask") !=
                            std::string::npos);
                } else if (masked && sm / 10 == 10 && version < 92600) {
                    REQUIRE(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
                    REQUIRE(status.get_message().find("requires cuDNN 9.26.0") != std::string::npos);
                } else {
                    REQUIRE(status.is_good());
                }
            }
        }
    }
}

TEST_CASE("SDPA THD backward dSink with a padded Stats declines at validate on affected backends",
          "[graph][sdpa][validate]") {
    namespace fe         = cudnn_frontend;
    auto const version   = fe::detail::get_backend_version();
    int64_t const h      = 4;
    int64_t const s      = 128;
    int64_t const d      = 64;
    auto const fp32      = fe::DataType_t::FLOAT;
    auto const i32       = fe::DataType_t::INT32;
    std::string const id = "padded Stats and a dSink_token";

    for (int64_t const b : {int64_t{1}, int64_t{2}}) {
        for (bool const ragged_stats : {false, true}) {
            CAPTURE(version, b, ragged_stats);
            auto graph = std::make_shared<fe::graph::Graph>();
            graph->set_io_data_type(fe::DataType_t::BFLOAT16)
                .set_intermediate_data_type(fe::DataType_t::FLOAT)
                .set_compute_data_type(fe::DataType_t::FLOAT);
            auto index = [&](std::string const& name, int64_t n) {
                return graph->tensor(fe::graph::Tensor_attributes()
                                         .set_name(name)
                                         .set_dim({n, 1, 1, 1})
                                         .set_stride({1, 1, 1, 1})
                                         .set_data_type(i32));
            };
            auto const offset = index("offset", b + 1);
            auto thd          = [&](std::string const& name) {
                return graph->tensor(fe::graph::Tensor_attributes()
                                         .set_name(name)
                                         .set_dim({b, h, s, d})
                                         .set_stride({s * h * d, d, h * d, 1})
                                         .set_ragged_offset(offset));
            };
            auto stats_attrs =
                fe::graph::Tensor_attributes().set_name("Stats").set_dim({b, h, s, 1}).set_data_type(fp32);
            if (ragged_stats) {
                stats_attrs.set_stride({s * h, 1, h, 1}).set_ragged_offset(index("stats_offset", b + 1));
            } else {
                stats_attrs.set_stride({h * s, s, 1, 1});
            }
            auto sink = [&](std::string const& name) {
                return graph->tensor(fe::graph::Tensor_attributes()
                                         .set_name(name)
                                         .set_dim({1, h, 1, 1})
                                         .set_stride({h, 1, 1, 1})
                                         .set_data_type(fp32));
            };
            auto options = fe::graph::SDPA_backward_attributes()
                               .set_attn_scale(0.125f)
                               .set_padding_mask(true)
                               .set_seq_len_q(index("seq_q", b))
                               .set_seq_len_kv(index("seq_kv", b))
                               .set_max_total_seq_len_q(b * s)
                               .set_max_total_seq_len_kv(b * s)
                               .set_sink_token(sink("sink"))
                               .set_dsink_token(sink("dsink"));
            auto grads = graph->sdpa_backward(
                thd("Q"), thd("K"), thd("V"), thd("O"), thd("dO"), graph->tensor(stats_attrs), options);
            for (auto const& grad : grads) {
                grad->set_output(true)
                    .set_dim({b, h, s, d})
                    .set_stride({s * h * d, d, h * d, 1})
                    .set_ragged_offset(offset);
            }

            auto status = graph->validate();
            INFO(status.get_message());
            if (!ragged_stats && version >= 92600 && version < 93000) {
                REQUIRE(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
                REQUIRE(status.get_message().find(id) != std::string::npos);
            } else {
                REQUIRE(status.get_message().find(id) == std::string::npos);
            }
        }
    }
}

TEST_CASE("SDPA backward validates the same way twice and keeps the caller's determinism request",
          "[graph][sdpa][validate]") {
    namespace fe       = cudnn_frontend;
    auto const version = fe::detail::get_backend_version();
    int64_t const b = 2, h = 4, s = 256;
    std::string const id = "Deterministic SDPA backward with a dSink_token";

    for (int64_t const d : {int64_t{128}, int64_t{256}}) {
        for (bool const deterministic : {false, true}) {
            for (bool const dsink : {false, true}) {
                CAPTURE(version, d, deterministic, dsink);
                fe::graph::Graph graph;
                graph.set_sm_version(100)
                    .set_io_data_type(fe::DataType_t::BFLOAT16)
                    .set_intermediate_data_type(fe::DataType_t::FLOAT)
                    .set_compute_data_type(fe::DataType_t::FLOAT);
                auto dense = [&](std::string const& name) {
                    return graph.tensor(fe::graph::Tensor_attributes()
                                            .set_name(name)
                                            .set_dim({b, h, s, d})
                                            .set_stride({s * h * d, d, h * d, 1}));
                };
                auto aux = [&](std::string const& name, int64_t n_b, int64_t n_s) {
                    return graph.tensor(fe::graph::Tensor_attributes()
                                            .set_name(name)
                                            .set_dim({n_b, h, n_s, 1})
                                            .set_stride({h * n_s, n_s, 1, 1})
                                            .set_data_type(fe::DataType_t::FLOAT));
                };
                auto options = fe::graph::SDPA_backward_attributes()
                                   .set_attn_scale(0.0625f)
                                   .set_deterministic_algorithm(deterministic)
                                   .set_sink_token(aux("sink", 1, 1));
                if (dsink) {
                    auto t = aux("dsink", 1, 1);
                    t->set_output(true);
                    options.set_dsink_token(t);
                }
                auto grads = graph.sdpa_backward(
                    dense("Q"), dense("K"), dense("V"), dense("O"), dense("dO"), aux("Stats", b, s), options);
                for (auto const& grad : grads) {
                    grad->set_output(true).set_dim({b, h, s, d}).set_stride({s * h * d, d, h * d, 1});
                }

                auto first  = graph.validate();
                auto second = graph.validate();
                INFO(first.get_message() << " | " << second.get_message());
                REQUIRE(first.get_code() == second.get_code());
                bool const declined = dsink && deterministic && version < 93000;
                REQUIRE((first.get_message().find(id) != std::string::npos) == declined);
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
                if (!deterministic) {
                    REQUIRE(json(graph).dump().find("\"is_deterministic_algorithm\":true") == std::string::npos);
                }
#endif
            }
        }
    }
}

TEST_CASE("SDPA backward names an O, dO or Stats whose dims do not follow Q and V", "[graph][sdpa][validate]") {
    namespace fe      = cudnn_frontend;
    using Dims        = std::vector<int64_t>;
    int64_t const b   = 2;
    int64_t const h_q = 4, h_kv = 2;
    int64_t const s_q = 256, s_kv = 128;
    int64_t const d_qk = 64, d_v = 32;
    auto const fp32 = fe::DataType_t::FLOAT;

    Dims const o_dim     = {b, h_q, s_q, d_v};
    Dims const stats_dim = {b, h_q, s_q, 1};

    // The explicit target SM avoids querying a device.
    auto validate = [&](Dims const& o, Dims const& dO, Dims const& stats, bool ragged = false) {
        fe::graph::Graph graph;
        graph.set_sm_version(80)
            .set_io_data_type(fe::DataType_t::HALF)
            .set_intermediate_data_type(fp32)
            .set_compute_data_type(fp32);
        auto index = [&](std::string const& name, int64_t n) {
            return graph.tensor(fe::graph::Tensor_attributes()
                                    .set_name(name)
                                    .set_dim({n, 1, 1, 1})
                                    .set_stride({1, 1, 1, 1})
                                    .set_data_type(fe::DataType_t::INT32));
        };
        // BSHD-physical, so that no stride pattern can be mistaken for a wrong shape.
        auto bshd    = [](Dims const& dim) { return Dims{dim[1] * dim[2] * dim[3], dim[3], dim[1] * dim[3], 1}; };
        auto operand = [&](std::string const& name, Dims const& dim) {
            auto t = graph.tensor(fe::graph::Tensor_attributes().set_name(name).set_dim(dim).set_stride(bshd(dim)));
            if (ragged) t->set_ragged_offset(index(name + "_offset", b + 1));
            return t;
        };
        // Stats stays padded and packed BHSD, also in the ragged graph.
        auto Stats = graph.tensor(fe::graph::Tensor_attributes()
                                      .set_name("Stats")
                                      .set_dim(stats)
                                      .set_stride({stats[1] * stats[2] * stats[3], stats[2] * stats[3], stats[3], 1})
                                      .set_data_type(fp32));

        auto options = fe::graph::SDPA_backward_attributes().set_attn_scale(0.125f);
        if (ragged) {
            options.set_padding_mask(true).set_seq_len_q(index("seq_len_q", b)).set_seq_len_kv(index("seq_len_kv", b));
        }
        Dims const q_dim = {b, h_q, s_q, d_qk}, k_dim = {b, h_kv, s_kv, d_qk}, v_dim = {b, h_kv, s_kv, d_v};
        auto [dQ, dK, dV] = graph.sdpa_backward(operand("Q", q_dim),
                                                operand("K", k_dim),
                                                operand("V", v_dim),
                                                operand("O", o),
                                                operand("dO", dO),
                                                Stats,
                                                options);
        dQ->set_output(true).set_dim(q_dim).set_stride(bshd(q_dim));
        dK->set_output(true).set_dim(k_dim).set_stride(bshd(k_dim));
        dV->set_output(true).set_dim(v_dim).set_stride(bshd(v_dim));
        return graph.validate();
    };
    auto check_named = [](fe::error_t status, std::string const& id) {
        INFO(status.get_message());
        CHECK(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
        CHECK(status.get_message().find(id) != std::string::npos);
    };

    auto const version = fe::detail::get_backend_version();
    for (bool const ragged : {false, true}) {
        // THD (ragged offset) needs cuDNN 9.18.1 on SM80.
        if (ragged && version < 91801) continue;
        CAPTURE(ragged, version);
        auto status = validate(o_dim, o_dim, stats_dim, ragged);
        if (version == 91000 || version == 91001) {
            // The FP16 backward is refused on these two versions, after the shapes are checked.
            check_named(status, "not supported on cuDNN 9.10.0/9.10.1");
        } else {
            INFO(status.get_message());
            REQUIRE(status.is_good());
        }

        // O left in {b, s, h, d} while Q, K, V and dO are {b, h, s, d}.
        check_named(validate({b, s_q, h_q, d_v}, o_dim, stats_dim, ragged),
                    "O of sdpa_backward has dim {2, 256, 4, 32}, but Q and V require {2, 4, 256, 32}");
        check_named(validate(o_dim, {b, h_q, s_q, d_qk}, stats_dim, ragged),
                    "dO of sdpa_backward has dim {2, 4, 256, 64}, but Q and V require {2, 4, 256, 32}");
        check_named(validate(o_dim, o_dim, {b, h_kv, s_q, 1}, ragged),
                    "Stats of sdpa_backward has dim {2, 2, 256, 1}, but Q and V require {2, 4, 256, 1}");
    }
}

TEST_CASE("SDPA FP8 backward declines a custom dropout mask with bottom-right causal masking",
          "[graph][sdpa][fp8][validate]") {
    namespace fe         = cudnn_frontend;
    int64_t const b      = 1;
    int64_t const h      = 2;
    int64_t const s      = 256;
    int64_t const d      = 128;
    auto const fp32      = fe::DataType_t::FLOAT;
    std::string const id = "Bottom right causal mask is only supported with is_bias=False";

    int device = 0;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess);
    cudaDeviceProp prop{};
    REQUIRE(cudaGetDeviceProperties(&prop, device) == cudaSuccess);
    auto const version = fe::detail::get_backend_version();
    if (prop.major < 10 || version < 90700 || version == 91000) {
        SKIP("bottom-right causal FP8 backward needs Blackwell or newer and cuDNN 9.7+ other than 9.10.0");
    }
    // The masked case declines at the bottom-right check. The unmasked control does not ask for the deterministic
    // algorithm, so the cuDNN 9.19 floor of the Blackwell deterministic one does not apply to it.

    for (bool const with_mask : {false, true}) {
        CAPTURE(with_mask);
        fe::graph::Graph graph;
        graph.set_io_data_type(fe::DataType_t::FP8_E4M3).set_intermediate_data_type(fp32).set_compute_data_type(fp32);
        auto bhsd = [&](std::string const& name) {
            return graph.tensor(fe::graph::Tensor_attributes()
                                    .set_name(name)
                                    .set_dim({b, h, s, d})
                                    .set_stride({s * h * d, d, h * d, 1}));
        };
        auto scalar = [&](std::string const& name) {
            return graph.tensor(fe::graph::Tensor_attributes()
                                    .set_name(name)
                                    .set_dim({1, 1, 1, 1})
                                    .set_stride({1, 1, 1, 1})
                                    .set_data_type(fp32));
        };
        auto stats = graph.tensor(fe::graph::Tensor_attributes()
                                      .set_name("Stats")
                                      .set_dim({b, h, s, 1})
                                      .set_stride({h * s, s, 1, 1})
                                      .set_data_type(fp32));
        auto options =
            fe::graph::SDPA_fp8_backward_attributes().set_causal_mask_bottom_right(true).set_attn_scale(0.125f);
        if (with_mask) {
            auto mask = graph.tensor(fe::graph::Tensor_attributes()
                                         .set_name("dropout_mask")
                                         .set_dim({b, h, s, s})
                                         .set_stride({h * s * s, s * s, s, 1})
                                         .set_data_type(fp32));
            options.set_dropout(mask, scalar("dropout_scale"), scalar("dropout_scale_inv"));
        }
        auto outputs = graph.sdpa_fp8_backward(bhsd("Q"),
                                               bhsd("K"),
                                               bhsd("V"),
                                               bhsd("O"),
                                               bhsd("dO"),
                                               stats,
                                               scalar("descale_q"),
                                               scalar("descale_k"),
                                               scalar("descale_v"),
                                               scalar("descale_o"),
                                               scalar("descale_dO"),
                                               scalar("descale_s"),
                                               scalar("descale_dP"),
                                               scalar("scale_s"),
                                               scalar("scale_dQ"),
                                               scalar("scale_dK"),
                                               scalar("scale_dV"),
                                               scalar("scale_dP"),
                                               options);
        for (int i = 0; i < 3; ++i) {
            outputs[i]->set_output(true).set_dim({b, h, s, d}).set_stride({s * h * d, d, h * d, 1});
        }
        for (int i = 3; i < 7; ++i) {
            outputs[i]->set_output(true).set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1}).set_data_type(fp32);
        }

        auto status = graph.validate();
        INFO(status.get_message());
        if (with_mask) {
            REQUIRE(status.get_code() == fe::error_code_t::GRAPH_NOT_SUPPORTED);
            REQUIRE(status.get_message().find(id) != std::string::npos);
        } else {
            REQUIRE(status.is_good());
        }
    }
}

namespace {
namespace fe       = cudnn_frontend;
using EngineConfig = std::pair<int64_t, std::unordered_map<fe::KnobType_t, int64_t>>;

enum class Gradients {
    DENSE_FP8,              // unragged, FP8 gradients
    RAGGED_HALF,            // ragged, gradients typed FP16
    RAGGED_INHERITED_HALF,  // ragged, untyped gradients under an FP16 graph IO type, FP8 inputs typed explicitly
};

// The backend FP8 SDPA backward at D128, B1, H2, S512, causal, validated twice and lowered. A ragged graph takes
// ragged Q/K/V/O/dO/dQ/dK/dV with a padding mask.
std::unique_ptr<fe::graph::Graph>
fp8_sdpa_backward_graph(cudnnHandle_t handle, bool deterministic, Gradients gradients) {
    int64_t const b = 1, h = 2, s = 512, d = 128;
    auto const fp32                  = fe::DataType_t::FLOAT;
    bool const ragged_half_gradients = gradients != Gradients::DENSE_FP8;
    bool const inherited             = gradients == Gradients::RAGGED_INHERITED_HALF;
    auto graph                       = std::make_unique<fe::graph::Graph>();
    graph->set_io_data_type(inherited ? fe::DataType_t::HALF : fe::DataType_t::FP8_E4M3)
        .set_intermediate_data_type(fp32)
        .set_compute_data_type(fp32);
    auto int32 = [&](std::string const& name, int64_t n) {
        return graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name(name)
                                 .set_dim({n, 1, 1, 1})
                                 .set_stride({1, 1, 1, 1})
                                 .set_data_type(fe::DataType_t::INT32));
    };
    auto const ragged_offset = ragged_half_gradients ? int32("ragged_offset", b + 1) : nullptr;
    auto bhsd                = [&](std::string const& name) {
        auto t = graph->tensor(
            fe::graph::Tensor_attributes().set_name(name).set_dim({b, h, s, d}).set_stride({s * h * d, d, h * d, 1}));
        if (ragged_offset) t->set_ragged_offset(ragged_offset);
        if (inherited) t->set_data_type(fe::DataType_t::FP8_E4M3);
        return t;
    };
    auto scalar = [&](std::string const& name) {
        return graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name(name)
                                 .set_dim({1, 1, 1, 1})
                                 .set_stride({1, 1, 1, 1})
                                 .set_data_type(fp32));
    };
    auto stats   = graph->tensor(fe::graph::Tensor_attributes()
                                   .set_name("Stats")
                                   .set_dim({b, h, s, 1})
                                   .set_stride({h * s, s, 1, 1})
                                   .set_data_type(fp32));
    auto options = fe::graph::SDPA_fp8_backward_attributes()
                       .set_causal_mask(true)
                       .set_attn_scale(0.125f)
                       .set_deterministic_algorithm(deterministic);
    if (ragged_half_gradients) {
        options.set_padding_mask(true).set_seq_len_q(int32("seq_len_q", b)).set_seq_len_kv(int32("seq_len_kv", b));
    }
    auto outputs = graph->sdpa_fp8_backward(bhsd("Q"),
                                            bhsd("K"),
                                            bhsd("V"),
                                            bhsd("O"),
                                            bhsd("dO"),
                                            stats,
                                            scalar("descale_q"),
                                            scalar("descale_k"),
                                            scalar("descale_v"),
                                            scalar("descale_o"),
                                            scalar("descale_dO"),
                                            scalar("descale_s"),
                                            scalar("descale_dP"),
                                            scalar("scale_s"),
                                            scalar("scale_dQ"),
                                            scalar("scale_dK"),
                                            scalar("scale_dV"),
                                            scalar("scale_dP"),
                                            options);
    for (int i = 0; i < 3; ++i) {
        outputs[i]->set_output(true).set_dim({b, h, s, d}).set_stride({s * h * d, d, h * d, 1});
        if (ragged_half_gradients) outputs[i]->set_ragged_offset(ragged_offset);
        if (gradients == Gradients::RAGGED_HALF) outputs[i]->set_data_type(fe::DataType_t::HALF);
    }
    for (int i = 3; i < 7; ++i) {
        outputs[i]->set_output(true).set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1}).set_data_type(fp32);
    }
    REQUIRE(graph->validate().is_good());
    REQUIRE(graph->validate().is_good());
    REQUIRE(graph->build_operation_graph(handle).is_good());
    return graph;
}

std::vector<EngineConfig>
listed_configs(fe::graph::Graph& graph) {
    std::vector<EngineConfig> configs;
    for (int64_t i = 0; i < graph.get_execution_plan_count(); ++i) {
        EngineConfig config;
        REQUIRE(graph.get_engine_and_knobs_at_index(i, config.first, config.second).is_good());
        configs.push_back(config);
    }
    return configs;
}

// The deterministic bprop config is the only one with STAGES 2.
bool
is_deterministic_config(EngineConfig const& config) {
    auto const stages = config.second.find(fe::KnobType_t::STAGES);
    return stages != config.second.end() && stages->second == 2;
}
}  // namespace

TEST_CASE("SDPA FP8 backward revalidation and replay keep the caller's determinism request",
          "[graph][sdpa][fp8][validate]") {
    int device = 0;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess);
    cudaDeviceProp prop{};
    REQUIRE(cudaGetDeviceProperties(&prop, device) == cudaSuccess);
    if (prop.major != 10 || fe::detail::get_backend_version() < 91900) {
        SKIP("the Blackwell deterministic FP8 backward config needs compute capability 10.x and cuDNN 9.19+");
    }
    cudnnHandle_t handle;
    REQUIRE(cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS);

    // The heuristics offer their own config for the unragged D128 graph, so it stays a candidate unless the caller
    // asked for determinism; validating twice must not turn the unset request into a deterministic one.
    auto unset = fp8_sdpa_backward_graph(handle, false, Gradients::DENSE_FP8);
    REQUIRE(unset->create_execution_plans({fe::HeurMode_t::A}).is_good());
    auto const unset_configs        = listed_configs(*unset);
    auto const deterministic_config = std::find_if(unset_configs.begin(), unset_configs.end(), is_deterministic_config);
    auto const other_config = std::find_if_not(unset_configs.begin(), unset_configs.end(), is_deterministic_config);
    INFO("plans listed for an unset request: " << unset_configs.size());
    REQUIRE(deterministic_config != unset_configs.end());
    REQUIRE(other_config != unset_configs.end());

    // The other configs return a wrong ragged FP16 dQ (also when dQ takes FP16 from the graph IO type), so even an
    // unset request lists only the deterministic one there.
    for (auto const& [deterministic, gradients] : {std::make_pair(true, Gradients::DENSE_FP8),
                                                   std::make_pair(false, Gradients::RAGGED_HALF),
                                                   std::make_pair(false, Gradients::RAGGED_INHERITED_HALF)}) {
        CAPTURE(deterministic, static_cast<int>(gradients));
        auto graph = fp8_sdpa_backward_graph(handle, deterministic, gradients);
        REQUIRE(graph->create_execution_plans({fe::HeurMode_t::A}).is_good());
        auto const configs = listed_configs(*graph);
        REQUIRE(!configs.empty());
        for (auto const& config : configs) {
            CHECK(is_deterministic_config(config));
        }
    }

    // A saved (engine ID, knobs) tuple replayed on a graph passes the same admission.
    auto replay = [&](bool deterministic, Gradients gradients, EngineConfig const& config) {
        auto graph  = fp8_sdpa_backward_graph(handle, deterministic, gradients);
        auto status = graph->create_execution_plan(config.first, config.second);
        INFO(status.get_message());
        return std::make_pair(status.get_code(), graph->get_execution_plan_count());
    };
    auto partial = *deterministic_config;
    partial.second.erase(fe::KnobType_t::STAGES);

    auto const accepted = std::make_pair(fe::error_code_t::OK, int64_t{1});
    auto const refused  = std::make_pair(fe::error_code_t::GRAPH_NOT_SUPPORTED, int64_t{0});
    CHECK(replay(false, Gradients::DENSE_FP8, *other_config) == accepted);
    CHECK(replay(true, Gradients::DENSE_FP8, *deterministic_config) == accepted);
    CHECK(replay(true, Gradients::DENSE_FP8, *other_config) == refused);
    CHECK(replay(true, Gradients::DENSE_FP8, partial) == refused);
    for (auto const gradients : {Gradients::RAGGED_HALF, Gradients::RAGGED_INHERITED_HALF}) {
        CAPTURE(static_cast<int>(gradients));
        CHECK(replay(false, gradients, *deterministic_config) == accepted);
        CHECK(replay(false, gradients, *other_config) == refused);
    }
    cudnnDestroy(handle);
}

TEST_CASE("Rmsnorm forward without scale", "[graph][rmsnorm][validate]") {
    namespace fe = cudnn_frontend;

    auto make = [](std::vector<int64_t> x_dim, fe::NormFwdPhase_t phase, std::vector<int64_t> inv_var_dim) {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
        std::vector<int64_t> x_stride(x_dim.size(), 1);
        for (int i = static_cast<int>(x_dim.size()) - 2; i >= 0; i--) x_stride[i] = x_stride[i + 1] * x_dim[i + 1];
        auto X       = graph->tensor(fe::graph::Tensor_attributes().set_name("X").set_dim(x_dim).set_stride(x_stride));
        auto epsilon = graph->tensor(1e-5f);
        auto options = fe::graph::Rmsnorm_attributes().set_forward_phase(phase).set_epsilon(epsilon);
        auto [Y, inv_var] = graph->rmsnorm(X, nullptr, options);
        Y->set_output(true);
        if (inv_var) {
            inv_var->set_output(true);
            if (!inv_var_dim.empty()) {
                std::vector<int64_t> s(inv_var_dim.size(), 1);
                for (int i = static_cast<int>(inv_var_dim.size()) - 2; i >= 0; i--)
                    s[i] = s[i + 1] * inv_var_dim[i + 1];
                inv_var->set_dim(inv_var_dim).set_stride(s);
            }
        }
        return std::make_pair(graph, inv_var);
    };

    // One non-unit axis after the first: unambiguous. Training used to dereference the null scale here.
    for (auto phase : {fe::NormFwdPhase_t::INFERENCE, fe::NormFwdPhase_t::TRAINING}) {
        auto [graph, inv_var] = make({64, 128, 1, 1}, phase, {});
        REQUIRE(graph->validate().is_good());
        if (inv_var) REQUIRE(inv_var->get_dim() == std::vector<int64_t>{64, 1, 1, 1});
    }

    // {B, S, H}: the backend's inference default and the inferred INV_VARIANCE disagree, so refuse.
    for (auto phase : {fe::NormFwdPhase_t::INFERENCE, fe::NormFwdPhase_t::TRAINING}) {
        auto status = make({4, 16, 128}, phase, {}).first->validate();
        REQUIRE(status.get_code() == fe::error_code_t::INVALID_VALUE);
    }

    // Explicit INV_VARIANCE dims state the axes.
    REQUIRE(make({4, 16, 128}, fe::NormFwdPhase_t::TRAINING, {4, 16, 1}).first->validate().is_good());
}

TEST_CASE("Rmsnorm and Layernorm backward without scale", "[graph][rmsnorm][layernorm][validate]") {
    namespace fe = cudnn_frontend;

    auto packed = [](std::vector<int64_t> const& d) {
        std::vector<int64_t> s(d.size(), 1);
        for (int i = static_cast<int>(d.size()) - 2; i >= 0; i--) s[i] = s[i + 1] * d[i + 1];
        return s;
    };
    std::vector<int64_t> const x_dim = {4, 16, 128}, stats_dim = {4, 16, 1};
    auto make_graph = [] {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
        return graph;
    };
    auto tensor = [&](std::shared_ptr<fe::graph::Graph>& graph, char const* name, std::vector<int64_t> const& d) {
        return graph->tensor(fe::graph::Tensor_attributes().set_name(name).set_dim(d).set_stride(packed(d)));
    };

    // These used to dereference the null scale. The stats dims state the axes, so no scale is needed.
    for (bool dbias : {false, true}) {
        auto graph               = make_graph();
        auto [DX, DScale, DBias] = graph->rmsnorm_backward(tensor(graph, "DY", x_dim),
                                                           tensor(graph, "X", x_dim),
                                                           nullptr,
                                                           tensor(graph, "inv_var", stats_dim),
                                                           fe::graph::Rmsnorm_backward_attributes().has_dbias(dbias));
        DX->set_output(true);
        REQUIRE(DScale == nullptr);
        REQUIRE(DBias == nullptr);
        // DBIAS needs a scale to take its dims from.
        REQUIRE(graph->validate().get_code() == (dbias ? fe::error_code_t::INVALID_VALUE : fe::error_code_t::OK));
        if (!dbias) REQUIRE(DX->get_dim() == x_dim);
    }

    auto graph = make_graph();
    auto [DX, DScale, DBias] =
        graph->layernorm_backward(tensor(graph, "DY", x_dim),
                                  tensor(graph, "X", x_dim),
                                  nullptr,
                                  fe::graph::Layernorm_backward_attributes().set_saved_mean_and_inv_variance(
                                      tensor(graph, "mean", stats_dim), tensor(graph, "inv_var", stats_dim)));
    DX->set_output(true);
    REQUIRE(DScale == nullptr);
    REQUIRE(DBias == nullptr);
    REQUIRE(graph->validate().is_good());
    REQUIRE(DX->get_dim() == x_dim);
}

TEST_CASE("Layernorm forward with optional scale and bias", "[graph][layernorm][validate]") {
    namespace fe = cudnn_frontend;

    // affine: 0 = scale only, 1 = bias only, 2 = neither (scale/bias over the last axis)
    auto make = [](std::vector<int64_t> x_dim, fe::NormFwdPhase_t phase, int affine, std::vector<int64_t> stats_dim) {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
        auto packed = [](std::vector<int64_t> const& d) {
            std::vector<int64_t> s(d.size(), 1);
            for (int i = static_cast<int>(d.size()) - 2; i >= 0; i--) s[i] = s[i + 1] * d[i + 1];
            return s;
        };
        auto X = graph->tensor(fe::graph::Tensor_attributes().set_name("X").set_dim(x_dim).set_stride(packed(x_dim)));
        std::vector<int64_t> affine_dim(x_dim.size(), 1);
        affine_dim.back() = x_dim.back();
        auto make_affine  = [&](char const* name) {
            return graph->tensor(
                fe::graph::Tensor_attributes().set_name(name).set_dim(affine_dim).set_stride(packed(affine_dim)));
        };
        std::shared_ptr<fe::graph::Tensor_attributes> scale = affine == 0 ? make_affine("scale") : nullptr;
        std::shared_ptr<fe::graph::Tensor_attributes> bias  = affine == 1 ? make_affine("bias") : nullptr;
        auto epsilon                                        = graph->tensor(1e-5f);
        auto options            = fe::graph::Layernorm_attributes().set_forward_phase(phase).set_epsilon(epsilon);
        auto [Y, mean, inv_var] = graph->layernorm(X, scale, bias, options);
        Y->set_output(true);
        for (auto const& T : {mean, inv_var}) {
            if (!T) continue;
            T->set_output(true).set_data_type(fe::DataType_t::FLOAT);
            if (!stats_dim.empty()) T->set_dim(stats_dim).set_stride(packed(stats_dim));
        }
        return std::make_tuple(graph, mean, inv_var);
    };

    for (auto phase : {fe::NormFwdPhase_t::INFERENCE, fe::NormFwdPhase_t::TRAINING}) {
        // Scale without bias (LayerNorm(bias=False)). This used to dereference the null bias.
        auto [graph, mean, inv_var] = make({4, 16, 128}, phase, 0, {});
        REQUIRE(graph->validate().is_good());
        if (inv_var) REQUIRE(inv_var->get_dim() == std::vector<int64_t>{4, 16, 1});

        // The backend refuses a bias without a scale; say so before it does.
        REQUIRE(std::get<0>(make({4, 16, 128}, phase, 1, {}))->validate().get_code() ==
                fe::error_code_t::INVALID_VALUE);

        // Neither: unambiguous with one non-unit axis after the first, refused otherwise (as for rmsnorm).
        auto [plain, plain_mean, plain_inv_var] = make({64, 128, 1, 1}, phase, 2, {});
        REQUIRE(plain->validate().is_good());
        if (plain_inv_var) REQUIRE(plain_inv_var->get_dim() == std::vector<int64_t>{64, 1, 1, 1});
        REQUIRE(std::get<0>(make({4, 16, 128}, phase, 2, {}))->validate().get_code() ==
                fe::error_code_t::INVALID_VALUE);
    }

    // Explicit stats dims state the axes.
    REQUIRE(std::get<0>(make({4, 16, 128}, fe::NormFwdPhase_t::TRAINING, 2, {4, 16, 1}))->validate().is_good());

    // Dims set on one stat are enough: the other takes them. Stats with different dims are refused.
    for (int set_mean : {0, 1}) {
        auto [graph, mean, inv_var] = make({4, 16, 128}, fe::NormFwdPhase_t::TRAINING, 2, {});
        (set_mean ? mean : inv_var)->set_dim({4, 16, 1}).set_stride({16, 1, 1});
        REQUIRE(graph->validate().is_good());
        REQUIRE(mean->get_dim() == std::vector<int64_t>{4, 16, 1});
        REQUIRE(inv_var->get_dim() == std::vector<int64_t>{4, 16, 1});
    }
    for (int affine : {0, 2}) {
        auto [graph, mean, inv_var] = make({4, 16, 128}, fe::NormFwdPhase_t::TRAINING, affine, {});
        mean->set_dim({4, 16, 1}).set_stride({16, 1, 1});
        inv_var->set_dim({4, 1, 1}).set_stride({1, 1, 1});
        REQUIRE(graph->validate().get_code() == fe::error_code_t::INVALID_VALUE);
    }
}

TEST_CASE("AdaLayernorm forward without bias", "[graph][adalayernorm][validate]") {
    namespace fe = cudnn_frontend;

    for (auto phase : {fe::NormFwdPhase_t::INFERENCE, fe::NormFwdPhase_t::TRAINING}) {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
        auto X = graph->tensor(
            fe::graph::Tensor_attributes().set_name("X").set_dim({4, 16, 128}).set_stride({16 * 128, 128, 1}));
        auto scale = graph->tensor(
            fe::graph::Tensor_attributes().set_name("scale").set_dim({4, 1, 128}).set_stride({128, 128, 1}));
        auto epsilon = graph->tensor(1e-5f);
        auto options = fe::graph::AdaLayernorm_attributes().set_forward_phase(phase).set_epsilon(epsilon);
        // The Python binding has always defaulted bias to None; the C++ node used to dereference it.
        auto [Y, mean, inv_var] = graph->adalayernorm(X, scale, nullptr, options);
        Y->set_output(true);
        if (mean) mean->set_output(true).set_data_type(fe::DataType_t::FLOAT);
        if (inv_var) inv_var->set_output(true).set_data_type(fe::DataType_t::FLOAT);
        REQUIRE(graph->validate().is_good());
    }
}
