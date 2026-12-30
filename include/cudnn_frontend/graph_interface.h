/*
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <tuple>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <string>

#include "../cudnn_frontend_version.h"
#include "node/batchnorm.h"
#include "node/batchnorm_inference.h"
#include "node/bn_finalize.h"
#include "node/conv_fprop.h"
#include "node/conv_dgrad.h"
#include "node/conv_wgrad.h"
#include "node/dbn.h"
#include "node/dln.h"
#include "node/dbn_weight.h"
#include "node/genstats.h"
#include "node/layernorm.h"
#include "node/adaptive_layernorm.h"
#include "node/instancenorm.h"
#include "node/rmsnorm.h"
#include "node/rope.h"
#include "node/rope_backward.h"
#include "node/resample.h"
#include "node/reshape.h"
#include "node/slice.h"
#include "node/transpose.h"
// #include "node/scaled_dot_product_attention.h"
#include "node/scaled_dot_product_flash_attention.h"
#include "node/sdpa_fp8_bwd.h"
#include "node/block_scale_quantize.h"
#include "node/block_scale_dequantize.h"
#include "node/concatenate.h"
#include "node/moe_grouped_matmul.h"
#include "node/moe_grouped_matmul_bwd.h"
#include "node/custom_reduction.h"

#include "backend/backend_descriptor.h"
#include "plans.h"
#include "knobs.h"
#include "graph_helpers.h"
#include "backend/kernel_cache.h"
#include "utils/plan_metadata.h"

namespace cudnn_frontend::graph {

class Graph : public ICudnn, public INode {
   private:
    static constexpr char const *GRAPH_JSON_VERSION = "2.0";

#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
    static error_t
    check_graph_json_version(json const &j) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(!j.contains("json_version") || !j["json_version"].is_string() ||
                                           j["json_version"].get<std::string>() != GRAPH_JSON_VERSION,
                                       error_code_t::UNSUPPORTED_GRAPH_FORMAT,
                                       "Unsupported graph JSON version. Expected " + std::string(GRAPH_JSON_VERSION));
        return {error_code_t::OK, ""};
    }
#endif

    std::unordered_set<std::shared_ptr<Tensor_attributes>> full_graph_inputs;
    int64_t fe_workspace_size = 0;
    uint64_t gid;

    std::unordered_set<std::shared_ptr<Tensor_attributes>> deserialized_tensor_properties;
    std::unordered_map<uid_t, pass_by_values_t> deserialized_pass_by_value;
    std::unordered_set<uid_t> deserialized_runtime_scalar_uids;
    bool runtime_scalar_ownership_recorded = true;  // false: loaded from a payload without runtime_scalar_uids
    std::unordered_map<uid_t, std::tuple<int64_t, int64_t, std::vector<float>>> deserialized_workspace_modifications;
    AlignedOperands deserialized_aligned_operands;

    // Cached values computed during build/deserialize, used during execute to avoid repeated collection.
    // These are mutable because execute() is const but needs non-const access for pointer extraction.
    mutable std::unordered_map<uid_t, pass_by_values_t> cached_pass_by_value;
    mutable std::unordered_map<uid_t, std::tuple<int64_t, int64_t, std::vector<float>>> cached_workspace_modifications;
    // How many entries of cached_workspace_modifications need a frontend CUDA
    // graph node (operation_type 0 == memcpy, 1 == memset). Counted once when the
    // cache is filled, and used by the direct-population eligibility check.
    int64_t cached_node_producing_workspace_modifications = 0;
    // uid -> byte alignment execute() enforces on the caller's pointer (SDPA operands, #1571).
    mutable AlignedOperands cached_aligned_operands;

    // Override checks need each operand's addressing mode as well as its alignment.
    // Cache it with the existing values so execute still needs only one UID lookup.
    std::unordered_map<uid_t, std::tuple<int64_t, int64_t, bool>> cached_aligned_stride_operands;

    error_t
    refresh_aligned_stride_operands_(std::unordered_set<uid_t> const &ragged_uids = {}) {
        cached_aligned_stride_operands.clear();
        for (auto const &[uid, value] : cached_aligned_operands) {
            cached_aligned_stride_operands.emplace(
                uid, std::make_tuple(value.first, value.second, ragged_uids.count(uid) != 0));
        }
        if (cached_aligned_stride_operands.empty()) {
            return {error_code_t::OK, ""};
        }
        std::vector<std::shared_ptr<Tensor_attributes>> tensors;
        CHECK_CUDNN_FRONTEND_ERROR(collect_tensor_attributes_subtree(tensors));
        tensors.insert(tensors.end(), full_graph_inputs.begin(), full_graph_inputs.end());
        tensors.insert(tensors.end(), full_graph_outputs.begin(), full_graph_outputs.end());
        tensors.insert(tensors.end(), deserialized_tensor_properties.begin(), deserialized_tensor_properties.end());
        for (auto const &tensor : tensors) {
            if (tensor && tensor->get_ragged_offset()) {
                auto it = cached_aligned_stride_operands.find(tensor->get_uid());
                if (it != cached_aligned_stride_operands.end()) {
                    std::get<2>(it->second) = true;
                }
            }
        }
        return {error_code_t::OK, ""};
    }

    // Host sources of the host-to-device copies among cached_workspace_modifications (operation 0, e.g.
    // ALiBi slopes), keyed by uid, in immutable shared storage. A CUDA graph that copies from them, whether
    // recorded by populate_cuda_graph()/update_cuda_graph() or by stream capture of execute(), holds a
    // reference to this storage (a CUDA user object), so it may outlive this Graph.
    //
    // The storage is pageable. Current drivers write a 1-D pageable host-to-device copy of up to 64 KiB
    // straight into the command stream at launch, so neither execute() nor a CUDA graph replay waits for
    // prior work; larger pageable copies may stall on the driver's staging buffers. These arrays (one
    // float per head, one int per batch entry) stay far below that. A much larger one should be uploaded
    // to device memory once instead, or pinned; pinned memory must then be freed through the deferred
    // release path, never from the user-object destructor, which may not call CUDA.
    using host_copy_sources_t                                    = std::unordered_map<uid_t, std::vector<float>>;
    std::shared_ptr<host_copy_sources_t const> host_copy_sources = std::make_shared<host_copy_sources_t const>();
    mutable cudnn_frontend::detail::CudaGraphRetainedResource host_copy_sources_retention;

    // set_cuda_graph_retention(), if called; see get_cuda_graph_retention().
    std::optional<CudaGraphRetention_t> cuda_graph_retention;

    // Whether a plan or the OSS engine was queued, or a plan saved without the flag was restored, while
    // set_disable_cooperative was off. Such a plan may need every CTA resident, so setting the flag afterwards
    // declines check_support(), the builds and execution instead of ignoring it.
    bool queued_without_disable_cooperative = false;

    // Rebuild host_copy_sources from cached_workspace_modifications.
    void
    refresh_host_copy_sources_() {
        auto sources = std::make_shared<host_copy_sources_t>();
        for (auto const &[uid, data] : cached_workspace_modifications) {
            if (std::get<0>(data) == 0) {
                sources->emplace(uid, std::get<2>(data));
            }
        }
        host_copy_sources = std::move(sources);
        // CUDA graphs recorded against the previous storage keep their own references to it.
        host_copy_sources_retention = cudnn_frontend::detail::CudaGraphRetainedResource{};
    }

    // The host source of the host-to-device copy for `uid`, or nullptr if there is none.
    float const *
    host_copy_source_(uid_t uid) const {
        auto it = host_copy_sources->find(uid);
        return it == host_copy_sources->end() ? nullptr : it->second.data();
    }

    std::shared_ptr<void>
    host_copy_sources_payload_() const {
        return std::const_pointer_cast<host_copy_sources_t>(host_copy_sources);
    }

    // char: 'x'=hex, 'd'=decimal, 'b'=base64
    std::vector<std::pair<std::shared_ptr<Tensor_attributes>, char>> tensors_to_dump;

    error_t
    collect_assigned_uid(std::shared_ptr<Tensor_attributes> const &tensor,
                         std::unordered_set<Tensor_attributes::uid_t> &used_uids,
                         std::unordered_set<Tensor_attributes const *> &visited_tensors) const {
        for (auto current = tensor; current != nullptr && visited_tensors.insert(current.get()).second;
             current      = current->get_ragged_offset()) {
            if (current->has_uid()) {
                auto uid = current->get_uid();
                RETURN_CUDNN_FRONTEND_ERROR_IF(used_uids.find(uid) != used_uids.end(),
                                               error_code_t::INVALID_VALUE,
                                               "uid " + std::to_string(uid) + " for tensor named " +
                                                   current->get_name() +
                                                   " has been already assigned to another tensor.");
                used_uids.insert(uid);
            }
        }
        return {error_code_t::OK, ""};
    }

    error_t
    assign_tensor_uid(std::shared_ptr<Tensor_attributes> const &tensor,
                      std::unordered_set<Tensor_attributes::uid_t> &used_uids,
                      std::unordered_set<Tensor_attributes const *> &visited_tensors) const {
        for (auto current = tensor; current != nullptr && visited_tensors.insert(current.get()).second;
             current      = current->get_ragged_offset()) {
            if (current->has_uid() == false) {
                Tensor_attributes::uid_t uid = 1;
                while (used_uids.find(uid) != used_uids.end()) {
                    ++uid;
                }
                current->set_uid(uid);
                used_uids.insert(uid);
                CUDNN_FE_LOG_LABEL_ENDL("INFO: Assigned UID " << current->get_uid() << " to tensor named '"
                                                              << current->get_name() << "'.");
            }
        }
        return {error_code_t::OK, ""};
    }

    error_t
    assign_uids() const {
        std::unordered_set<Tensor_attributes::uid_t> used_uids;
        std::unordered_set<Tensor_attributes const *> visited_tensors;
        std::vector<std::shared_ptr<Tensor_attributes>> tensors;

        CHECK_CUDNN_FRONTEND_ERROR(collect_tensor_attributes_subtree(tensors));
        for (auto const &input : full_graph_inputs) {
            tensors.push_back(input);
        }
        for (auto const &output : full_graph_outputs) {
            tensors.push_back(output);
        }

        for (auto const &tensor : tensors) {
            CHECK_CUDNN_FRONTEND_ERROR(collect_assigned_uid(tensor, used_uids, visited_tensors));
        }
        visited_tensors.clear();
        for (auto const &tensor : tensors) {
            CHECK_CUDNN_FRONTEND_ERROR(assign_tensor_uid(tensor, used_uids, visited_tensors));
        }

        return {error_code_t::OK, ""};
    }

    error_t
    log_tensors_to_dump_(cudnnHandle_t handle,
                         std::unordered_map<int64_t, void *> const &tensor_uid_to_pointer_map) const {
        if (!isLoggingTensorDumpEnabled()) {
            return {error_code_t::OK, ""};
        }

        for (auto const &[uid, ptr] : tensor_uid_to_pointer_map) {
            CHECK_CUDNN_FRONTEND_ERROR(detail::log_variant_pack_memory_type(uid, ptr));
        }

        cudaStream_t stream;
        _CUDNN_CHECK_CUDNN_ERROR(detail::get_stream(handle, &stream));
        for (auto const &[tensor, fmt] : tensors_to_dump) {
            auto it = tensor_uid_to_pointer_map.find(tensor->get_uid());
            if (it != tensor_uid_to_pointer_map.end()) {
                auto const &dims    = tensor->get_dim();
                size_t num_elements = 1;
                for (auto d : dims) num_elements *= static_cast<size_t>(d);
                size_t elem_size = detail::get_data_type_size(tensor->get_data_type());
                CHECK_CUDNN_FRONTEND_ERROR(detail::log_dump_tensor_content(
                    it->first, tensor->get_name(), it->second, num_elements, elem_size, fmt, stream));
            }
        }

        return {error_code_t::OK, ""};
    }

    error_t
    log_tensors_to_dump_(cudnnHandle_t handle,
                         std::vector<int64_t> const &tensor_uids,
                         void *const *tensor_ptrs) const {
        if (!isLoggingTensorDumpEnabled()) {
            return {error_code_t::OK, ""};
        }

        std::unordered_map<uid_t, void *> tensor_uid_to_pointer_map;
        tensor_uid_to_pointer_map.reserve(tensor_uids.size());
        for (size_t i = 0; i < tensor_uids.size(); i++) {
            if (tensor_ptrs[i] != nullptr) {
                tensor_uid_to_pointer_map.emplace(tensor_uids[i], tensor_ptrs[i]);
            }
        }

        return log_tensors_to_dump_(handle, tensor_uid_to_pointer_map);
    }

    error_t
    pre_validate_node() const override final {
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            (context.get_dynamic_shape_enabled() || kernel_cache != nullptr) && detail::get_backend_version() < 90400,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "Dynamic shapes or kernel caching enabled, but cuDNN version < 9.4!");
        RETURN_CUDNN_FRONTEND_ERROR_IF(((context.get_dynamic_shape_enabled() == false) && (kernel_cache != nullptr)),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "Kernel caching enabled but dynamic shapes is disabled");
        if (detail::get_backend_version() != detail::get_compiled_version()) {
            CUDNN_FE_LOG_LABEL_ENDL("INFO: The cuDNN version used at compilation ("
                                    << detail::get_compiled_version() << ") and the one used at runtime ("
                                    << detail::get_backend_version() << ") differ.");
        }
        return {error_code_t::OK, ""};
    }

    error_t
    infer_properties_node() override final {
        return {error_code_t::OK, ""};
    }

    error_t
    post_validate_node() const override final {
        return {error_code_t::OK, ""};
    }

    virtual error_t
    collect_pass_by_value_tensors_node(
        std::unordered_map<uid_t, pass_by_values_t> &pass_by_values) const override final {
        for (auto [uid, value] : deserialized_pass_by_value) {
            pass_by_values.emplace(uid, value);
        }
        return {error_code_t::OK, ""};
    }

    virtual error_t
    collect_tensors_in_workspace_node(
        std::unordered_map<Tensor_attributes::uid_t, std::tuple<int64_t, int64_t, std::vector<float>>>
            &worskspace_modifications,
        int64_t &) const override {
        for (auto [uid, value] : deserialized_workspace_modifications) {
            worskspace_modifications.emplace(uid, value);
        }
        return {error_code_t::OK, ""};
    }

    virtual error_t
    collect_aligned_operands_node(AlignedOperands &aligned_operands) const override {
        for (auto const &[uid, value] : deserialized_aligned_operands) {
            aligned_operands[uid] = value;
        }
        return {error_code_t::OK, ""};
    }

    virtual error_t
    create_cudnn_tensors_node(
        std::unordered_map<int64_t, std::shared_ptr<cudnn_frontend::Tensor>> &) const override final {
        return {error_code_t::OK, ""};
    }

    error_t
    extend_tensor_map_with_workspace_tensors_(
        std::unordered_map<int64_t, void *> &tensor_to_pointer_map,
        void *workspace,
        std::unordered_map<uid_t, std::tuple<int64_t, int64_t, std::vector<float>>> const &worskspace_modifications)
        const {
        for (auto const &[uid, data] : worskspace_modifications) {
            tensor_to_pointer_map.emplace(uid, static_cast<char *>(workspace) + std::get<1>(data));
        }
        return {error_code_t::OK, ""};
    }

    error_t
    extend_tensor_map_with_pass_by_value_tensors_(
        std::unordered_map<int64_t, void *> &tensor_to_pointer_map,
        std::unordered_map<uid_t, pass_by_values_t> &tensor_to_pass_by_value) const {
        for (auto &[uid, value] : tensor_to_pass_by_value) {
            if (half *half_value_ptr = std::get_if<half>(&value)) {
                tensor_to_pointer_map.emplace(uid, half_value_ptr);
            } else if (nv_bfloat16 *nv_bfloat16_value_ptr = std::get_if<nv_bfloat16>(&value)) {
                tensor_to_pointer_map.emplace(uid, nv_bfloat16_value_ptr);
            } else if (int32_t *int32_t_value_ptr = std::get_if<int32_t>(&value)) {
                tensor_to_pointer_map.emplace(uid, int32_t_value_ptr);
            } else if (int64_t *int64_t_value_ptr = std::get_if<int64_t>(&value)) {
                tensor_to_pointer_map.emplace(uid, int64_t_value_ptr);
            } else if (float *float_value_ptr = std::get_if<float>(&value)) {
                tensor_to_pointer_map.emplace(uid, float_value_ptr);
            } else if (double *double_value_ptr = std::get_if<double>(&value)) {
                tensor_to_pointer_map.emplace(uid, double_value_ptr);
            } else {
                RETURN_CUDNN_FRONTEND_ERROR_IF(
                    true, error_code_t::INVALID_VARIANT_PACK, "Unexpected type for pass by value tensor.");
            }
        }
        return {error_code_t::OK, ""};
    }

    static error_t
    order_variant_pack_replacements(std::unordered_map<uid_t, std::pair<uid_t, int64_t>> const &replacements,
                                    std::vector<std::pair<uid_t, std::pair<uid_t, int64_t>>> &ordered) {
        ordered.clear();
        std::unordered_set<uid_t> destinations;
        for (auto const &[source, edge] : replacements) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                source == edge.first || edge.second < 0 || !destinations.insert(edge.first).second,
                error_code_t::INVALID_VALUE,
                "Variant-pack replacements have a cycle, negative offset or "
                "duplicate destination");
        }
        for (auto const &[source, edge] : replacements) {
            (void)edge;
            if (destinations.count(source) != 0) {
                continue;
            }
            auto current         = source;
            int64_t total_offset = 0;
            auto next            = replacements.find(current);
            while (next != replacements.end()) {
                RETURN_CUDNN_FRONTEND_ERROR_IF(next->second.second > std::numeric_limits<int64_t>::max() - total_offset,
                                               error_code_t::INVALID_VALUE,
                                               "Variant-pack replacement offset overflows");
                total_offset += next->second.second;
                ordered.emplace_back(next->first, next->second);
                current = next->second.first;
                next    = replacements.find(current);
            }
        }
        RETURN_CUDNN_FRONTEND_ERROR_IF(ordered.size() != replacements.size(),
                                       error_code_t::INVALID_VALUE,
                                       "Variant-pack replacements contain a cycle");
        return {error_code_t::OK, ""};
    }

    error_t
    make_variant_pack_replacements(
        std::unordered_map<int64_t, void *> &tensor_to_pointer_map,
        std::unordered_map<Tensor_attributes::uid_t, std::pair<Tensor_attributes::uid_t, int64_t>> replacements) const {
        std::vector<std::pair<uid_t, std::pair<uid_t, int64_t>>> ordered;
        CHECK_CUDNN_FRONTEND_ERROR(order_variant_pack_replacements(replacements, ordered));
        for (auto const &[from_uid, value] : ordered) {
            const auto &[to_uid, start_offset] = value;

            // Check if from_uid exists in the map
            auto it = tensor_to_pointer_map.find(from_uid);
            RETURN_CUDNN_FRONTEND_ERROR_IF(it == tensor_to_pointer_map.end(),
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Variant pack expected uid " + std::to_string(from_uid) + " but not found.");

            // Perform pointer arithmetic
            tensor_to_pointer_map[to_uid] = static_cast<void *>(static_cast<char *>(it->second) + start_offset);
        }
        return {error_code_t::OK, ""};
    }

    int64_t
    get_max_cudnn_workspace_size() const {
        return get_max_cudnn_workspace_size_node();
    }

    // Key: uid to replace in variant pack
    // Value: uid to replace with, start offset to add to pointer
    std::unordered_map<Tensor_attributes::uid_t, std::pair<Tensor_attributes::uid_t, int64_t>>
        variant_pack_replacements;

    error_t
    run_auxiliary_kernels(
        cudnnHandle_t handle,
        void *fe_workspace,
        std::unordered_map<uid_t, std::tuple<int64_t, int64_t, std::vector<float>>> &workspace_modifications) const {
        cudaStream_t stream;
        _CUDNN_CHECK_CUDNN_ERROR(detail::get_stream(handle, &stream));
        char *workspace = static_cast<char *>(fe_workspace);

        // If `stream` is being captured, the recorded host-to-device copies read their host sources on every
        // replay; give the CUDA graph being recorded a reference to them first (unless the application keeps
        // this graph alive itself: CudaGraphRetention_t::NONE).
        if (!host_copy_sources->empty() && get_cuda_graph_retention() == CudaGraphRetention_t::PER_GRAPH) {
            _CUDNN_CHECK_CUDA_ERROR(host_copy_sources_retention.retain_on_capturing_stream(
                stream, [this]() { return host_copy_sources_payload_(); }));
        }

        for (auto const &[uid, data] : workspace_modifications) {
            if (std::get<0>(data) == 0) {
                auto const &vec_data = std::get<2>(data);
                float const *source  = host_copy_source_(uid);
                RETURN_CUDNN_FRONTEND_ERROR_IF(source == nullptr,
                                               error_code_t::INVALID_VALUE,
                                               "No host source for workspace uid " + std::to_string(uid));
                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_mem_cpy_async(workspace + std::get<1>(data),
                                                                   source,
                                                                   vec_data.size() * sizeof(float),
                                                                   cudaMemcpyHostToDevice,
                                                                   stream));
            } else if (std::get<0>(data) == 1) {
                int64_t memset_size = (int64_t)std::get<2>(data)[0];
                _CUDNN_CHECK_CUDA_ERROR(
                    detail::cuda_mem_set_async(workspace + std::get<1>(data), 0, memset_size, stream));
            }
        }
        return {error_code_t::OK, ""};
    }

    size_t
    key(bool remove_shape) {
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
        json j;
        serialize(j);
        j.erase("gid");
        if (remove_shape) {
            for (auto &tensor : j["tensors"]) {
                tensor["dim"].clear();
                tensor["stride"].clear();
            }
        }
        return std::hash<json>{}(j);
#else
        CUDNN_FRONTEND_UNUSED(remove_shape);
        return 1;
#endif
    }

    // Private unified sdpa method - internal implementation for both FP16 and FP8 modes
    inline SDPA_attributes::SDPA_outputs
    sdpa_internal(std::shared_ptr<Tensor_attributes> q,
                  std::shared_ptr<Tensor_attributes> k,
                  std::shared_ptr<Tensor_attributes> v,
                  SDPA_attributes &&attributes) {
        // Set inputs
        attributes.inputs[SDPA_attributes::input_names::Q] = q;
        attributes.inputs[SDPA_attributes::input_names::K] = k;
        attributes.inputs[SDPA_attributes::input_names::V] = v;

        // Make required output tensors
        SDPA_attributes::SDPA_outputs sdpa_outputs;

        sdpa_outputs.O = attributes.outputs[SDPA_attributes::output_names::O] = output_tensor(attributes.name + "::O");

        if (attributes.generate_stats == true) {
            sdpa_outputs.Stats = attributes.outputs[SDPA_attributes::output_names::Stats] =
                output_tensor(attributes.name + "::Stats");
            // Stats is always computed and stored in FP32; setting it at creation keeps
            // fill_from_context from assigning the (possibly narrower) io data type.
            sdpa_outputs.Stats->set_data_type(DataType_t::FLOAT);
        }

        // Dropout mask dump (created conditionally based on dropout parameters)
        if (attributes.outputs.find(SDPA_attributes::output_names::RNG_DUMP) != attributes.outputs.end() &&
            attributes.outputs.at(SDPA_attributes::output_names::RNG_DUMP) != nullptr) {
            sdpa_outputs.RNG_DUMP = attributes.outputs[SDPA_attributes::output_names::RNG_DUMP];
        }

        // FP8-specific outputs (created conditionally based on FP8 scaling parameters)
        if (attributes.inputs.find(SDPA_attributes::input_names::Descale_S) != attributes.inputs.end() &&
            attributes.inputs.at(SDPA_attributes::input_names::Descale_S) != nullptr) {
            sdpa_outputs.Amax_S = attributes.outputs[SDPA_attributes::output_names::Amax_S] =
                output_tensor(attributes.name + "::Amax_S");
        }
        if (attributes.mma_core_mode == DataType_t::FP8_E4M3 || attributes.mma_core_mode == DataType_t::FP8_E5M2) {
            sdpa_outputs.Amax_O = attributes.outputs[SDPA_attributes::output_names::Amax_O] =
                output_tensor(attributes.name + "::Amax_O");
        }

        if (attributes.implementation == AttentionImplementation_t::AUTO) {
            // Sets attributes.implementation to a supporting implementation,
            // or leaves as AUTO if none found
            attributes._auto_select_implementation(context);
        }

        switch (attributes.implementation) {
            case AttentionImplementation_t::AUTO:
                throw std::runtime_error("No suitable implementation for given SDPA_attributes");
                break;
            case AttentionImplementation_t::COMPOSITE:
                sub_nodes.emplace_back(std::make_unique<CompositeSDPANode>(std::move(attributes), context));
                break;
            case AttentionImplementation_t::UNIFIED:
                sub_nodes.emplace_back(std::make_unique<UnifiedSDPANode>(std::move(attributes), context));
                break;
        }

        return sdpa_outputs;
    }

    // Register an OSS NVRTC engine for RmsNorm+SiLU by detecting the fusion pattern:
    //   RMSNormNode(X, SCALE) → Y → PointwiseNode(SWISH_FWD) → Z
    // Extracts tensor metadata and instantiates the appropriate arch-specific engine.
    error_t
    register_oss_rms_norm_silu_engine_() {
        // Scan sub_nodes for the RMSNorm → SiLU pattern
        Rmsnorm_attributes const *rmsnorm_attrs = nullptr;
        Pointwise_attributes const *swish_attrs = nullptr;
        std::shared_ptr<Tensor_attributes> swish_output;

        for (size_t i = 0; i + 1 < sub_nodes.size(); ++i) {
            // getType() + static_cast rather than dynamic_cast so this header compiles under
            // -fno-rtti / /GR-. RMSNORM and POINTWISE are distinct Type values, so this is an
            // exact substitute for the type-check the dynamic_casts performed.
            if (sub_nodes[i]->getType() != Type::RMSNORM) continue;
            auto *rmsnorm_node = static_cast<RMSNormNode *>(sub_nodes[i].get());

            if (sub_nodes[i + 1]->getType() != Type::POINTWISE) continue;
            auto *pointwise_node = static_cast<PointwiseNode *>(sub_nodes[i + 1].get());

            if (pointwise_node->attributes.get_mode() != PointwiseMode_t::SWISH_FWD) continue;

            // OSS engine only supports SiLU (Swish with beta=1.0).
            // Reject if beta is explicitly set to a non-1.0 value.
            auto beta = pointwise_node->attributes.get_swish_beta().value_or(1.0f);
            if (beta != 1.0f) continue;

            // Verify the RMSNorm output feeds into the pointwise input
            auto rmsnorm_y_it = rmsnorm_node->attributes.outputs.find(Rmsnorm_attributes::output_names::Y);
            if (rmsnorm_y_it == rmsnorm_node->attributes.outputs.end() || !rmsnorm_y_it->second) continue;

            auto swish_in0_it = pointwise_node->attributes.inputs.find(Pointwise_attributes::input_names::IN_0);
            if (swish_in0_it == pointwise_node->attributes.inputs.end() || !swish_in0_it->second) continue;

            // Check that RMSNorm output Y == SiLU input IN_0 (same tensor)
            if (rmsnorm_y_it->second->get_uid() != swish_in0_it->second->get_uid()) continue;

            // Pattern matched!
            rmsnorm_attrs = &rmsnorm_node->attributes;
            swish_attrs   = &pointwise_node->attributes;
            swish_output  = pointwise_node->attributes.outputs.at(Pointwise_attributes::output_names::OUT_0);
            break;
        }

        RETURN_CUDNN_FRONTEND_ERROR_IF(rmsnorm_attrs == nullptr || swish_attrs == nullptr,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "No RMSNorm → SiLU fusion pattern found for OPENSOURCE engine");

        // Only inference is supported (no mean/inv_variance output for training)
        RETURN_CUDNN_FRONTEND_ERROR_IF(rmsnorm_attrs->forward_phase != NormFwdPhase_t::INFERENCE,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "OSS RmsNorm+SiLU engine only supports INFERENCE phase");

        // Extract tensor metadata
        graph::Execution_plan_list::OssRmsNormSiluContext ctx;

        // X input tensor
        auto x_it = rmsnorm_attrs->inputs.find(Rmsnorm_attributes::input_names::X);
        RETURN_CUDNN_FRONTEND_ERROR_IF(x_it == rmsnorm_attrs->inputs.end() || !x_it->second,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "X tensor not found in RMSNorm node");

        // Input must be bf16 (the kernel always uses ITYPE = nv_bfloat16)
        auto x_dtype = x_it->second->get_data_type();
        RETURN_CUDNN_FRONTEND_ERROR_IF(x_dtype != DataType_t::BFLOAT16,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "OSS RmsNorm+SiLU engine requires BFLOAT16 input");

        ctx.x_uid  = x_it->second->get_uid();
        auto x_dim = x_it->second->get_dim();
        // X shape in NCHW: [N, C, H, W] where norm operates per-row (N) across columns (C*H*W)
        // num_tokens = N (first dim), C = product of remaining dims (C*H*W)
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            x_dim.size() < 2, error_code_t::GRAPH_NOT_SUPPORTED, "X tensor must have at least 2 dimensions");
        ctx.num_tokens = x_dim[0];
        ctx.C          = 1;
        for (size_t d = 1; d < x_dim.size(); ++d) {
            ctx.C *= x_dim[d];
        }
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            ctx.num_tokens <= 0 || ctx.C <= 0,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "Invalid problem dimensions: num_tokens=" + std::to_string(ctx.num_tokens) + " C=" + std::to_string(ctx.C));

        // SCALE (gamma) tensor — must be bf16 (kernel uses WTYPE = nv_bfloat16)
        auto scale_it = rmsnorm_attrs->inputs.find(Rmsnorm_attributes::input_names::SCALE);
        RETURN_CUDNN_FRONTEND_ERROR_IF(scale_it == rmsnorm_attrs->inputs.end() || !scale_it->second,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "SCALE tensor not found in RMSNorm node");
        RETURN_CUDNN_FRONTEND_ERROR_IF(scale_it->second->get_data_type() != DataType_t::BFLOAT16,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "OSS RmsNorm+SiLU engine requires BFLOAT16 scale weights");
        ctx.scale_uid = scale_it->second->get_uid();

        // BIAS (beta) tensor — optional
        auto bias_it = rmsnorm_attrs->inputs.find(Rmsnorm_attributes::input_names::BIAS);
        if (bias_it != rmsnorm_attrs->inputs.end() && bias_it->second) {
            ctx.bias_uid = bias_it->second->get_uid();
        }

        // EPSILON tensor
        auto eps_it = rmsnorm_attrs->inputs.find(Rmsnorm_attributes::input_names::EPSILON);
        RETURN_CUDNN_FRONTEND_ERROR_IF(eps_it == rmsnorm_attrs->inputs.end() || !eps_it->second,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "EPSILON tensor not found in RMSNorm node");
        ctx.epsilon_uid = eps_it->second->get_uid();

        // Output Z tensor (output of SiLU, not RMSNorm)
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            !swish_output, error_code_t::GRAPH_NOT_SUPPORTED, "Output tensor not found in SiLU node");
        ctx.y_uid = swish_output->get_uid();

        // Determine output dtype from the output tensor
        auto out_dtype = swish_output->get_data_type();
        if (out_dtype == DataType_t::BFLOAT16) {
            ctx.output_dtype = experimental::RmsNormSiluDtype::BF16;
        } else if (out_dtype == DataType_t::FP8_E4M3) {
            ctx.output_dtype = experimental::RmsNormSiluDtype::FP8;
        } else if (out_dtype == DataType_t::FP4_E2M1) {
            ctx.output_dtype = experimental::RmsNormSiluDtype::NVFP4;
        } else {
            return {error_code_t::GRAPH_NOT_SUPPORTED,
                    "OSS RmsNorm+SiLU engine supports BFLOAT16, FP8_E4M3, or "
                    "FP4_E2M1 output"};
        }

        // Detect SM version and instantiate the appropriate OSS engine
        int oss_device_ordinal = 0;
        experimental::detail::cuda_get_device(&oss_device_ordinal);
        int oss_major = 0;
        int oss_minor = 0;
        cudnn_frontend::detail::cuda_device_get_attribute(
            &oss_major, cudaDevAttrComputeCapabilityMajor, oss_device_ordinal);
        cudnn_frontend::detail::cuda_device_get_attribute(
            &oss_minor, cudaDevAttrComputeCapabilityMinor, oss_device_ordinal);
        int oss_sm = oss_major * 10 + oss_minor;

        std::shared_ptr<experimental::IOssNormEngine> engine;
        if (oss_sm >= 80) {
            engine = std::make_shared<experimental::Sm100RmsNormSiluEngine>();
        } else {
            return {error_code_t::GRAPH_NOT_SUPPORTED,
                    "RmsNorm+SiLU OSS engine requires SM80+, got SM" + std::to_string(oss_sm)};
        }

        plans.set_oss_rms_norm_silu_engine(engine);
        plans.set_oss_rms_norm_silu_context(std::move(ctx));

        return {error_code_t::OK, ""};
    }

   public:
    Graph() : INode(detail::Context{}) {
        static std::atomic<uint64_t> next_gid{1};
        gid = next_gid.fetch_add(1, std::memory_order_relaxed);
    }

    using UidBindings = std::unordered_map<Tensor_attributes::uid_t, void *>;

    // Legacy Slice (cuDNN < 9.22) binds its output to the source pointer plus an offset, as execute() does.
    // Derived per call and never written back, so a reused caller map re-derives from its current source;
    // a destination the caller binds itself wins.
    UidBindings
    derive_variant_pack_replacements_(UidBindings const &uid_to_device_ptrs) const {
        UidBindings derived;
        std::vector<std::pair<uid_t, std::pair<uid_t, int64_t>>> ordered;
        if (order_variant_pack_replacements(variant_pack_replacements, ordered).is_bad()) {
            return derived;
        }
        for (auto const &[from_uid, value] : ordered) {
            auto const &[to_uid, start_offset] = value;
            auto source                        = uid_to_device_ptrs.find(from_uid);
            if (uid_to_device_ptrs.count(to_uid) == 0) {
                if (source != uid_to_device_ptrs.end()) {
                    derived[to_uid] = static_cast<char *>(source->second) + start_offset;
                } else if (auto previous = derived.find(from_uid); previous != derived.end()) {
                    derived[to_uid] = static_cast<char *>(previous->second) + start_offset;
                }
            }
        }
        return derived;
    }

    // Recording adds scalar defaults and workspace addresses only to call-local storage.
    // Dense graphs with neither retain the allocation-free caller-map path.
    UidBindings &
    cuda_graph_bindings_(UidBindings &caller, UidBindings &local) const {
        if (cached_pass_by_value.empty() && cached_workspace_modifications.empty()) {
            return caller;
        }
        local = caller;
        return local;
    }

    static void *const *
    find_binding_(Tensor_attributes::uid_t uid, UidBindings const &uid_to_device_ptrs, UidBindings const &derived) {
        auto search = uid_to_device_ptrs.find(uid);
        if (search != uid_to_device_ptrs.end()) {
            return &search->second;
        }
        search = derived.find(uid);
        return search != derived.end() ? &search->second : nullptr;
    }

    // The CUDA-graph paths build their own variant pack, so they apply execute()'s pointer check here (#1571).
    error_t
    check_aligned_operand_pointers_(UidBindings const &uid_to_device_ptrs, UidBindings const &derived) const {
        for (auto const &[uid, alignment_and_bytes] : cached_aligned_operands) {
            int64_t const alignment = alignment_and_bytes.first;
            void *const *binding    = find_binding_(uid, uid_to_device_ptrs, derived);
            if (alignment <= 1 || binding == nullptr ||
                cached_workspace_modifications.find(uid) != cached_workspace_modifications.end()) {
                continue;
            }
            RETURN_CUDNN_FRONTEND_ERROR_IF(reinterpret_cast<uintptr_t>(*binding) % alignment != 0,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Uid " + std::to_string(uid) +
                                               ": device pointer is not aligned to the tensor's " +
                                               std::to_string(alignment) + "-byte alignment.");
        }
        return {error_code_t::OK, ""};
    }

    error_t
    update_cuda_graph(cudnnHandle_t handle,
                      std::unordered_map<std::shared_ptr<Tensor_attributes>, void *> &tensor_to_pointer_map,
                      void *workspace,
                      cudaGraph_t cudnn_cuda_graph) {
        // First get all the uids from the map
        std::unordered_map<Tensor_attributes::uid_t, void *> tensor_uid_to_pointer_map;
        tensor_uid_to_pointer_map.reserve(tensor_to_pointer_map.size());
        for (auto const &[tensor, pointer] : tensor_to_pointer_map) {
            tensor_uid_to_pointer_map.emplace(tensor->get_uid(), pointer);
        }

        return update_cuda_graph(handle, tensor_uid_to_pointer_map, workspace, cudnn_cuda_graph);
    }

    // Rejects a node of the wrong type before a type-specific CUDA call on it. A graph that populate_cuda_graph() did
    // not record is then refused without leaving a CUDA runtime error pending on the calling thread.
    error_t
    expect_cuda_graph_node_type_(cudaGraphNode_t node, cudaGraphNodeType expected) const {
        cudaGraphNodeType type;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_node_get_type(node, &type));
        RETURN_CUDNN_FRONTEND_ERROR_IF(type != expected,
                                       error_code_t::INVALID_VALUE,
                                       "cudnn_cuda_graph does not have the node layout that populate_cuda_graph() "
                                       "records.");
        return {error_code_t::OK, ""};
    }

    error_t
    update_cuda_graph(cudnnHandle_t handle,
                      std::unordered_map<Tensor_attributes::uid_t, void *> &caller_uid_to_device_ptrs,
                      void *workspace,
                      cudaGraph_t cudnn_cuda_graph) {
        CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());
        UidBindings local_bindings;
        auto &uid_to_device_ptrs = cuda_graph_bindings_(caller_uid_to_device_ptrs, local_bindings);
        // Initializes this cudnn graph
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            cudnn_cuda_graph == nullptr, error_code_t::INVALID_VALUE, "cudnn_cuda_graph should not be a nullptr");
        // Only a cuDNN execution plan can be recorded into a CUDA graph by this
        // API.
        RETURN_CUDNN_FRONTEND_ERROR_IF(plans.is_frontend_engine_candidate(),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "The selected engine is not backed by a cuDNN execution plan, so "
                                       "update_cuda_graph() cannot "
                                       "record it; capture execute() on a stream instead.");
        UidBindings const derived_bindings = derive_variant_pack_replacements_(uid_to_device_ptrs);
        CHECK_CUDNN_FRONTEND_ERROR(check_aligned_operand_pointers_(uid_to_device_ptrs, derived_bindings));

        size_t num_root_nodes;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_get_root_nodes(cudnn_cuda_graph, nullptr, &num_root_nodes));
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            num_root_nodes != 1, error_code_t::INVALID_VALUE, "cudnn_cuda_graph should have exactly 1 root node.");

        cudaGraphNode_t current_node = nullptr;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_get_root_nodes(cudnn_cuda_graph, &current_node, &num_root_nodes));

        ///////////////////////////////////////
        //// PASS BY VALUE TENSOR HANDLING ////
        ///////////////////////////////////////
        // Add pass_by_value data pointers to uid_to_pointer map.
        // Using cached values to avoid repeated tree traversal overhead.
        // cuda graph will keep a copy of the kernel parameters, meaning that at the
        // time of launching the cuda_graph executable, cached values being
        // deallocated does not affect these cpu values. No cuda graph nodes are
        // required for handling fe owned pass by value tensors.
        CHECK_CUDNN_FRONTEND_ERROR(bind_scalar_defaults_(uid_to_device_ptrs));

        ////////////////////////////
        //// WORKSPACE HANDLING ////
        ////////////////////////////
        // The memcpy nodes below read their host sources on every launch of the CUDA graph.
        if (!host_copy_sources->empty() && get_cuda_graph_retention() == CudaGraphRetention_t::PER_GRAPH) {
            _CUDNN_CHECK_CUDA_ERROR(host_copy_sources_retention.retain_on_graph(
                cudnn_cuda_graph, [this]() { return host_copy_sources_payload_(); }));
        }
        // Using cached workspace modifications to avoid repeated tree traversal.
        for (auto const &[uid, data] : cached_workspace_modifications) {
            const auto &[operation_type, offset, vec_data] = data;
            uid_to_device_ptrs[uid]                        = static_cast<char *>(workspace) + offset;

            // 0 means memcpy
            if (operation_type == 0) {
                CHECK_CUDNN_FRONTEND_ERROR(expect_cuda_graph_node_type_(current_node, cudaGraphNodeTypeMemcpy));
                float const *source = host_copy_source_(uid);
                RETURN_CUDNN_FRONTEND_ERROR_IF(source == nullptr,
                                               error_code_t::INVALID_VALUE,
                                               "No host source for workspace uid " + std::to_string(uid));
                _CUDNN_CHECK_CUDA_ERROR(
                    detail::cuda_graph_add_memcpy_node_set_params_1D(current_node,
                                                                     static_cast<char *>(workspace) + offset,
                                                                     source,
                                                                     vec_data.size() * sizeof(float),
                                                                     cudaMemcpyHostToDevice));
            }
            // 1 means memset
            else if (operation_type == 1) {
                CHECK_CUDNN_FRONTEND_ERROR(expect_cuda_graph_node_type_(current_node, cudaGraphNodeTypeMemset));
                // offset from workspace
                void *device_ptr    = static_cast<char *>(workspace) + offset;
                int64_t memset_size = static_cast<int64_t>(vec_data[0]);

                cudaMemsetParams params;
                params.dst         = device_ptr;
                params.elementSize = sizeof(char);
                params.value       = 0x0;
                params.width       = memset_size;
                params.height      = 1;  // 1D memset currently
                params.pitch       = 0;  // unused

                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_add_memset_node_set_params(current_node, &params));
            }
            // Other values do not correspond to CUDA graph nodes
            else {
                continue;
            }

            size_t num_dependent_nodes;
            _CUDNN_CHECK_CUDA_ERROR(
                detail::cuda_graph_node_get_dependent_nodes(current_node, nullptr, &num_dependent_nodes));
            RETURN_CUDNN_FRONTEND_ERROR_IF(num_dependent_nodes != 1,
                                           error_code_t::INVALID_VALUE,
                                           "Each node of cudnn_cuda_graph before the backend graph node should "
                                           "have exactly 1 dependent node.");
            _CUDNN_CHECK_CUDA_ERROR(
                detail::cuda_graph_node_get_dependent_nodes(current_node, &current_node, &num_dependent_nodes));
        }

        std::vector<void *> device_ptrs;
        std::vector<uid_t> uids;

        device_ptrs.reserve(variant_pack_uids.size());
        uids.reserve(variant_pack_uids.size());

        for (auto const &uid : variant_pack_uids) {
            void *const *binding = find_binding_(uid, uid_to_device_ptrs, derived_bindings);
            RETURN_CUDNN_FRONTEND_ERROR_IF(binding == nullptr,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Uid " + std::to_string(uid) + " does not exist in variant pack.");
            device_ptrs.push_back(*binding);
            uids.push_back(uid);
        }

        ///////////////////
        //// BE GRAPH ////
        ///////////////////
        CHECK_CUDNN_FRONTEND_ERROR(expect_cuda_graph_node_type_(current_node, cudaGraphNodeTypeGraph));
        cudaGraph_t backend_cuda_graph;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_child_graph_node_get_graph(current_node, &backend_cuda_graph));

        detail::backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                       error_code_t::CUDNN_BACKEND_API_FAILED,
                                       "Failed to create variant pack's backend descriptor.");

        // offset workspace by the already used fe graph workspace
        // this is where cudnn backend can start using workspace for its execution
        // plans
        void *cudnn_workspace = static_cast<char *>(workspace) + fe_workspace_size;
        CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(variant_pack_descriptor, device_ptrs, uids, cudnn_workspace));

        int64_t candidate = plans.candidate;
        CHECK_CUDNN_FRONTEND_ERROR(plans.is_plan_index_executable(candidate));
        _CUDNN_CHECK_CUDNN_ERROR(detail::update_cuda_graph(handle,
                                                           plans.execution_plans[candidate]->get_raw_desc(),
                                                           variant_pack_descriptor.get_ptr(),
                                                           backend_cuda_graph));
        // The updated node may now launch a plan the graph does not hold a reference to yet.
        _CUDNN_CHECK_CUDA_ERROR(plans.execution_plans[candidate]->retain_on_cuda_graph(cudnn_cuda_graph));

        // There should be nothing after the backend graph
        size_t num_dependent_nodes;
        _CUDNN_CHECK_CUDA_ERROR(
            detail::cuda_graph_node_get_dependent_nodes(current_node, nullptr, &num_dependent_nodes));
        RETURN_CUDNN_FRONTEND_ERROR_IF(num_dependent_nodes != 0,
                                       error_code_t::INVALID_VALUE,
                                       "cudnn_cuda_graph should have no graph "
                                       "nodes after the backend graph node.");

        return {error_code_t::OK, ""};
    }

    error_t
    populate_cuda_graph(cudnnHandle_t handle,
                        std::unordered_map<std::shared_ptr<Tensor_attributes>, void *> &tensor_to_pointer_map,
                        void *workspace,
                        cudaGraph_t cudnn_cuda_graph) {
        // First get all the uids from the map
        std::unordered_map<Tensor_attributes::uid_t, void *> tensor_uid_to_pointer_map;
        tensor_uid_to_pointer_map.reserve(tensor_to_pointer_map.size());
        for (auto const &[tensor, pointer] : tensor_to_pointer_map) {
            tensor_uid_to_pointer_map.emplace(tensor->get_uid(), pointer);
        }

        return populate_cuda_graph(handle, tensor_uid_to_pointer_map, workspace, cudnn_cuda_graph);
    }

    error_t
    populate_cuda_graph(cudnnHandle_t handle,
                        std::unordered_map<Tensor_attributes::uid_t, void *> &caller_uid_to_device_ptrs,
                        void *workspace,
                        cudaGraph_t cudnn_cuda_graph) {
        CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());
        UidBindings local_bindings;
        auto &uid_to_device_ptrs = cuda_graph_bindings_(caller_uid_to_device_ptrs, local_bindings);
        // Only a cuDNN execution plan can be recorded into a CUDA graph by this
        // API.
        RETURN_CUDNN_FRONTEND_ERROR_IF(plans.is_frontend_engine_candidate(),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "The selected engine is not backed by a cuDNN execution plan, so "
                                       "populate_cuda_graph() cannot "
                                       "record it; capture execute() on a stream instead.");
        UidBindings const derived_bindings = derive_variant_pack_replacements_(uid_to_device_ptrs);
        CHECK_CUDNN_FRONTEND_ERROR(check_aligned_operand_pointers_(uid_to_device_ptrs, derived_bindings));

        // Check if the cuda graph is empty
        size_t numNodes = 0;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_get_nodes(cudnn_cuda_graph, nullptr, &numNodes));
        RETURN_CUDNN_FRONTEND_ERROR_IF(numNodes != 0,
                                       error_code_t::INVALID_VALUE,
                                       "cuda graph provided to populate is not empty. cuDNN requires it to be "
                                       "empty "
                                       "for the corresponding update APIs to work correctly.");

        // This function makes linear cuda graphs. And that makes it easy to walk
        // the graph when updating it.
        // So just keeping track of the last node in the cuda graph is sufficient.
        cudaGraphNode_t last_node = nullptr;

        ///////////////////////////////////////
        //// PASS BY VALUE TENSOR HANDLING ////
        ///////////////////////////////////////
        // Add pass_by_value data pointers to uid_to_pointer map.
        // Using cached values to avoid repeated tree traversal overhead.
        // cuda graph will keep a copy of the kernel parameters, meaning that at the
        // time of launching the cuda_graph executable, cached values being
        // deallocated does not affect these cpu values. No cuda graph nodes are
        // required for handling fe owned pass by value tensors.
        CHECK_CUDNN_FRONTEND_ERROR(bind_scalar_defaults_(uid_to_device_ptrs));

        /////////////////////////////////
        //// WORKSPACE HANDLING ////
        /////////////////////////////////
        // The memcpy nodes below read their host sources on every launch of the CUDA graph.
        if (!host_copy_sources->empty() && get_cuda_graph_retention() == CudaGraphRetention_t::PER_GRAPH) {
            _CUDNN_CHECK_CUDA_ERROR(host_copy_sources_retention.retain_on_graph(
                cudnn_cuda_graph, [this]() { return host_copy_sources_payload_(); }));
        }
        // Using cached workspace modifications to avoid repeated tree traversal.
        for (auto const &[uid, data] : cached_workspace_modifications) {
            const auto &[operation_type, offset, vec_data] = data;
            uid_to_device_ptrs[uid]                        = static_cast<char *>(workspace) + offset;

            cudaGraphNode_t node = nullptr;

            // 0 means memcpy
            if (operation_type == 0) {
                float const *source = host_copy_source_(uid);
                RETURN_CUDNN_FRONTEND_ERROR_IF(source == nullptr,
                                               error_code_t::INVALID_VALUE,
                                               "No host source for workspace uid " + std::to_string(uid));
                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_add_memcpy_node_1D(&node,
                                                                              cudnn_cuda_graph,
                                                                              &last_node,
                                                                              last_node != nullptr,
                                                                              static_cast<char *>(workspace) + offset,
                                                                              source,
                                                                              vec_data.size() * sizeof(float),
                                                                              cudaMemcpyHostToDevice));
            }
            // 1 means memset
            else if (operation_type == 1) {
                // offset from workspace
                void *device_ptr    = static_cast<char *>(workspace) + offset;
                int64_t memset_size = static_cast<int64_t>(vec_data[0]);

                cudaMemsetParams params;
                params.dst         = device_ptr;
                params.elementSize = sizeof(char);
                params.value       = 0x0;
                params.width       = memset_size;
                params.height      = 1;  // 1D memset currently
                params.pitch       = 0;  // unused

                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_add_memset_node(
                    &node, cudnn_cuda_graph, &last_node, last_node != nullptr, &params));
            }
            // Other values do not correspond to CUDA graph nodes
            else {
                continue;
            }

            last_node = node;
        }

        //////////////
        // BE graph //
        //////////////

        // Get the BE's cuda graph

        std::vector<void *> device_ptrs;
        device_ptrs.reserve(variant_pack_uids.size());
        std::vector<uid_t> uids;
        uids.reserve(variant_pack_uids.size());
        for (auto const &uid : variant_pack_uids) {
            void *const *binding = find_binding_(uid, uid_to_device_ptrs, derived_bindings);
            RETURN_CUDNN_FRONTEND_ERROR_IF(binding == nullptr,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Uid " + std::to_string(uid) + " does not exist in variant pack.");
            device_ptrs.push_back(*binding);
            uids.push_back(uid);
        }

        // Create the variant pack to pass to backend
        detail::backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                       error_code_t::CUDNN_BACKEND_API_FAILED,
                                       "Failed to create variant pack's backend descriptor.");

        // offset workspace by the already used fe graph workspace
        // this is where cudnn backend can start using workspace for its execution
        // plans
        void *cudnn_workspace = static_cast<char *>(workspace) + fe_workspace_size;
        CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(variant_pack_descriptor, device_ptrs, uids, cudnn_workspace));

        // Get the plan candidate. It only makes to sense to make cuda graph after execution plan has been built.
        // And in that case the candidate would have been set.
        int64_t candidate = plans.candidate;
        CHECK_CUDNN_FRONTEND_ERROR(plans.is_plan_index_executable(candidate));

        // Finally get the backend cuda graph.
        cudaGraph_t backend_cuda_graph;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_create(&backend_cuda_graph, 0));
        // The backend graph is temporary (it gets cloned into cudnn_cuda_graph below); destroy it
        // on every early return. The success path destroys it explicitly, with error checking.
        std::unique_ptr<std::remove_pointer<cudaGraph_t>::type, void (*)(cudaGraph_t)> backend_cuda_graph_guard(
            backend_cuda_graph, [](cudaGraph_t graph) { (void)detail::cuda_graph_destroy(graph); });

        _CUDNN_CHECK_CUDNN_ERROR(detail::populate_cuda_graph(handle,
                                                             plans.execution_plans[candidate]->get_raw_desc(),
                                                             variant_pack_descriptor.get_ptr(),
                                                             backend_cuda_graph));
        // The graph keeps launching this plan's kernels after the plan is gone; cuDNN releases
        // runtime-compiled kernel code with the plan. Give the graph a reference to the plan.
        _CUDNN_CHECK_CUDA_ERROR(plans.execution_plans[candidate]->retain_on_cuda_graph(cudnn_cuda_graph));

        // Clone BE graph into a graph_node
        // This same call also places the newly created into FE's graph
        // TODO: BE graph is at the end, so put in appropriate dependencies
        cudaGraphNode_t backend_cuda_graph_node;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_add_child_graph_node(
            &backend_cuda_graph_node, cudnn_cuda_graph, &last_node, last_node != nullptr, backend_cuda_graph));

        // Destroy the BE graph as it now has been cloned into a node
        // It was initialized by internals of backend, but the responsibility to destroy it is on FE.
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_destroy(backend_cuda_graph_guard.release()));

        return {error_code_t::OK, ""};
    }

    // -----------------------------------------------------------------------
    // Direct (unwrapped) CUDA graph population.
    //
    // populate_cuda_graph() always wraps the backend's CUDA graph in a
    // frontend-owned child graph node, and additionally emits one frontend
    // memcpy/memset node per node-producing workspace modification. When the
    // cached workspace modifications produce no CUDA graph node at all, that
    // wrapper is the only thing the frontend adds, and the backend graph can be
    // populated straight into an empty caller-owned graph instead.
    //
    // Eligibility is derived from the same cache that populate_cuda_graph() and
    // update_cuda_graph() already use to decide whether to emit frontend nodes.
    // It is deliberately NOT "workspace_size == 0": a plan may need a non-zero
    // workspace, and the frontend may rebind workspace pointers into the variant
    // pack, without producing any CUDA graph node (operation_type >= 2 entries
    // below only rewrite variant pack pointers).
    //
    // These entry points are explicit and paired on purpose. An update has to
    // know how the graph it is handed was populated, and that cannot be
    // recovered from the graph's topology without guessing: a backend graph may
    // legitimately have a single root node, or a root node that is itself a
    // child graph node. Callers that populate with
    // populate_cuda_graph_direct() must update with update_cuda_graph_direct()
    // for the same graph, and callers of the existing populate_cuda_graph()
    // must keep using update_cuda_graph().
    // -----------------------------------------------------------------------

    /// True when populate_cuda_graph() would not have to add any frontend
    /// CUDA graph node for the plan that is currently selected.
    bool
    cuda_graph_direct_population_eligible() const {
        return cached_node_producing_workspace_modifications == 0;
    }

    /// Recomputes cached_node_producing_workspace_modifications from the cached
    /// workspace modifications. Called wherever that cache is (re)filled.
    void
    count_node_producing_workspace_modifications_() {
        int64_t count = 0;
        for (auto const &[uid, data] : cached_workspace_modifications) {
            const auto &[operation_type, offset, vec_data] = data;
            // 0 == memcpy node, 1 == memset node. Any other value only rewrites
            // a variant pack pointer and does not need a CUDA graph node.
            if (operation_type == 0 || operation_type == 1) {
                ++count;
            }
            (void)uid;
            (void)offset;
            (void)vec_data;
        }
        cached_node_producing_workspace_modifications = count;
    }

    error_t
    populate_cuda_graph_direct(cudnnHandle_t handle,
                               std::unordered_map<std::shared_ptr<Tensor_attributes>, void *> &tensor_to_pointer_map,
                               void *workspace,
                               cudaGraph_t cudnn_cuda_graph) {
        // First get all the uids from the map
        std::unordered_map<Tensor_attributes::uid_t, void *> tensor_uid_to_pointer_map;
        tensor_uid_to_pointer_map.reserve(tensor_to_pointer_map.size());
        for (auto const &[tensor, pointer] : tensor_to_pointer_map) {
            tensor_uid_to_pointer_map.emplace(tensor->get_uid(), pointer);
        }

        return populate_cuda_graph_direct(handle, tensor_uid_to_pointer_map, workspace, cudnn_cuda_graph);
    }

    error_t
    populate_cuda_graph_direct(cudnnHandle_t handle,
                               std::unordered_map<Tensor_attributes::uid_t, void *> &caller_uid_to_device_ptrs,
                               void *workspace,
                               cudaGraph_t cudnn_cuda_graph) {
        UidBindings local_bindings;
        auto &uid_to_device_ptrs = cuda_graph_bindings_(caller_uid_to_device_ptrs, local_bindings);
        // Only a cuDNN execution plan can be recorded into a CUDA graph by this
        // API.
        RETURN_CUDNN_FRONTEND_ERROR_IF(plans.is_frontend_engine_candidate(),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "The selected engine is not backed by a cuDNN execution plan, so "
                                       "populate_cuda_graph_direct() "
                                       "cannot record it; capture execute() on a stream instead.");
        size_t numNodes = 0;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_get_nodes(cudnn_cuda_graph, nullptr, &numNodes));
        RETURN_CUDNN_FRONTEND_ERROR_IF(numNodes != 0,
                                       error_code_t::INVALID_VALUE,
                                       "cuda graph provided to populate_cuda_graph_direct is not empty. cuDNN "
                                       "requires "
                                       "it to be empty for the corresponding update APIs to work correctly.");
        RETURN_CUDNN_FRONTEND_ERROR_IF(!cuda_graph_direct_population_eligible(),
                                       error_code_t::INVALID_VALUE,
                                       "This graph needs cuDNN Frontend auxiliary CUDA graph nodes, so it "
                                       "cannot be populated directly. Use "
                                       "populate_cuda_graph() instead.");

        ///////////////////////////////////////
        //// PASS BY VALUE TENSOR HANDLING ////
        ///////////////////////////////////////
        CHECK_CUDNN_FRONTEND_ERROR(bind_scalar_defaults_(uid_to_device_ptrs));

        ////////////////////////////
        //// WORKSPACE HANDLING ////
        ////////////////////////////
        // Only pointer rebinding is needed here; by construction none of these
        // entries produces a CUDA graph node.
        for (auto const &entry : cached_workspace_modifications) {
            uid_to_device_ptrs[entry.first] = static_cast<char *>(workspace) + std::get<1>(entry.second);
        }

        // Make sure device pointer is provided for all uids expected for this plan
        // Legacy Slice destinations are derived from their source per call; a destination the caller binds wins.
        UidBindings const derived_bindings = derive_variant_pack_replacements_(uid_to_device_ptrs);
        CHECK_CUDNN_FRONTEND_ERROR(check_aligned_operand_pointers_(uid_to_device_ptrs, derived_bindings));

        std::vector<void *> device_ptrs;
        std::vector<uid_t> uids;
        device_ptrs.reserve(variant_pack_uids.size());
        uids.reserve(variant_pack_uids.size());
        for (auto const &uid : variant_pack_uids) {
            void *const *binding = find_binding_(uid, uid_to_device_ptrs, derived_bindings);
            RETURN_CUDNN_FRONTEND_ERROR_IF(binding == nullptr,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Uid " + std::to_string(uid) + " does not exist in variant pack.");
            device_ptrs.push_back(*binding);
            uids.push_back(uid);
        }

        detail::backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                       error_code_t::CUDNN_BACKEND_API_FAILED,
                                       "Failed to create variant pack's backend descriptor.");

        // offset workspace by the already used fe graph workspace
        void *cudnn_workspace = static_cast<char *>(workspace) + fe_workspace_size;
        CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(variant_pack_descriptor, device_ptrs, uids, cudnn_workspace));

        int64_t candidate = plans.candidate;
        CHECK_CUDNN_FRONTEND_ERROR(plans.is_plan_index_executable(candidate));

        // The backend graph goes directly into the caller's graph: no temporary
        // graph is created and no child graph node is added.
        _CUDNN_CHECK_CUDNN_ERROR(detail::populate_cuda_graph(handle,
                                                             plans.execution_plans[candidate]->get_raw_desc(),
                                                             variant_pack_descriptor.get_ptr(),
                                                             cudnn_cuda_graph));

        _CUDNN_CHECK_CUDA_ERROR(plans.execution_plans[candidate]->retain_on_cuda_graph(cudnn_cuda_graph));

        return {error_code_t::OK, ""};
    }

    error_t
    update_cuda_graph_direct(cudnnHandle_t handle,
                             std::unordered_map<std::shared_ptr<Tensor_attributes>, void *> &tensor_to_pointer_map,
                             void *workspace,
                             cudaGraph_t cudnn_cuda_graph) {
        // First get all the uids from the map
        std::unordered_map<Tensor_attributes::uid_t, void *> tensor_uid_to_pointer_map;
        tensor_uid_to_pointer_map.reserve(tensor_to_pointer_map.size());
        for (auto const &[tensor, pointer] : tensor_to_pointer_map) {
            tensor_uid_to_pointer_map.emplace(tensor->get_uid(), pointer);
        }

        return update_cuda_graph_direct(handle, tensor_uid_to_pointer_map, workspace, cudnn_cuda_graph);
    }

    error_t
    update_cuda_graph_direct(cudnnHandle_t handle,
                             std::unordered_map<Tensor_attributes::uid_t, void *> &caller_uid_to_device_ptrs,
                             void *workspace,
                             cudaGraph_t cudnn_cuda_graph) {
        UidBindings local_bindings;
        auto &uid_to_device_ptrs = cuda_graph_bindings_(caller_uid_to_device_ptrs, local_bindings);
        // Only a cuDNN execution plan can be updated in place by this API.
        RETURN_CUDNN_FRONTEND_ERROR_IF(plans.is_frontend_engine_candidate(),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "The selected engine is not backed by a cuDNN execution plan, so "
                                       "update_cuda_graph_direct() "
                                       "cannot update it; capture execute() on a stream instead.");
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            cudnn_cuda_graph == nullptr, error_code_t::INVALID_VALUE, "cudnn_cuda_graph should not be a nullptr");
        RETURN_CUDNN_FRONTEND_ERROR_IF(!cuda_graph_direct_population_eligible(),
                                       error_code_t::INVALID_VALUE,
                                       "This graph needs cuDNN Frontend auxiliary CUDA graph nodes, so it "
                                       "cannot be updated directly. Use "
                                       "update_cuda_graph() instead.");

        CHECK_CUDNN_FRONTEND_ERROR(bind_scalar_defaults_(uid_to_device_ptrs));
        for (auto const &entry : cached_workspace_modifications) {
            uid_to_device_ptrs[entry.first] = static_cast<char *>(workspace) + std::get<1>(entry.second);
        }

        // Legacy Slice destinations are derived from their source per call; a destination the caller binds wins.
        UidBindings const derived_bindings = derive_variant_pack_replacements_(uid_to_device_ptrs);
        CHECK_CUDNN_FRONTEND_ERROR(check_aligned_operand_pointers_(uid_to_device_ptrs, derived_bindings));

        std::vector<void *> device_ptrs;
        std::vector<uid_t> uids;
        device_ptrs.reserve(variant_pack_uids.size());
        uids.reserve(variant_pack_uids.size());
        for (auto const &uid : variant_pack_uids) {
            void *const *binding = find_binding_(uid, uid_to_device_ptrs, derived_bindings);
            RETURN_CUDNN_FRONTEND_ERROR_IF(binding == nullptr,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Uid " + std::to_string(uid) + " does not exist in variant pack.");
            device_ptrs.push_back(*binding);
            uids.push_back(uid);
        }

        detail::backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                       error_code_t::CUDNN_BACKEND_API_FAILED,
                                       "Failed to create variant pack's backend descriptor.");

        void *cudnn_workspace = static_cast<char *>(workspace) + fe_workspace_size;
        CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(variant_pack_descriptor, device_ptrs, uids, cudnn_workspace));

        int64_t candidate = plans.candidate;
        CHECK_CUDNN_FRONTEND_ERROR(plans.is_plan_index_executable(candidate));

        // The graph is the backend graph itself: update it in place with the
        // original execution plan.
        _CUDNN_CHECK_CUDNN_ERROR(detail::update_cuda_graph(handle,
                                                           plans.execution_plans[candidate]->get_raw_desc(),
                                                           variant_pack_descriptor.get_ptr(),
                                                           cudnn_cuda_graph));

        _CUDNN_CHECK_CUDA_ERROR(plans.execution_plans[candidate]->retain_on_cuda_graph(cudnn_cuda_graph));

        return {error_code_t::OK, ""};
    }

    error_t
    validate() {
        CUDNN_FE_LOG_BANNER("  VALIDATING GRAPH  ");
        reselect_implementations_of_sub_nodes();
        CHECK_CUDNN_FRONTEND_ERROR(assign_uids());
        CUDNN_FE_LOG(*this << std::endl;);

        // First validate all inputs that the user set.
        for (auto const &input : full_graph_inputs) {
            CHECK_CUDNN_FRONTEND_ERROR(input->validate());
        }

        // Validate the nodes, which in turn also infers missing tensor attributes.
        CHECK_CUDNN_FRONTEND_ERROR(validate_subtree());
        // Validate all outputs, which should now have everything set to be lowered to backend.
        for (auto const &output : full_graph_outputs) {
            CHECK_CUDNN_FRONTEND_ERROR(output->validate());
        }

        CUDNN_FE_LOG_BANNER("  VALIDATED ALL OK  ");

        return {error_code_t::OK, ""};
    }

    // overload for deviceless AoT compilation
    error_t
    build_operation_graph() {
        CUDNN_FE_LOG_BANNER("  BUILD OP GRAPH WITHOUT HANDLE  ");

        if (device_properties == nullptr) {
            return {error_code_t::ATTRIBUTE_NOT_SET, "Device properties are not set."};
        }
        CUDNN_FE_LOG_BANNER("  BUILT OP GRAPH WITHOUT HANDLE  ");
        return build_operation_graph(nullptr);
    }

    error_t
    build_operation_graph(cudnnHandle_t handle) {
        CUDNN_FE_LOG_BANNER("  BUILD OP GRAPH  ");

        CUDNN_FE_LOG_BANNER("  1/4 INFER PROPERTIES OF NODES  ");

        // expand composite nodes
        reselect_implementations_of_sub_nodes();
        CHECK_CUDNN_FRONTEND_ERROR(expand_subtree());
        CHECK_CUDNN_FRONTEND_ERROR(assign_uids());

        CUDNN_FE_LOG_BANNER("  2/4 CREATE TENSORS  ");

        CHECK_CUDNN_FRONTEND_ERROR(create_cudnn_tensors_subtree(uid_to_tensors));
        tensors_to_dump.clear();
        CHECK_CUDNN_FRONTEND_ERROR(collect_tensors_to_dump_subtree(tensors_to_dump));
        std::stable_sort(tensors_to_dump.begin(), tensors_to_dump.end(), [](auto const &lhs, auto const &rhs) {
            return lhs.first->get_uid() < rhs.first->get_uid();
        });
        tensors_to_dump.erase(
            std::unique(tensors_to_dump.begin(),
                        tensors_to_dump.end(),
                        [](auto const &lhs, auto const &rhs) { return lhs.first->get_uid() == rhs.first->get_uid(); }),
            tensors_to_dump.end());

        CUDNN_FE_LOG_BANNER("  3/4 CREATE OPERATIONS  ");
        // INode keeps track of all uids that an operation graph uses.
        // This helps to return errors to user during execution, without relying on backend to do so.
        // Also, as uid in a variant pack have to be unique, keep a set of them.
        CHECK_CUDNN_FRONTEND_ERROR(
            create_cudnn_operations(variant_pack_uids, operations, raw_operations, uid_to_tensors));

        // Collect variant pack modifiers when lowering to backend.
        // The collected map is used everytime when execute is called.
        CHECK_CUDNN_FRONTEND_ERROR(collect_variant_pack_replacements_subtree(variant_pack_replacements));

        fe_workspace_size = get_fe_workspace_size_subtree();

        // Cache pass_by_value tensors and workspace modifications for fast execution.
        // These are collected once here and reused in every execute() call to avoid
        // repeated tree traversal and map allocation overhead.
        CHECK_CUDNN_FRONTEND_ERROR(collect_pass_by_value_tensors_subtree(cached_pass_by_value));
        {
            int64_t temp_offset = 0;
            CHECK_CUDNN_FRONTEND_ERROR(
                collect_tensors_in_workspace_subtree(cached_workspace_modifications, temp_offset));
        }
        count_node_producing_workspace_modifications_();
        CHECK_CUDNN_FRONTEND_ERROR(collect_aligned_operands_subtree(cached_aligned_operands));
        CHECK_CUDNN_FRONTEND_ERROR(refresh_aligned_stride_operands_());
        refresh_host_copy_sources_();

        CUDNN_FE_LOG_BANNER("  4/4 LOWERING TO BACKEND OPERATION GRAPH  ");

        // The method here fuses all operations. There will be 1 operation graph in total.
        CHECK_CUDNN_FRONTEND_ERROR(create_cudnn_operation_graph(handle));

        if (context.get_dynamic_shape_enabled() && kernel_cache && !kernel_cache->is_finalized()) {
            CUDNN_FE_LOG_BANNER("  BUILD KERNEL CACHE  ");
            CHECK_CUDNN_FRONTEND_ERROR(kernel_cache->build(operation_graph->get_raw_desc()));
        }

#if (CUDNN_VERSION >= 90500)
        // Binding a cache to the operation graph requires 9.5 headers as well as a 9.5 runtime.
        // Older-header builds retain the existing no-cache path on newer runtimes.
        if (!kernel_cache && detail::get_backend_version() >= 90500) {
            auto scoped_cache = std::make_shared<KernelCache>();
            CHECK_CUDNN_FRONTEND_ERROR(scoped_cache->build(operation_graph->get_raw_desc()));
            plans.set_kernel_cache(std::move(scoped_cache));
        }
#endif

        CUDNN_FE_LOG_BANNER("  BUILD OP GRAPH ALL OK === ");

        return {error_code_t::OK, ""};
    }

    error_t
    get_plan_name(std::string &name) const {
        return get_plan_name_at_index(plans.candidate, name);
    }

    error_t
    get_plan_name_at_index(int64_t plan_index, std::string &name) const {
        auto ret_val = plans.get_name_at_index(plan_index, name);
        CUDNN_FE_LOG_LABEL_ENDL("INFO: get_plan_name_at_index(" << plan_index << ") is " + name);
        return ret_val;
    }

    // Structured counterpart of get_plan_name_at_index(): engine index + knob
    // choices, for replay via create_execution_plan().
    error_t
    get_engine_and_knobs_at_index(int64_t plan_index,
                                  int64_t &engine_id,
                                  std::unordered_map<KnobType_t, int64_t> &knobs) const {
        return plans.get_engine_and_knobs_at_index(plan_index, engine_id, knobs);
    }

    error_t
    get_workspace_size(int64_t &cudnn_workspace_size) const {
        return get_workspace_size_plan_at_index(plans.candidate, cudnn_workspace_size);
    }

    error_t
    get_workspace_size(cudnnHandle_t handle,
                       int64_t &cudnn_workspace_size,
                       std::vector<int64_t> const &override_uids,
                       std::vector<std::vector<int64_t>> const &override_shapes,
                       std::vector<std::vector<int64_t>> const &override_strides) const {
        return get_workspace_size_plan_at_index(
            handle, plans.candidate, cudnn_workspace_size, override_uids, override_shapes, override_strides);
    }

    error_t
    get_workspace_size_plan_at_index(int64_t plan_index, int64_t &cudnn_workspace_size) const {
        // OSS RmsNorm+SiLU engine workspace
        if (plan_index == graph::Execution_plan_list::OSS_RMS_NORM_SILU_ENGINE_CANDIDATE) {
            cudnn_workspace_size = fe_workspace_size + plans.get_oss_rms_norm_silu_workspace_size();
            CUDNN_FE_LOG_LABEL_ENDL("INFO: get_workspace_size() is " << cudnn_workspace_size
                                                                     << " (OSS RmsNorm+SiLU engine)");
            return {error_code_t::OK, ""};
        }

        // There are two workspaces:
        // - cudnn execution plan workspace
        // - FE node workspace (example: alibiSlope for fmha)
        int64_t cudnn_ws = 0;
        CHECK_CUDNN_FRONTEND_ERROR(get_cudnn_workspace_size_node(plan_index, cudnn_ws));
        cudnn_workspace_size = cudnn_ws + fe_workspace_size;
        CUDNN_FE_LOG_LABEL_ENDL("INFO: get_workspace_size() is " << cudnn_workspace_size);
        return {error_code_t::OK, ""};
    }

    error_t
    get_workspace_size_plan_at_index(cudnnHandle_t handle,
                                     int64_t plan_index,
                                     int64_t &cudnn_workspace_size,
                                     std::vector<int64_t> const &override_uids,
                                     std::vector<std::vector<int64_t>> const &override_shapes,
                                     std::vector<std::vector<int64_t>> const &override_strides) const {
        RETURN_CUDNN_FRONTEND_ERROR_IF(override_uids.size() != override_shapes.size(),
                                       error_code_t::INVALID_VALUE,
                                       "override_uids and override_shapes must have the same size.");
        RETURN_CUDNN_FRONTEND_ERROR_IF(override_uids.size() != override_strides.size(),
                                       error_code_t::INVALID_VALUE,
                                       "override_uids and override_strides must have the same size.");

        if (override_uids.empty()) {
            return get_workspace_size_plan_at_index(plan_index, cudnn_workspace_size);
        }

        // OSS engines are not backed by cuDNN execution plans, so their workspace stays frontend-owned.
        if (plan_index == graph::Execution_plan_list::OSS_RMS_NORM_SILU_ENGINE_CANDIDATE) {
            return get_workspace_size_plan_at_index(plan_index, cudnn_workspace_size);
        }

        auto cudnn_ver_error = error_t{error_code_t::GRAPH_NOT_SUPPORTED,
                                       "Runtime workspace query with override shapes requires cuDNN v9.23.0"};
        NV_CUDNN_FE_DYNAMIC_CHECK_CUDNN_BACKEND_VERSION(92300, cudnn_ver_error);

#if (CUDNN_VERSION < 92300)
        return cudnn_ver_error;
#endif

        CHECK_CUDNN_FRONTEND_ERROR(plans.is_plan_index_executable(plan_index));

        detail::backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                       error_code_t::CUDNN_BACKEND_API_FAILED,
                                       "Failed to create variant pack's backend descriptor.");

#if (CUDNN_VERSION >= 92100)
        _CUDNN_CHECK_CUDNN_ERROR(detail::set_attribute(variant_pack_descriptor.get_ptr(),
                                                       CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS,
                                                       CUDNN_TYPE_INT64,
                                                       override_uids.size(),
                                                       override_uids.data()));

        _CUDNN_CHECK_CUDNN_ERROR(detail::set_attribute(variant_pack_descriptor.get_ptr(),
                                                       CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES,
                                                       CUDNN_TYPE_VOID_PTR,
                                                       1,
                                                       (void *)&override_shapes));

        _CUDNN_CHECK_CUDNN_ERROR(detail::set_attribute(variant_pack_descriptor.get_ptr(),
                                                       CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES,
                                                       CUDNN_TYPE_VOID_PTR,
                                                       1,
                                                       (void *)&override_strides));
#else
        CUDNN_FRONTEND_UNUSED(override_uids);
        CUDNN_FRONTEND_UNUSED(override_shapes);
        CUDNN_FRONTEND_UNUSED(override_strides);
#endif

        _CUDNN_CHECK_CUDNN_ERROR(detail::finalize(variant_pack_descriptor.get_ptr()));

        size_t cudnn_ws = 0;
        _CUDNN_CHECK_CUDNN_ERROR(detail::get_execution_plan_workspace_size(
            handle, plans.execution_plans[plan_index]->get_raw_desc(), variant_pack_descriptor.get_ptr(), &cudnn_ws));
        cudnn_workspace_size = cudnn_ws + fe_workspace_size;
        CUDNN_FE_LOG_LABEL_ENDL("INFO: get_workspace_size() is " << cudnn_workspace_size
                                                                 << " (runtime override shape)");
        return {error_code_t::OK, ""};
    }

    int64_t
    get_workspace_size() const {
        return get_workspace_size_plan_at_index(plans.candidate);
    }

    int64_t
    get_workspace_size(cudnnHandle_t handle,
                       std::vector<int64_t> const &override_uids,
                       std::vector<std::vector<int64_t>> const &override_shapes,
                       std::vector<std::vector<int64_t>> const &override_strides) const {
        int64_t cudnn_workspace = 0;
        auto status = get_workspace_size(handle, cudnn_workspace, override_uids, override_shapes, override_strides);
        if (status.is_bad()) {
            CUDNN_FE_LOG_LABEL_ENDL("ERROR: Querying workspace failed.");
        }
        return cudnn_workspace;
    }

    int64_t
    get_workspace_size_plan_at_index(int64_t plan_index) const {
        int64_t cudnn_workspace = 0;
        auto status             = get_workspace_size_plan_at_index(plan_index, cudnn_workspace);
        if (status.is_bad()) {
            CUDNN_FE_LOG_LABEL_ENDL("ERROR: Querying workspace failed.");
        }
        return cudnn_workspace;
    }

    int64_t
    get_workspace_size_plan_at_index(cudnnHandle_t handle,
                                     int64_t plan_index,
                                     std::vector<int64_t> const &override_uids,
                                     std::vector<std::vector<int64_t>> const &override_shapes,
                                     std::vector<std::vector<int64_t>> const &override_strides) const {
        int64_t cudnn_workspace = 0;
        auto status             = get_workspace_size_plan_at_index(
            handle, plan_index, cudnn_workspace, override_uids, override_shapes, override_strides);
        if (status.is_bad()) {
            CUDNN_FE_LOG_LABEL_ENDL("ERROR: Querying workspace failed.");
        }
        return cudnn_workspace;
    }

    int64_t
    get_autotune_workspace_size() const {
        // There are two workspaces:
        // - cudnn execution plan workspace
        // - FE node workspace (example: alibiSlope for fmha)
        return fe_workspace_size + get_max_cudnn_workspace_size();
    }

    error_t
    autotune(cudnnHandle_t handle,
             std::unordered_map<int64_t, void *> &tensor_uid_to_pointer_map,
             void *workspace,
             void *user_impl = nullptr) {
        (void)user_impl;  // reserved for future use
        CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());

        const int maxIterCount = 100;
        const float threshold  = 0.95f;

        auto plan_cmp = [this](int64_t a, int64_t b) {
            return plans.execution_plans[a]->getExecutionTime() < plans.execution_plans[b]->getExecutionTime();
        };
        std::multiset<int64_t, decltype(plan_cmp)> timed_plan_indices(plan_cmp);

        // Release events on both successful tuning and any CUDA/cuDNN error.
        struct TimingEvents {
            cudaEvent_t start = nullptr;
            cudaEvent_t stop  = nullptr;
            ~TimingEvents() {
                if (start != nullptr) detail::cuda_event_destroy(start);
                if (stop != nullptr) detail::cuda_event_destroy(stop);
            }
        } events;
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_event_create(&events.start));
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_event_create(&events.stop));
        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_device_synchronize());

        cudaStream_t stream = nullptr;
        _CUDNN_CHECK_CUDNN_ERROR(detail::get_stream(handle, &stream));

        std::string failure_details;
        uint64_t successful_plan_count = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(plans.execution_plans.size()); i++) {
            if (plans.execution_plans[i] == nullptr) continue;

            // Warm-up run
            auto warmup_status = execute_plan_at_index(handle, tensor_uid_to_pointer_map, workspace, i);
            if (warmup_status.is_bad()) {
                CUDNN_FE_LOG_LABEL_ENDL("WARN: Plan " << i << " failed warmup, skipping.");
                failure_details += "\nPlan at index " + std::to_string(i) + ": " + warmup_status.get_message();
                continue;
            }
            _CUDNN_CHECK_CUDA_ERROR(detail::cuda_device_synchronize());

            bool measured = false;
            std::string last_iteration_error;
            float min_time_ms = std::numeric_limits<float>::max();
            for (int iter = 0; iter < maxIterCount; iter++) {
                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_event_record(events.start, stream));
                auto iter_status = execute_plan_at_index(handle, tensor_uid_to_pointer_map, workspace, i);
                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_event_record(events.stop, stream));
                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_event_synchronize(events.stop));

                if (iter_status.is_bad()) {
                    CUDNN_FE_LOG_LABEL_ENDL("WARN: Plan " << i << " failed at iter " << iter << ", skipping time.");
                    last_iteration_error = iter_status.get_message();
                    continue;
                }

                float time_ms = 0.0f;
                _CUDNN_CHECK_CUDA_ERROR(detail::cuda_event_elapsed_time(&time_ms, events.start, events.stop));
                measured      = true;
                float new_min = std::min(min_time_ms, time_ms);
                if (time_ms / min_time_ms < threshold) {
                    min_time_ms = new_min;
                } else {
                    break;
                }
            }

            if (!measured) {
                failure_details +=
                    "\nPlan at index " + std::to_string(i) + ": No successful timed execution. " + last_iteration_error;
                continue;
            }
            successful_plan_count++;
            CUDNN_FE_LOG_LABEL_ENDL("Plan " << plans.execution_plans[i]->getTag() << " took " << std::setw(10)
                                            << min_time_ms);
            plans.execution_plans[i]->setExecutionTime(min_time_ms);
            timed_plan_indices.insert(i);
        }

        CUDNN_FE_LOG_LABEL_ENDL("Autotuned " << successful_plan_count << " plans.");
        // Publish a winner only after a successful measurement. A failed tune
        // must leave the original plan list and selection available for retry.
        RETURN_CUDNN_FRONTEND_ERROR_IF(timed_plan_indices.empty(),
                                       error_code_t::GRAPH_EXECUTION_FAILED,
                                       "No execution plans were successfully timed." + failure_details);

        // Re-order plans and their metadata by measured time, winner at index 0.
        plans.reorder_plans(std::vector<int64_t>(timed_plan_indices.begin(), timed_plan_indices.end()));
        plans.candidate = 0;

        // Re-prepare OSS slot indices to match the new plan ordering
        apply_oss_slot_indices_to_plans();

        return {error_code_t::OK, ""};
    }

    error_t
    autotune(cudnnHandle_t handle,
             std::unordered_map<std::shared_ptr<Tensor_attributes>, void *> &tensor_to_pointer_map,
             void *workspace,
             void *user_impl = nullptr) {
        std::unordered_map<int64_t, void *> uid_map;
        for (auto const &[tensor, pointer] : tensor_to_pointer_map) {
            uid_map.emplace(tensor->get_uid(), pointer);
        }
        return autotune(handle, uid_map, workspace, user_impl);
    }

    // -----------------------------------------------------------------------
    // Execute overloads.
    // All roads lead to execute_plan_at_index(handle, sorted_ptrs, n, ws, plan_index).
    // -----------------------------------------------------------------------

    // --- Convenience wrappers: convert key types, use default plan index ---

    error_t
    execute(cudnnHandle_t handle,
            std::unordered_map<std::shared_ptr<Tensor_attributes>, void *> &tensor_to_pointer_map,
            void *workspace) const {
        std::unordered_map<int64_t, void *> uid_map;
        for (auto const &[tensor, pointer] : tensor_to_pointer_map) {
            uid_map.emplace(tensor->get_uid(), pointer);
        }
        return execute(handle, uid_map, workspace);
    }

    error_t
    execute(cudnnHandle_t handle,
            std::unordered_map<int64_t, void *> &tensor_uid_to_pointer_map,
            void *workspace) const {
        return execute_plan_at_index(handle, tensor_uid_to_pointer_map, workspace, plans.candidate);
    }

    error_t
    execute(cudnnHandle_t handle,
            std::unordered_map<int64_t, void *> &tensor_uid_to_pointer_map,
            void *workspace,
            std::vector<int64_t> const &override_uids,
            std::vector<std::vector<int64_t>> const &override_shapes,
            std::vector<std::vector<int64_t>> const &override_strides) const {
        return execute_plan_at_index(handle,
                                     tensor_uid_to_pointer_map,
                                     workspace,
                                     plans.candidate,
                                     override_uids,
                                     override_shapes,
                                     override_strides);
    }

    error_t
    execute(cudnnHandle_t handle, void **sorted_user_ptrs, int n_user, void *workspace) const {
        return execute_plan_at_index(handle, sorted_user_ptrs, n_user, workspace, plans.candidate);
    }

    // --- execute_plan_at_index: convert key types ---

    error_t
    execute_plan_at_index(cudnnHandle_t handle,
                          std::unordered_map<std::shared_ptr<Tensor_attributes>, void *> &tensor_to_pointer_map,
                          void *workspace,
                          int64_t plan_index) const {
        std::unordered_map<int64_t, void *> uid_map;
        for (auto const &[tensor, pointer] : tensor_to_pointer_map) {
            uid_map.emplace(tensor->get_uid(), pointer);
        }
        return execute_plan_at_index(handle, uid_map, workspace, plan_index);
    }

    // uid map → extract sorted ptrs, delegate to the sorted_ptrs implementation
    error_t
    execute_plan_at_index(cudnnHandle_t handle,
                          std::unordered_map<int64_t, void *> &tensor_uid_to_pointer_map,
                          void *workspace,
                          int64_t plan_index,
                          std::vector<int64_t> const &override_uids                 = {},
                          std::vector<std::vector<int64_t>> const &override_shapes  = {},
                          std::vector<std::vector<int64_t>> const &override_strides = {}) const {
        CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());
        CHECK_CUDNN_FRONTEND_ERROR(check_unrecorded_scalar_bindings_(tensor_uid_to_pointer_map));
        return execute_uid_map_impl(handle,
                                    tensor_uid_to_pointer_map,
                                    workspace,
                                    plan_index,
                                    override_uids,
                                    override_shapes,
                                    override_strides,
                                    true);
    }

   private:
    error_t
    execute_uid_map_impl(cudnnHandle_t handle,
                         std::unordered_map<int64_t, void *> &tensor_uid_to_pointer_map,
                         void *workspace,
                         int64_t plan_index,
                         std::vector<int64_t> const &override_uids,
                         std::vector<std::vector<int64_t>> const &override_shapes,
                         std::vector<std::vector<int64_t>> const &override_strides,
                         bool dump_tensors) const {
        if (!varpack_prep_state->prepared.load(std::memory_order_acquire)) {
            CHECK_CUDNN_FRONTEND_ERROR(const_cast<Graph *>(this)->prepare_variant_pack_template());
        }
        const int n_user        = (int)varpack_template.user_slots.size();
        constexpr int STACK_MAX = 32;
        void *stack_ptrs[STACK_MAX];
        std::vector<void *> heap_ptrs;
        void **user_ptrs = (n_user <= STACK_MAX) ? stack_ptrs : (heap_ptrs.resize(n_user), heap_ptrs.data());
        for (int i = 0; i < n_user; i++) {
            int64_t uid       = varpack_template.all_uids[varpack_template.user_slots[i]];
            auto it           = tensor_uid_to_pointer_map.find(uid);
            void *default_ptr = varpack_template.template_ptrs[varpack_template.user_slots[i]];
            RETURN_CUDNN_FRONTEND_ERROR_IF(it == tensor_uid_to_pointer_map.end() && default_ptr == nullptr,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Uid " + std::to_string(uid) + " not found in variant pack.");
            user_ptrs[i] = it == tensor_uid_to_pointer_map.end() ? default_ptr : it->second;
        }
        return execute_ordered_impl(handle,
                                    user_ptrs,
                                    n_user,
                                    workspace,
                                    plan_index,
                                    override_uids,
                                    override_shapes,
                                    override_strides,
                                    dump_tensors);
    }

   public:
    // --- THE implementation: sorted pointer array + plan index + optional overrides ---
    // Thread-safe: copies the pre-built template to stack, patches user pointers, dispatches.
    error_t
    execute_plan_at_index(cudnnHandle_t handle,
                          void **sorted_user_ptrs,
                          int n_user,
                          void *workspace,
                          int64_t plan_index,
                          std::vector<int64_t> const &override_uids                 = {},
                          std::vector<std::vector<int64_t>> const &override_shapes  = {},
                          std::vector<std::vector<int64_t>> const &override_strides = {}) const {
        CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());
        return execute_ordered_impl(handle,
                                    sorted_user_ptrs,
                                    n_user,
                                    workspace,
                                    plan_index,
                                    override_uids,
                                    override_shapes,
                                    override_strides,
                                    true);
    }

   private:
    error_t
    execute_ordered_impl(cudnnHandle_t handle,
                         void **sorted_user_ptrs,
                         int n_user,
                         void *workspace,
                         int64_t plan_index,
                         std::vector<int64_t> const &override_uids,
                         std::vector<std::vector<int64_t>> const &override_shapes,
                         std::vector<std::vector<int64_t>> const &override_strides,
                         bool dump_tensors) const {
        // The driver-API engines read the calling THREAD's context stack, and a
        // thread that has done no CUDA work yet (a PyTorch autograd worker) has
        // none. All roads reach here, so every execute is covered; the steady
        // state is one cuCtxGetCurrent, and the stream query only runs when a
        // context actually has to be established.
        if (!detail::has_current_context()) {
            cudaStream_t stream = nullptr;
            detail::get_stream(handle, &stream);
            detail::ensure_current_context(stream);
        }

        // Lazy init: prepare template if not done (e.g. deserialized graphs, build_plan_at_index)
        if (!varpack_prep_state->prepared.load(std::memory_order_acquire)) {
            CHECK_CUDNN_FRONTEND_ERROR(const_cast<Graph *>(this)->prepare_variant_pack_template());
        }

        CHECK_CUDNN_FRONTEND_ERROR(plans.is_plan_index_executable(plan_index));
        RETURN_CUDNN_FRONTEND_ERROR_IF(!override_uids.empty() && plans.refuses_shape_overrides(plan_index),
                                       error_code_t::GRAPH_EXECUTION_FAILED,
                                       "The streamK decode config of engine 8 ignores execute-time shape overrides "
                                       "(#3224); rebuild the plan with is_override_shape_enabled.");

        // Every mapping/ordered/raw-pointer entry reaches here. Reject a missing
        // required workspace before patching workspace-relative addresses or
        // launching auxiliary kernels. A zero-workspace plan may still use null.
        if (workspace == nullptr) {
            int64_t required_workspace = 0;
#if (CUDNN_VERSION >= 92300)
            if (!override_uids.empty() && detail::get_backend_version() >= 92300) {
                CHECK_CUDNN_FRONTEND_ERROR(get_workspace_size_plan_at_index(
                    handle, plan_index, required_workspace, override_uids, override_shapes, override_strides));
            } else
#endif
            {
                // Older headers/backends expose only the declared workspace.
                // Preserve their existing override availability while checking
                // the scratch requirement that this plan can report.
                CHECK_CUDNN_FRONTEND_ERROR(get_workspace_size_plan_at_index(plan_index, required_workspace));
            }
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                required_workspace > 0,
                error_code_t::INVALID_VARIANT_PACK,
                "Plan requires a " + std::to_string(required_workspace) + "-byte workspace but received null.");
        }

        // Older ordered callers pass only required UIDs, leaving graph-owned scalar defaults in the template.
        bool const use_defaults = n_user != static_cast<int>(varpack_template.user_slots.size());
        RETURN_CUDNN_FRONTEND_ERROR_IF(use_defaults && n_user != varpack_template.required_user_count,
                                       error_code_t::INVALID_VARIANT_PACK,
                                       "n_user (" + std::to_string(n_user) +
                                           ") does not match expected user slot count (" +
                                           std::to_string(varpack_template.user_slots.size()) + ").");
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            n_user > 0 && sorted_user_ptrs == nullptr, error_code_t::INVALID_VARIANT_PACK, "sorted_user_ptrs is null.");
        for (size_t k = 0; k < override_uids.size() && k < override_shapes.size() && k < override_strides.size(); k++) {
            auto it = cached_aligned_stride_operands.find(override_uids[k]);
            if (it == cached_aligned_stride_operands.end()) {
                continue;
            }
            auto const &[alignment, element_bytes, is_ragged] = it->second;
            auto const &stride                                = override_strides[k];
            auto const i = misaligned_stride_dimension(override_shapes[k], stride, element_bytes, alignment, is_ragged);
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                i >= 0,
                error_code_t::INVALID_VARIANT_PACK,
                "Uid " + std::to_string(override_uids[k]) + ": override stride " + std::to_string(stride[i]) +
                    " of dimension " + std::to_string(i) + " times element size " + std::to_string(element_bytes) +
                    " bytes is not a multiple of the tensor's " + std::to_string(alignment) + "-byte alignment.");
        }

        // Thread-safe: copy template to local stack, then patch.
        const int N             = (int)varpack_template.all_uids.size();
        constexpr int STACK_MAX = 32;
        void *stack_ptrs[STACK_MAX];
        std::vector<void *> heap_ptrs;
        void **ptrs;
        if (N <= STACK_MAX) {
            std::memcpy(stack_ptrs, varpack_template.template_ptrs.data(), N * sizeof(void *));
            ptrs = stack_ptrs;
        } else {
            heap_ptrs = varpack_template.template_ptrs;
            ptrs      = heap_ptrs.data();
        }

        // 1. Patch user pointers
        if (use_defaults) {
            int i = 0;
            for (auto slot : varpack_template.user_slots) {
                if (varpack_template.template_ptrs[slot] == nullptr) ptrs[slot] = sorted_user_ptrs[i++];
            }
        } else {
            for (int i = 0; i < n_user; i++) {
                ptrs[varpack_template.user_slots[i]] = sorted_user_ptrs[i];
            }
        }

        // 2. Update workspace-relative pointers (pre-computed slot indices)
        for (auto const &[slot, offset] : varpack_template.workspace_slots) {
            ptrs[slot] = static_cast<char *>(workspace) + offset;
        }

        // 3. Re-apply replacements (currently only Slice nodes)
        for (auto const &[dst_slot, src_info] : varpack_template.replacement_slots) {
            ptrs[dst_slot] = static_cast<char *>(ptrs[src_info.first]) + src_info.second;
        }

        for (auto const &[slot, alignment] : varpack_template.aligned_slots) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(reinterpret_cast<uintptr_t>(ptrs[slot]) % alignment != 0,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Uid " + std::to_string(varpack_template.all_uids[slot]) +
                                               ": device pointer is not aligned to the tensor's " +
                                               std::to_string(alignment) + "-byte alignment.");
        }

        // 4. Run auxiliary kernels (e.g. SDPA reduction accumulator init)
        CHECK_CUDNN_FRONTEND_ERROR(run_auxiliary_kernels(handle, workspace, cached_workspace_modifications));

        CUDNN_FE_LOG_LABEL_ENDL("INFO: Executing gid " << gid);
        if (dump_tensors) {
            CHECK_CUDNN_FRONTEND_ERROR(log_tensors_to_dump_(handle, varpack_template.all_uids, ptrs));
        }

        // 5. Dispatch
        void *engine_workspace = workspace == nullptr ? nullptr : static_cast<char *>(workspace) + fe_workspace_size;

        if (plan_index == graph::Execution_plan_list::OSS_RMS_NORM_SILU_ENGINE_CANDIDATE) {
            cudaStream_t stream = nullptr;
            _CUDNN_CHECK_CUDNN_ERROR(detail::get_stream(handle, &stream));
            int device_ordinal = 0;
            detail::cuda_get_device(&device_ordinal);
            CHECK_CUDNN_FRONTEND_ERROR(
                plans.execute_oss_rms_norm_silu_engine(ptrs, engine_workspace, device_ordinal, stream));
            return {error_code_t::OK, ""};
        }

        // Backend path
        std::vector<int64_t> const *backend_uids = &varpack_template.all_uids;
        void *backend_stack_ptrs[STACK_MAX];
        std::vector<void *> backend_heap_ptrs;
        if (!varpack_template.backend_slots.empty()) {
            int const n_backend = (int)varpack_template.backend_slots.size();
            void **backend_ptrs = n_backend <= STACK_MAX
                                      ? backend_stack_ptrs
                                      : (backend_heap_ptrs.resize(n_backend), backend_heap_ptrs.data());
            for (int i = 0; i < n_backend; i++) {
                backend_ptrs[i] = ptrs[varpack_template.backend_slots[i]];
            }
            ptrs         = backend_ptrs;
            backend_uids = &varpack_template.backend_uids;
        }
        if (override_uids.empty()) {
            CHECK_CUDNN_FRONTEND_ERROR(detail::execute(
                handle, plans.execution_plans[plan_index].get(), ptrs, *backend_uids, engine_workspace));
        } else {
            CHECK_CUDNN_FRONTEND_ERROR(detail::execute(handle,
                                                       plans.execution_plans[plan_index].get(),
                                                       ptrs,
                                                       *backend_uids,
                                                       engine_workspace,
                                                       override_uids,
                                                       override_shapes,
                                                       override_strides));
        }
        return {error_code_t::OK, ""};
    }

   public:
    error_t
    warmup(cudnnHandle_t handle) {
        cudaStream_t fake_stream;

        cudaStream_t original_stream;

        _CUDNN_CHECK_CUDNN_ERROR(detail::get_stream(handle, &original_stream));

        CUDNN_FE_LOG_BANNER("WARMUP (BEGIN FAKE GRAPH CAPTURE) ");

        if (original_stream == nullptr) {
            _CUDNN_CHECK_CUDA_ERROR(detail::cuda_stream_create(&fake_stream));
            _CUDNN_CHECK_CUDNN_ERROR(detail::set_stream(handle, fake_stream));
        } else {
            fake_stream = original_stream;
        }

        cudaGraph_t graph_obj;

        cudaStreamCaptureStatus capture_status;

        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_stream_is_capturing(fake_stream, &capture_status));

        CUDNN_FE_LOG_LABEL_ENDL("INFO: capture_status "
                                << capture_status << " original_stream "
                                << ((original_stream == nullptr) ? "DEFAULT (NULL) Stream" : "NON-DEFAULT Stream"));

        if (capture_status != cudaStreamCaptureStatusNone) {
            CUDNN_FE_LOG_LABEL_ENDL("INFO: cuda graph capture active, aborting warmup");
            return {error_code_t::OK, "cuda graph capture active, aborting warmup"};
        }

        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_begin_capture(fake_stream, cudaStreamCaptureModeRelaxed));

        std::unordered_map<int64_t, void *> tensor_uid_to_pointer_map;

        void *tmp_pointer = reinterpret_cast<void *>(0x7f0000000000llu);

        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_malloc((void **)&tmp_pointer, 1024 * 1024));

        // Capturing still packs PBV arguments on the host. DOUBLE/INT64 read
        // eight bytes even though no captured kernel is launched here.
        alignas(uint64_t) unsigned char tmp_scalar[sizeof(uint64_t)] = {};
        float const tmp_float                                        = 1.0F;
        std::memcpy(tmp_scalar, &tmp_float, sizeof(tmp_float));
        void *cpu_pointer = tmp_scalar;

        for (auto const &tensor : deserialized_tensor_properties) {
            if (tensor->get_is_virtual() == false) {
                if (tensor->get_is_pass_by_value() == false) {
                    tensor_uid_to_pointer_map.emplace(tensor->get_uid(), tmp_pointer);
                } else {
                    tensor_uid_to_pointer_map.emplace(tensor->get_uid(), cpu_pointer);
                }
            }
        }

        CUDNN_FE_LOG_LABEL_ENDL("INFO: full_graph_inputs: " << full_graph_inputs.size() << " elements");
        for (auto const &tensor : full_graph_inputs) {
            CUDNN_FE_LOG_LABEL_ENDL("\tuid: " << tensor->get_uid()
                                              << ", is_pass_by_value = " << tensor->get_is_pass_by_value());
            if (tensor->get_is_pass_by_value() == false) {
                tensor_uid_to_pointer_map.emplace(tensor->get_uid(), tmp_pointer);
            } else {
                tensor_uid_to_pointer_map.emplace(tensor->get_uid(), cpu_pointer);
            }
        }
        CUDNN_FE_LOG_LABEL_ENDL("INFO: full_graph_outputs: " << full_graph_outputs.size() << " elements");
        for (auto const &tensor : full_graph_outputs) {
            CUDNN_FE_LOG_LABEL_ENDL("\tuid: " << tensor->get_uid());
            tensor_uid_to_pointer_map.emplace(tensor->get_uid(), tmp_pointer);
        }

        CHECK_CUDNN_FRONTEND_ERROR(
            extend_tensor_map_with_pass_by_value_tensors_(tensor_uid_to_pointer_map, deserialized_pass_by_value));

        // Fake storage has no shape-sized allocation contract. Preserve normal
        // execution dumps while omitting them only for this fake capture call.
        auto cudnn_status =
            execute_uid_map_impl(handle, tensor_uid_to_pointer_map, tmp_pointer, plans.candidate, {}, {}, {}, false);
        (void)cudnn_status;  // No need to check bad executes

        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_end_capture(fake_stream, &graph_obj));

        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_graph_destroy(graph_obj));

        _CUDNN_CHECK_CUDA_ERROR(detail::cuda_free(tmp_pointer));

        _CUDNN_CHECK_CUDNN_ERROR(detail::set_stream(handle, original_stream));

        if (original_stream == nullptr) {
            _CUDNN_CHECK_CUDA_ERROR(detail::cuda_stream_destroy(fake_stream));
        }

        CUDNN_FE_LOG_BANNER("WARMUP (END FAKE GRAPH CAPTURE) ");

        return {error_code_t::OK, ""};
    }

    /**
     * @brief Serialize graph execution-plan payload, optionally with graph structure.
     *
     * When @p serialize_structure is true, the payload includes structural graph metadata
     * (context/nodes/tensors) in addition to plan fields. When false, the payload is
     * plan-only and is suitable for handle-based plan reload paths that do not rebuild
     * graph structure. Plan execution remains valid in plan-only mode.
     *
     * Recommendation: if the consumer does not call explicit structural deserialize
     * (deserialize(const json&, ...)), prefer serialize_structure=false.
     *
     * @param data Output UBJSON payload.
     * @param serialize_structure Include structural graph metadata when true.
     * @return error_t OK on success, otherwise an error code describing the failure.
     */
    error_t
    serialize(std::vector<uint8_t> &data, bool serialize_structure = true) const {
        CUDNN_FE_LOG_BANNER(" SERIALIZE PLAN  ");
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
        CHECK_CUDNN_FRONTEND_ERROR(assign_uids());
        json j;
        j["json_version"] = GRAPH_JSON_VERSION;
        // Optionally serialize the graph structure (nodes/tensors).
        if (serialize_structure) {
            serialize(j);
        }

        auto const candidate = plans.candidate;

        // OSS-sentinel candidates bypass the cuDNN backend and have no cudnnBackendExecutionPlan to write
        if (candidate == graph::Execution_plan_list::OSS_RMS_NORM_SILU_ENGINE_CANDIDATE) {
            return {error_code_t::GRAPH_NOT_SUPPORTED, "OSS engine graphs are not serializable"};
        }

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            candidate < 0 || candidate >= static_cast<int64_t>(plans.execution_plans.size()) ||
                plans.execution_plans[candidate] == nullptr,
            error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
            "Graph::serialize: no built execution plan (candidate = " + std::to_string(candidate) + ")");

        j["cudnn_backend_data"] = plan_serialization_detail::normalize_backend_plan_json(
            plans.execution_plans[candidate]->getJsonRepresentation());
        j["variant_pack_uids"] = variant_pack_uids;

        std::vector<BehaviorNote_t> selected_behavior_notes;
        CHECK_CUDNN_FRONTEND_ERROR(plans.get_behavior_notes_at_index(candidate, selected_behavior_notes));
        j["behavior_notes"] = std::vector<std::vector<BehaviorNote_t>>{std::move(selected_behavior_notes)};

        std::unordered_map<uid_t, pass_by_values_t> tensor_to_pass_by_value;
        // Pass-by-value data lives in the cached member restored on deserialize.
        if (sub_nodes.empty()) {
            tensor_to_pass_by_value = cached_pass_by_value;
        } else {
            CHECK_CUDNN_FRONTEND_ERROR(collect_pass_by_value_tensors_subtree(tensor_to_pass_by_value));
        }

        // Convert pass_by_values to JSON (unordered_map with numeric keys needs manual conversion)
        json pass_by_values_json = json::object();
        for (const auto &[uid, variant_value] : tensor_to_pass_by_value) {
            json variant_json;
            variant_json                             = variant_value;
            pass_by_values_json[std::to_string(uid)] = variant_json;
        }
        j["pass_by_values"] = pass_by_values_json;

        // Re-serializing a plan whose ownership was never recorded keeps it unrecorded.
        if (runtime_scalar_ownership_recorded) {
            std::vector<uid_t> runtime_scalar_uids;
            for (auto uid : runtime_scalar_uids_()) {
                if (tensor_to_pass_by_value.count(uid) != 0) runtime_scalar_uids.push_back(uid);
            }
            std::sort(runtime_scalar_uids.begin(), runtime_scalar_uids.end());
            j["runtime_scalar_uids"] = runtime_scalar_uids;
        }

        std::unordered_map<uid_t, std::tuple<int64_t, int64_t, std::vector<float>>> workspace_modifications;

        // Workspace modifications are cached when the graph is deserialized, walked otherwise.
        if (sub_nodes.empty()) {
            workspace_modifications = cached_workspace_modifications;
        } else {
            int64_t workspace_offset = 0;
            CHECK_CUDNN_FRONTEND_ERROR(collect_tensors_in_workspace_subtree(workspace_modifications, workspace_offset));
        }

        // Convert workspace_modifications to JSON (nlohmann::json doesn't support std::tuple directly)
        json workspace_modifications_json = json::object();
        for (const auto &[uid, tuple_value] : workspace_modifications) {
            json tuple_json = json::array();
            tuple_json.push_back(std::get<0>(tuple_value));
            tuple_json.push_back(std::get<1>(tuple_value));
            tuple_json.push_back(std::get<2>(tuple_value));
            workspace_modifications_json[std::to_string(uid)] = tuple_json;
        }
        j["workspace_modifications"] = workspace_modifications_json;

        AlignedOperands aligned_operands;
        if (sub_nodes.empty()) {
            aligned_operands = cached_aligned_operands;
        } else {
            CHECK_CUDNN_FRONTEND_ERROR(collect_aligned_operands_subtree(aligned_operands));
        }
        json aligned_operands_json = json::object();
        for (auto const &[uid, value] : aligned_operands) {
            aligned_operands_json[std::to_string(uid)] = json::array({value.first, value.second});
        }
        j["aligned_operands"] = aligned_operands_json;

        // Plan-only blobs omit tensors, so retain addressing mode separately from
        // the legacy two-integer alignment entries. Old readers may ignore this field.
        std::vector<uid_t> ragged_aligned_uids;
        for (auto const &[uid, value] : cached_aligned_stride_operands) {
            if (std::get<2>(value)) ragged_aligned_uids.push_back(uid);
        }
        std::sort(ragged_aligned_uids.begin(), ragged_aligned_uids.end());
        j["ragged_aligned_operands"] = ragged_aligned_uids;

        j["variant_pack_replacements"] = variant_pack_replacements;

        j["fe_workspace_size"] = fe_workspace_size;

        std::vector<std::pair<uid_t, char>> tensors_to_dump_uids;
        for (auto const &[tensor, fmt] : tensors_to_dump) {
            tensors_to_dump_uids.emplace_back(tensor->get_uid(), fmt);
        }
        j["tensors_to_dump"] = tensors_to_dump_uids;

        data = json::to_ubjson(j);
        CUDNN_FE_LOG_BANNER(" SERIALIZE PLAN (ALL OK) ");
        return {error_code_t::OK, ""};
#else
        CUDNN_FRONTEND_UNUSED(data);
        CUDNN_FRONTEND_UNUSED(serialize_structure);
        return {error_code_t::GRAPH_NOT_SUPPORTED, "unavailable when compiled with CUDNN_FRONTEND_SKIP_JSON_LIB"};
#endif
    }

    /**
     * @brief Deserialize an execution plan from a serialized byte blob.
     *
     * Parses @p data with from_ubjson and delegates to the json overload. Callers that
     * have already parsed the blob should call the json overload directly to avoid a
     * second parse.
     *
     * @param handle              cuDNN handle used to rebuild the execution plan.
     * @param data                UBJSON blob previously produced by serialize().
     * @param enforce_precompiled When true, fail unless the blob carries a precompiled plan.
     * @param run_warmup          When false, skip the throwaway warmup capture.
     * @return error_t OK on success, otherwise an error code describing the failure.
     */
    error_t
    deserialize(cudnnHandle_t handle,
                std::vector<uint8_t> const &data,
                bool const enforce_precompiled = false,
                bool run_warmup                = true) {
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
        return deserialize_plan_blob(handle, nullptr, data, enforce_precompiled, run_warmup);
#else
        CUDNN_FRONTEND_UNUSED(handle);
        CUDNN_FRONTEND_UNUSED(data);
        CUDNN_FRONTEND_UNUSED(enforce_precompiled);
        CUDNN_FRONTEND_UNUSED(run_warmup);
        return {error_code_t::GRAPH_NOT_SUPPORTED, "unavailable when compiled with CUDNN_FRONTEND_SKIP_JSON_LIB"};
#endif
    }

    /**
     * @brief Deserialize an execution plan without a cuDNN handle.
     *
     * Requires set_device_properties() to have been called before this method; the plan
     * is finalized against that descriptor instead of a handle. No warmup is performed —
     * warmup requires a handle. Execution still requires a handle: execute(handle, ...).
     *
     * The data parameter must be a std::vector<uint8_t> blob produced by serialize().
     * Note that std::vector<char> and std::string forms convert via nlohmann's implicit
     * constructor and enter the structural-graph deserialize(json) overload instead.
     *
     * Requires cuDNN >= 9.8 at compile and runtime; returns GRAPH_NOT_SUPPORTED when
     * compiled without JSON support. Runtime tests gate at 9.11 (matching the existing
     * deviceless sample) because this path has not been validated on 9.8–9.10.
     *
     * @param data                UBJSON blob previously produced by serialize().
     * @param enforce_precompiled When true, fail unless the blob carries a precompiled plan.
     * @return error_t OK on success, otherwise an error code describing the failure.
     */
    error_t
    deserialize(std::vector<uint8_t> const &data, bool const enforce_precompiled = false) {
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
        CUDNN_FE_LOG_BANNER(" DESERIALIZE PLAN WITHOUT HANDLE ");
        if (device_properties == nullptr) {
            return {error_code_t::ATTRIBUTE_NOT_SET,
                    "device_properties is not set; call set_device_properties() "
                    "before deserialize(), "
                    "or use deserialize(handle, data) to supply a cuDNN handle"};
        }
        return deserialize_plan_blob(nullptr, device_properties, data, enforce_precompiled, false);
#else
        CUDNN_FRONTEND_UNUSED(data);
        CUDNN_FRONTEND_UNUSED(enforce_precompiled);
        return {error_code_t::GRAPH_NOT_SUPPORTED, "unavailable when compiled with CUDNN_FRONTEND_SKIP_JSON_LIB"};
#endif
    }

#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
    /**
     * @brief Deserialize an execution plan from an already-parsed json.
     *
     * Avoids a second from_ubjson parse. run_warmup=false skips the throwaway warmup capture.
     *
     * @param handle              cuDNN handle used to rebuild the execution plan.
     * @param j                   Parsed json graph, as produced by serialize().
     * @param enforce_precompiled When true, fail unless the json carries a precompiled plan.
     * @param run_warmup          When false, skip the throwaway warmup capture.
     * @return error_t OK on success, otherwise an error code describing the failure.
     */
    error_t
    deserialize(cudnnHandle_t handle, json const &j, bool const enforce_precompiled = false, bool run_warmup = true) {
        CUDNN_FE_LOG_BANNER(" DESERIALIZE PLAN WITH HANDLE  ");
        return deserialize_plan_impl(handle, nullptr, j, enforce_precompiled, run_warmup);
    }

   private:
    // NV_CUDNN_DISABLE_EXCEPTION controls FE throwing helpers, not exceptions from JSON conversion.
    static error_t
    tensor_from_json(json const &tensor_info, Tensor_attributes &tensor_attributes) {
        try {
            from_json(tensor_info, tensor_attributes);
        } catch (std::exception const &e) {
            return {error_code_t::INVALID_VALUE, std::string("Serialized tensor is malformed: ") + e.what()};
        }
        return {error_code_t::OK, ""};
    }

    error_t
    deserialize_plan_blob(cudnnHandle_t handle,
                          std::shared_ptr<const DeviceProperties> device_prop,
                          std::vector<uint8_t> const &data,
                          bool enforce_precompiled,
                          bool run_warmup) {
        try {
            return deserialize_plan_impl(
                handle, std::move(device_prop), json::from_ubjson(data), enforce_precompiled, run_warmup);
        } catch (std::exception const &error) {
            return {error_code_t::INVALID_VALUE,
                    std::string("Serialized execution plan is malformed: ") + error.what()};
        }
    }

    error_t
    deserialize_plan_impl(cudnnHandle_t handle,
                          std::shared_ptr<const DeviceProperties> device_prop,
                          json const &j,
                          bool const enforce_precompiled,
                          bool run_warmup) {
        try {
            Graph restored;
            restored.INode::operator=(*this);
            restored.sub_nodes.clear();
            restored.full_graph_outputs.clear();
            restored.gid               = gid;
            restored.device_properties = device_properties;
            restored.kernel_cache      = kernel_cache;
            restored.plans.set_kernel_cache(kernel_cache);
            restored.cuda_graph_retention = cuda_graph_retention;
            restored.plans.set_cuda_graph_retention(cuda_graph_retention);
            restored.is_dynamic_shape_enabled  = is_dynamic_shape_enabled;
            restored.is_override_shape_enabled = is_override_shape_enabled;
            auto status =
                restored.restore_plan_state(handle, std::move(device_prop), j, enforce_precompiled, run_warmup);
            if (status.is_good()) {
                *this = std::move(restored);
            }
            return status;
        } catch (std::exception const &error) {
            return {error_code_t::INVALID_VALUE,
                    std::string("Serialized execution plan is malformed: ") + error.what()};
        }
    }

    error_t
    restore_plan_state(cudnnHandle_t handle,
                       std::shared_ptr<const DeviceProperties> device_prop,
                       json const &j,
                       bool enforce_precompiled,
                       bool run_warmup) {
        CHECK_CUDNN_FRONTEND_ERROR(check_graph_json_version(j));
        // Preserve tensor-parser diagnostics even for a structural payload without a backend plan.
        if (j.contains("tensors") && j.at("tensors").is_array()) {
            for (auto const &info : j.at("tensors")) {
                Tensor_attributes tensor;
                CHECK_CUDNN_FRONTEND_ERROR(tensor_from_json(info, tensor));
            }
        }
        RETURN_CUDNN_FRONTEND_ERROR_IF(enforce_precompiled && !j.contains("cudnn_backend_data"),
                                       error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                                       "enforce_precompiled requested, but serialized graph has no "
                                       "precompiled execution plan");

        // Parse every frontend field before constructing a plan or publishing any executable state.
        auto metadata = plan_serialization_detail::parse(j);
        std::vector<std::pair<uid_t, std::pair<uid_t, int64_t>>> ordered;
        CHECK_CUDNN_FRONTEND_ERROR(order_variant_pack_replacements(metadata.replacements, ordered));
        plan_serialization_detail::validate_owned_spans(metadata, ordered);

        auto const &serialized_plan = j["cudnn_backend_data"].get_ref<std::string const &>();
        if (device_prop != nullptr) {
            CHECK_CUDNN_FRONTEND_ERROR(plans.build_plans(device_prop, serialized_plan));
        } else {
            CHECK_CUDNN_FRONTEND_ERROR(plans.build_plans(handle, serialized_plan));
        }
        // A plan saved before #3224, or by a graph without override shapes, still holds the streamK decode config.
        // The backend op graph is the only record of its kind; any SDPA forward mode counts, as Q is not identified.
        auto const backend_graph = json::parse(serialized_plan, nullptr, false);
        auto const is_sdpa_fwd   = [&backend_graph] {
            if (!backend_graph.is_object() || !backend_graph.contains("operationGraph")) return false;
            auto const &op_graph = backend_graph.at("operationGraph");
            if (!op_graph.is_object() || !op_graph.contains("finalizeMode")) return false;
            auto const &mode = op_graph.at("finalizeMode");
            return mode.is_string() && (mode == "SDPA_FWD" || mode == "UNIFIED_SDPA_FWD");
        }();
        CHECK_CUDNN_FRONTEND_ERROR(plans.mark_restored_streamk_decode(is_sdpa_fwd));
        // The backend records the flag on a saved plan's engine. A plan saved without it may need every CTA
        // resident, so a graph that disables cooperative configs declines it instead of running it, now or once the
        // flag is set later.
        auto const saved_with_flag = backend_graph.is_object() && backend_graph.contains("engine") &&
                                     backend_graph.at("engine").is_object() &&
                                     backend_graph.at("engine").value("disableCooperative", false);
        RETURN_CUDNN_FRONTEND_ERROR_IF(context.get_disable_cooperative() && !saved_with_flag,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "The serialized plan was saved without set_disable_cooperative(true).");
        queued_without_disable_cooperative = !saved_with_flag;

        auto const backend_workspace = plans.execution_plans.at(0)->getWorkspaceSize();
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            backend_workspace < 0 || metadata.workspace_size > std::numeric_limits<int64_t>::max() - backend_workspace,
            error_code_t::INVALID_VALUE,
            "Serialized total workspace size overflows");
        std::vector<BehaviorNote_t> behaviors;
        for (auto note : plans.execution_plans.at(0)->getAllBehaviorNotes()) {
            behaviors.push_back(detail::convert_from_cudnn_type(note));
        }
        plans.behavior_notes = {std::move(behaviors)};
        std::vector<NumericalNote_t> numerics;
        for (auto note : plans.execution_plans.at(0)->getAllNumericNotes()) {
            numerics.push_back(detail::convert_from_cudnn_type(note));
        }
        plans.numeric_notes                  = {std::move(numerics)};
        variant_pack_uids                    = std::move(metadata.uids);
        deserialized_pass_by_value           = std::move(metadata.scalars);
        deserialized_runtime_scalar_uids     = std::move(metadata.runtime_scalars);
        runtime_scalar_ownership_recorded    = metadata.runtime_scalars_recorded;
        deserialized_workspace_modifications = std::move(metadata.workspace);
        deserialized_aligned_operands        = std::move(metadata.aligned);
        variant_pack_replacements            = std::move(metadata.replacements);
        fe_workspace_size                    = metadata.workspace_size;
        if (metadata.has_structure) {
            gid = metadata.gid;
        }
        for (auto &[uid, tensor] : metadata.tensors) {
            (void)uid;
            deserialized_tensor_properties.insert(std::move(tensor));
        }
        tensors_to_dump = std::move(metadata.dumps);

        // Initialize the execution caches from deserialized data
        cached_pass_by_value           = deserialized_pass_by_value;
        cached_workspace_modifications = deserialized_workspace_modifications;
        count_node_producing_workspace_modifications_();
        cached_aligned_operands = deserialized_aligned_operands;
        CHECK_CUDNN_FRONTEND_ERROR(refresh_aligned_stride_operands_(metadata.ragged_aligned));
        refresh_host_copy_sources_();

        // Reset prep state in case this Graph is being re-deserialized; otherwise the
        // eager prep below would early-return with the old slot layout.
        varpack_prep_state->prepared.store(false, std::memory_order_release);
        varpack_template = {};

        // Eager prep, matching what build_plans() does for fresh-build graphs.
        CHECK_CUDNN_FRONTEND_ERROR(prepare_variant_pack_template());

        if (run_warmup && handle != nullptr) {
            CHECK_CUDNN_FRONTEND_ERROR(warmup(handle));
        }

        CUDNN_FE_LOG_BANNER(" DESERIALIZE PLAN (ALL OK) ");

        return {error_code_t::OK, ""};
    }

   public:
#endif

    Type
    getType() override {
        return Type::COMPOSITE;
    }

    Graph &
    set_intermediate_data_type(DataType_t type);
    Graph &
    set_io_data_type(DataType_t type);
    Graph &
    set_compute_data_type(DataType_t type);
    Graph &
    set_dynamic_shape_enabled(bool is_enabled);
    Graph &
    set_override_shape_enabled(bool is_enabled);
    Graph &
    set_sm_count(int32_t type);
    //! When true, the graph's plans avoid configurations that need all of their CTAs resident on the GPU at once
    //! (cooperative launches, cross-CTA barriers outside a cluster). Those deadlock when other kernels hold SMs
    //! until this graph's kernel finishes, as communication kernels do. Requires cuDNN 9.30.0 or later, whose
    //! normalization engines and most runtime fusion convolution, matmul and attention engines honor it; other
    //! engines ignore it. The heuristics query leaves those configurations out, create_execution_plan(engine_id,
    //! knobs) refuses them, a restored plan must have been saved with the flag set, and the open-source
    //! RmsNorm+SiLU engine is skipped. Call it before create_execution_plans() and before deserialize(): once it is
    //! set, plans created without it, or restored from a plan saved without it, make check_support(), the builds,
    //! execute(), autotune() and the CUDA graph calls return GRAPH_NOT_SUPPORTED.
    Graph &
    set_disable_cooperative(bool disable);
    Graph &
    set_sm_version(int32_t version);
    Graph &
    set_kernel_cache(std::shared_ptr<KernelCache> cache);

    //! How CUDA graphs recorded from this graph keep its execution plans'
    //! resources alive (see CudaGraphRetention_t). Takes effect for execution
    //! plans built afterwards, so call it before
    //! create_execution_plans()/build_plans() or deserialize(). With cuDNN 9.28+,
    //! the setting also applies to the backend's retention
    //! (CUDNN_ATTR_EXECUTION_PLAN_CUDA_GRAPH_RETENTION); with cuDNN 9.27, whose
    //! backend always retains, CudaGraphRetention_t::NONE only removes the
    //! frontend's own references.
    Graph &
    set_cuda_graph_retention(CudaGraphRetention_t retention) {
        cuda_graph_retention = retention;
        plans.set_cuda_graph_retention(retention);
        return *this;
    }

    //! The mode in effect: the one set with set_cuda_graph_retention(), else the
    //! CUDNN_CUDA_GRAPH_RETENTION environment variable ("per_graph" or "none"),
    //! else CudaGraphRetention_t::PER_GRAPH.
    CudaGraphRetention_t
    get_cuda_graph_retention() const {
        return detail::effective_cuda_graph_retention(cuda_graph_retention);
    }
    Graph &
    set_device_properties(std::shared_ptr<const DeviceProperties> device_prop);

    Graph &
    set_name(std::string const &name) {
        context.set_name(name);
        return *this;
    }

    error_t
    query_tensor_attributes_of_uid(int64_t const uid, Tensor_attributes &tensor) const;

    std::shared_ptr<Tensor_attributes>
    tensor(Tensor_attributes const &tensor);

    // Overloaded tensor() methods for compile-time constants
    std::shared_ptr<Tensor_attributes>
    tensor(float const &scalar, ScalarType scalar_type);

    std::shared_ptr<Tensor_attributes>
    tensor(half const &scalar, ScalarType scalar_type);

    std::shared_ptr<Tensor_attributes>
    tensor(nv_bfloat16 const &scalar, ScalarType scalar_type);

    std::shared_ptr<Tensor_attributes>
    tensor(int32_t const &scalar, ScalarType scalar_type);

    std::shared_ptr<Tensor_attributes>
    tensor(int64_t const &scalar, ScalarType scalar_type);

    std::shared_ptr<Tensor_attributes>
    tensor(double const &scalar, ScalarType scalar_type);

    std::shared_ptr<Tensor_attributes>
    tensor_like(std::shared_ptr<Tensor_attributes> const &tensor, std::string const &name = std::string{});

    std::array<std::shared_ptr<Tensor_attributes>, 3> layernorm(std::shared_ptr<Tensor_attributes>,
                                                                std::shared_ptr<Tensor_attributes>,
                                                                std::shared_ptr<Tensor_attributes>,
                                                                Layernorm_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> adalayernorm(std::shared_ptr<Tensor_attributes>,
                                                                   std::shared_ptr<Tensor_attributes>,
                                                                   std::shared_ptr<Tensor_attributes>,
                                                                   AdaLayernorm_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> instancenorm(std::shared_ptr<Tensor_attributes>,
                                                                   std::shared_ptr<Tensor_attributes>,
                                                                   std::shared_ptr<Tensor_attributes>,
                                                                   Instancenorm_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 5> batchnorm(std::shared_ptr<Tensor_attributes>,
                                                                std::shared_ptr<Tensor_attributes>,
                                                                std::shared_ptr<Tensor_attributes>,
                                                                Batchnorm_attributes);

    std::shared_ptr<Tensor_attributes> batchnorm_inference(std::shared_ptr<Tensor_attributes>,
                                                           std::shared_ptr<Tensor_attributes>,
                                                           std::shared_ptr<Tensor_attributes>,
                                                           std::shared_ptr<Tensor_attributes>,
                                                           std::shared_ptr<Tensor_attributes>,
                                                           Batchnorm_inference_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 6> bn_finalize(std::shared_ptr<Tensor_attributes>,
                                                                  std::shared_ptr<Tensor_attributes>,
                                                                  std::shared_ptr<Tensor_attributes>,
                                                                  std::shared_ptr<Tensor_attributes>,
                                                                  std::shared_ptr<Tensor_attributes>,
                                                                  std::shared_ptr<Tensor_attributes>,
                                                                  BN_finalize_attributes);

    std::shared_ptr<Tensor_attributes> conv_fprop(std::shared_ptr<Tensor_attributes>,
                                                  std::shared_ptr<Tensor_attributes>,
                                                  Conv_fprop_attributes);

    std::shared_ptr<Tensor_attributes> conv_dgrad(std::shared_ptr<Tensor_attributes>,
                                                  std::shared_ptr<Tensor_attributes>,
                                                  Conv_dgrad_attributes);

    std::shared_ptr<Tensor_attributes> conv_wgrad(std::shared_ptr<Tensor_attributes>,
                                                  std::shared_ptr<Tensor_attributes>,
                                                  Conv_wgrad_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 5> dbn_weight(std::shared_ptr<Tensor_attributes>,
                                                                 std::shared_ptr<Tensor_attributes>,
                                                                 std::shared_ptr<Tensor_attributes>,
                                                                 std::shared_ptr<Tensor_attributes>,
                                                                 std::shared_ptr<Tensor_attributes>,
                                                                 DBN_weight_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> batchnorm_backward(std::shared_ptr<Tensor_attributes>,
                                                                         std::shared_ptr<Tensor_attributes>,
                                                                         std::shared_ptr<Tensor_attributes>,
                                                                         Batchnorm_backward_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> layernorm_backward(std::shared_ptr<Tensor_attributes>,
                                                                         std::shared_ptr<Tensor_attributes>,
                                                                         std::shared_ptr<Tensor_attributes>,
                                                                         Layernorm_backward_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> adalayernorm_backward(std::shared_ptr<Tensor_attributes>,
                                                                            std::shared_ptr<Tensor_attributes>,
                                                                            std::shared_ptr<Tensor_attributes>,
                                                                            AdaLayernorm_backward_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> instancenorm_backward(std::shared_ptr<Tensor_attributes>,
                                                                            std::shared_ptr<Tensor_attributes>,
                                                                            std::shared_ptr<Tensor_attributes>,
                                                                            Instancenorm_backward_attributes);
    std::array<std::shared_ptr<Tensor_attributes>, 2> genstats(std::shared_ptr<Tensor_attributes>, Genstats_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 2> rmsnorm(std::shared_ptr<Tensor_attributes>,
                                                              std::shared_ptr<Tensor_attributes>,
                                                              Rmsnorm_attributes);

    std::shared_ptr<Tensor_attributes> rope(std::shared_ptr<Tensor_attributes>,
                                            std::shared_ptr<Tensor_attributes>,
                                            RoPE_attributes);

    std::shared_ptr<Tensor_attributes> rope_backward(std::shared_ptr<Tensor_attributes>,
                                                     std::shared_ptr<Tensor_attributes>,
                                                     RoPE_backward_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> rmsnorm_backward(std::shared_ptr<Tensor_attributes>,
                                                                       std::shared_ptr<Tensor_attributes>,
                                                                       std::shared_ptr<Tensor_attributes>,
                                                                       std::shared_ptr<Tensor_attributes>,
                                                                       Rmsnorm_backward_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 2> sdpa(std::shared_ptr<Tensor_attributes>,
                                                           std::shared_ptr<Tensor_attributes>,
                                                           std::shared_ptr<Tensor_attributes>,
                                                           SDPA_attributes);

    // FP8 version
    std::array<std::shared_ptr<Tensor_attributes>, 4> sdpa_fp8(std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               SDPA_fp8_attributes);

    // MXFP8 version
    std::array<std::shared_ptr<Tensor_attributes>, 3> sdpa_fp8(std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               std::shared_ptr<Tensor_attributes>,
                                                               SDPA_fp8_attributes);

    inline std::array<std::shared_ptr<Tensor_attributes>, 7> sdpa_fp8_backward(std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               std::shared_ptr<Tensor_attributes>,
                                                                               SDPA_fp8_backward_attributes);

    // MXFP8 version
    std::array<std::shared_ptr<Tensor_attributes>, 6> sdpa_fp8_backward(std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        std::shared_ptr<Tensor_attributes>,
                                                                        SDPA_fp8_backward_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 3> sdpa_backward(std::shared_ptr<Tensor_attributes>,
                                                                    std::shared_ptr<Tensor_attributes>,
                                                                    std::shared_ptr<Tensor_attributes>,
                                                                    std::shared_ptr<Tensor_attributes>,
                                                                    std::shared_ptr<Tensor_attributes>,
                                                                    std::shared_ptr<Tensor_attributes>,
                                                                    SDPA_backward_attributes);

    std::shared_ptr<Tensor_attributes> slice(std::shared_ptr<Tensor_attributes>, Slice_attributes);

    std::shared_ptr<Tensor_attributes> transpose(std::shared_ptr<Tensor_attributes>, Transpose_attributes);

    std::array<std::shared_ptr<Tensor_attributes>, 2> block_scale_quantize(std::shared_ptr<Tensor_attributes>,
                                                                           Block_scale_quantize_attributes);

    std::shared_ptr<Tensor_attributes> block_scale_dequantize(std::shared_ptr<Tensor_attributes>,
                                                              std::shared_ptr<Tensor_attributes>,
                                                              Block_scale_dequantize_attributes);

    std::shared_ptr<Tensor_attributes> concatenate(std::vector<std::shared_ptr<Tensor_attributes>>,
                                                   Concatenate_attributes);

    std::shared_ptr<Tensor_attributes> moe_grouped_matmul(std::shared_ptr<Tensor_attributes>,
                                                          std::shared_ptr<Tensor_attributes>,
                                                          std::shared_ptr<Tensor_attributes>,
                                                          std::shared_ptr<Tensor_attributes>,
                                                          std::shared_ptr<Tensor_attributes>,
                                                          Moe_grouped_matmul_attributes);

    std::shared_ptr<Tensor_attributes> moe_grouped_matmul_bwd(std::shared_ptr<Tensor_attributes>,
                                                              std::shared_ptr<Tensor_attributes>,
                                                              std::shared_ptr<Tensor_attributes>,
                                                              Moe_grouped_matmul_bwd_attributes);

    [[deprecated]] std::array<std::shared_ptr<Tensor_attributes>, 2>
    scaled_dot_product_flash_attention(std::shared_ptr<Tensor_attributes> q,
                                       std::shared_ptr<Tensor_attributes> k,
                                       std::shared_ptr<Tensor_attributes> v,
                                       SDPA_attributes attributes) {
        return sdpa(q, k, v, attributes);
    }
    [[deprecated]] std::array<std::shared_ptr<Tensor_attributes>, 3>
    scaled_dot_product_flash_attention_backward(std::shared_ptr<Tensor_attributes> q,
                                                std::shared_ptr<Tensor_attributes> k,
                                                std::shared_ptr<Tensor_attributes> v,
                                                std::shared_ptr<Tensor_attributes> o,
                                                std::shared_ptr<Tensor_attributes> dO,
                                                std::shared_ptr<Tensor_attributes> stats,
                                                SDPA_backward_attributes attributes) {
        return sdpa_backward(q, k, v, o, dO, stats, attributes);
    }

    error_t
    create_execution_plans(std::vector<HeurMode_t> const &mode);

    error_t
    create_execution_plan(int64_t const engine_id, std::unordered_map<KnobType_t, int64_t> const &knobs);

    int64_t
    get_execution_plan_count() const;

    inline error_t
    get_engine_count(int64_t &count);

    inline error_t
    get_knobs_for_engine(int64_t const engine, std::vector<Knob> &);

    error_t
    check_support(cudnnHandle_t h) {
        // handle not required anymore
        // TODO: remove this function in next release
        (void)h;
        return check_support();
    }

    bool
    has_single_row_sdpa_forward_() const {
        return std::any_of(
            sub_nodes.begin(), sub_nodes.end(), [](auto const &node) { return node->is_single_row_sdpa_forward(); });
    }

    // An SDPA decode graph marks the streamK decode config to refuse execute-time overrides, and declines it up
    // front when overrides are enabled (#3224).
    void
    flag_streamk_decode_() {
        auto const decode = has_single_row_sdpa_forward_();
        plans.set_single_row_sdpa_forward(decode);
        plans.set_decline_streamk_decode(decode && context.get_override_shape_enabled());
    }

    // The first node preference (INode::override_heuristics_query) and its rank; engine ID -1 when there is none.
    std::tuple<int64_t, std::unordered_map<KnobType_t, int64_t>, INode::PreferredConfigRank>
    preferred_config_() const {
        for (auto const &sub_node : sub_nodes) {
            auto preferred = sub_node->override_heuristics_query();
            if (preferred.first != -1) {
                return {preferred.first, std::move(preferred.second), sub_node->preferred_config_rank()};
            }
        }
        return {-1, {}, INode::PreferredConfigRank::AHEAD};
    }

    // An explicitly created config (a saved or replayed engine ID and knobs) passes the admission the heuristics
    // query applies: where a node admits ONLY its preferred config, the engine ID and every knob of that config must
    // match. A record without one of those knobs would let the backend choose it, so it is refused too.
    error_t
    check_explicit_config_admitted_(int64_t const engine_id,
                                    std::unordered_map<KnobType_t, int64_t> const &user_knobs) const {
        auto const preferred = preferred_config_();
        if (std::get<0>(preferred) == -1 || std::get<2>(preferred) != INode::PreferredConfigRank::ONLY) {
            return {error_code_t::OK, ""};
        }
        auto const &preferred_knobs = std::get<1>(preferred);
        bool const admitted         = engine_id == std::get<0>(preferred) &&
                              std::all_of(preferred_knobs.begin(), preferred_knobs.end(), [&](auto const &knob) {
                                  auto const it = user_knobs.find(knob.first);
                                  return it != user_knobs.end() && it->second == knob.second;
                              });
        RETURN_CUDNN_FRONTEND_ERROR_IF(!admitted,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "Engine ID " + std::to_string(engine_id) +
                                           " with these knobs is not admissible for this graph: the only admissible "
                                           "config is engine ID " +
                                           std::to_string(std::get<0>(preferred)) +
                                           " with all of its knobs, as the heuristics query lists it.");
        return {error_code_t::OK, ""};
    }

    // On SM90 no backend plan computes per-tensor FP8 SDPA with dropout correctly, and none raises: the forward faults
    // (TILE_N 3 writes shared memory out of bounds) or returns O without the dropout mask (TILE_N 2), and the backward
    // returns wrong dQ / dK / dV. A dropout node at probability 0 still lowers the RNG and is wrong in the backward
    // too. Measured on cuDNN 9.21 through 9.30; no fixed version is known, so the decline has no upper bound yet.
    error_t
    check_sm90_fp8_dropout_() const {
        auto const fp8_dropout = std::any_of(
            sub_nodes.begin(), sub_nodes.end(), [](auto const &node) { return node->is_fp8_dropout_sdpa(); });
        if (!fp8_dropout) return {error_code_t::OK, ""};
        auto const target_sm = plan_target_sm_();
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            target_sm == 90 || (target_sm == 0 && device_properties != nullptr),
            error_code_t::GRAPH_NOT_SUPPORTED,
            "cuDNN " + std::to_string(detail::get_backend_version()) +
                ": per-tensor FP8 SDPA with dropout (forward and backward) is not supported on "
                "SM90; the backend's plans fault or return wrong results. Use FP16/BF16 "
                "SDPA for dropout, or omit the dropout node (a probability of 0 still lowers it)." +
                (target_sm == 0 ? " The target SM could not be read from the device properties." : ""));
        return {error_code_t::OK, ""};
    }

    // The SM the backend plans for. A device-properties descriptor reaches the heuristics and the engine and wins over
    // set_sm_version and the current device; its JSON carries the SM as "deviceVer" (900 for SM90). 0: unreadable.
    int32_t
    plan_target_sm_() const {
        if (device_properties == nullptr) {
            (void)context.populate_sm_version_from_device();
            return context.get_sm_version();
        }
        std::vector<uint8_t> buf;
        if (device_properties->serialize(buf).is_bad()) return 0;
        std::string const json(buf.begin(), buf.end());
        std::string const key = "\"deviceVer\":";
        auto const at         = json.find(key);
        if (at == std::string::npos) return 0;
        return static_cast<int32_t>(std::strtol(json.c_str() + at + key.size(), nullptr, 10) / 10);
    }

    // cuDNN 9.11 removed Maxwell, Pascal and Volta (compute capability below 7.5), but its heuristics still return
    // plans for them that build and only fail at execute (CUDNN_STATUS_EXECUTION_FAILED); decline them up front.
    error_t
    check_backend_supports_sm_(int32_t const sm_version) const {
        RETURN_CUDNN_FRONTEND_ERROR_IF(sm_version > 0 && sm_version < 75 && detail::get_backend_version() >= 91100,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "cuDNN " + std::to_string(detail::get_backend_version()) +
                                           " supports compute capability 7.5 (Turing) and newer; the target is SM" +
                                           std::to_string(sm_version) +
                                           ". cuDNN 9.10 is the last release for Maxwell, Pascal and Volta.");
        return {error_code_t::OK, ""};
    }

    // The flag maps to backend attributes that ship in cuDNN 9.30.0 (pre-release 9.30.0 builds before .32 lack them).
    // Decline it, never ignore it, when either the headers this was compiled against or the loaded backend are older.
    error_t
    check_backend_supports_disable_cooperative_() const {
        if (!context.get_disable_cooperative()) {
            return {error_code_t::OK, ""};
        }
#if (CUDNN_VERSION >= 93000)
        RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 93000,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "set_disable_cooperative(true) requires cuDNN 9.30.0 or later; the backend is " +
                                           std::to_string(detail::get_backend_version()) + ".");
        return {error_code_t::OK, ""};
#else
        return {error_code_t::GRAPH_NOT_SUPPORTED,
                "set_disable_cooperative(true) requires cuDNN 9.30.0 or later headers; this build uses " +
                    std::to_string(CUDNN_VERSION) + "."};
#endif
    }

    // Plans queued or restored before set_disable_cooperative(true) were chosen without it; decline them rather than
    // build or run them.
    error_t
    check_queued_plans_honor_disable_cooperative_() const {
        RETURN_CUDNN_FRONTEND_ERROR_IF(context.get_disable_cooperative() && queued_without_disable_cooperative,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "set_disable_cooperative(true) was called after execution plans were created "
                                       "or deserialized without it; call it before create_execution_plans() and "
                                       "deserialize().");
        return {error_code_t::OK, ""};
    }

    // overload for deviceless AoT compilation
    error_t
    check_support() {
        CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());

        // Check OSS engine first if registered

        CHECK_CUDNN_FRONTEND_ERROR(context.populate_sm_version_from_device());
        auto sm_version = context.get_sm_version();
        CHECK_CUDNN_FRONTEND_ERROR(check_backend_supports_sm_(sm_version));
        CHECK_CUDNN_FRONTEND_ERROR(check_sm90_fp8_dropout_());

        // Check OSS RmsNorm+SiLU engine
        if (plans.has_oss_rms_norm_silu_engine()) {
            auto oss_status = plans.check_oss_rms_norm_silu_support(sm_version);
            if (oss_status.is_good()) {
                return {error_code_t::OK, ""};
            }
            // Fall through to check cuDNN plans
        }

        CHECK_CUDNN_FRONTEND_ERROR(plans.check_support());
        return {error_code_t::OK, ""};
    }

    // TODO: remove this function in next release
    error_t
    build(cudnnHandle_t const &handle,
          std::vector<HeurMode_t> const &mode,
          BuildPlanPolicy_t const policy     = BuildPlanPolicy_t::HEURISTICS_CHOICE,
          bool const do_multithreaded_builds = false);

    // overload for deviceless AoT compilation
    error_t
    build(std::vector<HeurMode_t> const &mode,
          BuildPlanPolicy_t const policy     = BuildPlanPolicy_t::HEURISTICS_CHOICE,
          bool const do_multithreaded_builds = false);

    // -----------------------------------------------------------------------
    // Variant pack template: pre-indexed flat array built at build_plans() time.
    // Eliminates per-call map operations in execute().
    // -----------------------------------------------------------------------

    struct VariantPackTemplate {
        std::vector<int64_t> all_uids;      // all UIDs in sorted order (user + internal)
        std::vector<void *> template_ptrs;  // pre-filled: pass_by_value entries,
                                            // nullptr for user/workspace slots
        std::vector<int> user_slots;        // indices into template_ptrs that the user
                                            // fills (sorted UID order)

        int required_user_count = 0;  // ordered bindings with every runtime scalar default omitted

        // Pre-computed slot indices for per-call updates (avoid linear scans at execute time)
        std::vector<std::pair<int, int64_t>> workspace_slots;                    // (slot, byte_offset)
        std::vector<std::pair<int, std::pair<int, int64_t>>> replacement_slots;  // (dst_slot, (src_slot, offset)) —
                                                                                 // only used by Slice nodes
        std::vector<std::pair<int, int64_t>> aligned_slots;  // (slot, byte alignment), user and replacement slots
        // Slots and uids handed to the backend, when a legacy Slice source the backend graph does not consume must be
        // left out (the backend rejects an unknown uid). Empty when every slot goes to the backend.
        std::vector<int> backend_slots;
        std::vector<int64_t> backend_uids;
    };

    VariantPackTemplate varpack_template;

    // Per-Graph sync state for lazy varpack-template prep. Wrapped in a box so
    // Graph stays default-copy/move-constructible (samples build Graphs into
    // std::tuple by copy).
    struct VarpackPrepState {
        std::atomic<bool> prepared{false};
        std::mutex mu;
    };
    struct VarpackPrepStateBox {
        std::unique_ptr<VarpackPrepState> ptr                = std::make_unique<VarpackPrepState>();
        VarpackPrepStateBox()                                = default;
        VarpackPrepStateBox(VarpackPrepStateBox &&) noexcept = default;
        VarpackPrepStateBox &
        operator=(VarpackPrepStateBox &&) noexcept = default;
        // Copy semantics: never copy the prepared flag. The cached template_ptrs
        // store raw addresses into the source Graph's pass-by-value storage; a
        // copied Graph must rebuild its own template on first use.
        VarpackPrepStateBox(VarpackPrepStateBox const & /*other*/) : ptr(std::make_unique<VarpackPrepState>()) {}
        VarpackPrepStateBox &
        operator=(VarpackPrepStateBox const &other) {
            if (this != &other) {
                ptr = std::make_unique<VarpackPrepState>();
            }
            return *this;
        }
        VarpackPrepState *
        operator->() const {
            return ptr.get();
        }
    };
    mutable VarpackPrepStateBox varpack_prep_state;

    // Prepares the variant pack template. Called automatically at the end of build_plans().
    error_t
    prepare_variant_pack_template() {
        std::lock_guard<std::mutex> lk(varpack_prep_state->mu);
        if (varpack_prep_state->prepared.load(std::memory_order_relaxed)) {
            return {error_code_t::OK, ""};
        }

        VariantPackTemplate t;

        // 1. Start with variant_pack_uids + any replacement source UIDs not already included.
        //    Replacement sources (e.g. slice input on cuDNN < 9.22 pointer-arithmetic fallback) may not
        //    be in variant_pack_uids; we still need a slot for the source pointer when replacements apply.
        t.all_uids.assign(variant_pack_uids.begin(), variant_pack_uids.end());
        std::vector<std::pair<uid_t, std::pair<uid_t, int64_t>>> ordered_replacements;
        CHECK_CUDNN_FRONTEND_ERROR(order_variant_pack_replacements(variant_pack_replacements, ordered_replacements));
        for (auto const &[from_uid, value] : ordered_replacements) {
            if (variant_pack_uids.find(from_uid) == variant_pack_uids.end()) {
                t.all_uids.push_back(from_uid);
            }
        }
        std::sort(t.all_uids.begin(), t.all_uids.end());
        t.template_ptrs.assign(t.all_uids.size(), nullptr);

        // 2. Build UID → slot index
        std::unordered_map<int64_t, int> uid_to_slot;
        for (int i = 0; i < (int)t.all_uids.size(); i++) {
            uid_to_slot[t.all_uids[i]] = i;
        }

        // 3. Pre-fill pass_by_value entries (scalars like epsilon, alpha, beta)
        std::unordered_map<int64_t, void *> pbv_ptrs;
        CHECK_CUDNN_FRONTEND_ERROR(extend_tensor_map_with_pass_by_value_tensors_(pbv_ptrs, cached_pass_by_value));
        for (auto const &[uid, ptr] : pbv_ptrs) {
            auto it = uid_to_slot.find(uid);
            if (it != uid_to_slot.end()) {
                t.template_ptrs[it->second] = ptr;
            } else {
                int slot = (int)t.all_uids.size();
                t.all_uids.push_back(uid);
                t.template_ptrs.push_back(ptr);
                uid_to_slot[uid] = slot;
            }
        }

        // 4. Register workspace entries (slots allocated, pointers filled at execute time)
        for (auto const &[uid, data] : cached_workspace_modifications) {
            auto it = uid_to_slot.find(uid);
            if (it == uid_to_slot.end()) {
                int slot = (int)t.all_uids.size();
                t.all_uids.push_back(uid);
                t.template_ptrs.push_back(nullptr);  // filled at execute time
                uid_to_slot[uid] = slot;
            }
        }

        // 5. Caller-declared runtime PBV defaults remain user-fillable: an explicit binding takes
        // precedence over the graph's value. Node-internal scalars, workspace and replacement
        // targets are graph-owned.
        auto const runtime_scalars = runtime_scalar_uids_();
        std::unordered_set<int64_t> workspace_uids;
        for (auto const &[uid, data] : cached_workspace_modifications) {
            workspace_uids.insert(uid);
        }
        std::unordered_set<int64_t> replacement_dst_uids;
        for (auto const &[from_uid, value] : variant_pack_replacements) {
            (void)from_uid;
            replacement_dst_uids.insert(value.first);  // value.first = to_uid (the destination)
        }
        for (int i = 0; i < (int)t.template_ptrs.size(); i++) {
            int64_t uid = t.all_uids[i];
            if (workspace_uids.find(uid) != workspace_uids.end() ||
                replacement_dst_uids.find(uid) != replacement_dst_uids.end()) {
                continue;
            }
            if (t.template_ptrs[i] == nullptr) {
                t.user_slots.push_back(i);
                ++t.required_user_count;
            } else if (runtime_scalars.count(uid) != 0) {
                t.user_slots.push_back(i);
            }
        }

        // Known PBV values may have appended slots outside the original sorted
        // variant-pack UIDs. Every caller-facing binding order must stay sorted.
        std::sort(
            t.user_slots.begin(), t.user_slots.end(), [&](int a, int b) { return t.all_uids[a] < t.all_uids[b]; });

        // A legacy Slice destination is checked too: its pointer is the source pointer plus the slice offset.
        for (int slot = 0; slot < (int)t.all_uids.size(); slot++) {
            auto it = cached_aligned_operands.find(t.all_uids[slot]);
            if (it != cached_aligned_operands.end() && it->second.first > 1 && t.template_ptrs[slot] == nullptr &&
                workspace_uids.find(t.all_uids[slot]) == workspace_uids.end()) {
                t.aligned_slots.emplace_back(slot, it->second.first);
            }
        }

        // 6. Pre-compute workspace slot indices
        for (auto const &[uid, data] : cached_workspace_modifications) {
            const auto &[operation_type, offset, vec_data] = data;
            auto it                                        = uid_to_slot.find(uid);
            if (it != uid_to_slot.end()) {
                t.workspace_slots.emplace_back(it->second, offset);
            }
        }

        // 7. Pre-compute replacement slot indices
        // variant_pack_replacements: key = from_uid (source), value = {to_uid (destination), byte_offset}
        // Meaning: ptr[to_uid] = ptr[from_uid] + byte_offset (e.g. legacy slice fallback on cuDNN < 9.22)
        for (auto const &[from_uid, value] : ordered_replacements) {
            const auto &[to_uid, byte_offset] = value;
            auto it_src                       = uid_to_slot.find(from_uid);
            auto it_dst                       = uid_to_slot.find(to_uid);
            // Replacement: dst_ptr = src_ptr + byte_offset
            if (it_src != uid_to_slot.end() && it_dst != uid_to_slot.end()) {
                t.replacement_slots.emplace_back(it_dst->second, std::make_pair(it_src->second, byte_offset));
            }
        }

        for (int slot = 0; slot < (int)t.all_uids.size(); slot++) {
            int64_t uid = t.all_uids[slot];
            if (variant_pack_replacements.count(uid) == 0 || variant_pack_uids.count(uid) != 0) {
                t.backend_slots.push_back(slot);
                t.backend_uids.push_back(uid);
            }
        }
        if (t.backend_slots.size() == t.all_uids.size()) {
            t.backend_slots.clear();
            t.backend_uids.clear();
        }

        varpack_template = std::move(t);
        // Apply OSS slot indices before the release-store so a reader that
        // observes prepared=true also sees the slot writes.
        apply_oss_slot_indices_to_plans();
        varpack_prep_state->prepared.store(true, std::memory_order_release);

        return {error_code_t::OK, ""};
    }

    // Depends on plans.candidate; kept separate so autotune can re-apply without
    // rebuilding the (candidate-independent) variant pack template.
    void
    apply_oss_slot_indices_to_plans() {
        plans.set_oss_slot_indices([this](int64_t uid) -> int {
            if (uid < 0) return -1;
            for (size_t i = 0; i < varpack_template.all_uids.size(); ++i) {
                if (varpack_template.all_uids[i] == uid) return static_cast<int>(i);
            }
            return -1;
        });
    }

    std::unordered_map<uid_t, pass_by_values_t> const &
    get_variant_pack_scalar_defaults() const {
        return cached_pass_by_value;
    }

    // Scalar uids of a plan loaded from a payload without runtime_scalar_uids. Such a plan cannot
    // tell a caller-declared runtime scalar from a node-internal one, so a binding under any of
    // these uids is rejected; rebuilding and re-serializing the graph records the ownership.
    std::vector<int64_t>
    get_unrecorded_scalar_uids() const {
        std::vector<int64_t> uids;
        if (!runtime_scalar_ownership_recorded) {
            for (auto const &[uid, value] : deserialized_pass_by_value) {
                (void)value;
                uids.push_back(uid);
            }
            std::sort(uids.begin(), uids.end());
        }
        return uids;
    }

    error_t
    check_unrecorded_scalar_bindings_(std::unordered_map<int64_t, void *> const &bindings) const {
        if (runtime_scalar_ownership_recorded) {
            return {error_code_t::OK, ""};
        }
        for (auto const &[uid, value] : deserialized_pass_by_value) {
            (void)value;
            RETURN_CUDNN_FRONTEND_ERROR_IF(bindings.count(uid) != 0,
                                           error_code_t::INVALID_VARIANT_PACK,
                                           "Scalar uid " + std::to_string(uid) +
                                               " is bound, but this plan was serialized without runtime_scalar_uids "
                                               "and cannot tell a runtime scalar from a graph-owned one. Rebuild and "
                                               "re-serialize the graph to override it.");
        }
        return {error_code_t::OK, ""};
    }

    // Runtime scalars the caller declared as graph inputs; only these may be rebound at execute.
    // A node-internal scalar's uid is auto-assigned and can equal an unrelated caller key, so it
    // stays graph-owned. A deserialized plan knows only what it recorded (none if the field is absent).
    std::unordered_set<uid_t>
    runtime_scalar_uids_() const {
        std::unordered_set<uid_t> uids = deserialized_runtime_scalar_uids;
        for (auto const &input : full_graph_inputs) {
            if (input != nullptr && input->has_uid() && input->get_pass_by_value().has_value()) {
                uids.insert(input->get_uid());
            }
        }
        return uids;
    }

    // CUDA graph recording: a caller entry wins only for a caller-declared runtime scalar;
    // every other scalar default replaces whatever the (call-local) map holds under its uid.
    error_t
    bind_scalar_defaults_(std::unordered_map<int64_t, void *> &uid_to_device_ptrs) const {
        CHECK_CUDNN_FRONTEND_ERROR(check_unrecorded_scalar_bindings_(uid_to_device_ptrs));
        std::unordered_map<int64_t, void *> defaults;
        CHECK_CUDNN_FRONTEND_ERROR(extend_tensor_map_with_pass_by_value_tensors_(defaults, cached_pass_by_value));
        auto const rebindable = runtime_scalar_uids_();
        for (auto const &[uid, ptr] : defaults) {
            if (rebindable.count(uid) != 0) {
                uid_to_device_ptrs.emplace(uid, ptr);
            } else {
                uid_to_device_ptrs[uid] = ptr;
            }
        }
        return {error_code_t::OK, ""};
    }

    std::vector<int64_t>
    get_variant_pack_uids_sorted() const {
        std::vector<int64_t> user_uids;
        for (int slot : varpack_template.user_slots) {
            user_uids.push_back(varpack_template.all_uids[slot]);
        }
        return user_uids;
    }

    error_t
    build_plans(cudnnHandle_t const &handle,
                BuildPlanPolicy_t const policy     = BuildPlanPolicy_t::HEURISTICS_CHOICE,
                bool const do_multithreaded_builds = false) {
        // handle not required anymore
        // TODO: remove this function in next release
        (void)handle;
        return build_plans(policy, do_multithreaded_builds);
    }

    // overload for deviceless AoT compilation
    error_t
    build_plans(BuildPlanPolicy_t const policy     = BuildPlanPolicy_t::HEURISTICS_CHOICE,
                bool const do_multithreaded_builds = false);

    error_t
    build_plan_at_index(cudnnHandle_t const &handle, int64_t index) {
        // handle not required anymore
        // TODO: remove this function in next release
        (void)handle;
        return build_plan_at_index(index);
    }

    // overload for deviceless AoT compilation
    error_t
    build_plan_at_index(int64_t index);

    Graph &
    deselect_workspace_greater_than(int64_t const workspace) {
        plans.set_max_workspace_allowed(workspace);
        return *this;
    }

    /**
     * @brief Sets the maximum dynamic shared memory, in bytes, allowed for an execution plan.
     *
     * Call this before create_execution_plans() to let supported backends use the limit while
     * selecting pipeline stages. For direct-engine flows, call it before get_knobs_for_engine()
     * or create_execution_plan(). Changing the limit after a query does not regenerate existing
     * engine configurations or resize their pipeline stages; it only affects subsequent queries
     * and the existing post-query engine-config filter.
     */
    Graph &
    deselect_shared_mem_greater_than(int64_t const shared_memory_limit) {
        plans.set_max_shared_mem_allowed(shared_memory_limit);
        return *this;
    }

    Graph &
    deselect_engines(std::vector<std::string> const &engine_names) {
        plans.set_barred_names(engine_names);
        return *this;
    }

    Graph &
    select_behavior_notes(std::vector<BehaviorNote_t> const &notes) {
        auto status = plans.filter_behavior_notes(notes, true);
        if (status.is_bad()) {
            CUDNN_FE_LOG(status.get_message() << std::endl);
        }
        return *this;
    }

    Graph &
    select_numeric_notes(std::vector<NumericalNote_t> const &notes) {
        if (std::find(notes.begin(), notes.end(), NumericalNote_t::BATCH_INVARIANT) != notes.end()) {
            throw std::invalid_argument("The BATCH_INVARIANT numerical note requires a frontend Python graph engine.");
        }
        auto status = plans.filter_numeric_notes(notes, true);
        if (status.is_bad()) {
            CUDNN_FE_LOG(status.get_message() << std::endl);
        }
        return *this;
    }

    Graph &
    deselect_behavior_notes(std::vector<BehaviorNote_t> const &notes) {
        auto status = plans.filter_behavior_notes(notes, false);
        if (status.is_bad()) {
            CUDNN_FE_LOG(status.get_message() << std::endl);
        }
        return *this;
    }

    Graph &
    deselect_numeric_notes(std::vector<NumericalNote_t> const &notes) {
        auto status = plans.filter_numeric_notes(notes, false);
        if (status.is_bad()) {
            CUDNN_FE_LOG(status.get_message() << std::endl);
        }
        return *this;
    }

    error_t
    get_behavior_notes_for_plan_at_index(int64_t const index, std::vector<BehaviorNote_t> &notes) const;

    error_t
    get_behavior_notes(std::vector<BehaviorNote_t> &notes) const;

#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
    virtual void
    serialize(json &j) const override final {
        auto status = assign_uids();
        if (status.is_bad()) {
            throw std::runtime_error(status.get_message());
        }

        // Different from serialization of other INodes.
        // Go over each subnode and serialize them.
        json full_json;

        full_json["gid"]                                  = gid;
        full_json["context"]["compute_data_type"]         = context.get_compute_data_type();
        full_json["context"]["intermediate_data_type"]    = context.get_intermediate_data_type();
        full_json["context"]["io_data_type"]              = context.get_io_data_type();
        full_json["context"]["sm_count"]                  = context.get_target_sm_count();
        full_json["context"]["is_dynamic_shape_enabled"]  = context.get_dynamic_shape_enabled();
        full_json["context"]["is_override_shape_enabled"] = context.get_override_shape_enabled();
        // Written only when set, so graphs without it keep their serialized form and key().
        if (context.get_disable_cooperative()) {
            full_json["context"]["disable_cooperative"] = true;
        }
        if (!context.get_name().empty()) {
            full_json["context"]["name"] = context.get_name();
        }

        full_json.update(R"( {"tag": "GRAPH"})"_json);
        full_json["nodes"];
        for (auto const &sub_node : sub_nodes) {
            json j_sub_node;
            sub_node->serialize(j_sub_node);
            full_json["nodes"].push_back(std::move(j_sub_node));
        }

        j["gid"]     = full_json["gid"];
        j["context"] = full_json["context"];

        j["json_version"]           = GRAPH_JSON_VERSION;
        j["cudnn_backend_version"]  = detail::get_backend_version_string();
        j["cudnn_frontend_version"] = CUDNN_FRONTEND_VERSION;
        j["nodes"]                  = json::array();
        j["tensors"]                = json::array();
        std::map<Tensor_attributes::uid_t, json> tensors;
        // Plan reloads keep tensor metadata without reconstructing a node subtree.
        for (auto const &tensor : deserialized_tensor_properties) {
            tensors.emplace(tensor->get_uid(), json(*tensor));
        }
        std::vector<std::shared_ptr<Tensor_attributes>> tensors_in_graph;
        status = collect_tensor_attributes_subtree(tensors_in_graph);
        if (status.is_bad()) {
            throw std::runtime_error(status.get_message());
        }
        std::unordered_set<Tensor_attributes const *> collected_ragged_offsets;
        auto add_ragged_offsets = [&](std::shared_ptr<Tensor_attributes> const &tensor) -> void {
            for (auto current = tensor; current != nullptr && collected_ragged_offsets.insert(current.get()).second;
                 current      = current->get_ragged_offset()) {
                tensors.emplace(current->get_uid(), json(*current));
            }
        };
        for (auto const &tensor : tensors_in_graph) {
            if (tensor != nullptr) {
                add_ragged_offsets(tensor->get_ragged_offset());
            }
        }
        auto add_tensor = [&](json &refs, std::string const &port_name, json const &tensor_info) {
            if (tensor_info.is_null()) {
                return;
            }
            auto tensor_uid = tensor_info.at("uid").get<Tensor_attributes::uid_t>();
            refs[port_name] = tensor_uid;
            tensors.try_emplace(tensor_uid, tensor_info);
        };
        for (const auto &sub_node : full_json["nodes"]) {
            auto short_node = json::object();
            for (auto const &field : sub_node.items()) {
                if (field.key() != "inputs" && field.key() != "outputs") {
                    short_node[field.key()] = field.value();
                }
            }
            short_node["inputs"]  = json::object();
            short_node["outputs"] = json::object();

            auto node_name = sub_node["tag"].get<std::string>();
            auto i         = 0;
            for (const auto &input : sub_node["inputs"]) {
                if (node_name == "CONCATENATE") {
                    add_tensor(short_node["inputs"], std::to_string(i), input);
                    i++;
                } else {
                    add_tensor(short_node["inputs"], input[0].get<std::string>(), input[1]);
                }
            }

            for (const auto &output : sub_node["outputs"]) {
                auto port_name          = output[0].get<std::string>();
                auto const &tensor_info = output[1];
                add_tensor(short_node["outputs"], port_name, tensor_info);
            }

            j["nodes"].push_back(std::move(short_node));
        }
        for (auto &tensor : tensors) {
            j["tensors"].push_back(std::move(tensor.second));
        }
    };
#endif

    size_t
    key() override final {
        return key(context.get_dynamic_shape_enabled());
    }

    // TODO: temparorily placed in graphs class. This function needs to be a free standing function.
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
    error_t
    deserialize(const json &j, bool const enforce_precompiled = false) {
        try {
            return deserialize_graph_impl(j, enforce_precompiled);
        } catch (std::exception const &error) {
            return {error_code_t::INVALID_VALUE, std::string("Serialized graph is malformed: ") + error.what()};
        }
    }

   private:
    error_t
    deserialize_graph_impl(const json &j, bool const enforce_precompiled) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(enforce_precompiled,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "enforce_precompiled requires plan serialization; JSON deserialization "
                                       "reconstructs the graph");

        CHECK_CUDNN_FRONTEND_ERROR(check_graph_json_version(j));

        // Refuse inspection-only reducers before reconstructing unrelated
        // operations or converting their fields.
        RETURN_CUDNN_FRONTEND_ERROR_IF(j.contains("nodes") && !j.at("nodes").is_array(),
                                       error_code_t::UNSUPPORTED_GRAPH_FORMAT,
                                       "Serialized graph nodes must be a list.");
        if (j.contains("nodes") && j.at("nodes").is_array()) {
            for (auto const &node : j.at("nodes")) {
                RETURN_CUDNN_FRONTEND_ERROR_IF(
                    !node.is_object() || !node.contains("tag") || !node.at("tag").is_string(),
                    error_code_t::UNSUPPORTED_GRAPH_FORMAT,
                    "Serialized graph node must have a string tag.");
                if (node.is_object() && node.contains("tag") && node.at("tag").is_string() &&
                    node.at("tag").get<std::string>() == "CUSTOM_REDUCTION") {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "CUSTOM_REDUCTION graph structure is inspection-only because "
                            "reducer callbacks cannot "
                            "be serialized or reconstructed; deserialize the execution "
                            "plan instead"};
                }
            }
        }

        if (j.contains("context")) {
            const auto &j_context = j["context"];
            if (j_context.contains("compute_data_type") && !j_context["compute_data_type"].is_null()) {
                context.set_compute_data_type(j_context["compute_data_type"].get<DataType_t>());
            }
            if (j_context.contains("intermediate_data_type") && !j_context["intermediate_data_type"].is_null()) {
                context.set_intermediate_data_type(j_context["intermediate_data_type"].get<DataType_t>());
            }
            if (j_context.contains("io_data_type") && !j_context["io_data_type"].is_null()) {
                context.set_io_data_type(j_context["io_data_type"].get<DataType_t>());
            }
            if (j_context.contains("name") && !j_context["name"].is_null()) {
                context.set_name(j_context["name"].get<std::string>());
            }
            if (j_context.contains("sm_count") && !j_context["sm_count"].is_null()) {
                context.set_target_sm_count(::cudnn_frontend::serialization_detail::integer32(j_context["sm_count"]));
            }
            if (j_context.contains("is_dynamic_shape_enabled") && !j_context["is_dynamic_shape_enabled"].is_null()) {
                context.set_dynamic_shape_enabled(j_context["is_dynamic_shape_enabled"].get<bool>());
            }
            if (j_context.contains("is_override_shape_enabled") && !j_context["is_override_shape_enabled"].is_null()) {
                context.set_override_shape_enabled(j_context["is_override_shape_enabled"].get<bool>());
            }
            if (j_context.contains("disable_cooperative") && !j_context["disable_cooperative"].is_null()) {
                context.set_disable_cooperative(j_context["disable_cooperative"].get<bool>());
            }
        }

        gid = ::cudnn_frontend::serialization_detail::unsigned_integer(j.at("gid"));

        RETURN_CUDNN_FRONTEND_ERROR_IF(!j.contains("tensors") || !j["tensors"].is_array(),
                                       error_code_t::UNSUPPORTED_GRAPH_FORMAT,
                                       "Serialized graph tensors must be a list.");
        std::map<Tensor_attributes::uid_t, json> tensor_table;
        for (auto const &tensor_info : j["tensors"]) {
            auto tensor_uid = ::cudnn_frontend::serialization_detail::signed_integer(tensor_info.at("uid"));
            RETURN_CUDNN_FRONTEND_ERROR_IF(!tensor_table.emplace(tensor_uid, tensor_info).second,
                                           error_code_t::UNSUPPORTED_GRAPH_FORMAT,
                                           "Serialized graph has duplicate tensor uid " + std::to_string(tensor_uid));
        }

        std::map<Tensor_attributes::uid_t, std::shared_ptr<Tensor_attributes>> created_tensors;
        for (auto const &[uid, tensor_info] : tensor_table) {
            auto tensor_attributes = std::make_shared<Tensor_attributes>();
            CHECK_CUDNN_FRONTEND_ERROR(tensor_from_json(tensor_info, *tensor_attributes));
            created_tensors[uid] = tensor_attributes;
        }

        std::vector<std::pair<std::shared_ptr<Tensor_attributes>, std::shared_ptr<Tensor_attributes>>> ragged_offsets;
        for (auto const &[_, tensor] : created_tensors) {
            auto ragged_offset = tensor->get_ragged_offset();
            if (ragged_offset != nullptr) {
                ragged_offsets.emplace_back(tensor, ragged_offset);
            }
        }
        for (auto const &[tensor, ragged_offset] : ragged_offsets) {
            auto [created_tensor, inserted] = created_tensors.emplace(ragged_offset->get_uid(), ragged_offset);
            (void)inserted;
            tensor->set_ragged_offset(created_tensor->second);
        }

        auto resolve_tensor_ref = [&tensor_table](json const &tensor_ref, json &tensor_info) -> error_t {
            auto tensor_uid  = ::cudnn_frontend::serialization_detail::signed_integer(tensor_ref);
            auto tensor_iter = tensor_table.find(tensor_uid);
            RETURN_CUDNN_FRONTEND_ERROR_IF(tensor_iter == tensor_table.end(),
                                           error_code_t::UNSUPPORTED_GRAPH_FORMAT,
                                           "Serialized graph is missing tensor for uid " + std::to_string(tensor_uid));

            tensor_info = tensor_iter->second;
            return {error_code_t::OK, ""};
        };
        auto fill_tensor_refs = [&resolve_tensor_ref](json const &tensor_refs, json &tensor_infos) -> error_t {
            if (!tensor_refs.is_object()) {
                return {error_code_t::OK, ""};
            }
            for (auto &[port_name, tensor_ref] : tensor_refs.items()) {
                json tensor_info;
                CHECK_CUDNN_FRONTEND_ERROR(resolve_tensor_ref(tensor_ref, tensor_info));
                tensor_infos.push_back({port_name, tensor_info});
            }
            return {error_code_t::OK, ""};
        };

        if (j.contains("nodes") && j["nodes"].is_array()) {
            for (auto j_sub_node : j["nodes"]) {
                if (j_sub_node.contains("tag") && j_sub_node["tag"].is_string() &&
                    j_sub_node["tag"].get<std::string>() == "CUSTOM_REDUCTION") {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "CUSTOM_REDUCTION graph structure is inspection-only because "
                            "reducer callbacks cannot "
                            "be serialized or reconstructed; deserialize the execution "
                            "plan instead"};
                }

                json inputs;
                CHECK_CUDNN_FRONTEND_ERROR(fill_tensor_refs(j_sub_node["inputs"], inputs));

                json outputs;
                CHECK_CUDNN_FRONTEND_ERROR(fill_tensor_refs(j_sub_node["outputs"], outputs));

                j_sub_node["inputs"]  = inputs;
                j_sub_node["outputs"] = outputs;

                auto check_if_pre_created_tensor = [&created_tensors](std::shared_ptr<Tensor_attributes> t) {
                    if (t == nullptr) {
                        return t;
                    }

                    auto const uid                  = t->get_uid();
                    auto [created_tensor, inserted] = created_tensors.emplace(uid, t);
                    (void)inserted;
                    return created_tensor->second;
                };

#define CHECK_TENSORS(attributes)                                      \
    for (const auto &[key, tensor] : attributes.inputs) {              \
        attributes.inputs[key] = check_if_pre_created_tensor(tensor);  \
    }                                                                  \
    for (const auto &[key, tensor] : attributes.outputs) {             \
        attributes.outputs[key] = check_if_pre_created_tensor(tensor); \
    }

#define FILL_GLOBAL_IO_TENSOR_MAP(attributes)                              \
    for (auto input_name_to_attr_pair : attributes.inputs) {               \
        if (input_name_to_attr_pair.second != nullptr &&                   \
            (input_name_to_attr_pair.second->get_is_virtual() == false)) { \
            full_graph_inputs.emplace(input_name_to_attr_pair.second);     \
        }                                                                  \
    }                                                                      \
    for (auto output_name_to_attr_pair : attributes.outputs) {             \
        if (output_name_to_attr_pair.second != nullptr) {                  \
            full_graph_outputs.emplace(output_name_to_attr_pair.second);   \
        }                                                                  \
    }
                if (j_sub_node.contains("tag") && j_sub_node["tag"].is_string()) {
                    auto tag = j_sub_node["tag"].get<std::string>();
                    if (tag == "CONV_FPROP") {
                        auto conv_fprop_attributes = j_sub_node.get<Conv_fprop_attributes>();
                        CHECK_TENSORS(conv_fprop_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(conv_fprop_attributes);
                        sub_nodes.emplace_back(
                            std::make_unique<ConvolutionNode>(std::move(conv_fprop_attributes), context));
                    } else if (tag == "POINTWISE") {
                        auto pointwise_attributes = j_sub_node.get<Pointwise_attributes>();
                        CHECK_TENSORS(pointwise_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(pointwise_attributes);
                        sub_nodes.emplace_back(
                            std::make_unique<PointwiseNode>(std::move(pointwise_attributes), context));
                    } else if (tag == "REDUCTION") {
                        auto reduction_attributes = j_sub_node.get<Reduction_attributes>();
                        CHECK_TENSORS(reduction_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(reduction_attributes);
                        sub_nodes.emplace_back(
                            std::make_unique<ReductionNode>(std::move(reduction_attributes), context));
                    } else if (tag == "SDPA") {
                        auto sdpa_attributes = j_sub_node.get<SDPA_attributes>();
                        CHECK_TENSORS(sdpa_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(sdpa_attributes);
                        switch (sdpa_attributes.implementation) {
                            case AttentionImplementation_t::AUTO:
                                return {error_code_t::INVALID_VALUE,
                                        "Implementation cannot be AUTO in serialized form"};
                            case AttentionImplementation_t::COMPOSITE:
                                sub_nodes.emplace_back(
                                    std::make_unique<CompositeSDPANode>(std::move(sdpa_attributes), context));
                                break;
                            case AttentionImplementation_t::UNIFIED:
                                sub_nodes.emplace_back(
                                    std::make_unique<UnifiedSDPANode>(std::move(sdpa_attributes), context));
                        }
                    } else if (tag == "SDPA_BWD") {
                        // JSON written before the unified backward node existed has no "implementation" key and
                        // was always lowered through the composite node.
                        auto j_sdpa_bwd = j_sub_node;
                        if (!j_sdpa_bwd.contains("implementation")) {
                            j_sdpa_bwd["implementation"] = AttentionImplementation_t::COMPOSITE;
                        }
                        auto sdpa_bwd_attributes = j_sdpa_bwd.get<SDPA_backward_attributes>();
                        CHECK_TENSORS(sdpa_bwd_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(sdpa_bwd_attributes);
                        switch (sdpa_bwd_attributes.implementation) {
                            case AttentionImplementation_t::AUTO:
                                return {error_code_t::INVALID_VALUE,
                                        "Implementation cannot be AUTO in serialized form"};
                            case AttentionImplementation_t::COMPOSITE:
                                sub_nodes.emplace_back(std::make_unique<CompositeSDPABackwardNode>(
                                    std::move(sdpa_bwd_attributes), context));
                                break;
                            case AttentionImplementation_t::UNIFIED:
                                sub_nodes.emplace_back(
                                    std::make_unique<UnifiedSDPABackwardNode>(std::move(sdpa_bwd_attributes), context));
                        }
                    } else if (tag == "MATMUL") {
                        auto matmul_attributes = j_sub_node.get<Matmul_attributes>();
                        CHECK_TENSORS(matmul_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(matmul_attributes);
                        sub_nodes.emplace_back(std::make_unique<MatmulNode>(std::move(matmul_attributes), context));
                    } else if (tag == "SLICE") {
                        auto slice_attributes = j_sub_node.get<Slice_attributes>();
                        CHECK_TENSORS(slice_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(slice_attributes);
                        sub_nodes.emplace_back(std::make_unique<SliceNode>(std::move(slice_attributes), context));
                    } else if (tag == "TRANSPOSE") {
                        auto transpose_attributes = j_sub_node.get<Transpose_attributes>();
                        CHECK_TENSORS(transpose_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(transpose_attributes);
                        sub_nodes.emplace_back(
                            std::make_unique<TransposeNode>(std::move(transpose_attributes), context));
                    } else if (tag == "RESAMPLE") {
                        auto resample_attributes = j_sub_node.get<Resample_attributes>();
                        CHECK_TENSORS(resample_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(resample_attributes);
                        sub_nodes.emplace_back(std::make_unique<ResampleNode>(std::move(resample_attributes), context));
                    } else if (tag == "CONV_DGRAD") {
                        auto dgrad_attributes = j_sub_node.get<Conv_dgrad_attributes>();
                        CHECK_TENSORS(dgrad_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(dgrad_attributes);
                        sub_nodes.emplace_back(std::make_unique<DgradNode>(std::move(dgrad_attributes), context));
                    } else if (tag == "CONV_WGRAD") {
                        auto wgrad_attributes = j_sub_node.get<Conv_wgrad_attributes>();
                        CHECK_TENSORS(wgrad_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(wgrad_attributes);
                        sub_nodes.emplace_back(std::make_unique<WgradNode>(std::move(wgrad_attributes), context));
                    } else if (tag == "MOE_GROUPED_MATMUL") {
                        auto moe_grouped_matmul_attributes = j_sub_node.get<Moe_grouped_matmul_attributes>();
                        CHECK_TENSORS(moe_grouped_matmul_attributes);
                        FILL_GLOBAL_IO_TENSOR_MAP(moe_grouped_matmul_attributes);
                        sub_nodes.emplace_back(
                            std::make_unique<MoeGroupedMatmulNode>(std::move(moe_grouped_matmul_attributes), context));
                    } else {
                        return {error_code_t::UNSUPPORTED_GRAPH_FORMAT,
                                "Unsupported serialized graph node tag: " + tag};
                    }
                }
#undef CHECK_TENSORS
            }
        }

        return {error_code_t::OK, ""};
    }

   public:
#endif

    std::string
    print(void) const {
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
        std::stringstream ss;
        json j = *this;
        ss << j;
        return ss.str();
#else
        return "print is unavailable when compiled with "
               "CUDNN_FRONTEND_SKIP_JSON_LIB";
#endif
    }
};

inline error_t
CustomReductionNode::expand_node() {
    // Before the reducer runs: older headers or an older library do not know the reduction attributes.
#if (CUDNN_VERSION < 92900)
    return {error_code_t::GRAPH_NOT_SUPPORTED, "Custom reduction requires cuDNN v9.29.0"};
#endif
    RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 92900,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Custom reduction requires cuDNN v9.29.0");
    if (subgraph != nullptr) {
        return {error_code_t::OK, ""};
    }
    RETURN_CUDNN_FRONTEND_ERROR_IF(reducer_running,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Custom reduction cannot expand while its own reducer runs.");

    auto candidate_subgraph             = std::make_shared<Graph>();
    candidate_subgraph->context         = context;
    candidate_subgraph->is_reducer_body = true;

    auto const stream_count        = attributes.inputs.size();
    auto const stream_compute_type = [this](size_t i) {
        return attributes.compute_data_types.empty() ? attributes.outputs.at(static_cast<int64_t>(i))->get_data_type()
                                                     : attributes.compute_data_types[i];
    };
    std::vector<std::shared_ptr<Tensor_attributes>> candidate_lhs_tensors;
    std::vector<std::shared_ptr<Tensor_attributes>> candidate_rhs_tensors;
    std::vector<std::shared_ptr<Tensor_attributes>> candidate_reducer_output_tensors;
    candidate_lhs_tensors.reserve(stream_count);
    candidate_rhs_tensors.reserve(stream_count);
    candidate_reducer_output_tensors.reserve(stream_count);
    std::vector<std::shared_ptr<Tensor_attributes>> reducer_lhs;
    std::vector<std::shared_ptr<Tensor_attributes>> reducer_rhs;
    reducer_lhs.reserve(stream_count);
    reducer_rhs.reserve(stream_count);

    for (size_t i = 0; i < stream_count; ++i) {
        auto const compute_type = stream_compute_type(i);

        auto lhs = candidate_subgraph->tensor(Tensor_attributes()
                                                  .set_name(attributes.name + "::lhs" + std::to_string(i))
                                                  .set_is_virtual(true)
                                                  .set_data_type(compute_type)
                                                  .set_dim({1})
                                                  .set_stride({1}));
        auto rhs = candidate_subgraph->tensor(Tensor_attributes()
                                                  .set_name(attributes.name + "::rhs" + std::to_string(i))
                                                  .set_is_virtual(true)
                                                  .set_data_type(compute_type)
                                                  .set_dim({1})
                                                  .set_stride({1}));
        candidate_lhs_tensors.emplace_back(lhs);
        candidate_rhs_tensors.emplace_back(rhs);
        reducer_lhs.emplace_back(std::move(lhs));
        reducer_rhs.emplace_back(std::move(rhs));
    }

    std::vector<std::shared_ptr<Tensor_attributes>> reducer_values;
    {
        reducer_running = true;
        struct Reset_on_exit {
            bool &flag;
            ~Reset_on_exit() { flag = false; }
        } const reset_on_exit{reducer_running};
        try {
            reducer_values = attributes.reducer(candidate_subgraph, reducer_lhs, reducer_rhs);
        } catch (std::exception const &e) {
            return {error_code_t::INVALID_VALUE,
                    std::string("Custom reduction reducer callback threw an exception: ") + e.what()};
        } catch (...) {
            return {error_code_t::INVALID_VALUE,
                    "Custom reduction reducer callback threw an exception of unknown "
                    "type."};
        }
    }
    // Also when the reducer cleared the body mark by an assignment to the body.
    CHECK_CUDNN_FRONTEND_ERROR(candidate_subgraph->refuse_non_pointwise_sub_nodes());
    RETURN_CUDNN_FRONTEND_ERROR_IF(reducer_values.size() != stream_count,
                                   error_code_t::INVALID_VALUE,
                                   "Custom reduction reducer callback must return one tensor per stream.");

    for (size_t i = 0; i < stream_count; ++i) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            reducer_values[i] == nullptr,
            error_code_t::INVALID_VALUE,
            "Custom reduction reducer callback returned a null tensor for stream " + std::to_string(i) + ".");
        auto const compute_type = stream_compute_type(i);
        if (reducer_values[i]->get_data_type() == DataType_t::NOT_SET) {
            reducer_values[i]->set_data_type(compute_type);
        }

        bool reducer_value_is_produced = false;
        for (auto const &child_node : candidate_subgraph->sub_nodes) {
            if (child_node->getType() != Type::POINTWISE) {
                continue;
            }
            auto const pointwise_node = std::static_pointer_cast<PointwiseNode>(child_node);
            auto const produced = pointwise_node->attributes.outputs.at(Pointwise_attributes::output_names::OUT_0);
            if (produced.get() == reducer_values[i].get()) {
                reducer_value_is_produced = true;
                break;
            }
        }

        if (reducer_value_is_produced) {
            candidate_reducer_output_tensors.emplace_back(reducer_values[i]);
        } else {
            auto reducer_output =
                candidate_subgraph->pointwise(reducer_values[i],
                                              Pointwise_attributes()
                                                  .set_name(attributes.name + "::produce_output" + std::to_string(i))
                                                  .set_mode(PointwiseMode_t::IDENTITY)
                                                  .set_compute_data_type(compute_type));
            reducer_output->set_data_type(compute_type).set_dim({1}).set_stride({1});
            candidate_reducer_output_tensors.emplace_back(std::move(reducer_output));
        }
    }

    std::unordered_set<Tensor_attributes const *> consumed_tensors;
    for (auto const &child_node : candidate_subgraph->sub_nodes) {
        if (child_node->getType() != Type::POINTWISE) {
            continue;
        }
        auto const pointwise_node = std::static_pointer_cast<PointwiseNode>(child_node);
        for (auto const &[input_name, input] : pointwise_node->attributes.inputs) {
            CUDNN_FRONTEND_UNUSED(input_name);
            if (input != nullptr) {
                consumed_tensors.insert(input.get());
            }
        }
    }

    auto repair_ignored_boundary =
        [&](std::shared_ptr<Tensor_attributes> const &boundary, std::string const &name, DataType_t compute_type) {
            if (consumed_tensors.count(boundary.get()) != 0) {
                return;
            }
            auto repair = candidate_subgraph->pointwise(boundary,
                                                        Pointwise_attributes()
                                                            .set_name(name)
                                                            .set_mode(PointwiseMode_t::IDENTITY)
                                                            .set_compute_data_type(compute_type));
            repair->set_data_type(compute_type).set_dim({1}).set_stride({1});
        };

    for (size_t i = 0; i < stream_count; ++i) {
        auto const compute_type = stream_compute_type(i);
        repair_ignored_boundary(
            candidate_lhs_tensors[i], attributes.name + "::consume_lhs" + std::to_string(i), compute_type);
        repair_ignored_boundary(
            candidate_rhs_tensors[i], attributes.name + "::consume_rhs" + std::to_string(i), compute_type);
    }

    for (auto const &child_node : candidate_subgraph->sub_nodes) {
        if (child_node->getType() != Type::POINTWISE) {
            continue;
        }
        auto const pointwise_node       = std::static_pointer_cast<PointwiseNode>(child_node);
        pointwise_node->in_reducer_body = true;
        // Fused-scalar shape inference reads the rank of the output when the other operand is rank 1, so an unset
        // output shape would give a constant operand the shape [].
        auto const &result = pointwise_node->attributes.outputs.at(Pointwise_attributes::output_names::OUT_0);
        if (result->get_dim().empty()) {
            result->set_dim({1}).set_stride({1});
        }
    }

    CHECK_CUDNN_FRONTEND_ERROR(candidate_subgraph->expand_subtree());
    // Commit only a body that passes, so that the next build calls the reducer again after a refusal.
    CHECK_CUDNN_FRONTEND_ERROR(validate_reducer_body(
        *candidate_subgraph, candidate_lhs_tensors, candidate_rhs_tensors, candidate_reducer_output_tensors));
    lhs_tensors            = std::move(candidate_lhs_tensors);
    rhs_tensors            = std::move(candidate_rhs_tensors);
    reducer_output_tensors = std::move(candidate_reducer_output_tensors);
    subgraph               = std::move(candidate_subgraph);
    return {error_code_t::OK, ""};
}

inline error_t
CustomReductionNode::post_validate_node() const {
    auto const stream_count = attributes.inputs.size();
    for (size_t i = 0; i < stream_count; ++i) {
        auto const &input  = attributes.inputs[i];
        auto const &output = attributes.outputs.at(static_cast<int64_t>(i));
        // Intermediate inputs may not be full graph inputs. Validate their
        // descriptors after inference, including any ragged-offset chain.
        CHECK_CUDNN_FRONTEND_ERROR(input->validate());
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            output->get_data_type() != input->get_data_type(),
            error_code_t::INVALID_VALUE,
            "Custom reduction output and input data types must match for stream " + std::to_string(i) + ".");
        RETURN_CUDNN_FRONTEND_ERROR_IF(attributes.identity_values[i].get_data_type() != output->get_data_type(),
                                       error_code_t::INVALID_VALUE,
                                       "Custom reduction identity type must exactly match output type for "
                                       "stream " +
                                           std::to_string(i) + ".");

        auto expected_output_dim = input->get_dim();
        for (auto const dim : attributes.reduction_dims) {
            expected_output_dim[static_cast<size_t>(dim)] = 1;
        }
        RETURN_CUDNN_FRONTEND_ERROR_IF(output->get_dim() != expected_output_dim,
                                       error_code_t::INVALID_VALUE,
                                       "Custom reduction outputs must use keep-dims shape inference.");
        if (!attributes.compute_data_types.empty()) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(attributes.compute_data_types[i] == DataType_t::NOT_SET,
                                           error_code_t::INVALID_VALUE,
                                           "Custom reduction compute types cannot contain NOT_SET.");
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                is_integer_class(attributes.compute_data_types[i]) != is_integer_class(output->get_data_type()),
                error_code_t::INVALID_VALUE,
                "Custom reduction compute type for stream " + std::to_string(i) +
                    " must be in the same integer or floating-point class as the "
                    "stream type.");
        }
    }

    return {error_code_t::OK, ""};
}

inline error_t
CustomReductionNode::validate_reducer_body(Graph const &body,
                                           std::vector<std::shared_ptr<Tensor_attributes>> const &lhs,
                                           std::vector<std::shared_ptr<Tensor_attributes>> const &rhs,
                                           std::vector<std::shared_ptr<Tensor_attributes>> const &outputs) {
    std::vector<std::shared_ptr<Tensor_attributes>> child_tensors;
    CHECK_CUDNN_FRONTEND_ERROR(body.collect_tensor_attributes_subtree(child_tensors));
    for (auto const &tensor : child_tensors) {
        if (tensor == nullptr) {
            continue;
        }
        // The lhs and rhs boundaries are rank 1 and a backend pointwise operation needs equal ranks, so a body
        // tensor of shape [1, 1] that is connected to a boundary passes the backend reducer rule but fails at
        // pointwise finalize.
        if (tensor->get_dim() != std::vector<int64_t>{1}) {
            std::string shape;
            for (auto const extent : tensor->get_dim()) {
                shape += (shape.empty() ? "" : ", ") + std::to_string(extent);
            }
            RETURN_CUDNN_FRONTEND_ERROR_IF(true,
                                           error_code_t::INVALID_VALUE,
                                           "Custom reduction reducer-body tensors "
                                           "must be singleton scalars; tensor '" +
                                               tensor->get_name() + "' has shape [" + shape + "].");
        }
        RETURN_CUDNN_FRONTEND_ERROR_IF(!tensor->get_is_virtual() && !tensor->get_has_compile_time_constant(),
                                       error_code_t::INVALID_VALUE,
                                       "Custom reduction reducer-body tensor '" + tensor->get_name() +
                                           "' must be virtual or a compile-time constant.");
        CHECK_CUDNN_FRONTEND_ERROR(tensor->validate());
    }

    std::unordered_set<Tensor_attributes const *> distinct_boundaries;
    for (size_t i = 0; i < outputs.size(); ++i) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(!distinct_boundaries.insert(lhs[i].get()).second ||
                                           !distinct_boundaries.insert(rhs[i].get()).second ||
                                           !distinct_boundaries.insert(outputs[i].get()).second,
                                       error_code_t::INVALID_VALUE,
                                       "Custom reduction lhs, rhs, and output boundaries must be pairwise "
                                       "distinct.");
    }

    return {error_code_t::OK, ""};
}

inline error_t
CustomReductionNode::create_cudnn_operations(
    std::unordered_set<Tensor_attributes::uid_t> &uids_involved_in_operations,
    std::vector<std::shared_ptr<cudnn_frontend::Operation>> &operations,
    managed_backend_descriptor_t &raw_operations,
    std::unordered_map<int64_t, std::shared_ptr<cudnn_frontend::Tensor>> &tensors) const {
#if (CUDNN_VERSION >= 92900)
    CUDNN_FRONTEND_UNUSED(operations);
    RETURN_CUDNN_FRONTEND_ERROR_IF(subgraph == nullptr,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Custom reduction reducer subgraph has not been materialized.");

    CHECK_CUDNN_FRONTEND_ERROR(subgraph->build_operation_graph(/*handle=*/nullptr));
    auto subgraph_cudnn = std::static_pointer_cast<ICudnn>(subgraph);
    RETURN_CUDNN_FRONTEND_ERROR_IF(subgraph_cudnn->get_operation_graph() == nullptr,
                                   error_code_t::CUDNN_BACKEND_API_FAILED,
                                   "Custom reduction reducer subgraph did not produce an operation graph.");

    auto custom_operation =
        make_shared_backend_pointer((cudnnBackendDescriptorType_t)CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR);
    auto set_custom_attribute = [&](cudnnBackendAttributeName_t attribute,
                                    cudnnBackendAttributeType_t type,
                                    int64_t count,
                                    void const *values,
                                    char const *name) -> error_t {
        auto const status =
            detail::set_attribute(custom_operation->get_backend_descriptor(), attribute, type, count, values);
        if (status != CUDNN_STATUS_SUCCESS) {
            return {error_code_t::CUDNN_BACKEND_API_FAILED,
                    std::string("Failed to set custom-reduction attribute ") + name + ": " +
                        detail::get_error_string(status) + ". " + detail::get_last_error_string_()};
        }
        return {error_code_t::OK, ""};
    };

    auto const stream_count = static_cast<int64_t>(attributes.inputs.size());
    std::vector<cudnnDataType_t> identity_types;
    std::vector<void const *> identity_values;
    identity_types.reserve(static_cast<size_t>(stream_count));
    identity_values.reserve(static_cast<size_t>(stream_count));
    for (auto const &identity : attributes.identity_values) {
        cudnnDataType_t type;
        _CUDNN_CHECK_CUDNN_ERROR(detail::convert_to_cudnn_type(identity.get_data_type(), type));
        identity_types.emplace_back(type);
        identity_values.emplace_back(identity.data());
    }

    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_IDENTITY_VALUE_TYPES,
                                                    CUDNN_TYPE_DATA_TYPE,
                                                    stream_count,
                                                    identity_types.data(),
                                                    "IDENTITY_VALUE_TYPES"));
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_IDENTITY_VALUES,
                                                    CUDNN_TYPE_VOID_PTR,
                                                    stream_count,
                                                    identity_values.data(),
                                                    "IDENTITY_VALUES"));

    std::vector<cudnnBackendDescriptor_t> y_descriptors;
    y_descriptors.reserve(static_cast<size_t>(stream_count));
    for (int64_t i = 0; i < stream_count; ++i) {
        auto const output = attributes.outputs.at(i);
        y_descriptors.emplace_back(tensors.at(output->get_uid())->get_raw_desc());
    }
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_YDESC,
                                                    CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                                    stream_count,
                                                    y_descriptors.data(),
                                                    "YDESC"));

    std::vector<cudnnBackendDescriptor_t> x_descriptors;
    x_descriptors.reserve(static_cast<size_t>(stream_count));
    for (auto const &input : attributes.inputs) {
        x_descriptors.emplace_back(tensors.at(input->get_uid())->get_raw_desc());
    }
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_XDESC,
                                                    CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                                    stream_count,
                                                    x_descriptors.data(),
                                                    "XDESC"));
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_DIMS,
                                                    CUDNN_TYPE_INT64,
                                                    static_cast<int64_t>(attributes.reduction_dims.size()),
                                                    attributes.reduction_dims.data(),
                                                    "DIMS"));

    // The reducer subgraph, not this descriptor, defines the arithmetic, but the backend still requires a
    // finalized reduction descriptor on every reduction operation.
    auto reduction_desc = make_shared_backend_pointer(CUDNN_BACKEND_REDUCTION_DESCRIPTOR);
    RETURN_CUDNN_FRONTEND_ERROR_IF(reduction_desc->get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::CUDNN_BACKEND_API_FAILED,
                                   "Failed to create the custom-reduction reduction descriptor.");
    auto const reduction_operator  = CUDNN_REDUCE_TENSOR_ADD;
    auto const reduction_comp_type = CUDNN_DATA_FLOAT;
    _CUDNN_CHECK_CUDNN_ERROR(detail::set_attribute(reduction_desc->get_backend_descriptor(),
                                                   CUDNN_ATTR_REDUCTION_OPERATOR,
                                                   CUDNN_TYPE_REDUCTION_OPERATOR_TYPE,
                                                   1,
                                                   &reduction_operator));
    _CUDNN_CHECK_CUDNN_ERROR(detail::set_attribute(reduction_desc->get_backend_descriptor(),
                                                   CUDNN_ATTR_REDUCTION_COMP_TYPE,
                                                   CUDNN_TYPE_DATA_TYPE,
                                                   1,
                                                   &reduction_comp_type));
    _CUDNN_CHECK_CUDNN_ERROR(detail::finalize(reduction_desc->get_backend_descriptor()));
    auto raw_reduction_desc = reduction_desc->get_backend_descriptor();
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(
        CUDNN_ATTR_OPERATION_REDUCTION_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &raw_reduction_desc, "DESC"));

    auto backend_subgraph = subgraph_cudnn->get_operation_graph()->get_raw_desc();
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(
        CUDNN_ATTR_OPERATION_REDUCTION_SUBGRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &backend_subgraph, "SUBGRAPH"));

    std::vector<int64_t> lhs_uids;
    std::vector<int64_t> rhs_uids;
    std::vector<int64_t> output_uids;
    lhs_uids.reserve(static_cast<size_t>(stream_count));
    rhs_uids.reserve(static_cast<size_t>(stream_count));
    output_uids.reserve(static_cast<size_t>(stream_count));
    std::unordered_set<int64_t> distinct_uids;
    for (int64_t i = 0; i < stream_count; ++i) {
        auto const lhs_uid    = lhs_tensors[static_cast<size_t>(i)]->get_uid();
        auto const rhs_uid    = rhs_tensors[static_cast<size_t>(i)]->get_uid();
        auto const output_uid = reducer_output_tensors[static_cast<size_t>(i)]->get_uid();
        RETURN_CUDNN_FRONTEND_ERROR_IF(!distinct_uids.insert(lhs_uid).second || !distinct_uids.insert(rhs_uid).second ||
                                           !distinct_uids.insert(output_uid).second,
                                       error_code_t::INVALID_VALUE,
                                       "Custom reduction boundary UIDs must be pairwise distinct after graph "
                                       "UID assignment.");
        lhs_uids.emplace_back(lhs_uid);
        rhs_uids.emplace_back(rhs_uid);
        output_uids.emplace_back(output_uid);
    }
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_SUBGRAPH_LHS_UIDS,
                                                    CUDNN_TYPE_INT64,
                                                    stream_count,
                                                    lhs_uids.data(),
                                                    "SUBGRAPH_LHS_UIDS"));
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_SUBGRAPH_RHS_UIDS,
                                                    CUDNN_TYPE_INT64,
                                                    stream_count,
                                                    rhs_uids.data(),
                                                    "SUBGRAPH_RHS_UIDS"));
    CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_SUBGRAPH_OUTPUT_UIDS,
                                                    CUDNN_TYPE_INT64,
                                                    stream_count,
                                                    output_uids.data(),
                                                    "SUBGRAPH_OUTPUT_UIDS"));

    if (!attributes.compute_data_types.empty()) {
        std::vector<cudnnDataType_t> compute_types;
        compute_types.reserve(static_cast<size_t>(stream_count));
        for (auto const type : attributes.compute_data_types) {
            cudnnDataType_t cudnn_type;
            _CUDNN_CHECK_CUDNN_ERROR(detail::convert_to_cudnn_type(type, cudnn_type));
            compute_types.emplace_back(cudnn_type);
        }
        CHECK_CUDNN_FRONTEND_ERROR(set_custom_attribute(CUDNN_ATTR_OPERATION_REDUCTION_SUBGRAPH_COMPUTE_TYPES,
                                                        CUDNN_TYPE_DATA_TYPE,
                                                        stream_count,
                                                        compute_types.data(),
                                                        "SUBGRAPH_COMPUTE_TYPES"));
    }

    auto const finalize_status = detail::finalize(custom_operation->get_backend_descriptor());
    if (finalize_status != CUDNN_STATUS_SUCCESS) {
        std::stringstream error_msg;
        error_msg << "detail::finalize(custom_operation->get_backend_descriptor()) "
                     "failed with message: "
                  << detail::get_last_error_string_() << ", and code: " << detail::get_error_string(finalize_status);
        CUDNN_FE_LOG_LABEL_ENDL("ERROR: " << error_msg.str() << " at " << __FILE__ << ":" << __LINE__);
        auto const frontend_status =
            finalize_status == CUDNN_STATUS_NOT_SUPPORTED || finalize_status == CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN
                ? error_code_t::GRAPH_NOT_SUPPORTED
                : error_code_t::CUDNN_BACKEND_API_FAILED;
        return {frontend_status, error_msg.str()};
    }
    raw_operations.emplace_back(std::move(custom_operation));

    auto const &non_virtual_uids = attributes.get_non_virtual_uids();
    uids_involved_in_operations.insert(non_virtual_uids.begin(), non_virtual_uids.end());
    return {error_code_t::OK, ""};
#else
    CUDNN_FRONTEND_UNUSED(uids_involved_in_operations);
    CUDNN_FRONTEND_UNUSED(operations);
    CUDNN_FRONTEND_UNUSED(raw_operations);
    CUDNN_FRONTEND_UNUSED(tensors);
    return {error_code_t::GRAPH_NOT_SUPPORTED, "Custom reduction requires cuDNN v9.29.0"};
#endif
}

inline error_t
Graph::get_behavior_notes_for_plan_at_index(int64_t const index, std::vector<BehaviorNote_t> &notes) const {
    CHECK_CUDNN_FRONTEND_ERROR(plans.get_behavior_notes_at_index(index, notes));
    return {error_code_t::OK, ""};
}

inline error_t
Graph::get_behavior_notes(std::vector<BehaviorNote_t> &notes) const {
    int64_t const candidate = plans.candidate;
    RETURN_CUDNN_FRONTEND_ERROR_IF(candidate == -1,
                                   error_code_t::INVALID_VALUE,
                                   "No candiate plan set for the graph. You can set one by building a plan, "
                                   "which in turn sets the "
                                   "candidate internally. Do note that you also query behaviour notes for a "
                                   "created-but-not-built plan by using "
                                   "get_behavior_notes_for_plan_at_index API.");

    CHECK_CUDNN_FRONTEND_ERROR(get_behavior_notes_for_plan_at_index(candidate, notes));
    return {error_code_t::OK, ""};
}

inline int64_t
Graph::get_execution_plan_count() const {
    return plans.execution_plans.size();
}

inline error_t
Graph::get_engine_count(int64_t &count) {
    _CUDNN_CHECK_CUDNN_ERROR(detail::get_attribute(operation_graph->get_raw_desc(),
                                                   CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT,
                                                   CUDNN_TYPE_INT64,
                                                   1,
                                                   nullptr,
                                                   &count));

    return {error_code_t::OK, ""};
}

inline error_t
Graph::get_knobs_for_engine(int64_t const engine, std::vector<Knob> &knobs) {
    CHECK_CUDNN_FRONTEND_ERROR(
        detail::query_knobs(engine, operation_graph->get_raw_desc(), knobs, plans.get_max_shared_mem_allowed()));

    return {error_code_t::OK, ""};
}

inline error_t
Graph::create_execution_plans(std::vector<HeurMode_t> const &mode) {
    CUDNN_FE_LOG_BANNER("  CREATE EXECUTION PLANS  (HEURISTICS QUERY)  ");

    // An unset target (-1, or 0) resolves from the current device; a deviceless AoT graph without a target stays
    // unresolved and skips this gate.
    if (context.get_sm_version() <= 0 && detail::get_backend_version() >= 91100) {
        (void)context.populate_sm_version_from_device();
    }
    CHECK_CUDNN_FRONTEND_ERROR(check_backend_supports_sm_(context.get_sm_version()));
    CHECK_CUDNN_FRONTEND_ERROR(check_sm90_fp8_dropout_());
    CHECK_CUDNN_FRONTEND_ERROR(check_backend_supports_disable_cooperative_());

    // A node's preferred engine (INode::override_heuristics_query) ranks against the heuristics' configs as the node
    // says (INode::preferred_config_rank). The deterministic SDPA backward on Blackwell needs the part's own bprop
    // engine, which no heuristics mode proposes (they return only the SM80 bprop over a quadratic dS workspace, 5-26x
    // slower on cc 10.7, or nothing for D192 / D256). A preference that the backend cannot create is skipped with a
    // WARN (cuDNN 9.24.0.43 declines engine 17 on cc 10.7), unless it is the ONLY admissible config; one that is
    // created but fails later leaves the heuristics' configs beside it for build_plans.
    using PreferredConfigRank   = INode::PreferredConfigRank;
    auto const preferred_config = preferred_config_();
    std::pair<int64_t, std::unordered_map<KnobType_t, int64_t>> const preferred{std::get<0>(preferred_config),
                                                                                std::get<1>(preferred_config)};
    PreferredConfigRank const preferred_rank = std::get<2>(preferred_config);
    bool preferred_enqueued                  = false;
    auto const enqueue_preferred             = [&]() -> error_t {
        auto const &[engine_id, user_knobs] = preferred;
        char const *const where = preferred_rank == PreferredConfigRank::AHEAD ? " ahead of the heuristics query"
                                              : preferred_rank == PreferredConfigRank::BEHIND ? " behind the heuristics query"
                                                                                              : " as the only admissible config";
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
        CUDNN_FE_LOG_LABEL_ENDL("INFO: Preferring engine ID " << engine_id << " with user knobs "
                                                              << nlohmann::json(user_knobs).dump() << where);
#else
        CUDNN_FE_LOG_LABEL_ENDL("INFO: Preferring engine ID " << engine_id << " with "
                                                              << static_cast<int>(user_knobs.size()) << " user knobs"
                                                              << where);
#endif
        int64_t const plan_count_before = get_execution_plan_count();
        auto preferred_status           = create_execution_plan(engine_id, user_knobs);
        if (preferred_status.is_good()) {
            preferred_enqueued = true;
            return {error_code_t::OK, ""};
        }
        // Nothing enqueued yet: the graph takes the path a graph without a preference takes. A failure past the
        // enqueue is a property query on a created config and still propagates.
        RETURN_CUDNN_FRONTEND_ERROR_IF(get_execution_plan_count() != plan_count_before,
                                       preferred_status.get_code(),
                                       preferred_status.get_message());
        RETURN_CUDNN_FRONTEND_ERROR_IF(preferred_rank == PreferredConfigRank::ONLY,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "The backend does not serve engine ID " + std::to_string(engine_id) +
                                           ", the only admissible config for this graph on this device (" +
                                           preferred_status.get_message() + ").");
        CUDNN_FE_LOG_LABEL_ENDL("WARN: The backend does not serve the preferred engine ID "
                                << engine_id << " for this graph on this device (" << preferred_status.get_message()
                                << "); using the heuristics query alone.");
        return {error_code_t::OK, ""};
    };
    if (preferred.first != -1 && preferred_rank != PreferredConfigRank::BEHIND) {
        CHECK_CUDNN_FRONTEND_ERROR(enqueue_preferred());
        if (preferred_rank == PreferredConfigRank::ONLY) {
            CUDNN_FE_LOG_BANNER("  HEURISTICS QUERY ALL OK  ");
            return {error_code_t::OK, ""};
        }
    }

    // Separate OPENSOURCE from cuDNN modes
    bool has_opensource = false;
    std::vector<HeurMode_t> cudnn_modes;
    for (auto const &m : mode) {
        if (m == HeurMode_t::OPENSOURCE) {
            has_opensource = true;
        } else {
            cudnn_modes.push_back(m);
        }
    }

    // Register OSS engines if OPENSOURCE mode requested. When its knob table picks a column split, the RmsNorm+SiLU
    // engine splits a row across CTAs that wait on each other through a global-memory barrier. It is skipped for
    // every shape while cooperative configs are disabled, rather than tracking which shapes split.
    if (has_opensource && context.get_disable_cooperative()) {
        // With no other mode requested and nothing queued, the graph would be left with no plan to build.
        RETURN_CUDNN_FRONTEND_ERROR_IF(cudnn_modes.empty() && get_execution_plan_count() == 0,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "The OSS RmsNorm+SiLU engine (HeurMode_t::OPENSOURCE) is skipped while "
                                       "set_disable_cooperative(true) is set, and no other heuristics mode was "
                                       "requested.");
        CUDNN_FE_LOG_LABEL_ENDL(
            "WARN: The OSS RmsNorm+SiLU engine is skipped because cooperative configs are disabled");
    } else if (has_opensource) {
        // Try RmsNorm+SiLU OSS engine
        auto oss_norm_status = register_oss_rms_norm_silu_engine_();
        if (oss_norm_status.is_good()) {
            queued_without_disable_cooperative = true;
            CUDNN_FE_LOG_LABEL_ENDL("INFO: Registered OSS RmsNorm+SiLU engine");
        } else {
            CUDNN_FE_LOG_LABEL_ENDL("WARN: No OSS engine matched the graph pattern");
        }
    }

    // Query cuDNN heuristics for non-OPENSOURCE modes
    if (!cudnn_modes.empty()) {
        EngineConfigList op_graph_to_configs;
        auto heuristics_status = detail::query_cudnn_heuristics_impl(operation_graph,
                                                                     op_graph_to_configs,
                                                                     cudnn_modes,
                                                                     context.get_target_sm_count(),
                                                                     device_properties,
                                                                     plans.get_max_shared_mem_allowed(),
                                                                     context.get_disable_cooperative());
        if (heuristics_status.is_bad() && preferred.first != -1 && preferred_rank == PreferredConfigRank::BEHIND) {
            CHECK_CUDNN_FRONTEND_ERROR(enqueue_preferred());
        }
        if (heuristics_status.is_bad() && preferred_enqueued) {
            // The heuristics have nothing for this graph (D192 / D256 deterministic backward), but the preferred config
            // does: the plan list is that config alone.
            CUDNN_FE_LOG_LABEL_ENDL("INFO: The heuristics query returned no configs ("
                                    << heuristics_status.get_message() << "); the preferred engine stands alone.");
            return {error_code_t::OK, ""};
        }
        CHECK_CUDNN_FRONTEND_ERROR(heuristics_status);

        CUDNN_FE_LOG_LABEL_ENDL("INFO: Extracting engine configs.");

        plans.set_tag(operation_graph->getTag());
        flag_streamk_decode_();
        plans.enqueue_engine_configs(op_graph_to_configs);
        if (!context.get_disable_cooperative()) {
            queued_without_disable_cooperative = true;
        }
        if (kernel_cache) {
            plans.set_kernel_cache(kernel_cache);
        }

        CUDNN_FE_LOG_LABEL_ENDL("INFO: Querying engine config properties.");
        CHECK_CUDNN_FRONTEND_ERROR(plans.query_properties());
    }

    if (preferred.first != -1 && preferred_rank == PreferredConfigRank::BEHIND) {
        CHECK_CUDNN_FRONTEND_ERROR(enqueue_preferred());
    }

    CUDNN_FE_LOG_BANNER("  HEURISTICS QUERY ALL OK  ");
    return {error_code_t::OK, ""};
}

inline error_t
Graph::create_execution_plan(int64_t const engine_id, std::unordered_map<KnobType_t, int64_t> const &user_knobs) {
    // first create the engine
    // this just uses the global engine id and operation graph
    CUDNN_FE_LOG_BANNER("  CREATE EXECUTION PLAN  for engine id " << engine_id << "  ");
    CHECK_CUDNN_FRONTEND_ERROR(check_sm90_fp8_dropout_());
    CHECK_CUDNN_FRONTEND_ERROR(check_backend_supports_disable_cooperative_());
    CHECK_CUDNN_FRONTEND_ERROR(check_explicit_config_admitted_(engine_id, user_knobs));
    detail::backend_descriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    RETURN_CUDNN_FRONTEND_ERROR_IF(engine.get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::CUDNN_BACKEND_API_FAILED,
                                   "Failed to create engine's backend descriptor.");
    CHECK_CUDNN_FRONTEND_ERROR(detail::create_engine(engine,
                                                     engine_id,
                                                     operation_graph->get_raw_desc(),
                                                     device_properties,
                                                     plans.get_max_shared_mem_allowed(),
                                                     context.get_disable_cooperative()));

    // Create an array of knob choices
    std::vector<detail::backend_descriptor> knob_choices;
    CHECK_CUDNN_FRONTEND_ERROR(detail::set_knob_choices(user_knobs, knob_choices));

    auto engine_config = make_shared_backend_pointer((cudnnBackendDescriptorType_t)CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    CHECK_CUDNN_FRONTEND_ERROR(detail::create_engine_config(engine_config, engine, knob_choices));
    flag_streamk_decode_();
    plans.enqueue_engine_configs({engine_config});
    if (!context.get_disable_cooperative()) {
        queued_without_disable_cooperative = true;
    }
    CHECK_CUDNN_FRONTEND_ERROR(plans.query_properties());

    CUDNN_FE_LOG_BANNER("  CREATE EXECUTION PLAN ALL OK  ");

    return {error_code_t::OK, ""};
}

inline error_t
Graph::build_plan_at_index(int64_t plan_index) {
    CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());
    CHECK_CUDNN_FRONTEND_ERROR(plans.build_plan_at_index(plan_index));
    return {error_code_t::OK, ""};
}

inline error_t
Graph::build_plans(BuildPlanPolicy_t const policy, bool const do_multithreaded_builds) {
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
    CUDNN_FE_LOG_BANNER("  BUILD PLANS  for policy " << nlohmann::json(policy).dump() << "  ");
#else
    CUDNN_FE_LOG_BANNER("  BUILD PLANS  for policy " << static_cast<int>(policy) << "  ");
#endif
    CHECK_CUDNN_FRONTEND_ERROR(check_queued_plans_honor_disable_cooperative_());

    // Build OSS RmsNorm+SiLU engine if it passed check_support
    std::string oss_build_failure;
    if (plans.has_oss_rms_norm_silu_engine()) {
        bool const oss_selected = plans.is_oss_rms_norm_silu_candidate();
        auto oss_status         = plans.build_oss_rms_norm_silu_engine();
        if (oss_status.is_good()) {
            CUDNN_FE_LOG_LABEL_ENDL(
                "INFO: OSS RmsNorm+SiLU engine built "
                "successfully (NVRTC compilation done)");
            if (policy == BuildPlanPolicy_t::HEURISTICS_CHOICE) {
                CUDNN_FE_LOG_BANNER("  BUILD PLANS ALL OK (OSS RmsNorm+SiLU engine)  ");
                return {error_code_t::OK, ""};
            }
        } else {
            CUDNN_FE_LOG_LABEL_ENDL("WARN: OSS RmsNorm+SiLU engine build failed: " << oss_status.get_message());
            if (oss_selected) {
                oss_build_failure = oss_status.get_message();
            }
        }
    }

    auto plans_status = plans.build_plans(policy, do_multithreaded_builds);
    RETURN_CUDNN_FRONTEND_ERROR_IF(plans_status.is_bad() && !oss_build_failure.empty(),
                                   plans_status.get_code(),
                                   plans_status.get_message() + "\nOSS RmsNorm+SiLU engine: " + oss_build_failure);
    CHECK_CUDNN_FRONTEND_ERROR(plans_status);

    // Prepare the variant pack template for fast execution.
    // This pre-computes slot indices so execute() can skip map operations.
    CHECK_CUDNN_FRONTEND_ERROR(prepare_variant_pack_template());

    CUDNN_FE_LOG_BANNER("  BUILD PLANS ALL OK  ");
    return {error_code_t::OK, ""};
}

inline error_t
Graph::build(cudnnHandle_t const &handle,
             std::vector<HeurMode_t> const &modes,
             BuildPlanPolicy_t const policy,
             bool const do_multithreaded_builds) {
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
    CUDNN_FE_LOG_BANNER(" BUILD with handle " << nlohmann::json(policy).dump());
#else
    CUDNN_FE_LOG_BANNER(" BUILD with handle " << static_cast<int>(policy) << "  ");
#endif
    CHECK_CUDNN_FRONTEND_ERROR(this->validate());
    CHECK_CUDNN_FRONTEND_ERROR(this->build_operation_graph(handle));
    CHECK_CUDNN_FRONTEND_ERROR(this->create_execution_plans(modes));
    CHECK_CUDNN_FRONTEND_ERROR(this->check_support());
    CHECK_CUDNN_FRONTEND_ERROR(this->build_plans(policy, do_multithreaded_builds));
    CUDNN_FE_LOG_BANNER("  BUILD ALL OK (with handle) ");
    return {error_code_t::OK, ""};
}

inline error_t
Graph::build(std::vector<HeurMode_t> const &modes, BuildPlanPolicy_t const policy, bool const do_multithreaded_builds) {
#ifndef CUDNN_FRONTEND_SKIP_JSON_LIB
    CUDNN_FE_LOG_BANNER("  BUILD PLANS  without handle " << nlohmann::json(policy).dump() << "  ");
#else
    CUDNN_FE_LOG_BANNER("  BUILD PLANS  without handle " << static_cast<int>(policy) << "  ");
#endif
    CHECK_CUDNN_FRONTEND_ERROR(this->validate());
    CHECK_CUDNN_FRONTEND_ERROR(this->build_operation_graph());
    CHECK_CUDNN_FRONTEND_ERROR(this->create_execution_plans(modes));
    CHECK_CUDNN_FRONTEND_ERROR(this->check_support());
    CHECK_CUDNN_FRONTEND_ERROR(this->build_plans(policy, do_multithreaded_builds));
    CUDNN_FE_LOG_BANNER("  BUILD PLANS ALL OK (no handle) ");
    return {error_code_t::OK, ""};
}

inline Graph &
Graph::set_intermediate_data_type(DataType_t const type) {
    context.set_intermediate_data_type(type);
    return *this;
}

inline Graph &
Graph::set_io_data_type(DataType_t const type) {
    context.set_io_data_type(type);
    return *this;
}

inline Graph &
Graph::set_compute_data_type(DataType_t const type) {
    context.set_compute_data_type(type);
    return *this;
}

inline Graph &
Graph::set_dynamic_shape_enabled(bool is_enabled) {
    context.set_dynamic_shape_enabled(is_enabled);
    this->is_dynamic_shape_enabled = is_enabled;
    return *this;
}

inline Graph &
Graph::set_override_shape_enabled(bool is_enabled) {
    context.set_override_shape_enabled(is_enabled);
    this->is_override_shape_enabled = is_enabled;
    return *this;
}

inline Graph &
Graph::set_kernel_cache(std::shared_ptr<KernelCache> cache) {
    kernel_cache = cache;
    return *this;
}

inline Graph &
Graph::set_device_properties(std::shared_ptr<const DeviceProperties> device_prop) {
    device_properties = device_prop;
    return *this;
}

inline Graph &
Graph::set_sm_count(int32_t count) {
    context.set_target_sm_count(count);
    return *this;
}

inline Graph &
Graph::set_disable_cooperative(bool disable) {
    context.set_disable_cooperative(disable);
    return *this;
}

inline Graph &
Graph::set_sm_version(int32_t version) {
    context.set_sm_version(version);
    return *this;
}

inline std::shared_ptr<Tensor_attributes>
Graph::tensor(Tensor_attributes const &tensor) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(tensor);
    full_graph_inputs.emplace(tensor_ptr);
    return tensor_ptr;
}

// Overloaded tensor() methods for compile-time constants
inline std::shared_ptr<Tensor_attributes>
Graph::tensor(float const &scalar, ScalarType scalar_type) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(scalar, scalar_type);
    full_graph_inputs.emplace(tensor_ptr);
    return tensor_ptr;
}

inline std::shared_ptr<Tensor_attributes>
Graph::tensor(half const &scalar, ScalarType scalar_type) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(scalar, scalar_type);
    full_graph_inputs.emplace(tensor_ptr);
    return tensor_ptr;
}

inline std::shared_ptr<Tensor_attributes>
Graph::tensor(nv_bfloat16 const &scalar, ScalarType scalar_type) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(scalar, scalar_type);
    full_graph_inputs.emplace(tensor_ptr);
    return tensor_ptr;
}

inline std::shared_ptr<Tensor_attributes>
Graph::tensor(int32_t const &scalar, ScalarType scalar_type) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(scalar, scalar_type);
    full_graph_inputs.emplace(tensor_ptr);
    return tensor_ptr;
}

inline std::shared_ptr<Tensor_attributes>
Graph::tensor(int64_t const &scalar, ScalarType scalar_type) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(scalar, scalar_type);
    full_graph_inputs.emplace(tensor_ptr);
    return tensor_ptr;
}

inline std::shared_ptr<Tensor_attributes>
Graph::tensor(double const &scalar, ScalarType scalar_type) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(scalar, scalar_type);
    full_graph_inputs.emplace(tensor_ptr);
    return tensor_ptr;
}

inline error_t
Graph::query_tensor_attributes_of_uid(int64_t const uid, Tensor_attributes &tensor) const {
    for (auto const &o_tensor : full_graph_outputs) {
        if (uid == o_tensor->get_uid()) {
            tensor = *o_tensor;
            return {error_code_t::OK, ""};
        }
    }

    for (auto const &i_tensor : full_graph_inputs) {
        if (uid == i_tensor->get_uid()) {
            tensor = *i_tensor;
            return {error_code_t::OK, ""};
        }
    }

    for (auto const &d_tensor : deserialized_tensor_properties) {
        if (uid == d_tensor->get_uid()) {
            tensor = *d_tensor;
            return {error_code_t::OK, ""};
        }
    }

    return {error_code_t::INVALID_VALUE, "No matching tensor for this UID"};
}

// tensor_like is meant to create "useable" copies of a tensor.
// By usable, it means not copying over the uids, as uids are FE-level(internal) detail.
// It also means not copying over names, which are user-level(external) detail. But user is given option to provide a
// new name.
inline std::shared_ptr<Tensor_attributes>
Graph::tensor_like(std::shared_ptr<Tensor_attributes> const &tensor, std::string const &name) {
    auto tensor_ptr = std::make_shared<Tensor_attributes>(*tensor);

    // reset the uid of the cloned tensor
    // uids are not meant to be copied by tensor_like
    // When lowering to cudnn backend, both tensors involved here will get unique uids.
    tensor_ptr->clear_uid();

    // reset the name too. Defaults to empty string.
    tensor_ptr->set_name(name);
    full_graph_inputs.emplace(tensor_ptr);

    return tensor_ptr;
}

inline std::array<std::shared_ptr<Tensor_attributes>, 6>
Graph::bn_finalize(std::shared_ptr<Tensor_attributes> sum,
                   std::shared_ptr<Tensor_attributes> sq_sum,
                   std::shared_ptr<Tensor_attributes> scale,
                   std::shared_ptr<Tensor_attributes> bias,
                   std::shared_ptr<Tensor_attributes> epsilon,
                   std::shared_ptr<Tensor_attributes> accum_count,
                   BN_finalize_attributes attributes) {
    // Set outputs
    auto EQ_SCALE = attributes.outputs[BN_finalize_attributes::output_names::EQ_SCALE] =
        output_tensor(attributes.name + "::EQ_SCALE");
    auto EQ_BIAS = attributes.outputs[BN_finalize_attributes::output_names::EQ_BIAS] =
        output_tensor(attributes.name + "::EQ_BIAS");
    auto MEAN = attributes.outputs[BN_finalize_attributes::output_names::MEAN] =
        output_tensor(attributes.name + "::MEAN");
    auto INV_VARIANCE = attributes.outputs[BN_finalize_attributes::output_names::INV_VARIANCE] =
        output_tensor(attributes.name + "::INV_VARIANCE");
    std::shared_ptr<Tensor_attributes> NEXT_RUNNING_MEAN = nullptr;
    std::shared_ptr<Tensor_attributes> NEXT_RUNNING_VAR  = nullptr;
    if (attributes.inputs[BN_finalize_attributes::input_names::PREV_RUNNING_MEAN] &&
        attributes.inputs[BN_finalize_attributes::input_names::PREV_RUNNING_VAR] &&
        attributes.inputs[BN_finalize_attributes::input_names::MOMENTUM]) {
        NEXT_RUNNING_MEAN = output_tensor(attributes.name + "::NEXT_RUNNING_MEAN");
        NEXT_RUNNING_VAR  = output_tensor(attributes.name + "::NEXT_RUNNING_VAR");
    }
    attributes.outputs[BN_finalize_attributes::output_names::NEXT_RUNNING_MEAN] = NEXT_RUNNING_MEAN;
    attributes.outputs[BN_finalize_attributes::output_names::NEXT_RUNNING_VAR]  = NEXT_RUNNING_VAR;

    // Set inputs
    attributes.inputs[BN_finalize_attributes::input_names::SUM]         = sum;
    attributes.inputs[BN_finalize_attributes::input_names::SQ_SUM]      = sq_sum;
    attributes.inputs[BN_finalize_attributes::input_names::SCALE]       = scale;
    attributes.inputs[BN_finalize_attributes::input_names::BIAS]        = bias;
    attributes.inputs[BN_finalize_attributes::input_names::EPSILON]     = epsilon;
    attributes.inputs[BN_finalize_attributes::input_names::ACCUM_COUNT] = accum_count;

    sub_nodes.emplace_back(std::make_unique<BatchNormFinalizeNode>(std::move(attributes), context));

    return {EQ_SCALE, EQ_BIAS, MEAN, INV_VARIANCE, NEXT_RUNNING_MEAN, NEXT_RUNNING_VAR};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::layernorm(std::shared_ptr<Tensor_attributes> x,
                 std::shared_ptr<Tensor_attributes> scale,
                 std::shared_ptr<Tensor_attributes> bias,
                 Layernorm_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[Layernorm_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");
    std::shared_ptr<Tensor_attributes> MEAN                            = nullptr;
    std::shared_ptr<Tensor_attributes> INV_VARIANCE                    = nullptr;
    if (attributes.forward_phase == NormFwdPhase_t::TRAINING) {
        MEAN = attributes.outputs[Layernorm_attributes::output_names::MEAN] = output_tensor(attributes.name + "::MEAN");
        INV_VARIANCE = attributes.outputs[Layernorm_attributes::output_names::INV_VARIANCE] =
            output_tensor(attributes.name + "::INV_VARIANCE");
    }
    // Set inputs
    attributes.inputs[Layernorm_attributes::input_names::X] = x;
    // scale and bias are optional (#188); keep nullptr out of the inputs map
    if (scale) {
        attributes.inputs[Layernorm_attributes::input_names::SCALE] = scale;
    }
    if (bias) {
        attributes.inputs[Layernorm_attributes::input_names::BIAS] = bias;
    }

    sub_nodes.emplace_back(std::make_unique<LayerNormNode>(std::move(attributes), context));

    return {Y, MEAN, INV_VARIANCE};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::adalayernorm(std::shared_ptr<Tensor_attributes> x,
                    std::shared_ptr<Tensor_attributes> scale,
                    std::shared_ptr<Tensor_attributes> bias,
                    AdaLayernorm_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[AdaLayernorm_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");
    std::shared_ptr<Tensor_attributes> MEAN                               = nullptr;
    std::shared_ptr<Tensor_attributes> INV_VARIANCE                       = nullptr;
    if (attributes.forward_phase == NormFwdPhase_t::TRAINING) {
        MEAN = attributes.outputs[AdaLayernorm_attributes::output_names::MEAN] =
            output_tensor(attributes.name + "::MEAN");
        INV_VARIANCE = attributes.outputs[AdaLayernorm_attributes::output_names::INV_VARIANCE] =
            output_tensor(attributes.name + "::INV_VARIANCE");
    }
    // Set inputs
    attributes.inputs[AdaLayernorm_attributes::input_names::X]     = x;
    attributes.inputs[AdaLayernorm_attributes::input_names::SCALE] = scale;
    // bias is optional (#188); keep nullptr out of the inputs map
    if (bias) {
        attributes.inputs[AdaLayernorm_attributes::input_names::BIAS] = bias;
    }

    sub_nodes.emplace_back(std::make_unique<AdaLayerNormNode>(std::move(attributes), context));

    return {std::move(Y), std::move(MEAN), std::move(INV_VARIANCE)};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::instancenorm(std::shared_ptr<Tensor_attributes> x,
                    std::shared_ptr<Tensor_attributes> scale,
                    std::shared_ptr<Tensor_attributes> bias,
                    Instancenorm_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[Instancenorm_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");
    std::shared_ptr<Tensor_attributes> MEAN                               = nullptr;
    std::shared_ptr<Tensor_attributes> INV_VARIANCE                       = nullptr;
    if (attributes.forward_phase == NormFwdPhase_t::TRAINING) {
        MEAN = attributes.outputs[Instancenorm_attributes::output_names::MEAN] =
            output_tensor(attributes.name + "::MEAN");
        INV_VARIANCE = attributes.outputs[Instancenorm_attributes::output_names::INV_VARIANCE] =
            output_tensor(attributes.name + "::INV_VARIANCE");
    }
    // Set inputs
    attributes.inputs[Instancenorm_attributes::input_names::X]     = x;
    attributes.inputs[Instancenorm_attributes::input_names::SCALE] = scale;
    attributes.inputs[Instancenorm_attributes::input_names::BIAS]  = bias;

    sub_nodes.emplace_back(std::make_unique<InstanceNormNode>(std::move(attributes), context));

    return {Y, MEAN, INV_VARIANCE};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 5>
Graph::batchnorm(std::shared_ptr<Tensor_attributes> x,
                 std::shared_ptr<Tensor_attributes> scale,
                 std::shared_ptr<Tensor_attributes> bias,
                 Batchnorm_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[Batchnorm_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");
    auto MEAN = attributes.outputs[Batchnorm_attributes::output_names::MEAN] =
        output_tensor(attributes.name + "::MEAN");
    auto INV_VARIANCE = attributes.outputs[Batchnorm_attributes::output_names::INV_VARIANCE] =
        output_tensor(attributes.name + "::INV_VARIANCE");
    std::shared_ptr<Tensor_attributes> NEXT_RUNNING_MEAN = nullptr;
    std::shared_ptr<Tensor_attributes> NEXT_RUNNING_VAR  = nullptr;
    if (attributes.inputs[Batchnorm_attributes::input_names::PREV_RUNNING_MEAN] &&
        attributes.inputs[Batchnorm_attributes::input_names::PREV_RUNNING_VAR] &&
        attributes.inputs[Batchnorm_attributes::input_names::MOMENTUM]) {
        NEXT_RUNNING_MEAN = output_tensor(attributes.name + "::NEXT_RUNNING_MEAN");
        NEXT_RUNNING_VAR  = output_tensor(attributes.name + "::NEXT_RUNNING_VAR");
    }
    attributes.outputs[Batchnorm_attributes::output_names::NEXT_RUNNING_MEAN] = NEXT_RUNNING_MEAN;
    attributes.outputs[Batchnorm_attributes::output_names::NEXT_RUNNING_VAR]  = NEXT_RUNNING_VAR;

    // Set inputs
    attributes.inputs[Batchnorm_attributes::input_names::X]     = x;
    attributes.inputs[Batchnorm_attributes::input_names::SCALE] = scale;
    attributes.inputs[Batchnorm_attributes::input_names::BIAS]  = bias;

    sub_nodes.emplace_back(std::make_unique<BatchNormNode>(std::move(attributes), context));

    return {Y, MEAN, INV_VARIANCE, NEXT_RUNNING_MEAN, NEXT_RUNNING_VAR};
}

inline std::shared_ptr<Tensor_attributes>
Graph::batchnorm_inference(std::shared_ptr<Tensor_attributes> x,
                           std::shared_ptr<Tensor_attributes> mean,
                           std::shared_ptr<Tensor_attributes> inv_variance,
                           std::shared_ptr<Tensor_attributes> scale,
                           std::shared_ptr<Tensor_attributes> bias,
                           Batchnorm_inference_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[Batchnorm_inference_attributes::output_names::Y] =
        output_tensor(attributes.name + "::Y");

    // Set inputs
    attributes.inputs[Batchnorm_inference_attributes::input_names::X]            = x;
    attributes.inputs[Batchnorm_inference_attributes::input_names::MEAN]         = mean;
    attributes.inputs[Batchnorm_inference_attributes::input_names::INV_VARIANCE] = inv_variance;
    attributes.inputs[Batchnorm_inference_attributes::input_names::SCALE]        = scale;
    attributes.inputs[Batchnorm_inference_attributes::input_names::BIAS]         = bias;

    sub_nodes.emplace_back(std::make_unique<BatchnormInferenceNode>(std::move(attributes), context));

    return Y;
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::batchnorm_backward(std::shared_ptr<Tensor_attributes> dy,
                          std::shared_ptr<Tensor_attributes> x,
                          std::shared_ptr<Tensor_attributes> scale,
                          Batchnorm_backward_attributes attributes) {
    // Set outputs
    auto DX = attributes.outputs[Batchnorm_backward_attributes::output_names::DX] =
        output_tensor(attributes.name + "::DX");
    auto DSCALE = attributes.outputs[Batchnorm_backward_attributes::output_names::DSCALE] =
        output_tensor(attributes.name + "::DSCALE");
    auto DBIAS = attributes.outputs[Batchnorm_backward_attributes::output_names::DBIAS] =
        output_tensor(attributes.name + "::DBIAS");

    // Set inputs
    attributes.inputs[Batchnorm_backward_attributes::input_names::DY]    = dy;
    attributes.inputs[Batchnorm_backward_attributes::input_names::X]     = x;
    attributes.inputs[Batchnorm_backward_attributes::input_names::SCALE] = scale;

    sub_nodes.emplace_back(std::make_unique<DBNNode>(std::move(attributes), context));

    return {DX, DSCALE, DBIAS};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::instancenorm_backward(std::shared_ptr<Tensor_attributes> dy,
                             std::shared_ptr<Tensor_attributes> x,
                             std::shared_ptr<Tensor_attributes> scale,
                             Instancenorm_backward_attributes attributes) {
    // Set outputs
    auto DX = attributes.outputs[Instancenorm_backward_attributes::output_names::DX] =
        output_tensor(attributes.name + "::DX");
    auto DSCALE = attributes.outputs[Instancenorm_backward_attributes::output_names::DSCALE] =
        output_tensor(attributes.name + "::DSCALE");
    auto DBIAS = attributes.outputs[Instancenorm_backward_attributes::output_names::DBIAS] =
        output_tensor(attributes.name + "::DBIAS");

    // Set inputs
    attributes.inputs[Instancenorm_backward_attributes::input_names::DY]    = dy;
    attributes.inputs[Instancenorm_backward_attributes::input_names::X]     = x;
    attributes.inputs[Instancenorm_backward_attributes::input_names::SCALE] = scale;

    sub_nodes.emplace_back(std::make_unique<DINNode>(std::move(attributes), context));

    return {DX, DSCALE, DBIAS};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::layernorm_backward(std::shared_ptr<Tensor_attributes> dy,
                          std::shared_ptr<Tensor_attributes> x,
                          std::shared_ptr<Tensor_attributes> scale,
                          Layernorm_backward_attributes attributes) {
    // Set outputs
    auto DX = attributes.outputs[Layernorm_backward_attributes::output_names::DX] =
        output_tensor(attributes.name + "::DX");
    // scale is optional (#188); without one there is no DSCALE or DBIAS
    std::shared_ptr<Tensor_attributes> DSCALE = nullptr;
    std::shared_ptr<Tensor_attributes> DBIAS  = nullptr;
    if (scale) {
        DSCALE = attributes.outputs[Layernorm_backward_attributes::output_names::DSCALE] =
            output_tensor(attributes.name + "::DSCALE");
        DBIAS = attributes.outputs[Layernorm_backward_attributes::output_names::DBIAS] =
            output_tensor(attributes.name + "::DBIAS");
    }

    // Set inputs
    attributes.inputs[Layernorm_backward_attributes::input_names::DY] = dy;
    attributes.inputs[Layernorm_backward_attributes::input_names::X]  = x;
    if (scale) {
        attributes.inputs[Layernorm_backward_attributes::input_names::SCALE] = scale;
    }

    sub_nodes.emplace_back(std::make_unique<DLNNode>(std::move(attributes), context));

    return {DX, DSCALE, DBIAS};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::adalayernorm_backward(std::shared_ptr<Tensor_attributes> dy,
                             std::shared_ptr<Tensor_attributes> x,
                             std::shared_ptr<Tensor_attributes> scale,
                             AdaLayernorm_backward_attributes attributes) {
    // Set outputs
    auto DX = attributes.outputs[AdaLayernorm_backward_attributes::output_names::DX] =
        output_tensor(attributes.name + "::DX");
    auto DSCALE = attributes.outputs[AdaLayernorm_backward_attributes::output_names::DSCALE] =
        output_tensor(attributes.name + "::DSCALE");
    auto DBIAS = attributes.outputs[AdaLayernorm_backward_attributes::output_names::DBIAS] =
        output_tensor(attributes.name + "::DBIAS");
    // Set inputs
    attributes.inputs[AdaLayernorm_backward_attributes::input_names::DY]    = dy;
    attributes.inputs[AdaLayernorm_backward_attributes::input_names::X]     = x;
    attributes.inputs[AdaLayernorm_backward_attributes::input_names::SCALE] = scale;

    sub_nodes.emplace_back(std::make_unique<DAdaLayerNormNode>(std::move(attributes), context));

    return {std::move(DX), std::move(DSCALE), std::move(DBIAS)};
}

inline std::shared_ptr<Tensor_attributes>
Graph::conv_fprop(std::shared_ptr<Tensor_attributes> x,
                  std::shared_ptr<Tensor_attributes> w,
                  Conv_fprop_attributes attributes) {
    // Make required output tensors
    if (attributes.name.empty()) {
        attributes.name += std::to_string(sub_nodes.size());
    }
    auto Y                                                     = output_tensor(attributes.name + "::Y");
    attributes.outputs[Conv_fprop_attributes::output_names::Y] = Y;

    // Set inputs
    attributes.inputs[Conv_fprop_attributes::input_names::X] = x;
    attributes.inputs[Conv_fprop_attributes::input_names::W] = w;

    sub_nodes.emplace_back(std::make_unique<ConvolutionNode>(std::move(attributes), context));

    return Y;
}

inline std::array<std::shared_ptr<Tensor_attributes>, 5>
Graph::dbn_weight(std::shared_ptr<Tensor_attributes> dy,
                  std::shared_ptr<Tensor_attributes> x,
                  std::shared_ptr<Tensor_attributes> mean,
                  std::shared_ptr<Tensor_attributes> inv_variance,
                  std::shared_ptr<Tensor_attributes> scale,
                  DBN_weight_attributes attributes) {
    if (attributes.name.empty()) {
        attributes.name += std::to_string(sub_nodes.size());
    }
    // Make required output tensors
    auto DBIAS = attributes.outputs[DBN_weight_attributes::output_names::DBIAS] =
        output_tensor(attributes.name + "::DBIAS");
    auto DSCALE = attributes.outputs[DBN_weight_attributes::output_names::DSCALE] =
        output_tensor(attributes.name + "::DSCALE");
    auto EQ_BIAS = attributes.outputs[DBN_weight_attributes::output_names::EQ_BIAS] =
        output_tensor(attributes.name + "::EQ_BIAS");
    auto EQ_SCALE_DY = attributes.outputs[DBN_weight_attributes::output_names::EQ_SCALE_DY] =
        output_tensor(attributes.name + "::EQ_SCALE_DY");
    auto EQ_SCALE_X = attributes.outputs[DBN_weight_attributes::output_names::EQ_SCALE_X] =
        output_tensor(attributes.name + "::EQ_SCALE_X");

    // Set inputs
    attributes.inputs[DBN_weight_attributes::input_names::DY]           = dy;
    attributes.inputs[DBN_weight_attributes::input_names::X]            = x;
    attributes.inputs[DBN_weight_attributes::input_names::SCALE]        = scale;
    attributes.inputs[DBN_weight_attributes::input_names::MEAN]         = mean;
    attributes.inputs[DBN_weight_attributes::input_names::INV_VARIANCE] = inv_variance;

    sub_nodes.emplace_back(std::make_unique<DBNWeightNode>(std::move(attributes), context));

    return {DSCALE, DBIAS, EQ_SCALE_DY, EQ_SCALE_X, EQ_BIAS};
}

inline std::shared_ptr<Tensor_attributes>
Graph::conv_dgrad(std::shared_ptr<Tensor_attributes> dy,
                  std::shared_ptr<Tensor_attributes> w,
                  Conv_dgrad_attributes attributes) {
    // Make required output tensors
    auto DX = attributes.outputs[Conv_dgrad_attributes::output_names::DX] = output_tensor(attributes.name + "::DX");

    // Set inputs
    attributes.inputs[Conv_dgrad_attributes::input_names::DY] = dy;
    attributes.inputs[Conv_dgrad_attributes::input_names::W]  = w;

    sub_nodes.emplace_back(std::make_unique<DgradNode>(std::move(attributes), context));

    return DX;
}

inline std::array<std::shared_ptr<Tensor_attributes>, 2>
Graph::genstats(std::shared_ptr<Tensor_attributes> x, Genstats_attributes attributes) {
    // Set outputs
    auto SUM = attributes.outputs[Genstats_attributes::output_names::SUM] =
        output_tensor(attributes.name + "_sum_output");
    auto SQ_SUM = attributes.outputs[Genstats_attributes::output_names::SQ_SUM] =
        output_tensor(attributes.name + "_sq_sum_output");

    // Set inputs
    attributes.inputs[Genstats_attributes::input_names::X] = x;

    sub_nodes.emplace_back(std::make_unique<GenstatsNode>(std::move(attributes), context));

    return {SUM, SQ_SUM};
}

inline std::shared_ptr<Tensor_attributes>
Graph::conv_wgrad(std::shared_ptr<Tensor_attributes> dy,
                  std::shared_ptr<Tensor_attributes> x,
                  Conv_wgrad_attributes attributes) {
    // Make required output tensors
    auto DW = attributes.outputs[Conv_wgrad_attributes::output_names::DW] = output_tensor(attributes.name + "::DW");

    // Set inputs
    attributes.inputs[Conv_wgrad_attributes::input_names::X]  = x;
    attributes.inputs[Conv_wgrad_attributes::input_names::DY] = dy;

    sub_nodes.emplace_back(std::make_unique<WgradNode>(std::move(attributes), context));

    return DW;
}

inline std::array<std::shared_ptr<Tensor_attributes>, 2>
Graph::rmsnorm(std::shared_ptr<Tensor_attributes> x,
               std::shared_ptr<Tensor_attributes> scale,
               Rmsnorm_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[Rmsnorm_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");
    std::shared_ptr<Tensor_attributes> INV_VARIANCE                  = nullptr;
    if (attributes.forward_phase == NormFwdPhase_t::TRAINING) {
        INV_VARIANCE = attributes.outputs[Rmsnorm_attributes::output_names::INV_VARIANCE] =
            output_tensor(attributes.name + "::INV_VARIANCE");
    }
    // Set inputs
    attributes.inputs[Rmsnorm_attributes::input_names::X] = x;
    // scale is optional (the backend accepts a null SCALE_DESC, #188); keep nullptr out of the inputs map
    if (scale) {
        attributes.inputs[Rmsnorm_attributes::input_names::SCALE] = scale;
    }

    sub_nodes.emplace_back(std::make_unique<RMSNormNode>(std::move(attributes), context));

    return {Y, INV_VARIANCE};
}

inline std::shared_ptr<Tensor_attributes>
Graph::rope(std::shared_ptr<Tensor_attributes> input,
            std::shared_ptr<Tensor_attributes> freqs,
            RoPE_attributes attributes) {
    // RoPE writes to a user-bound buffer (no longer a virtual workspace tensor),
    // because the rotated Q/K need to be saved across fwd→bwd for the bwd to consume them
    // as inputs to SDPA bwd.
    auto OUTPUT = attributes.outputs[RoPE_attributes::output_names::OUTPUT] =
        output_tensor(attributes.name + "::OUTPUT");
    OUTPUT->set_is_virtual(false);

    // Set inputs
    attributes.inputs[RoPE_attributes::input_names::INPUT] = input;
    attributes.inputs[RoPE_attributes::input_names::FREQS] = freqs;

    sub_nodes.emplace_back(std::make_unique<RoPENode>(std::move(attributes), context));

    return OUTPUT;
}

inline std::shared_ptr<Tensor_attributes>
Graph::rope_backward(std::shared_ptr<Tensor_attributes> dy,
                     std::shared_ptr<Tensor_attributes> freqs,
                     RoPE_backward_attributes attributes) {
    // dX is a real (user-bound) tensor by default — symmetric to fwd RoPE's Y output.
    auto DX = attributes.outputs[RoPE_backward_attributes::output_names::DX] = output_tensor(attributes.name + "::DX");
    DX->set_is_virtual(false);

    attributes.inputs[RoPE_backward_attributes::input_names::DY]    = dy;
    attributes.inputs[RoPE_backward_attributes::input_names::FREQS] = freqs;

    sub_nodes.emplace_back(std::make_unique<RoPEBackwardNode>(std::move(attributes), context));

    return DX;
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::rmsnorm_backward(std::shared_ptr<Tensor_attributes> dy,
                        std::shared_ptr<Tensor_attributes> x,
                        std::shared_ptr<Tensor_attributes> scale,
                        std::shared_ptr<Tensor_attributes> inv_variance,
                        Rmsnorm_backward_attributes attributes) {
    // Set outputs
    auto DX = attributes.outputs[Rmsnorm_backward_attributes::output_names::DX] =
        output_tensor(attributes.name + "::DX");
    // scale is optional (#188); without one there is no DSCALE or DBIAS
    std::shared_ptr<Tensor_attributes> DScale = nullptr;
    std::shared_ptr<Tensor_attributes> DBias  = nullptr;
    if (scale) {
        DScale = attributes.outputs[Rmsnorm_backward_attributes::output_names::DSCALE] =
            output_tensor(attributes.name + "::Dscale");
        if (attributes.use_dbias.value_or(true)) {
            DBias = attributes.outputs[Rmsnorm_backward_attributes::output_names::DBIAS] =
                output_tensor(attributes.name + "::Dbias");
        }
    }

    // Set inputs
    attributes.inputs[Rmsnorm_backward_attributes::input_names::DY] = dy;
    attributes.inputs[Rmsnorm_backward_attributes::input_names::X]  = x;
    if (scale) {
        attributes.inputs[Rmsnorm_backward_attributes::input_names::SCALE] = scale;
    }
    attributes.inputs[Rmsnorm_backward_attributes::input_names::INV_VARIANCE] = inv_variance;

    sub_nodes.emplace_back(std::make_unique<DRMSNormNode>(std::move(attributes), context));

    return {DX, DScale, DBias};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 2>
Graph::sdpa(std::shared_ptr<Tensor_attributes> q,
            std::shared_ptr<Tensor_attributes> k,
            std::shared_ptr<Tensor_attributes> v,
            SDPA_attributes attributes) {
    if (attributes.mma_core_mode == DataType_t::NOT_SET) {
        attributes._set_mma_core_mode(DataType_t::HALF);
    }

    // Call internal implementation and return only the O and Stats outputs for backward compatibility
    auto internal_result = sdpa_internal(q, k, v, std::move(attributes));
    return {internal_result.O, internal_result.Stats};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 4>
Graph::sdpa_fp8(std::shared_ptr<Tensor_attributes> q,
                std::shared_ptr<Tensor_attributes> k,
                std::shared_ptr<Tensor_attributes> v,
                std::shared_ptr<Tensor_attributes> descale_q,
                std::shared_ptr<Tensor_attributes> descale_k,
                std::shared_ptr<Tensor_attributes> descale_v,
                std::shared_ptr<Tensor_attributes> descale_s,
                std::shared_ptr<Tensor_attributes> scale_s,
                std::shared_ptr<Tensor_attributes> scale_o,
                SDPA_fp8_attributes attributes) {
    if (attributes.mma_core_mode == DataType_t::NOT_SET) {
        attributes._set_mma_core_mode(DataType_t::FP8_E4M3);
    }

    // Set FP8 scaling inputs
    attributes.inputs[SDPA_fp8_attributes::input_names::Descale_Q] = descale_q;
    attributes.inputs[SDPA_fp8_attributes::input_names::Descale_K] = descale_k;
    attributes.inputs[SDPA_fp8_attributes::input_names::Descale_V] = descale_v;
    attributes.inputs[SDPA_fp8_attributes::input_names::Descale_S] = descale_s;
    attributes.inputs[SDPA_fp8_attributes::input_names::Scale_S]   = scale_s;
    attributes.inputs[SDPA_fp8_attributes::input_names::Scale_O]   = scale_o;

    // Call internal implementation and return {Output, Stats, Amax_S, Amax_O} as array for backward compatibility
    auto internal_result = sdpa_internal(q, k, v, std::move(attributes));
    return {internal_result.O, internal_result.Stats, internal_result.Amax_S, internal_result.Amax_O};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::sdpa_fp8(std::shared_ptr<Tensor_attributes> q,
                std::shared_ptr<Tensor_attributes> k,
                std::shared_ptr<Tensor_attributes> v,
                std::shared_ptr<Tensor_attributes> descale_q,
                std::shared_ptr<Tensor_attributes> descale_k,
                std::shared_ptr<Tensor_attributes> descale_v,
                SDPA_fp8_attributes attributes) {
    if (attributes.mma_core_mode == DataType_t::NOT_SET) {
        attributes._set_mma_core_mode(DataType_t::FP8_E4M3);
    }

    // Set FP8 scaling inputs
    attributes.inputs[SDPA_fp8_attributes::input_names::Descale_Q] = descale_q;
    attributes.inputs[SDPA_fp8_attributes::input_names::Descale_K] = descale_k;
    attributes.inputs[SDPA_fp8_attributes::input_names::Descale_V] = descale_v;

    // Call internal implementation and return {Output, Stats, Amax_O} as array for backward compatibility
    auto internal_result = sdpa_internal(q, k, v, std::move(attributes));
    return {internal_result.O, internal_result.Stats, internal_result.Amax_O};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 7>
Graph::sdpa_fp8_backward(std::shared_ptr<Tensor_attributes> q,
                         std::shared_ptr<Tensor_attributes> k,
                         std::shared_ptr<Tensor_attributes> v,
                         std::shared_ptr<Tensor_attributes> o,
                         std::shared_ptr<Tensor_attributes> dO,
                         std::shared_ptr<Tensor_attributes> Stats,
                         std::shared_ptr<Tensor_attributes> descale_q,
                         std::shared_ptr<Tensor_attributes> descale_k,
                         std::shared_ptr<Tensor_attributes> descale_v,
                         std::shared_ptr<Tensor_attributes> descale_o,
                         std::shared_ptr<Tensor_attributes> descale_do,
                         std::shared_ptr<Tensor_attributes> descale_s,
                         std::shared_ptr<Tensor_attributes> descale_dp,
                         std::shared_ptr<Tensor_attributes> scale_s,
                         std::shared_ptr<Tensor_attributes> scale_dq,
                         std::shared_ptr<Tensor_attributes> scale_dk,
                         std::shared_ptr<Tensor_attributes> scale_dv,
                         std::shared_ptr<Tensor_attributes> scale_dp,
                         SDPA_fp8_backward_attributes attributes) {
    // Make required output tensors
    auto dQ = attributes.outputs[SDPA_fp8_backward_attributes::output_names::dQ] =
        output_tensor(attributes.name + "::dQ");
    auto dK = attributes.outputs[SDPA_fp8_backward_attributes::output_names::dK] =
        output_tensor(attributes.name + "::dK");
    auto dV = attributes.outputs[SDPA_fp8_backward_attributes::output_names::dV] =
        output_tensor(attributes.name + "::dV");
    auto Amax_dQ = attributes.outputs[SDPA_fp8_backward_attributes::output_names::Amax_dQ] =
        output_tensor(attributes.name + "::Amax_dQ");
    auto Amax_dK = attributes.outputs[SDPA_fp8_backward_attributes::output_names::Amax_dK] =
        output_tensor(attributes.name + "::Amax_dK");
    auto Amax_dV = attributes.outputs[SDPA_fp8_backward_attributes::output_names::Amax_dV] =
        output_tensor(attributes.name + "::Amax_dV");
    auto Amax_dP = attributes.outputs[SDPA_fp8_backward_attributes::output_names::Amax_dP] =
        output_tensor(attributes.name + "::Amax_dP");

    // Set inputs
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Q]     = q;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::K]     = k;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::V]     = v;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::O]     = o;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Stats] = Stats;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::dO]    = dO;

    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_Q]  = descale_q;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_K]  = descale_k;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_V]  = descale_v;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_S]  = descale_s;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_O]  = descale_o;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_dO] = descale_do;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_dP] = descale_dp;

    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Scale_dQ] = scale_dq;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Scale_dK] = scale_dk;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Scale_dV] = scale_dv;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Scale_S]  = scale_s;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Scale_dP] = scale_dp;

    // AUTO stays on the composite node for FP8 / MXFP8 backward; UNIFIED is opt-in.
    if (attributes.implementation == AttentionImplementation_t::UNIFIED) {
        sub_nodes.emplace_back(std::make_unique<UnifiedSDPAFP8BackwardNode>(std::move(attributes), context));
    } else {
        sub_nodes.emplace_back(std::make_unique<SDPAFP8BackwardNode>(std::move(attributes), context));
    }

    return {dQ, dK, dV, Amax_dQ, Amax_dK, Amax_dV, Amax_dP};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 6>
Graph::sdpa_fp8_backward(std::shared_ptr<Tensor_attributes> q,
                         std::shared_ptr<Tensor_attributes> q_T,
                         std::shared_ptr<Tensor_attributes> k,
                         std::shared_ptr<Tensor_attributes> k_T,
                         std::shared_ptr<Tensor_attributes> v,
                         std::shared_ptr<Tensor_attributes> o_f16,
                         std::shared_ptr<Tensor_attributes> dO_f16,
                         std::shared_ptr<Tensor_attributes> dO,
                         std::shared_ptr<Tensor_attributes> dO_T,
                         std::shared_ptr<Tensor_attributes> Stats,
                         std::shared_ptr<Tensor_attributes> descale_q,
                         std::shared_ptr<Tensor_attributes> descale_q_T,
                         std::shared_ptr<Tensor_attributes> descale_k,
                         std::shared_ptr<Tensor_attributes> descale_k_T,
                         std::shared_ptr<Tensor_attributes> descale_v,
                         std::shared_ptr<Tensor_attributes> descale_dO,
                         std::shared_ptr<Tensor_attributes> descale_dO_T,
                         SDPA_fp8_backward_attributes attributes) {
    // Make required output tensors
    auto dQ = attributes.outputs[SDPA_fp8_backward_attributes::output_names::dQ] =
        output_tensor(attributes.name + "::dQ");
    auto dK = attributes.outputs[SDPA_fp8_backward_attributes::output_names::dK] =
        output_tensor(attributes.name + "::dK");
    auto dV = attributes.outputs[SDPA_fp8_backward_attributes::output_names::dV] =
        output_tensor(attributes.name + "::dV");
    auto Amax_dQ = attributes.outputs[SDPA_fp8_backward_attributes::output_names::Amax_dQ] =
        output_tensor(attributes.name + "::Amax_dQ");
    auto Amax_dK = attributes.outputs[SDPA_fp8_backward_attributes::output_names::Amax_dK] =
        output_tensor(attributes.name + "::Amax_dK");
    auto Amax_dV = attributes.outputs[SDPA_fp8_backward_attributes::output_names::Amax_dV] =
        output_tensor(attributes.name + "::Amax_dV");

    // Set inputs
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Q]      = q;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::K]      = k;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::V]      = v;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Q_T]    = q_T;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::K_T]    = k_T;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::O]      = o_f16;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::dO_f16] = dO_f16;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::dO_T]   = dO_T;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Stats]  = Stats;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::dO]     = dO;

    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_Q]    = descale_q;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_Q_T]  = descale_q_T;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_K]    = descale_k;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_K_T]  = descale_k_T;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_V]    = descale_v;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_dO]   = descale_dO;
    attributes.inputs[SDPA_fp8_backward_attributes::input_names::Descale_dO_T] = descale_dO_T;

    // AUTO stays on the composite node for FP8 / MXFP8 backward; UNIFIED is opt-in.
    if (attributes.implementation == AttentionImplementation_t::UNIFIED) {
        sub_nodes.emplace_back(std::make_unique<UnifiedSDPAFP8BackwardNode>(std::move(attributes), context));
    } else {
        sub_nodes.emplace_back(std::make_unique<SDPAFP8BackwardNode>(std::move(attributes), context));
    }

    return {dQ, dK, dV, Amax_dQ, Amax_dK, Amax_dV};
}

inline std::array<std::shared_ptr<Tensor_attributes>, 3>
Graph::sdpa_backward(std::shared_ptr<Tensor_attributes> q,
                     std::shared_ptr<Tensor_attributes> k,
                     std::shared_ptr<Tensor_attributes> v,
                     std::shared_ptr<Tensor_attributes> o,
                     std::shared_ptr<Tensor_attributes> dO,
                     std::shared_ptr<Tensor_attributes> stats,
                     SDPA_backward_attributes attributes) {
    // Set inputs
    attributes.inputs[SDPA_backward_attributes::input_names::Q]     = q;
    attributes.inputs[SDPA_backward_attributes::input_names::K]     = k;
    attributes.inputs[SDPA_backward_attributes::input_names::V]     = v;
    attributes.inputs[SDPA_backward_attributes::input_names::O]     = o;
    attributes.inputs[SDPA_backward_attributes::input_names::dO]    = dO;
    attributes.inputs[SDPA_backward_attributes::input_names::Stats] = stats;

    // Make required output tensors
    auto dQ = attributes.outputs[SDPA_backward_attributes::output_names::dQ] = output_tensor(attributes.name + "::dQ");
    auto dK = attributes.outputs[SDPA_backward_attributes::output_names::dK] = output_tensor(attributes.name + "::dK");
    auto dV = attributes.outputs[SDPA_backward_attributes::output_names::dV] = output_tensor(attributes.name + "::dV");

    bool const is_auto = attributes.implementation == AttentionImplementation_t::AUTO;
    if (is_auto) {
        // Sets attributes.implementation to a supporting implementation,
        // or leaves as AUTO if none found
        attributes._auto_select_implementation(context);
    }

    switch (attributes.implementation) {
        case AttentionImplementation_t::AUTO:
            throw std::runtime_error("No suitable implementation for given SDPA_backward_attributes");
            break;
        case AttentionImplementation_t::COMPOSITE:
            sub_nodes.emplace_back(std::make_unique<CompositeSDPABackwardNode>(std::move(attributes), context));
            break;
        case AttentionImplementation_t::UNIFIED:
            sub_nodes.emplace_back(std::make_unique<UnifiedSDPABackwardNode>(std::move(attributes), context, is_auto));
            break;
    }

    return {dQ, dK, dV};
}

inline std::shared_ptr<Tensor_attributes>
Graph::slice(std::shared_ptr<Tensor_attributes> input, Slice_attributes attributes) {
    attributes.inputs[Slice_attributes::input_names::X] = input;
    auto Y = attributes.outputs[Slice_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");

    sub_nodes.emplace_back(std::make_unique<SliceNode>(std::move(attributes), context));
    return Y;
}

inline std::shared_ptr<Tensor_attributes>
Graph::transpose(std::shared_ptr<Tensor_attributes> input, Transpose_attributes attributes) {
    attributes.inputs[Transpose_attributes::input_names::X] = input;
    auto Y = attributes.outputs[Transpose_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");

    sub_nodes.emplace_back(std::make_unique<TransposeNode>(std::move(attributes), context));
    return Y;
}

inline std::array<std::shared_ptr<Tensor_attributes>, 2>
Graph::block_scale_quantize(std::shared_ptr<Tensor_attributes> x, Block_scale_quantize_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[Block_scale_quantize_attributes::output_names::Y] =
        output_tensor(attributes.name + "::Y");
    auto scale = attributes.outputs[Block_scale_quantize_attributes::output_names::scale] =
        output_tensor(attributes.name + "::scale");

    // Set inputs
    attributes.inputs[Block_scale_quantize_attributes::input_names::X] = x;

    sub_nodes.emplace_back(std::make_unique<BlockScaleQuantizeNode>(std::move(attributes), context));

    return {Y, scale};
}

inline std::shared_ptr<Tensor_attributes>
Graph::block_scale_dequantize(std::shared_ptr<Tensor_attributes> x,
                              std::shared_ptr<Tensor_attributes> scale,
                              Block_scale_dequantize_attributes attributes) {
    // Set outputs
    auto Y = attributes.outputs[Block_scale_dequantize_attributes::output_names::Y] =
        output_tensor(attributes.name + "::Y");

    // Set inputs
    attributes.inputs[Block_scale_dequantize_attributes::input_names::X]     = x;
    attributes.inputs[Block_scale_dequantize_attributes::input_names::scale] = scale;

    sub_nodes.emplace_back(std::make_unique<BlockScaleDequantizeNode>(std::move(attributes), context));

    return Y;
}

inline std::shared_ptr<Tensor_attributes>
Graph::concatenate(std::vector<std::shared_ptr<Tensor_attributes>> x, Concatenate_attributes attributes) {
    if (attributes.name.empty()) {
        attributes.name += std::to_string(sub_nodes.size());
    }

    // Set outputs
    auto Y = attributes.outputs[Concatenate_attributes::output_names::Y] = output_tensor(attributes.name + "::Y");

    // Set inputs
    for (auto &element : x) {
        attributes.inputs.push_back(element);
    }

    sub_nodes.emplace_back(std::make_unique<ConcatenateNode>(std::move(attributes), context));

    return Y;
}

inline std::shared_ptr<Tensor_attributes>
Graph::moe_grouped_matmul(std::shared_ptr<Tensor_attributes> token,
                          std::shared_ptr<Tensor_attributes> weight,
                          std::shared_ptr<Tensor_attributes> first_token_offset,
                          std::shared_ptr<Tensor_attributes> token_index,
                          std::shared_ptr<Tensor_attributes> token_ks,
                          Moe_grouped_matmul_attributes attributes) {
    if (attributes.name.empty()) {
        attributes.name += std::to_string(sub_nodes.size());
    }

    auto output = attributes.outputs[Moe_grouped_matmul_attributes::output_names::Output] =
        output_tensor(attributes.name + "::Output");

    attributes.inputs[Moe_grouped_matmul_attributes::input_names::Token]            = token;
    attributes.inputs[Moe_grouped_matmul_attributes::input_names::Weight]           = weight;
    attributes.inputs[Moe_grouped_matmul_attributes::input_names::FirstTokenOffset] = first_token_offset;
    attributes.inputs[Moe_grouped_matmul_attributes::input_names::TokenIndex]       = token_index;
    attributes.inputs[Moe_grouped_matmul_attributes::input_names::TokenKs]          = token_ks;

    sub_nodes.emplace_back(std::make_unique<MoeGroupedMatmulNode>(std::move(attributes), context));

    return output;
}

inline std::shared_ptr<Tensor_attributes>
Graph::moe_grouped_matmul_bwd(std::shared_ptr<Tensor_attributes> doutput,
                              std::shared_ptr<Tensor_attributes> token,
                              std::shared_ptr<Tensor_attributes> first_token_offset,
                              Moe_grouped_matmul_bwd_attributes attributes) {
    if (attributes.name.empty()) {
        attributes.name += std::to_string(sub_nodes.size());
    }

    auto dweight = attributes.outputs[Moe_grouped_matmul_bwd_attributes::output_names::DWeight] =
        output_tensor(attributes.name + "::DWeight");

    attributes.inputs[Moe_grouped_matmul_bwd_attributes::input_names::DOutput]          = doutput;
    attributes.inputs[Moe_grouped_matmul_bwd_attributes::input_names::Token]            = token;
    attributes.inputs[Moe_grouped_matmul_bwd_attributes::input_names::FirstTokenOffset] = first_token_offset;

    sub_nodes.emplace_back(std::make_unique<MoeGroupedMatmulBwdNode>(std::move(attributes), context));

    return dweight;
}

static inline std::ostream &
operator<<(std::ostream &os, Graph const &graph) {
    os << graph.print();
    return os;
}

}  // namespace cudnn_frontend::graph
