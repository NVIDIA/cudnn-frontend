/*
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "knobs.h"
#include "../cudnn_frontend_EngineConfig.h"
#include "../cudnn_frontend_Logging.h"
#include "graph_helpers.h"

#include "backend/execution_helpers.h"
#include "backend/plan_helpers.h"
#include "utils/cuda_graph_retention.h"
#include "experimental/sm100_rms_norm_silu_engine.h"

namespace cudnn_frontend {

namespace detail {

// If the handle's stream is being captured, the CUDA graph being recorded will keep launching
// this plan's kernels after the plan is gone. cuDNN releases runtime-compiled kernel code with
// the plan, so give the graph a reference to the plan first.
inline error_t
retain_plan_on_capturing_stream(cudnnHandle_t handle, ExecutionPlan* plan) {
    if (!plan->needs_cuda_graph_retention()) {
        return {error_code_t::OK, ""};
    }
    cudaStream_t stream = nullptr;
    _CUDNN_CHECK_CUDNN_ERROR(detail::get_stream(handle, &stream));
    _CUDNN_CHECK_CUDA_ERROR(plan->retain_on_capturing_stream(stream));
    return {error_code_t::OK, ""};
}

inline error_t
execute(cudnnHandle_t handle,
        ExecutionPlan* plan,
        std::vector<void*>& device_ptrs,
        std::vector<int64_t> const& uids,
        void* workspace_ptr,
        std::vector<int64_t> const& override_uids,
        std::vector<std::vector<int64_t>> const& override_shapes,
        std::vector<std::vector<int64_t>> const& override_strides) {
    if (plan == nullptr) {
        return {error_code_t::GRAPH_EXECUTION_FAILED, "No plan found to execute!"};
    }
    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executing " << plan->getTag() << "...");

    backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::CUDNN_BACKEND_API_FAILED,
                                   "Failed to create variant pack's backend descriptor.");

    CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(
        variant_pack_descriptor, device_ptrs, uids, workspace_ptr, override_uids, override_shapes, override_strides));
    CHECK_CUDNN_FRONTEND_ERROR(retain_plan_on_capturing_stream(handle, plan));
    _CUDNN_CHECK_CUDNN_ERROR(execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()));

    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executed " << plan->getTag() << ".");

    return {error_code_t::OK, ""};
}

inline error_t
execute(cudnnHandle_t handle,
        ExecutionPlan* plan,
        std::vector<void*>& device_ptrs,
        std::vector<int64_t> const& uids,
        void* workspace_ptr) {
    if (plan == nullptr) {
        return {error_code_t::GRAPH_EXECUTION_FAILED, "No plan found to execute!"};
    }
    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executing " << plan->getTag() << "...");

    backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::CUDNN_BACKEND_API_FAILED,
                                   "Failed to create variant pack's backend descriptor.");

    CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(variant_pack_descriptor, device_ptrs, uids, workspace_ptr));
    CHECK_CUDNN_FRONTEND_ERROR(retain_plan_on_capturing_stream(handle, plan));
    _CUDNN_CHECK_CUDNN_ERROR(execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()));

    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executed " << plan->getTag() << ".");

    return {error_code_t::OK, ""};
}

// Raw-pointer overloads. Array length is inferred from uids.size().

inline error_t
execute(cudnnHandle_t handle,
        ExecutionPlan* plan,
        void* const* device_ptrs,
        std::vector<int64_t> const& uids,
        void* workspace_ptr) {
    if (plan == nullptr) {
        return {error_code_t::GRAPH_EXECUTION_FAILED, "No plan found to execute!"};
    }
    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executing " << plan->getTag() << "...");

    backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::CUDNN_BACKEND_API_FAILED,
                                   "Failed to create variant pack's backend descriptor.");

    CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(variant_pack_descriptor, device_ptrs, uids, workspace_ptr));
    CHECK_CUDNN_FRONTEND_ERROR(retain_plan_on_capturing_stream(handle, plan));
    _CUDNN_CHECK_CUDNN_ERROR(execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()));

    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executed " << plan->getTag() << ".");
    return {error_code_t::OK, ""};
}

inline error_t
execute(cudnnHandle_t handle,
        ExecutionPlan* plan,
        void* const* device_ptrs,
        std::vector<int64_t> const& uids,
        void* workspace_ptr,
        std::vector<int64_t> const& override_uids,
        std::vector<std::vector<int64_t>> const& override_shapes,
        std::vector<std::vector<int64_t>> const& override_strides) {
    if (plan == nullptr) {
        return {error_code_t::GRAPH_EXECUTION_FAILED, "No plan found to execute!"};
    }
    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executing " << plan->getTag() << "...");

    backend_descriptor variant_pack_descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    RETURN_CUDNN_FRONTEND_ERROR_IF(variant_pack_descriptor.get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::CUDNN_BACKEND_API_FAILED,
                                   "Failed to create variant pack's backend descriptor.");

    CHECK_CUDNN_FRONTEND_ERROR(create_variant_pack(
        variant_pack_descriptor, device_ptrs, uids, workspace_ptr, override_uids, override_shapes, override_strides));
    CHECK_CUDNN_FRONTEND_ERROR(retain_plan_on_capturing_stream(handle, plan));
    _CUDNN_CHECK_CUDNN_ERROR(execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()));

    CUDNN_FE_LOG_LABEL_ENDL("INFO: Executed " << plan->getTag() << ".");
    return {error_code_t::OK, ""};
}

inline error_t
query_cudnn_heuristics_impl(std::shared_ptr<OperationGraph_v8> const& operation_graph,
                            cudnn_frontend::EngineConfigList& configs,
                            std::vector<HeurMode_t> const& modes,
                            int32_t sm_count,
                            std::shared_ptr<const DeviceProperties> device_properties = nullptr,
                            int64_t shared_memory_limit                               = -1,
                            bool disable_cooperative                                  = false) {
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        operation_graph == nullptr,
        error_code_t::HEURISTIC_QUERY_FAILED,
        "Empty operation graph provided. Did you forget to call graph.build_operation_graph()?");

    auto const& operation_graph_tag = operation_graph->getTag();
    CUDNN_FE_LOG_LABEL_ENDL("INFO: " << " Getting plan from heuristics for " << operation_graph_tag << " ...");

    std::vector<cudnnStatus_t> statuses;
#ifdef NV_CUDNN_DISABLE_EXCEPTION
    // disable exception macro is defined. Calling build will not throw.
    // Check status of desc and return error.
    statuses = cudnn_frontend::get_heuristics_list(modes,
                                                   *operation_graph,
                                                   allowAllConfig,
                                                   configs,
                                                   true,
                                                   sm_count,
                                                   device_properties,
                                                   shared_memory_limit,
                                                   disable_cooperative);
#else
    // build() can throw
    // wrap in try catch
    try {
        statuses = cudnn_frontend::get_heuristics_list(modes,
                                                       *operation_graph,
                                                       allowAllConfig,
                                                       configs,
                                                       true,
                                                       sm_count,
                                                       device_properties,
                                                       shared_memory_limit,
                                                       disable_cooperative);
    } catch (cudnn_frontend::cudnnException& e) {
        // Silly MSVC error that thinks below condition is constexpr
        // RETURN_CUDNN_FRONTEND_ERROR_IF(
        //     e.getCudnnStatus() != CUDNN_STATUS_SUCCESS, error_code_t::HEURISTIC_QUERY_FAILED, e.what());
        CUDNN_FE_LOG_LABEL("ERROR: " << e.what() << ". ");
        CUDNN_FE_LOG(error_code_t::HEURISTIC_QUERY_FAILED << " because querying heuristics failed at " << __FILE__
                                                          << ":" << __LINE__ << "\n");
        return {error_code_t::HEURISTIC_QUERY_FAILED, e.what()};
    }
#endif

    CUDNN_FE_LOG_LABEL("INFO: get_heuristics_list statuses: ");
    for (size_t i = 0; i < statuses.size(); i++) {
        CUDNN_FE_LOG(cudnn_frontend::to_string(statuses[i]) << " ");
    }
    CUDNN_FE_LOG(std::endl);

    CUDNN_FE_LOG_LABEL_ENDL("INFO: config list has " << configs.size() << " configurations.");

    if (configs.empty()) {
        std::string err_msg = detail::get_last_error_string_();
        CUDNN_FE_LOG_LABEL_ENDL("ERROR: No valid engine configs returned from heuristics.\n" << err_msg);
        return {error_code_t::HEURISTIC_QUERY_FAILED,
                "No valid engine configs for " + operation_graph_tag + "\n" + err_msg};
    }
    return {error_code_t::OK, ""};
}

inline error_t
create_cudnn_execution_plan_impl(std::shared_ptr<ExecutionPlan>& plan,
                                 std::string const& serialized_data,
                                 cudnnHandle_t handle,
                                 std::shared_ptr<const DeviceProperties> device_properties,
                                 std::optional<CudaGraphRetention_t> cuda_graph_retention = std::nullopt) {
    auto&& plan_builder = cudnn_frontend::ExecutionPlanBuilder();
    plan_builder.setCudaGraphRetention(cuda_graph_retention);

    if (device_properties != nullptr) {
        plan_builder.setDeviceProperties(device_properties);
    } else {
        plan_builder.setHandle(handle);
    }

#ifdef NV_CUDNN_DISABLE_EXCEPTION
    // disable exception macro is defined. Calling build will not throw.
    // Check status of desc and return error.
    auto built_plan = plan_builder.loadFromJson(serialized_data);
    RETURN_CUDNN_FRONTEND_ERROR_IF(built_plan.get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                                   built_plan.get_error());
    plan = std::make_shared<ExecutionPlan>(std::move(built_plan));
#else
    // build() can throw
    // wrap in try catch
    try {
        auto built_plan = plan_builder.loadFromJson(serialized_data);
        plan            = std::make_shared<ExecutionPlan>(std::move(built_plan));
    } catch (cudnn_frontend::cudnnException& e) {
        // Silly MSVC error that thinks below condition is constexpr
        // RETURN_CUDNN_FRONTEND_ERROR_IF(
        //     e.getCudnnStatus() != CUDNN_STATUS_SUCCESS, error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
        //     e.what());
        CUDNN_FE_LOG_LABEL(" ERROR: " << e.what() << ". ");
        CUDNN_FE_LOG(error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED << " because plan building failed at "
                                                                        << __FILE__ << ":" << __LINE__ << "\n");
        return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED, e.what()};
    }
#endif

    return {error_code_t::OK, ""};
}

inline error_t
create_cudnn_execution_plan(std::shared_ptr<ExecutionPlan>& plan,
                            std::string const& serialized_data,
                            cudnnHandle_t handle,
                            std::optional<CudaGraphRetention_t> cuda_graph_retention = std::nullopt) {
    return create_cudnn_execution_plan_impl(plan, serialized_data, handle, nullptr, cuda_graph_retention);
}

inline error_t
create_cudnn_execution_plan(std::shared_ptr<ExecutionPlan>& plan,
                            std::string const& serialized_data,
                            std::shared_ptr<const DeviceProperties> device_properties,
                            std::optional<CudaGraphRetention_t> cuda_graph_retention = std::nullopt) {
    return create_cudnn_execution_plan_impl(
        plan, serialized_data, nullptr, std::move(device_properties), cuda_graph_retention);
}

inline error_t
create_cudnn_execution_plan(std::shared_ptr<ExecutionPlan>& plan,
                            ManagedOpaqueDescriptor const& config,
                            std::string const& operation_graph_tag,
                            std::shared_ptr<KernelCache> kernel_cache,
                            std::optional<CudaGraphRetention_t> cuda_graph_retention = std::nullopt) {
    auto&& plan_builder = cudnn_frontend::ExecutionPlanBuilder();

    plan_builder.setEngineConfig(config, operation_graph_tag)
        .setKernelCache(kernel_cache)
        .setCudaGraphRetention(cuda_graph_retention);

#ifdef NV_CUDNN_DISABLE_EXCEPTION
    // disable exception macro is defined. Calling build will not throw.
    // Check status of desc and return error.
    auto built_plan = plan_builder.build();
    RETURN_CUDNN_FRONTEND_ERROR_IF(built_plan.get_status() != CUDNN_STATUS_SUCCESS,
                                   error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                                   built_plan.get_error());
    plan = std::make_shared<ExecutionPlan>(std::move(built_plan));
#else
    // build() can throw
    // wrap in try catch
    try {
        auto built_plan = plan_builder.build();
        plan            = std::make_shared<ExecutionPlan>(std::move(built_plan));
    } catch (cudnn_frontend::cudnnException& e) {
        // Silly MSVC error that thinks below condition is constexpr
        // RETURN_CUDNN_FRONTEND_ERROR_IF(
        //     e.getCudnnStatus() != CUDNN_STATUS_SUCCESS, error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
        //     e.what());
        CUDNN_FE_LOG_LABEL("ERROR: " << e.what() << ". ");
        CUDNN_FE_LOG(error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED << " because plan building failed at "
                                                                        << __FILE__ << ":" << __LINE__ << "\n");
        return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED, e.what()};
    }
#endif

    return {error_code_t::OK, ""};
}

}  // namespace detail

namespace graph {
class Execution_plan_list {
    friend struct KernelCacheTestAccess;

    std::string operation_tag;

    std::vector<bool> barred_indices;
    std::shared_ptr<KernelCache> kernel_cache = nullptr;
    std::optional<CudaGraphRetention_t> cuda_graph_retention;  // Graph::set_cuda_graph_retention(), if called

    int64_t max_workspace_allowed  = std::numeric_limits<int64_t>::max();
    int64_t max_shared_mem_allowed = 1024 * 1024 * 1024;  // Crazy high number (2GB) which will never be hit
    // Only propagate a shared-memory limit when the application explicitly requested one.
    bool max_shared_mem_allowed_set = false;

    std::vector<std::string> barred_engine_names = {};
    EngineConfigList engine_configs;

    // The streamK decode config of the unified (engine 8) and composite (engine 1) SDPA forward engines ignores
    // execute-time shape overrides and returns wrong O on every cuDNN that accepts overrides (9.21 through 9.30;
    // #3224). cuDNN 9.21 and 9.22 spell it KERNEL_CFG 35, later ones STREAM_K 1.
    bool decline_streamk_decode  = false;
    bool single_row_sdpa_forward = false;
    // Built or restored plans of that config. Execute refuses shape overrides on them: the build-time decline needs
    // is_override_shape_enabled, which neither a restored plan nor a graph that omits the flag goes through.
    std::unordered_set<ExecutionPlan const*> override_refusing_plans;

    static bool
    _is_streamk_decode_config(ManagedOpaqueDescriptor const& config) {
        int64_t engine_id = -1;
        std::vector<std::pair<cudnnBackendKnobType_t, int64_t>> knobs;
        if (detail::get_engine_id_and_knobs(config, engine_id, knobs) != CUDNN_STATUS_SUCCESS ||
            (engine_id != 8 && engine_id != 1)) {
            return false;
        }
        for (auto const& [type, value] : knobs) {
#if (CUDNN_VERSION >= 90700)
            if (type == CUDNN_KNOB_TYPE_STREAM_K && value != 0) return true;
#endif
            if (type == CUDNN_KNOB_TYPE_KERNEL_CFG && value == 35 && detail::get_backend_version() < 92300) return true;
        }
        return false;
    }

    bool
    _is_declined_streamk_decode(ManagedOpaqueDescriptor const& config) const {
        return decline_streamk_decode && _is_streamk_decode_config(config);
    }

    error_t
    _get_restored_engine_config_at_index(int64_t index, ManagedOpaqueDescriptor& config) const {
        RETURN_CUDNN_FRONTEND_ERROR_IF(!engine_configs.empty() || index < 0 ||
                                           index >= static_cast<int64_t>(execution_plans.size()) ||
                                           execution_plans[index] == nullptr,
                                       error_code_t::GRAPH_EXECUTION_FAILED,
                                       "Plan index " + std::to_string(index) + " is invalid.");
        // Deserialization restores executable plans without the heuristic candidate
        // list. Read their retained config only for these metadata queries; leave
        // candidate state and the execution path unchanged.
        config = make_shared_backend_pointer(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        _CUDNN_CHECK_CUDNN_ERROR(config->get_status());
        auto descriptor = config->get_backend_descriptor();
        int64_t count   = 0;
        _CUDNN_CHECK_CUDNN_ERROR(detail::get_attribute(execution_plans[index]->get_raw_desc(),
                                                       CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                       CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                                       1,
                                                       &count,
                                                       &descriptor));
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            count != 1,
            error_code_t::CUDNN_BACKEND_API_FAILED,
            "Failed to query engine config for restored plan at index " + std::to_string(index));
        return {error_code_t::OK, ""};
    }

    error_t
    _build_plan_at_index_impl(int64_t index) {
        if (index < static_cast<int64_t>(engine_configs.size()) && _is_declined_streamk_decode(engine_configs[index])) {
            barred_indices[index] = true;
            return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                    "[cudnn_frontend] Error: Deselecting the streamK decode config at position " +
                        std::to_string(index) + ": it ignores execute-time shape overrides (#3224)"};
        }
        if (execution_plans[index] == nullptr) {
            CHECK_CUDNN_FRONTEND_ERROR(detail::create_cudnn_execution_plan(
                execution_plans[index], engine_configs[index], operation_tag, kernel_cache, cuda_graph_retention));
        }

        auto is_blocked = [](std::string const& full_name, std::vector<std::string> const& blocked_names) -> bool {
            for (auto const& blocked_name : blocked_names) {
                if (full_name.find(blocked_name) != std::string::npos) {
                    return true;
                }
            }
            return false;
        };
        auto const& plan_tag = execution_plans[index]->getTag();
        if (is_blocked(plan_tag, barred_engine_names)) {
            barred_indices[index] = true;

            return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                    "[cudnn_frontend] Error: Deselecting execution plan with name " + plan_tag + " at position " +
                        std::to_string(index)};
        }

        // workspace check for 9.2+ is already done at engine config level
        if (detail::get_backend_version() < 90200 || detail::get_compiled_version() < 90200) {
            if (execution_plans[index]->getWorkspaceSize() > max_workspace_allowed) {
                barred_indices[index] = true;
                return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                        "[cudnn_frontend] Error: Workspace size is too large."};
            }
        }

        if (single_row_sdpa_forward && _is_streamk_decode_config(engine_configs[index])) {
            override_refusing_plans.insert(execution_plans[index].get());
        }

        // Sets candidate in case user does not call execute with plan_index later.
        candidate = index;

        return {error_code_t::OK, ""};
    }

   public:
    std::vector<std::vector<NumericalNote_t>> numeric_notes;
    std::vector<std::vector<BehaviorNote_t>> behavior_notes;

    std::vector<std::shared_ptr<ExecutionPlan>>
        execution_plans;  // a built plan corresponding to each engine config, irrespective of whether config is
                          // selected or deselected.

    // Stores position of best plan in above vector of execution plan
    int64_t candidate = -1;

    void
    set_tag(std::string const& tag) {
        operation_tag = tag;
    }
    void
    enqueue_engine_configs(EngineConfigList list) {
        std::move(list.begin(), list.end(), back_inserter(engine_configs));
    }
    void
    set_kernel_cache(std::shared_ptr<KernelCache> kernel_cache_) {
        kernel_cache = kernel_cache_;
    }
    void
    set_cuda_graph_retention(std::optional<CudaGraphRetention_t> retention) {
        cuda_graph_retention = retention;
    }

    std::vector<std::shared_ptr<ExecutionPlan>>&
    get_execution_plans() {
        return execution_plans;
    }

    // Keep each retained plan's metadata at the same index after autotuning.
    // Deserialized plans can have behavior notes without engine configs or
    // numerical notes; leave absent metadata absent.
    void
    reorder_plans(std::vector<int64_t> const& indices) {
        auto reorder = [&indices](auto& values) {
            if (values.empty()) return;
            std::decay_t<decltype(values)> reordered;
            reordered.reserve(indices.size());
            for (auto index : indices) {
                reordered.push_back(values[index]);
            }
            values = std::move(reordered);
        };
        reorder(execution_plans);
        reorder(engine_configs);
        reorder(numeric_notes);
        reorder(behavior_notes);
        reorder(barred_indices);

        // A pruned plan's address can be reused by a later plan, which must not inherit its refusal.
        std::unordered_set<ExecutionPlan const*> retained;
        for (auto const& plan : execution_plans) {
            if (override_refusing_plans.count(plan.get()) != 0) retained.insert(plan.get());
        }
        override_refusing_plans = std::move(retained);
    }

    error_t
    query_properties() {
        numeric_notes.reserve(engine_configs.size());
        behavior_notes.reserve(engine_configs.size());

        barred_indices.resize(engine_configs.size(), 0);
        execution_plans.resize(engine_configs.size());

        // Only the configs whose notes are not computed yet. create_execution_plan()
        // appends one config and calls this again, so re-scanning from the start
        // appended a second full set of notes and the indices stopped lining up
        // with engine_configs: the replayed config reported config 0's notes, and
        // filter_*_notes matched it against them.
        for (auto config_index = numeric_notes.size(); config_index < engine_configs.size(); config_index++) {
            auto& engine_config = engine_configs[config_index];
            int64_t elem_count  = 0;
            std::vector<cudnnBackendNumericalNote_t> numeric;
            std::vector<cudnnBackendBehaviorNote_t> behavior;

            ManagedOpaqueDescriptor extractedEngine   = make_shared_backend_pointer(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
            cudnnBackendDescriptor_t extractedEngine_ = extractedEngine->get_backend_descriptor();
            auto status                               = detail::get_attribute(engine_config->get_backend_descriptor(),
                                                CUDNN_ATTR_ENGINECFG_ENGINE,
                                                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                                1,
                                                &elem_count,
                                                &extractedEngine_);
            RETURN_CUDNN_FRONTEND_ERROR_IF((status != CUDNN_STATUS_SUCCESS),
                                           error_code_t::HEURISTIC_QUERY_FAILED,
                                           "Heuristic query Engine failed.");

            status = detail::get_attribute(extractedEngine_,
                                           CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                                           CUDNN_TYPE_NUMERICAL_NOTE,
                                           CUDNN_NUMERICAL_NOTE_TYPE_COUNT,
                                           &elem_count,
                                           nullptr);
            RETURN_CUDNN_FRONTEND_ERROR_IF((status != CUDNN_STATUS_SUCCESS),
                                           error_code_t::HEURISTIC_QUERY_FAILED,
                                           "Heuristic query Numerical Note failed");

            numeric.resize(static_cast<size_t>(elem_count));
            status = detail::get_attribute(extractedEngine_,
                                           CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                                           CUDNN_TYPE_NUMERICAL_NOTE,
                                           CUDNN_NUMERICAL_NOTE_TYPE_COUNT,
                                           &elem_count,
                                           numeric.data());
            RETURN_CUDNN_FRONTEND_ERROR_IF((status != CUDNN_STATUS_SUCCESS),
                                           error_code_t::HEURISTIC_QUERY_FAILED,
                                           "Heuristic query Numerical Note failed");
            status = detail::get_attribute(extractedEngine_,
                                           CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE,
                                           CUDNN_TYPE_BEHAVIOR_NOTE,
                                           CUDNN_BEHAVIOR_NOTE_TYPE_COUNT,
                                           &elem_count,
                                           nullptr);
            RETURN_CUDNN_FRONTEND_ERROR_IF((status != CUDNN_STATUS_SUCCESS),
                                           error_code_t::HEURISTIC_QUERY_FAILED,
                                           "Heuristic query Behavior Note failed");

            behavior.resize(static_cast<size_t>(elem_count));
            status = detail::get_attribute(extractedEngine_,
                                           CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE,
                                           CUDNN_TYPE_BEHAVIOR_NOTE,
                                           CUDNN_BEHAVIOR_NOTE_TYPE_COUNT,
                                           &elem_count,
                                           behavior.data());
            RETURN_CUDNN_FRONTEND_ERROR_IF((status != CUDNN_STATUS_SUCCESS),
                                           error_code_t::HEURISTIC_QUERY_FAILED,
                                           "Heuristic query Behavior Note failed");

            std::vector<NumericalNote_t> numerics;
            numerics.resize(numeric.size());
            for (auto& note : numeric) {
                numerics.push_back(detail::convert_from_cudnn_type(note));
            }
            numeric_notes.emplace_back(std::move(numerics));

            std::vector<BehaviorNote_t> behaviors;
            behaviors.reserve(behaviors.size());
            for (auto& note : behavior) {
                behaviors.push_back(detail::convert_from_cudnn_type(note));
            }
            behavior_notes.emplace_back(std::move(behaviors));
        }
        return {error_code_t::OK, ""};
    }

    error_t
    filter_numeric_notes(std::vector<NumericalNote_t> const& notes, bool const keep) {
        for (auto& note : notes) {
            for (auto i = 0u; i < engine_configs.size(); i++) {
                bool has_barred_note =
                    std::find(numeric_notes[i].begin(), numeric_notes[i].end(), note) != numeric_notes[i].end();

                barred_indices[i] = barred_indices[i] || (has_barred_note ? !keep : keep);
            }
        }
        return {error_code_t::OK, ""};
    }

    error_t
    filter_behavior_notes(std::vector<BehaviorNote_t> const& notes, bool const keep) {
        for (auto& note : notes) {
            for (auto i = 0u; i < engine_configs.size(); i++) {
                bool has_barred_note =
                    std::find(behavior_notes[i].begin(), behavior_notes[i].end(), note) != behavior_notes[i].end();

                barred_indices[i] = barred_indices[i] || (has_barred_note ? !keep : keep);
            }
        }
        return {error_code_t::OK, ""};
    }

    void
    set_max_workspace_allowed(int64_t const workspace_allowed) {
        max_workspace_allowed = workspace_allowed;
    }

    void
    set_max_shared_mem_allowed(int64_t const smem_allowed) {
        max_shared_mem_allowed     = smem_allowed;
        max_shared_mem_allowed_set = true;
    }

    int64_t
    get_max_shared_mem_allowed() const {
        return max_shared_mem_allowed_set ? max_shared_mem_allowed : -1;
    }

    void
    set_decline_streamk_decode(bool decline) {
        decline_streamk_decode = decline;
    }

    void
    set_single_row_sdpa_forward(bool value) {
        single_row_sdpa_forward = value;
    }

    // A restored plan has no frontend nodes; the caller reads the SDPA forward mode from its backend op graph.
    error_t
    mark_restored_streamk_decode(bool is_sdpa_forward) {
        if (!is_sdpa_forward) return {error_code_t::OK, ""};
        ManagedOpaqueDescriptor config;
        CHECK_CUDNN_FRONTEND_ERROR(_get_restored_engine_config_at_index(0, config));
        if (_is_streamk_decode_config(config)) override_refusing_plans.insert(execution_plans[0].get());
        return {error_code_t::OK, ""};
    }

    bool
    refuses_shape_overrides(int64_t index) const {
        return index >= 0 && index < static_cast<int64_t>(execution_plans.size()) &&
               override_refusing_plans.count(execution_plans[index].get()) != 0;
    }

    void
    set_barred_names(std::vector<std::string> const& engine_names) {
        barred_engine_names = engine_names;
    }

    EngineConfigList
    get_barred_engine_configs() {
        EngineConfigList barred_engine_configs;
        CUDNN_FE_LOG_LABEL_ENDL("INFO: " << " Filtering engine_configs ..." << engine_configs.size());
        for (auto i = 0u; i < engine_configs.size(); i++) {
            if (barred_indices[i] == false) {
                barred_engine_configs.push_back(engine_configs[i]);
            }
        }
        CUDNN_FE_LOG_LABEL_ENDL("INFO: " << " barred engine_configs ..." << barred_engine_configs.size());
        return barred_engine_configs;
    }

    error_t
    get_name_at_index(int64_t index, std::string& name) const {
        ManagedOpaqueDescriptor restored_config;
        if (index < 0 || index >= static_cast<int64_t>(engine_configs.size())) {
            CHECK_CUDNN_FRONTEND_ERROR(_get_restored_engine_config_at_index(index, restored_config));
        }
        name = detail::get_engine_tag(restored_config ? restored_config : engine_configs[index]);
        return {error_code_t::OK, ""};
    }

    // Structured counterpart of get_name_at_index(): engine index + knob choices,
    // suitable for replay via Graph::create_execution_plan(engine_id, knobs).
    error_t
    get_engine_and_knobs_at_index(int64_t index,
                                  int64_t& engine_id,
                                  std::unordered_map<KnobType_t, int64_t>& knobs) const {
        ManagedOpaqueDescriptor restored_config;
        if (index < 0 || index >= static_cast<int64_t>(engine_configs.size())) {
            CHECK_CUDNN_FRONTEND_ERROR(_get_restored_engine_config_at_index(index, restored_config));
        }
        std::vector<std::pair<cudnnBackendKnobType_t, int64_t>> backend_knobs;
        auto status = detail::get_engine_id_and_knobs(
            restored_config ? restored_config : engine_configs[index], engine_id, backend_knobs);
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            status != CUDNN_STATUS_SUCCESS,
            error_code_t::CUDNN_BACKEND_API_FAILED,
            "Failed to query engine id / knob choices for plan at index " + std::to_string(index));
        knobs.clear();
        for (auto const& backend_knob : backend_knobs) {
            auto const type = convert_from_backend_knob_type(backend_knob.first);
            RETURN_CUDNN_FRONTEND_ERROR_IF(type == KnobType_t::NOT_SET,
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "Cannot represent backend knob type " +
                                               std::to_string(static_cast<int64_t>(backend_knob.first)) +
                                               " in the public knob vocabulary.");
            knobs[type] = backend_knob.second;
        }
        return {error_code_t::OK, ""};
    }

    error_t
    check_support_at_index(int64_t index) {
        // Ignore if the engine config was deselected.
        // This usually happens when user deselects by numerical and behavioural notes.

        RETURN_CUDNN_FRONTEND_ERROR_IF((index < 0) || (static_cast<int64_t>(barred_indices.size()) <= index),
                                       error_code_t::GRAPH_EXECUTION_FAILED,
                                       "Plan index " + std::to_string(index) + " is invalid.");

        if (barred_indices[index] == true) {
            CUDNN_FE_LOG_LABEL_ENDL("Deselecting execution plan at position " << index);
        }

        RETURN_CUDNN_FRONTEND_ERROR_IF(barred_indices[index] == true,
                                       error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                                       "Deselecting execution plan");

        // Ignore if engine name was specified to be ignored by the user.
        auto is_blocked = [](std::string const& full_name, std::vector<std::string> const& blocked_names) -> bool {
            for (auto const& blocked_name : blocked_names) {
                if (full_name.find(blocked_name) != std::string::npos) {
                    return true;
                }
            }
            return false;
        };
        auto cfg_tag = detail::get_engine_tag(engine_configs[index]);
        if (is_blocked(cfg_tag, barred_engine_names) || _is_declined_streamk_decode(engine_configs[index])) {
            barred_indices[index] = true;
            return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                    "[cudnn_frontend] Error: Deselecting execution plan with name " + cfg_tag + " at position " +
                        std::to_string(index)};
        }

        if (detail::get_backend_version() >= 90200 && detail::get_compiled_version() >= 90200) {
            // Ignore kernels that require larger than tolerable shared memory.
            int32_t shared_memory_size = INT32_MAX;
            auto status                = detail::get_shared_memory_size(engine_configs[index], shared_memory_size);
            if (status.is_bad()) {
                CUDNN_FE_LOG_LABEL_ENDL("WARN: Unknown Shared memory size, so not deselecting plan at position "
                                        << index);
            } else if (shared_memory_size > max_shared_mem_allowed) {
                barred_indices[index] = true;
                return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                        "[cudnn_frontend] Error: Skipping plan since shared memory violation. Requires " +
                            std::to_string(shared_memory_size)};
            }

            // Filter by workspace can happen at this engine config stage itself.
            int64_t workspace_size = INT64_MAX;
            CHECK_CUDNN_FRONTEND_ERROR(detail::get_workspace_size(engine_configs[index], workspace_size));
            if (workspace_size > max_workspace_allowed) {
                barred_indices[index] = true;
                return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                        "[cudnn_frontend] Error: Skipping plan since workspace violation. Requires " +
                            std::to_string(workspace_size)};
            }
        }
        // Else we need to build the config. A successful execution plan build means that check_support succeeded.
        else {
            CHECK_CUDNN_FRONTEND_ERROR(_build_plan_at_index_impl(index));
        }

        CUDNN_FE_LOG_LABEL_ENDL("Check support for index " << index << " passed with cfg " << cfg_tag);
        // All checks passed for this config, so return success.
        return {error_code_t::OK, ""};
    }

    error_t
    check_support() {
        // Go over each engine config and return true when you find the first one that is supported.
        std::string failure_details;
        for (auto i = 0u; i < engine_configs.size(); i++) {
            auto status = check_support_at_index(i);
            if (status.is_good()) {
                return {error_code_t::OK, ""};
            }
            failure_details += "\nPlan at index " + std::to_string(i) + ": " + status.get_message();
        }

        std::string err_msg = detail::get_last_error_string_();
        CUDNN_FE_LOG_LABEL_ENDL("ERROR: No valid engine configs returned from heuristics.\n" << err_msg);
        return {error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                "[cudnn_frontend] Error: No execution plans support the graph." + failure_details +
                    (err_msg.empty() ? "" : "\n" + err_msg)};
    }

    error_t
    get_behavior_notes_at_index(int64_t const index, std::vector<BehaviorNote_t>& notes) const {
        RETURN_CUDNN_FRONTEND_ERROR_IF((index < 0) || (static_cast<int64_t>(behavior_notes.size()) <= index),
                                       error_code_t::GRAPH_EXECUTION_FAILED,
                                       "Plan index " + std::to_string(index) + " is invalid.");

        notes = behavior_notes[index];

        return {error_code_t::OK, ""};
    }

    error_t
    build_plans(cudnnHandle_t handle, std::string const& json) {
        override_refusing_plans.clear();
        execution_plans.resize(1);
        auto const& fe_status =
            detail::create_cudnn_execution_plan(execution_plans[0], json, handle, cuda_graph_retention);

        if (fe_status.is_good()) {
            candidate = 0;
        }

        return fe_status;
    }

    error_t
    build_plans(std::shared_ptr<const DeviceProperties> device_properties, std::string const& json) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(device_properties == nullptr,
                                       error_code_t::ATTRIBUTE_NOT_SET,
                                       "build_plans: device_properties must not be null");
        override_refusing_plans.clear();
        execution_plans.resize(1);
        auto const& fe_status = detail::create_cudnn_execution_plan(
            execution_plans[0], json, std::move(device_properties), cuda_graph_retention);

        if (fe_status.is_good()) {
            candidate = 0;
        }

        return fe_status;
    }

    error_t
    build_plan_at_index(int64_t index) {
        CHECK_CUDNN_FRONTEND_ERROR(check_support_at_index(index));
        CHECK_CUDNN_FRONTEND_ERROR(_build_plan_at_index_impl(index));

        return {error_code_t::OK, ""};
    }

    error_t
    build_plans(BuildPlanPolicy_t const policy, bool const do_multithreaded_builds) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(do_multithreaded_builds,
                                       error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                                       "Doing multithreaded builds is not yet supported.");

        auto const previous_candidate = candidate;
        auto selected_candidate =
            candidate == OSS_RMS_NORM_SILU_ENGINE_CANDIDATE && oss_rms_norm_silu_built_ ? candidate : int64_t{-1};

        // short circuit in case a plan was already created.
        // This happens as check_support for v8 builds a plan.
        if (policy == BuildPlanPolicy_t::HEURISTICS_CHOICE && candidate != -1) {
            return {error_code_t::OK, ""};
        }

        std::string failure_details;
        for (auto i = 0u; i < engine_configs.size(); i++) {
            auto status = build_plan_at_index(i);
            if (status.is_bad()) {
                CUDNN_FE_LOG_LABEL_ENDL("WARN: Failed to build plan at " << i << ": " << status.get_message());
                failure_details += "\nPlan at index " + std::to_string(i) + ": " + status.get_message();
                continue;
            }

            // Keep a previous selection only if it still passes the current filters.
            // Otherwise select the first successful config in heuristic priority order.
            if (selected_candidate == -1 || previous_candidate == static_cast<int64_t>(i)) {
                selected_candidate = static_cast<int64_t>(i);
                CUDNN_FE_LOG_LABEL_ENDL("INFO: Candidate set as " << i);
            }
            candidate = selected_candidate;

            // Return from this function as first successfully built plan is found.
            if (policy == BuildPlanPolicy_t::HEURISTICS_CHOICE) {
                return {error_code_t::OK, ""};
            }
        }

        candidate = selected_candidate;
        // Return an error if no execution plans could be built
        RETURN_CUDNN_FRONTEND_ERROR_IF(candidate == -1,
                                       error_code_t::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                                       "[cudnn_frontend] Error: No valid execution plans built." + failure_details);

        return {error_code_t::OK, ""};
    }

    int64_t
    get_autotune_workspace() const {
        int64_t max_size = 0;
        for (auto& plan : execution_plans) {
            if (plan != nullptr) {
                max_size = std::max(max_size, plan->getWorkspaceSize());
            }
        }
        return max_size;
    }

    static error_t
    autotune_default_impl(std::vector<std::shared_ptr<ExecutionPlan>>& execution_plans,
                          cudnnHandle_t handle,
                          std::unordered_map<int64_t, void*> const& tensor_to_pointer_map,
                          void* workspace_ptr,
                          void*) {
        // Create the variant pack for all the plans to use.
        std::vector<int64_t> uids;
        std::vector<void*> ptrs;
        for (auto it : tensor_to_pointer_map) {
            uids.push_back(it.first);
            ptrs.push_back(it.second);
        }

        std::vector<std::shared_ptr<ExecutionPlan>> time_sorted_plans;

        auto plan_cmp = [](std::shared_ptr<ExecutionPlan> a, std::shared_ptr<ExecutionPlan> b) {
            return a->getExecutionTime() < b->getExecutionTime();
        };

        std::multiset<std::shared_ptr<ExecutionPlan>, decltype(plan_cmp)> timed_execution_plans(plan_cmp);

        const int maxIterCount         = 100;
        const float threshhold         = 0.95f;
        uint64_t successful_plan_count = 0;
        cudaEvent_t start, stop;
        detail::cuda_event_create(&start);
        detail::cuda_event_create(&stop);
        detail::cuda_device_synchronize();

        cudaStream_t stream = nullptr;
        detail::get_stream(handle, &stream);

        for (auto plan : execution_plans) {
            float time_ms       = 0.0f;
            float final_time_ms = 0.0f;
            float min_time_ms   = std::numeric_limits<float>::max();

            // Warm-up run
            CHECK_CUDNN_FRONTEND_ERROR(detail::execute(handle, plan.get(), ptrs, uids, workspace_ptr));
            successful_plan_count++;
            detail::cuda_device_synchronize();

            for (int i = 0; i < maxIterCount; i++) {
                detail::cuda_event_record(start, stream);

                auto status = detail::execute(handle, plan.get(), ptrs, uids, workspace_ptr);

                detail::cuda_event_record(stop, stream);
                detail::cuda_event_synchronize(stop);
                detail::cuda_event_elapsed_time(&time_ms, start, stop);

                final_time_ms = std::min(min_time_ms, time_ms);
                if (time_ms / min_time_ms < threshhold) {
                    min_time_ms = final_time_ms;
                } else {
                    break;
                }
            }

            CUDNN_FE_LOG_LABEL_ENDL("Plan " << plan->getTag() << " took " << std::setw(10) << final_time_ms);
            plan->setExecutionTime(final_time_ms);
            timed_execution_plans.insert(plan);
        }

        execution_plans.clear();
        for (auto sorted_plan : timed_execution_plans) {
            execution_plans.push_back(sorted_plan);
        }

        detail::cuda_event_destroy(start);
        detail::cuda_event_destroy(stop);

        CUDNN_FE_LOG_LABEL_ENDL("Autotuned " << successful_plan_count << " plans.");
        return {error_code_t::OK, ""};
    }

    std::function<error_t(std::vector<std::shared_ptr<ExecutionPlan>>&,
                          cudnnHandle_t,
                          std::unordered_map<int64_t, void*> const&,
                          void*,
                          void*)>
        autotune_impl = &Execution_plan_list::autotune_default_impl;

    error_t
    autotune(cudnnHandle_t handle,
             std::unordered_map<int64_t, void*> const& tensor_to_pointer_map,
             void* workspace,
             void* user_impl = nullptr) {
        // Callbacks sort/prune plan pointers. Keep the canonical list intact
        // until their result can be applied to plans and metadata together.
        auto ranked_plans = execution_plans;
        CHECK_CUDNN_FRONTEND_ERROR(autotune_impl(ranked_plans, handle, tensor_to_pointer_map, workspace, user_impl));
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            ranked_plans.empty(), error_code_t::GRAPH_EXECUTION_FAILED, "Autotune returned no execution plans.");
        std::vector<int64_t> indices;
        indices.reserve(ranked_plans.size());
        for (auto const& plan : ranked_plans) {
            auto it = std::find(execution_plans.begin(), execution_plans.end(), plan);
            RETURN_CUDNN_FRONTEND_ERROR_IF(plan == nullptr || it == execution_plans.end(),
                                           error_code_t::GRAPH_EXECUTION_FAILED,
                                           "Autotune returned an unknown or unbuilt execution plan.");
            auto index = static_cast<int64_t>(it - execution_plans.begin());
            RETURN_CUDNN_FRONTEND_ERROR_IF(std::find(indices.begin(), indices.end(), index) != indices.end(),
                                           error_code_t::GRAPH_EXECUTION_FAILED,
                                           "Autotune returned a duplicate execution plan.");
            indices.push_back(index);
        }
        reorder_plans(indices);
        candidate = 0;
        return {error_code_t::OK, ""};
    }

    error_t
    is_plan_index_executable(int64_t const index) const {
        // OSS RmsNorm+SiLU engine path
        if (index == OSS_RMS_NORM_SILU_ENGINE_CANDIDATE) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                !oss_rms_norm_silu_built_, error_code_t::GRAPH_EXECUTION_FAILED, "OSS RmsNorm+SiLU engine not built.");
            return {error_code_t::OK, ""};
        }

        RETURN_CUDNN_FRONTEND_ERROR_IF((index < 0) || (static_cast<int64_t>(execution_plans.size()) <= index),
                                       error_code_t::GRAPH_EXECUTION_FAILED,
                                       "Plan index " + std::to_string(index) + " is invalid.");

        RETURN_CUDNN_FRONTEND_ERROR_IF(execution_plans[index] == nullptr,
                                       error_code_t::GRAPH_EXECUTION_FAILED,
                                       "Plan index " + std::to_string(index) + " did not build.");

        return {error_code_t::OK, ""};
    }

    // ================================================================
    // Open-source NVRTC engine support: RmsNorm + SiLU
    // ================================================================

    static constexpr int64_t OSS_RMS_NORM_SILU_ENGINE_CANDIDATE = -3;

    // Context cached from the Graph for RmsNorm+SiLU engine execution
    struct OssRmsNormSiluContext {
        int64_t num_tokens = 0;
        int64_t C          = 0;

        // Tensor UIDs for pointer lookup from variant pack
        int64_t x_uid       = -1;  // input [num_tokens, C]
        int64_t y_uid       = -1;  // output [num_tokens, C] (after SiLU)
        int64_t scale_uid   = -1;  // gamma weights [C]
        int64_t bias_uid    = -1;  // beta bias [C], optional (-1 if absent)
        int64_t epsilon_uid = -1;  // epsilon scalar

        // FP8 output: optional scale/scale_inv/amax tensor UIDs
        int64_t fp8_scale_uid     = -1;
        int64_t fp8_scale_inv_uid = -1;
        int64_t fp8_amax_uid      = -1;

        // NVFP4 output: row-wise block-scale tensor UID
        int64_t nvfp4_scale_row_uid = -1;

        experimental::RmsNormSiluDtype output_dtype = experimental::RmsNormSiluDtype::BF16;

        // Pre-computed slot indices into the variant pack template
        int x_slot = -1, y_slot = -1, scale_slot = -1, bias_slot = -1, epsilon_slot = -1;
        int fp8_scale_slot = -1, fp8_scale_inv_slot = -1, fp8_amax_slot = -1;
        int nvfp4_scale_row_slot = -1;
    };

    void
    set_oss_rms_norm_silu_engine(std::shared_ptr<experimental::IOssNormEngine> engine) {
        oss_rms_norm_silu_engine_ = std::move(engine);
        // Graphs recorded from a previous engine keep their own references to it.
        oss_rms_norm_silu_graph_retention_ = cudnn_frontend::detail::CudaGraphRetainedResource{};
    }

    void
    set_oss_rms_norm_silu_context(OssRmsNormSiluContext ctx) {
        oss_rms_norm_silu_ctx_ = std::move(ctx);
    }

    bool
    has_oss_rms_norm_silu_engine() const {
        return oss_rms_norm_silu_engine_ != nullptr;
    }

    bool
    is_oss_rms_norm_silu_candidate() const {
        return candidate == OSS_RMS_NORM_SILU_ENGINE_CANDIDATE;
    }

    // True when the selected candidate is an engine the frontend runs itself (such as the open-source
    // RmsNorm+SiLU engine) rather than a cuDNN execution plan. Those engines use negative sentinel
    // indices below -1; -1 means that no candidate has been selected.
    bool
    is_frontend_engine_candidate() const {
        return candidate < -1;
    }

    error_t
    check_oss_rms_norm_silu_support(int64_t sm_version) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            !oss_rms_norm_silu_engine_, error_code_t::GRAPH_NOT_SUPPORTED, "No RmsNorm+SiLU OSS engine registered");
        experimental::NormSiluShape_t shape;
        shape.C            = static_cast<int>(oss_rms_norm_silu_ctx_.C);
        shape.num_tokens   = static_cast<int>(oss_rms_norm_silu_ctx_.num_tokens);
        shape.output_dtype = oss_rms_norm_silu_ctx_.output_dtype;
        auto status        = oss_rms_norm_silu_engine_->check_support(shape, static_cast<int>(sm_version));
        if (status.is_good()) {
            oss_rms_norm_silu_supported_ = true;
            candidate                    = OSS_RMS_NORM_SILU_ENGINE_CANDIDATE;
        }
        return status;
    }

    error_t
    build_oss_rms_norm_silu_engine() {
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            !oss_rms_norm_silu_supported_, error_code_t::GRAPH_NOT_SUPPORTED, "RmsNorm+SiLU OSS engine not supported");
        auto status = oss_rms_norm_silu_engine_->build();
        if (status.is_good()) {
            oss_rms_norm_silu_built_ = true;
            candidate                = OSS_RMS_NORM_SILU_ENGINE_CANDIDATE;
        } else if (candidate == OSS_RMS_NORM_SILU_ENGINE_CANDIDATE) {
            // Unselect it, so build_plans() tries the cuDNN configs instead of reporting a plan it does not have.
            candidate = -1;
        }
        return status;
    }

    int64_t
    get_oss_rms_norm_silu_workspace_size() const {
        if (!oss_rms_norm_silu_engine_) return 0;
        return oss_rms_norm_silu_engine_->get_workspace_size();
    }

    // Set pre-computed slot indices for OSS engines (called by prepare_variant_pack_template)
    void
    set_oss_slot_indices(std::function<int(int64_t)> const& slot_for) {
        if (is_oss_rms_norm_silu_candidate()) {
            oss_rms_norm_silu_ctx_.x_slot               = slot_for(oss_rms_norm_silu_ctx_.x_uid);
            oss_rms_norm_silu_ctx_.y_slot               = slot_for(oss_rms_norm_silu_ctx_.y_uid);
            oss_rms_norm_silu_ctx_.scale_slot           = slot_for(oss_rms_norm_silu_ctx_.scale_uid);
            oss_rms_norm_silu_ctx_.bias_slot            = slot_for(oss_rms_norm_silu_ctx_.bias_uid);
            oss_rms_norm_silu_ctx_.epsilon_slot         = slot_for(oss_rms_norm_silu_ctx_.epsilon_uid);
            oss_rms_norm_silu_ctx_.fp8_scale_slot       = slot_for(oss_rms_norm_silu_ctx_.fp8_scale_uid);
            oss_rms_norm_silu_ctx_.fp8_scale_inv_slot   = slot_for(oss_rms_norm_silu_ctx_.fp8_scale_inv_uid);
            oss_rms_norm_silu_ctx_.fp8_amax_slot        = slot_for(oss_rms_norm_silu_ctx_.fp8_amax_uid);
            oss_rms_norm_silu_ctx_.nvfp4_scale_row_slot = slot_for(oss_rms_norm_silu_ctx_.nvfp4_scale_row_uid);
        }
    }

    // Flat-array overload for RmsNorm+SiLU
    error_t
    execute_oss_rms_norm_silu_engine(void* const* ptrs, void* workspace, int device, cudaStream_t stream) const {
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            !oss_rms_norm_silu_built_, error_code_t::GRAPH_EXECUTION_FAILED, "RmsNorm+SiLU OSS engine not built");

        auto const& ctx = oss_rms_norm_silu_ctx_;
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            ctx.x_slot < 0 || ctx.y_slot < 0 || ctx.scale_slot < 0 || ctx.epsilon_slot < 0,
            error_code_t::INVALID_VARIANT_PACK,
            "OSS RmsNorm+SiLU slot indices not initialized. Call prepare_variant_pack_template() first.");

        void* x_ptr     = ptrs[ctx.x_slot];
        void* y_ptr     = ptrs[ctx.y_slot];
        void* scale_ptr = ptrs[ctx.scale_slot];
        void* bias_ptr  = (ctx.bias_slot >= 0) ? ptrs[ctx.bias_slot] : nullptr;
        void* eps_ptr   = ptrs[ctx.epsilon_slot];

        RETURN_CUDNN_FRONTEND_ERROR_IF(!x_ptr || !y_ptr || !scale_ptr,
                                       error_code_t::INVALID_VARIANT_PACK,
                                       "Missing X/Y/SCALE pointers for RmsNorm+SiLU OSS engine");
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            !eps_ptr, error_code_t::INVALID_VARIANT_PACK, "Missing EPSILON pointer for RmsNorm+SiLU OSS engine");

        float epsilon = *static_cast<float const*>(eps_ptr);

        experimental::RmsNormSiluExtraParams extra;
        auto slot_ptr         = [&](int slot) -> void* { return (slot >= 0) ? ptrs[slot] : nullptr; };
        extra.fp8_scale       = slot_ptr(ctx.fp8_scale_slot);
        extra.fp8_scale_inv   = slot_ptr(ctx.fp8_scale_inv_slot);
        extra.fp8_amax        = slot_ptr(ctx.fp8_amax_slot);
        extra.nvfp4_scale_row = slot_ptr(ctx.nvfp4_scale_row_slot);

        // If `stream` is being captured, the CUDA graph being recorded keeps launching this engine's
        // kernel after the frontend graph is gone, and the engine unloads its kernel library when it
        // is destroyed. Give the graph a reference to the engine first (unless the application keeps
        // the graph alive itself: CudaGraphRetention_t::NONE).
        if (detail::effective_cuda_graph_retention(cuda_graph_retention) == CudaGraphRetention_t::PER_GRAPH) {
            _CUDNN_CHECK_CUDA_ERROR(oss_rms_norm_silu_graph_retention_.retain_on_capturing_stream(
                stream, [this]() -> std::shared_ptr<void> { return oss_rms_norm_silu_engine_; }));
        }

        return oss_rms_norm_silu_engine_->execute(x_ptr,
                                                  y_ptr,
                                                  scale_ptr,
                                                  bias_ptr,
                                                  static_cast<int>(ctx.num_tokens),
                                                  static_cast<int>(ctx.C),
                                                  epsilon,
                                                  workspace,
                                                  device,
                                                  stream,
                                                  extra);
    }

   private:
    std::shared_ptr<experimental::IOssNormEngine> oss_rms_norm_silu_engine_;
    bool oss_rms_norm_silu_supported_ = false;
    bool oss_rms_norm_silu_built_     = false;
    OssRmsNormSiluContext oss_rms_norm_silu_ctx_;
    // Keeps the engine (and so its loaded kernel library) alive for the CUDA graphs captured from it.
    mutable cudnn_frontend::detail::CudaGraphRetainedResource oss_rms_norm_silu_graph_retention_;
};

}  // namespace graph
}  // namespace cudnn_frontend
