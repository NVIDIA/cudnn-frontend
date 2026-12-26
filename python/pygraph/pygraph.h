/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include <nanobind/nanobind.h>

#include "cudnn_frontend.h"

namespace py = nanobind;

namespace cudnn_frontend::python_bindings {

// This class is only meant direct pythonic API calls to c++ Graph class.
class PyGraph {
   public:
    using Tensor_t   = std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>;
    using Graph_t    = std::shared_ptr<cudnn_frontend::graph::Graph>;
    using PyCallback = std::function<Tensor_t(PyGraph&, Tensor_t)>;

    template <cudnn_frontend::PointwiseMode_t MODE>
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    pointwise_ternary(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& a,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& b,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& c,
                      cudnn_frontend::DataType_t const& compute_data_type,
                      std::string const& name);

    template <cudnn_frontend::PointwiseMode_t MODE>
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    pointwise_binary(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& a,
                     std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& b,
                     cudnn_frontend::DataType_t const& compute_data_type,
                     std::string const& name);

    template <cudnn_frontend::PointwiseMode_t MODE>
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    pointwise_unary(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& a,
                    cudnn_frontend::DataType_t const& compute_data_type,
                    std::string const& name);

    // This Graph class is the sole structure which implicitly makes PyGraph own all tensors, nodes, and cudnn
    // descriptors.
    Graph_t graph;
    cudnnHandle_t handle                                                = nullptr;
    bool is_handle_owner                                                = false;
    std::shared_ptr<cudnn_frontend::DeviceProperties> device_properties = nullptr;

    std::optional<PyCallback> callback_fn;
    std::optional<PyCallback> callback_fn_bprop;

    struct CustomCallbackState {
        py::callable reducer;
        py::object owner_weakref;
    };
    // Each callable has one native owner. Only the root visits it for cyclic GC; child proxies
    // hold a real Python lease to that root, including proxies whose native graph outlives them.
    std::vector<std::weak_ptr<CustomCallbackState>> custom_callback_states;
    py::object callback_gc_owner;

    py::object
    callback_root_owner() const {
        return callback_gc_owner ? callback_gc_owner : py::borrow<py::object>(py::find(*this));
    }

    PyGraph(Graph_t graph_, py::object owner = {}) : graph(graph_), callback_gc_owner(std::move(owner)) {};

    PyGraph(std::string const&,
            cudnn_frontend::DataType_t io_data_type,
            cudnn_frontend::DataType_t intermediate_data_type,
            cudnn_frontend::DataType_t compute_data_type,
            std::optional<std::intptr_t> handle_,
            py::object sm_count,
            py::object sm_version,
            std::shared_ptr<KernelCache> kernel_cache,
            std::shared_ptr<cudnn_frontend::DeviceProperties> device_properties,
            bool is_dynamic_shape_enabled,
            bool is_override_shape_enabled,
            std::optional<cudnn_frontend::CudaGraphRetention_t> cuda_graph_retention = std::nullopt)
        : graph(std::make_shared<cudnn_frontend::graph::Graph>()) {
        graph->set_compute_data_type(compute_data_type)
            .set_intermediate_data_type(intermediate_data_type)
            .set_io_data_type(io_data_type);

        if (device_properties != nullptr) {
            this->device_properties = device_properties;
            graph->set_device_properties(device_properties);
        }
        // Store explicit handle independently of device_properties so that a caller
        // who supplies both (devprop for deserialization, handle for execution) does
        // not silently lose the handle.
        if (handle_.has_value()) {
            handle = static_cast<cudnnHandle_t>((void*)(handle_.value()));
        } else if (device_properties == nullptr) {
            detail::create_handle(&handle);
            is_handle_owner = true;
        }

        if (sm_count.is(py::none()) == false) {
            graph->set_sm_count(py::cast<int32_t>(sm_count));
        }

        if (cuda_graph_retention.has_value()) {
            graph->set_cuda_graph_retention(*cuda_graph_retention);
        }

        if (sm_version.is(py::none()) == false) {
            graph->set_sm_version(py::cast<int32_t>(sm_version));
        }

        if (is_dynamic_shape_enabled) {
            graph->set_dynamic_shape_enabled(true);
        }

        if (is_override_shape_enabled) {
            graph->set_override_shape_enabled(true);
        }

        if (kernel_cache) {
            graph->set_kernel_cache(kernel_cache);
            graph->set_dynamic_shape_enabled(true);
        }
    }

    ~PyGraph() {
        // Python cyclic GC can reclaim an unrelated graph during CUDA graph
        // capture. Its resource release must not invalidate that capture. The
        // mode is thread-local; restore it even if backend cleanup throws.
        struct CaptureModeGuard {
            CUstreamCaptureMode previous = CU_STREAM_CAPTURE_MODE_RELAXED;
            bool exchanged               = detail::cu_thread_exchange_stream_capture_mode(&previous) == CUDA_SUCCESS;

            ~CaptureModeGuard() noexcept {
                if (exchanged) {
                    try {
                        auto status = detail::cu_thread_exchange_stream_capture_mode(&previous);
                        if (status != CUDA_SUCCESS) {
                            CUDNN_FE_LOG_LABEL_ENDL("PyGraph capture-mode restoration failed: " << status);
                        }
                    } catch (...) {
                        // Dynamic CUDA loading may already be unavailable at
                        // interpreter teardown; never throw from a finalizer.
                    }
                }
            }
        };
        try {
            CaptureModeGuard guard;
            // Members normally die after the destructor body, outside guard.
            // Release the backend graph and its allocations while it is live.
            graph.reset();
            device_properties.reset();
            if (is_handle_owner) {
                auto status = detail::destroy_handle(handle);
                if (status != CUDNN_STATUS_SUCCESS) {
                    CUDNN_FE_LOG_LABEL_ENDL("PyGraph handle cleanup failed: " << status);
                }
            }
        } catch (std::exception const& exc) {
            CUDNN_FE_LOG_LABEL_ENDL("PyGraph cleanup failed: " << exc.what());
        }
    }

    std::function<Tensor_t(Graph_t, Tensor_t)> wrapper_function = [this](Graph_t graph, Tensor_t q_kt) {
        auto py_graph = std::make_shared<PyGraph>(graph, callback_root_owner());

        if (callback_fn.has_value()) {
            q_kt = this->callback_fn.value()(*py_graph, q_kt);
        }

        return q_kt;
    };

    std::function<Tensor_t(Graph_t, Tensor_t)> wrapper_function_bprop = [this](Graph_t graph, Tensor_t q_kt) {
        auto py_graph = std::make_shared<PyGraph>(graph, callback_root_owner());

        if (callback_fn_bprop.has_value()) {
            q_kt = this->callback_fn_bprop.value()(*py_graph, q_kt);
        }

        return q_kt;
    };

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    tensor(std::vector<int64_t> const& dim,
           std::vector<int64_t> const& stride,
           cudnn_frontend::DataType_t const& data_type,
           bool const& is_virtual,
           bool const& is_pass_by_value,
           std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& ragged_offset,
           cudnn_frontend::TensorReordering_t const reordering_type,
           std::string const& name,
           int64_t const& uid,
           int64_t const& ragged_offset_multiplier);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    tensor_like(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& pyobj, std::string const&);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    tensor_like(py::object const& pyobj);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    batchnorm(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& x,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& in_running_mean,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& in_running_var,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& epsilon,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& momentum,
              std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>& peer_stats,
              cudnn_frontend::DataType_t const& compute_data_type,
              std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    layernorm(cudnn_frontend::NormFwdPhase_t const forward_phase,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& x,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& epsilon,
              cudnn_frontend::DataType_t const& compute_data_type,
              std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    batchnorm_inference(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& x,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& mean,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& inv_variance,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
                        cudnn_frontend::DataType_t const& compute_data_type,
                        std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    layernorm_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& dy,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& x,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& scale,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& mean,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& inv_variance,
                       cudnn_frontend::DataType_t const& compute_data_type,
                       std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    adalayernorm(cudnn_frontend::NormFwdPhase_t const forward_phase,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& x,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& epsilon,
                 cudnn_frontend::DataType_t const& compute_data_type,
                 std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    adalayernorm_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& dy,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& x,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& scale,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& mean,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& inv_variance,
                          cudnn_frontend::DataType_t const& compute_data_type,
                          std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    batchnorm_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& dy,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& x,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& scale,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& mean,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& inv_variance,
                       std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>& peer_stats,
                       cudnn_frontend::DataType_t const& compute_data_type,
                       std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    slice(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
          std::vector<py::slice> const& slices,
          cudnn_frontend::DataType_t const& compute_data_type,
          std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    conv_fprop(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& image,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& weight,
               std::vector<int64_t> const& pre_padding,
               std::vector<int64_t> const& post_padding,
               std::vector<int64_t> const& stride,
               std::vector<int64_t> const& dilation,
               cudnn_frontend::ConvolutionMode_t const& conv_mode,
               cudnn_frontend::DataType_t const& compute_data_type,
               std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    conv_dgrad(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& loss,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& filter,
               std::vector<int64_t> const& pre_padding,
               std::vector<int64_t> const& post_padding,
               std::vector<int64_t> const& stride,
               std::vector<int64_t> const& dilation,
               cudnn_frontend::ConvolutionMode_t const& conv_mode,
               cudnn_frontend::DataType_t const& compute_data_type,
               std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    conv_wgrad(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& image,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& loss,
               std::vector<int64_t> const& pre_padding,
               std::vector<int64_t> const& post_padding,
               std::vector<int64_t> const& stride,
               std::vector<int64_t> const& dilation,
               cudnn_frontend::ConvolutionMode_t const& conv_mode,
               cudnn_frontend::DataType_t const& compute_data_type,
               std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    matmul(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& A,
           std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& B,
           cudnn_frontend::DataType_t const& compute_data_type,
           double const padding,
           std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    relu(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
         std::optional<float> const& negative_slope,
         std::optional<float> const& lower_clip,
         std::optional<float> const& upper_clip,
         cudnn_frontend::DataType_t const& compute_data_type,
         std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    swish(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
          std::optional<float> const& swish_beta,
          cudnn_frontend::DataType_t const& compute_data_type,
          std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    swish_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& loss,
                   std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
                   cudnn_frontend::DataType_t const& compute_data_type,
                   std::optional<float> const& swish_beta,
                   std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    block_scale_dequantize(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
                           std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale,
                           std::vector<int32_t> const& block_size,
                           bool const is_negative_scale,
                           cudnn_frontend::DataType_t const& compute_data_type,
                           std::string const& name);

    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 2>
    block_scale_quantize(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
                         int32_t block_size,
                         std::optional<int64_t> axis,
                         bool transpose,
                         cudnn_frontend::DataType_t const& compute_data_type,
                         std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    gen_index(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
              int64_t const axis,
              cudnn_frontend::DataType_t const& compute_data_type,
              std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    relu_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& loss,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,

                  std::optional<float> const& negative_slope,
                  std::optional<float> const& lower_clip,
                  std::optional<float> const& upper_clip,
                  cudnn_frontend::DataType_t const& compute_data_type,
                  std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    leaky_relu_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& loss,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
                        float const negative_slope,
                        cudnn_frontend::DataType_t const& compute_data_type,
                        std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    leaky_relu(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
               float const negative_slope,
               cudnn_frontend::DataType_t const& compute_data_type,
               std::string const& name);

    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 2UL>
    genstats(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
             cudnn_frontend::DataType_t const& compute_data_type,
             std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    reduction(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
              cudnn_frontend::ReductionMode_t const mode,
              cudnn_frontend::DataType_t const& compute_data_type,
              std::string const& name,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> group_offset = nullptr);

    std::vector<Tensor_t>
    custom_reduction(std::vector<Tensor_t> inputs,
                     py::callable reducer,
                     std::string const& reducer_semantic_key,
                     std::vector<int64_t> reduction_dims,
                     std::vector<cudnn_frontend::graph::Custom_reduction_identity> identity_values,
                     std::optional<std::vector<cudnn_frontend::DataType_t>> compute_data_types,
                     std::optional<cudnn_frontend::DataType_t> compute_data_type,
                     std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    reshape(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
            std::string const& name,
            cudnn_frontend::ReshapeMode_t reshape_mode = cudnn_frontend::ReshapeMode_t::VIEW_ONLY);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    transpose(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
              std::vector<int64_t> const& permutation,
              cudnn_frontend::DataType_t const& compute_data_type,
              std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    concatenate(std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>> inputs,
                int64_t axis,
                std::optional<int64_t> in_place_index,
                std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    tensor_scalar(float const& value, cudnn_frontend::graph::ScalarType scalar_type);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    tensor_scalar(double const& value, cudnn_frontend::graph::ScalarType scalar_type);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    tensor_scalar(int32_t const& value, cudnn_frontend::graph::ScalarType scalar_type);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    tensor_scalar(int64_t const& value, cudnn_frontend::graph::ScalarType scalar_type);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    rmsnorm(cudnn_frontend::NormFwdPhase_t const forward_phase,
            std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& x,
            std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale,
            std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
            std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& epsilon,
            cudnn_frontend::DataType_t const& compute_data_type,
            std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    rope(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& input,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& freqs,
         float output_scale,
         int64_t rope_dim,
         cudnn_frontend::DataType_t const& compute_data_type,
         std::string const& name);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    rope_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dy,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& freqs,
                  float output_scale,
                  int64_t rope_dim,
                  cudnn_frontend::DataType_t const& compute_data_type,
                  std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    rmsnorm_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& dy,
                     std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& x,
                     std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& scale,
                     std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& inv_variance,
                     bool const has_dbias,
                     cudnn_frontend::DataType_t const& compute_data_type,
                     std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    instancenorm(cudnn_frontend::NormFwdPhase_t const forward_phase,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& x,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
                 std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& epsilon,
                 cudnn_frontend::DataType_t const& compute_data_type,
                 std::string const& name);

    std::vector<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>
    instancenorm_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& dy,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& x,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& scale,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& mean,
                          std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> const& inv_variance,
                          cudnn_frontend::DataType_t const& compute_data_type,
                          std::string const& name);

    // return [o, stats]
    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 2>
    sdpa(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
         py::object const& is_inference,
         py::object const& attn_scale,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& block_mask,
         bool const use_alibi_mask,
         bool const use_padding_mask,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_q,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_kv,
         bool const use_causal_mask,
         bool const use_causal_mask_bottom_right,
         py::object const& sliding_window_length,
         cudnn_frontend::DiagonalAlignment_t const& diagonal_alignment,
         py::object const& left_bound,
         py::object const& right_bound,
         py::object const& dropout,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& rng_dump,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_k_table,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_v_table,
         py::object const& paged_attention_max_seq_len_kv,
         py::object const& max_total_seq_len_q,
         py::object const& max_total_seq_len_kv,
         cudnn_frontend::DataType_t const& compute_data_type,
         std::string const& name,
         std::optional<PyCallback> fn,
         py::object const& generate_stats,
         cudnn_frontend::AttentionImplementation_t const& implementation,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_max,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_sum_exp,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
         bool const unfuse_fma,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_q,
         std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_kv,
         bool const stats_use_log2);

    // return [dQ, dK, dV]
    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 3>
    sdpa_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& o,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& stats,
                  py::object const& attn_scale,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dBias,
                  bool const use_alibi_mask,
                  bool const use_padding_mask,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_q,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_kv,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_q,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_kv,
                  py::object const& max_total_seq_len_q,
                  py::object const& max_total_seq_len_kv,
                  bool const use_causal_mask,
                  bool const use_causal_mask_bottom_right,
                  py::object const& sliding_window_length,
                  cudnn_frontend::DiagonalAlignment_t const& diagonal_alignment,
                  py::object const& left_bound,
                  py::object const& right_bound,
                  py::object const& dropout,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& rng_dump,
                  bool const use_deterministic_algorithm,
                  cudnn_frontend::DataType_t const& compute_data_type,
                  std::string const& name,
                  std::optional<PyCallback> fn,
                  std::optional<PyCallback> fn_bprop,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> dSink_token,
                  cudnn_frontend::AttentionImplementation_t const& implementation);

    // return [o, stats, amax_s, amax_o]
    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 4>
    sdpa_fp8(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_q,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_k,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_v,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_s,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale_s,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale_o,
             py::object const& is_inference,
             py::object const& attn_scale,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
             bool const use_alibi_mask,
             bool const use_padding_mask,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_q,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_kv,
             bool const use_causal_mask,
             bool const use_causal_mask_bottom_right,
             py::object const& sliding_window,
             cudnn_frontend::DiagonalAlignment_t const& diagonal_alignment,
             py::object const& left_bound,
             py::object const& right_bound,
             py::object const& dropout,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& rng_dump,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_k_table,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_v_table,
             py::object const& paged_attention_max_seq_len_kv,
             py::object const& max_total_seq_len_q,
             py::object const& max_total_seq_len_kv,
             cudnn_frontend::DataType_t const& compute_data_type,
             std::string const& name,
             std::optional<PyCallback> fn,
             py::object const& generate_stats,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_max,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_sum_exp,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
             bool const unfuse_fma,
             cudnn_frontend::AttentionImplementation_t const& implementation,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_q,
             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_kv,
             bool const stats_use_log2 = false);

    // MXFP8 SDPA forward - uses block-wise scale factors (E8M0 with F8_128x4 reordering)
    // return [o, stats, amax_o]
    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 3>
    sdpa_mxfp8(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_q,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_k,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_v,
               py::object const& attn_scale,
               bool const use_causal_mask,
               bool const use_causal_mask_bottom_right,
               cudnn_frontend::DiagonalAlignment_t const& diagonal_alignment,
               py::object const& left_bound,
               py::object const& right_bound,
               cudnn_frontend::DataType_t const& compute_data_type,
               std::string const& name,
               py::object const& generate_stats,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
               bool const unfuse_fma,
               cudnn_frontend::AttentionImplementation_t const& implementation,
               bool const use_padding_mask,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_q,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_kv,
               py::object const& max_total_seq_len_q,
               py::object const& max_total_seq_len_kv,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_q,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_kv,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_k_table,
               std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_v_table,
               py::object const& paged_attention_max_seq_len_kv);

    // return [dQ, dK, dV, amax_dQ, amax_dK, amax_dV, amax_dP]
    // dSink_token is an optional output set via set_dsink_token() attribute
    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 7>
    sdpa_fp8_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& o,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& stats,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_q,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_k,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_v,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_o,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_dO,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_s,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_dP,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale_s,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale_dQ,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale_dK,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale_dV,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& scale_dP,
                      py::object const& attn_scale,
                      bool const use_padding_mask,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_q,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_kv,
                      bool const use_causal_mask,
                      bool const use_causal_mask_bottom_right,
                      cudnn_frontend::DiagonalAlignment_t const& diagonal_alignment,
                      py::object const& left_bound,
                      py::object const& right_bound,
                      bool const use_deterministic_algorithm,
                      py::object const& dropout,
                      cudnn_frontend::DataType_t const& compute_data_type,
                      std::string const& name,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
                      std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> dSink_token,
                      py::object const& max_total_seq_len_q,
                      py::object const& max_total_seq_len_kv,
                      cudnn_frontend::AttentionImplementation_t const& implementation);

    // MXFP8 SDPA backward - uses block-wise scale factors (E8M0 with F8_128x4 reordering)
    // return [dQ, dK, dV, amax_dQ, amax_dK, amax_dV]
    // dSink_token is an optional output set via set_dsink_token() attribute
    std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 6>
    sdpa_mxfp8_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q_T,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k_T,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& o_f16,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO_f16,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO_T,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& stats,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_q,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_q_T,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_k,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_k_T,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_v,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_dO,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& descale_dO_T,
                        py::object const& attn_scale,
                        bool const use_padding_mask,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_q,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_kv,
                        bool const use_causal_mask,
                        bool const use_causal_mask_bottom_right,
                        cudnn_frontend::DiagonalAlignment_t const& diagonal_alignment,
                        py::object const& left_bound,
                        py::object const& right_bound,
                        bool const use_deterministic_algorithm,
                        py::object const& dropout,
                        cudnn_frontend::DataType_t const& compute_data_type,
                        std::string const& name,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
                        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> dSink_token,
                        py::object const& max_total_seq_len_q,
                        py::object const& max_total_seq_len_kv,
                        cudnn_frontend::AttentionImplementation_t const& implementation);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    moe_grouped_matmul(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& token,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& weight,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& first_token_offset,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& token_index,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& token_ks,
                       cudnn_frontend::MoeGroupedMatmulMode_t const& mode,
                       cudnn_frontend::DataType_t const& compute_data_type,
                       int32_t const& top_k,
                       std::string const& name,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> top_k_scores);

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    moe_grouped_matmul_bwd(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& doutput,
                           std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& token,
                           std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& first_token_offset,
                           cudnn_frontend::DataType_t const& compute_data_type,
                           std::string const& name);

    void
    validate();

    size_t
    key();

    void
    build_operation_graph();

    void
    create_execution_plans(std::vector<cudnn_frontend::HeurMode_t> const&);

    void
    create_execution_plan(int64_t const engine_id, std::unordered_map<KnobType_t, int64_t> const& knobs);

    int64_t
    get_engine_count();

    std::vector<Knob>
    get_knobs_for_engine(int64_t const engine_id);

    void
    build_plans(BuildPlanPolicy_t const);

    void
    build_plan_at_index(int64_t const index);

    void
    check_support();

    void
    build(std::vector<cudnn_frontend::HeurMode_t> const&);

    void
    build();

    int64_t
    get_workspace_size();

    int64_t
    get_workspace_size(std::optional<std::intptr_t>,
                       py::object override_uids    = py::none(),
                       py::object override_shapes  = py::none(),
                       py::object override_strides = py::none());

    void
    populate_cuda_graph(std::intptr_t handle,
                        std::unordered_map<cudnn_frontend::graph::Tensor_attributes::uid_t, int64_t> var_pack,
                        std::intptr_t workspace,
                        std::intptr_t cuda_graph);

    void
    update_cuda_graph(std::intptr_t handle,
                      std::unordered_map<cudnn_frontend::graph::Tensor_attributes::uid_t, int64_t> var_pack,
                      std::intptr_t workspace,
                      std::intptr_t cuda_graph);

    void
    execute(std::unordered_map<int64_t, int64_t> var_pack,
            int64_t workspace,
            std::optional<std::intptr_t>,
            py::object override_uids               = py::none(),
            py::object override_shapes             = py::none(),
            py::object override_strides            = py::none(),
            std::optional<int64_t> workspace_bytes = std::nullopt);

    void
    execute_plan_at_index(std::unordered_map<int64_t, int64_t> var_pack,
                          int64_t workspace,
                          int64_t index,
                          std::optional<std::intptr_t>,
                          py::object override_uids               = py::none(),
                          py::object override_shapes             = py::none(),
                          py::object override_strides            = py::none(),
                          std::optional<int64_t> workspace_bytes = std::nullopt);

    // --- Variant pack template (called automatically by build_plans) ---
    void
    prepare_variant_pack_template();

    py::dict
    get_variant_pack_scalar_defaults();

    std::vector<int64_t>
    get_unrecorded_scalar_uids() const;

    std::vector<int64_t>
    get_variant_pack_uids_sorted() {
        return graph->get_variant_pack_uids_sorted();
    }

    // Observed byte capacity is per call; a bare pointer carries none. Check
    // before graph->execute can initialize FE scratch or launch any kernels.
    void
    check_workspace_capacity(std::intptr_t workspace,
                             std::optional<int64_t> workspace_bytes,
                             cudnnHandle_t exec_handle,
                             int64_t plan_index,
                             const std::vector<int64_t>& override_uids                 = {},
                             const std::vector<std::vector<int64_t>>& override_shapes  = {},
                             const std::vector<std::vector<int64_t>>& override_strides = {});

    // Takes a pointer to a contiguous array of device pointers, ordered as
    // get_variant_pack_uids_sorted() reports — no nanobind container copy and no
    // per-operand uid->pointer hash lookup. ``plan_index`` selects the plan;
    // -1 means the graph's own candidate.
    void
    execute_with_raw_ptrs(std::intptr_t user_ptrs_array,
                          int64_t n_user,
                          std::intptr_t workspace,
                          std::intptr_t exec_handle,
                          int64_t plan_index,
                          std::optional<int64_t> workspace_bytes = std::nullopt);

    void
    execute_ordered_pack(py::handle pack,
                         std::intptr_t workspace,
                         std::intptr_t exec_handle,
                         int64_t plan_index,
                         std::optional<int64_t> workspace_bytes = std::nullopt);

    py::object
    execute_ordered(py::handle schema,
                    py::handle buffers,
                    py::handle tensor_uids,
                    const py::dict& auto_bindings,
                    py::handle workspace,
                    py::handle override_uids,
                    py::handle override_shapes,
                    py::handle override_strides,
                    std::intptr_t exec_handle,
                    int64_t plan_index);

    std::vector<BehaviorNote_t>
    get_behavior_notes();

    std::vector<BehaviorNote_t>
    get_behavior_notes_for_plan_at_index(int64_t const index);

    void
    select_numeric_notes(std::vector<NumericalNote_t> const& notes) {
        graph->select_numeric_notes(notes);
        return;
    }

    void
    select_behavior_notes(std::vector<BehaviorNote_t> const& notes) {
        graph->select_behavior_notes(notes);
        return;
    }

    void
    deselect_engines(std::vector<std::string> const& engine_names) {
        graph->deselect_engines(engine_names);
        return;
    }

    void
    deselect_numeric_notes(std::vector<NumericalNote_t> const& notes) {
        graph->deselect_numeric_notes(notes);
        return;
    }

    void
    deselect_behavior_notes(std::vector<BehaviorNote_t> const& notes) {
        graph->deselect_behavior_notes(notes);
        return;
    }

    void
    deselect_workspace_greater_than(int64_t const workspace) {
        graph->deselect_workspace_greater_than(workspace);
        return;
    }

    std::vector<uint8_t>
    serialize() const;

    void
    deserialize(std::optional<std::intptr_t> handle_,
                py::object const& pyobj,
                bool const enforce_precompiled = false,
                bool const run_warmup          = true);

    void
    deserialize(py::object const& pyobj, bool const enforce_precompiled = false, bool const run_warmup = true);

    int64_t
    get_execution_plan_count() const {
        return graph->get_execution_plan_count();
    }

    int64_t
    get_workspace_size_plan_at_index(int64_t index);

    int64_t
    get_workspace_size_plan_at_index(int64_t index,
                                     std::optional<std::intptr_t>,
                                     py::object override_uids    = py::none(),
                                     py::object override_shapes  = py::none(),
                                     py::object override_strides = py::none());

    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>
    query_tensor_attributes_of_uid(int64_t const uid) const;

    std::string
    get_plan_name_at_index(int64_t index);

    std::pair<int64_t, std::unordered_map<KnobType_t, int64_t>>
    get_engine_and_knobs_at_index(int64_t index);

   private:
    // Internal SDPA implementation - delegates to sdpa() or sdpa_fp8() based on mma_core_mode
    // return SDPA_outputs struct: {O, Stats, RNG_DUMP, Amax_S, Amax_O}
    cudnn_frontend::graph::SDPA_attributes::SDPA_outputs
    sdpa_internal(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
                  py::object const& attn_scale,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& bias,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& block_mask,
                  bool const use_alibi_mask,
                  bool const use_padding_mask,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_q,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& seq_len_kv,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_q,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_kv,
                  cudnn_frontend::DiagonalAlignment_t const& diagonal_alignment,
                  py::object const& left_bound,
                  py::object const& right_bound,
                  py::object const& dropout,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& rng_dump,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_k_table,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& paged_attention_v_table,
                  py::object const& paged_attention_max_seq_len_kv,
                  py::object const& max_total_seq_len_q,
                  py::object const& max_total_seq_len_kv,
                  cudnn_frontend::DataType_t const& compute_data_type,
                  std::string const& name,
                  std::optional<PyCallback> fn,
                  py::object const& generate_stats,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_max,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_sum_exp,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
                  cudnn_frontend::DataType_t const& mma_core_mode = cudnn_frontend::DataType_t::HALF,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_q = nullptr,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_k = nullptr,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_v = nullptr,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_s = nullptr,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> scale_s   = nullptr,
                  std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> scale_o   = nullptr,
                  cudnn_frontend::AttentionImplementation_t const& implementation     = AttentionImplementation_t::AUTO,
                  bool const unfuse_fma                                               = false,
                  bool const stats_use_log2                                           = false);
};

using PyGraphClass = py::class_<PyGraph>;

}  // namespace cudnn_frontend::python_bindings
