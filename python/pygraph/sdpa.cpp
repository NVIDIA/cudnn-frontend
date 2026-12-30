/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include "cudnn_frontend.h"
#include "pygraph.h"

namespace py = nanobind;

namespace cudnn_frontend::python_bindings {

namespace {
void
validate_causal_alignment(bool use_causal_mask, cudnn_frontend::DiagonalAlignment_t diagonal_alignment) {
    if (use_causal_mask && diagonal_alignment == cudnn_frontend::DiagonalAlignment_t::BOTTOM_RIGHT) {
        throw std::runtime_error(
            "use_causal_mask=True requires diagonal_alignment=TOP_LEFT; "
            "use use_causal_mask_bottom_right=True for bottom-right causal masking");
    }
}
}  // namespace

// Internal SDPA implementation - delegates to sdpa() or sdpa_fp8() based on mma_core_mode
cudnn_frontend::graph::SDPA_attributes::SDPA_outputs
PyGraph::sdpa_internal(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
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
                       cudnn_frontend::DataType_t const& mma_core_mode,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_q,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_k,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_v,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_s,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> scale_s,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> scale_o,
                       cudnn_frontend::AttentionImplementation_t const& implementation,
                       bool const unfuse_fma,
                       bool const stats_use_log2) {
    auto attributes = cudnn_frontend::graph::SDPA_attributes()
                          .set_bias(bias)
                          .set_alibi_mask(use_alibi_mask)
                          .set_padding_mask(use_padding_mask)
                          .set_seq_len_q(seq_len_q)
                          .set_seq_len_kv(seq_len_kv)
                          .set_cu_seq_len_q(cu_seq_len_q)
                          .set_cu_seq_len_kv(cu_seq_len_kv)
                          .set_diagonal_alignment(diagonal_alignment)
                          .set_compute_data_type(compute_data_type)
                          ._set_mma_core_mode(mma_core_mode)
                          .set_name(name)
                          .set_implementation(implementation)
                          .set_logit_max(score_max)
                          .set_score_sum_exp(score_sum_exp)
                          .set_unfuse_fma(unfuse_fma)
                          .set_stats_use_log2(stats_use_log2);

    if (block_mask) {
        attributes.set_block_mask(block_mask);
    }

    if (sink_token) {
        attributes.set_sink_token(sink_token);
    }

    // Set generate_stats
    if (!generate_stats.is_none()) {
        if (py::isinstance<py::bool_>(generate_stats)) {
            attributes.set_generate_stats(py::cast<bool>(generate_stats));
        } else {
            throw std::runtime_error("generate_stats must be a bool.");
        }
    } else {
        throw std::runtime_error("generate_stats must be provided.");
    }

    // Paged attention features
    // Note: previously fp16 only, newly enabled for fp8
    if (paged_attention_k_table) {
        attributes.set_paged_attention_k_table(paged_attention_k_table);
    }

    if (paged_attention_v_table) {
        attributes.set_paged_attention_v_table(paged_attention_v_table);
    }

    if (!paged_attention_max_seq_len_kv.is_none()) {
        if (py::isinstance<py::int_>(paged_attention_max_seq_len_kv)) {
            attributes.set_paged_attention_max_seq_len_kv(py::cast<int>(paged_attention_max_seq_len_kv));
        } else {
            throw std::runtime_error("paged_attention_max_seq_len_kv must be an int (or None)");
        }
    }

    if (!max_total_seq_len_q.is_none()) {
        int64_t const max_total_seq_len_q_value = py::cast<int64_t>(max_total_seq_len_q);
        attributes.set_max_total_seq_len_q(max_total_seq_len_q_value);
    }

    if (!max_total_seq_len_kv.is_none()) {
        int64_t const max_total_seq_len_kv_value = py::cast<int64_t>(max_total_seq_len_kv);
        attributes.set_max_total_seq_len_kv(max_total_seq_len_kv_value);
    }

    // Set attn_scale
    if (!attn_scale.is_none()) {
        if (py::isinstance<py::float_>(attn_scale)) {
            auto const attn_scale_value = py::cast<float>(attn_scale);
            attributes.set_attn_scale(attn_scale_value);
        } else {
            auto const attn_scale_tensor =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(attn_scale);
            if (!attn_scale_tensor) {
                throw std::runtime_error("attn_scale must be a cudnn_tensor or float.");
            }
            attributes.set_attn_scale(attn_scale_tensor);
        }
    }

    // Set diagonal masking bounds
    // Note: previously fp16 only, newly enabled for fp8
    if (!left_bound.is_none()) {
        if (py::isinstance<py::int_>(left_bound)) {
            attributes.set_diagonal_band_left_bound(py::cast<int64_t>(left_bound));
        } else {
            throw std::runtime_error("diagonal_band_left_bound must be an int (or None)");
        }
    }

    if (!right_bound.is_none()) {
        if (py::isinstance<py::int_>(right_bound)) {
            attributes.set_diagonal_band_right_bound(py::cast<int64_t>(right_bound));
        } else {
            throw std::runtime_error("diagonal_band_right_bound must be an int (or None)");
        }
    }

    // Set dropout
    if (!dropout.is_none()) {
        py::tuple dropout_tuple = py::cast<py::tuple>(dropout);
        if ((!dropout_tuple) || (dropout_tuple.size() != 3 && dropout_tuple.size() != 2)) {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor, and an offset tensor) or (mask "
                "tensor, scale tensor)");
        }
        if (py::isinstance<py::float_>(dropout_tuple[0])) {
            auto const probability = py::cast<float>(dropout_tuple[0]);
            auto const seed   = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            auto const offset = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[2]);

            if (!seed) {
                throw std::runtime_error("dropout seed must be a cudnn_tensor.");
            }
            if (!offset) {
                throw std::runtime_error("dropout offset must be a cudnn_tensor.");
            }
            attributes.set_dropout(probability, seed, offset);
            if (rng_dump) {
                attributes.set_rng_dump(rng_dump);
            }
        } else {
            auto const mask = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[0]);
            if (!mask) {
                throw std::runtime_error("dropout mask must be a cudnn_tensor.");
            }

            auto const scale = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            if (!scale) {
                throw std::runtime_error("dropout scale must be a cudnn_tensor.");
            }

            attributes.set_dropout(mask, scale);
        }
    }

    // Score modification callback
    // Note: previously fp16 only, newly enabled for fp8
    if (fn.has_value()) {
        attributes.set_score_mod(wrapper_function);
        callback_fn = fn;
    }

    // Check mma_core_mode to decide which Graph method to call
    if (mma_core_mode == cudnn_frontend::DataType_t::FP8_E4M3 ||
        mma_core_mode == cudnn_frontend::DataType_t::FP8_E5M2) {
        attributes.inputs[cudnn_frontend::graph::SDPA_attributes::input_names::Descale_Q] = descale_q;
        attributes.inputs[cudnn_frontend::graph::SDPA_attributes::input_names::Descale_K] = descale_k;
        attributes.inputs[cudnn_frontend::graph::SDPA_attributes::input_names::Descale_V] = descale_v;
        attributes.inputs[cudnn_frontend::graph::SDPA_attributes::input_names::Descale_S] = descale_s;
        attributes.inputs[cudnn_frontend::graph::SDPA_attributes::input_names::Scale_S]   = scale_s;
        attributes.inputs[cudnn_frontend::graph::SDPA_attributes::input_names::Scale_O]   = scale_o;

        auto result_array =
            graph->sdpa_fp8(q, k, v, descale_q, descale_k, descale_v, descale_s, scale_s, scale_o, attributes);

        cudnn_frontend::graph::SDPA_attributes::SDPA_outputs result;
        result.O        = result_array[0];
        result.Stats    = result_array[1];
        result.RNG_DUMP = nullptr;
        result.Amax_S   = result_array[2];
        result.Amax_O   = result_array[3];
        return result;

    } else if (mma_core_mode == cudnn_frontend::DataType_t::HALF) {
        auto result_array = graph->sdpa(q, k, v, attributes);

        cudnn_frontend::graph::SDPA_attributes::SDPA_outputs result;
        result.O        = result_array[0];
        result.Stats    = result_array[1];
        result.RNG_DUMP = nullptr;
        result.Amax_S   = nullptr;
        result.Amax_O   = nullptr;
        return result;
    } else {
        throw std::runtime_error(
            "Unsupported MMA core mode. Supported modes are: DataType_t::HALF (FP16), "
            "DataType_t::FP8_E4M3, or DataType_t::FP8_E5M2.");
    }
}

std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 2>
PyGraph::sdpa(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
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
              cudnn_frontend::AttentionImplementation_t const& implementation,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_max,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> score_sum_exp,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> sink_token,
              bool const unfuse_fma,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_q,
              std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_kv,
              bool const stats_use_log2) {
    validate_causal_alignment(use_causal_mask, diagonal_alignment);

    cudnn_frontend::DataType_t mma_core_mode                            = cudnn_frontend::DataType_t::HALF;
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_q = nullptr;
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_k = nullptr;
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_v = nullptr;
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> descale_s = nullptr;
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> scale_s   = nullptr;
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> scale_o   = nullptr;

    // Handle sliding_window to left_bound mapping for backward compatibility
    py::object actual_left_bound = left_bound;
    if (!sliding_window.is_none() && !left_bound.is_none()) {
        throw std::runtime_error("sliding window and left_bound cannot be set at the same time");
    }
    if (!sliding_window.is_none()) {
        actual_left_bound = sliding_window;
    }

    // Handle is_inference/generate_stats conversion for backward compatibility
    py::object actual_generate_stats = generate_stats;
    if (generate_stats.is_none() == is_inference.is_none()) {
        throw std::runtime_error("Exactly one of {generate_stats, is_inference} must be set (prefer generate_stats).");
    }
    if (!is_inference.is_none()) {
        if (py::isinstance<py::bool_>(is_inference)) {
            actual_generate_stats = py::bool_(!py::cast<bool>(is_inference));
        } else {
            throw std::runtime_error("is_inference must be a bool.");
        }
    }

    // Handle deprecated causal mask conversion for backward compatibility
    cudnn_frontend::DiagonalAlignment_t actual_diagonal_alignment = diagonal_alignment;
    py::object actual_right_bound                                 = right_bound;

    if (use_causal_mask && use_causal_mask_bottom_right) {
        throw std::runtime_error("use_causal_mask and use_causal_mask_bottom_right cannot both be true");
    }

    if (use_causal_mask && !right_bound.is_none()) {
        throw std::runtime_error("use_causal_mask and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask_bottom_right && !right_bound.is_none()) {
        throw std::runtime_error(
            "use_causal_mask_bottom_right and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT;
        actual_right_bound        = py::int_(0);
    }

    if (use_causal_mask_bottom_right) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::BOTTOM_RIGHT;
        actual_right_bound        = py::int_(0);
    }

    auto internal_result = sdpa_internal(q,
                                         k,
                                         v,
                                         attn_scale,
                                         bias,
                                         block_mask,
                                         use_alibi_mask,
                                         use_padding_mask,
                                         seq_len_q,
                                         seq_len_kv,
                                         cu_seq_len_q,
                                         cu_seq_len_kv,
                                         actual_diagonal_alignment,
                                         actual_left_bound,
                                         actual_right_bound,
                                         dropout,
                                         rng_dump,
                                         paged_attention_k_table,
                                         paged_attention_v_table,
                                         paged_attention_max_seq_len_kv,
                                         max_total_seq_len_q,
                                         max_total_seq_len_kv,
                                         compute_data_type,
                                         name,
                                         fn,
                                         actual_generate_stats,
                                         score_max,
                                         score_sum_exp,
                                         sink_token,
                                         mma_core_mode,
                                         descale_q,
                                         descale_k,
                                         descale_v,
                                         descale_s,
                                         scale_s,
                                         scale_o,
                                         implementation,
                                         unfuse_fma,
                                         stats_use_log2);

    // Return {O, Stats} for backward compatibility
    return {internal_result.O, internal_result.Stats};
}

std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 3>
PyGraph::sdpa_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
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
                       py::object const& max_total_seq_len_q,
                       py::object const& max_total_seq_len_kv,
                       bool const use_causal_mask,
                       bool const use_causal_mask_bottom_right,
                       py::object const& sliding_window,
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
                       cudnn_frontend::AttentionImplementation_t const& implementation,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_q,
                       std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& cu_seq_len_kv) {
    validate_causal_alignment(use_causal_mask, diagonal_alignment);

    auto attributes =
        cudnn_frontend::graph::SDPA_backward_attributes()
            .set_bias(bias)
            .set_dbias(dBias)
            .set_alibi_mask(use_alibi_mask)
            .set_padding_mask(use_padding_mask)
            .set_seq_len_q(seq_len_q)
            .set_seq_len_kv(seq_len_kv)
            .set_cu_seq_len_q(cu_seq_len_q)
            .set_cu_seq_len_kv(cu_seq_len_kv)
            .set_diagonal_alignment(
                diagonal_alignment)  // for backwards compatibility, this must be called prior to set_causal_mask_*
            .set_causal_mask(use_causal_mask)
            .set_causal_mask_bottom_right(use_causal_mask_bottom_right)
            .set_deterministic_algorithm(use_deterministic_algorithm)
            .set_compute_data_type(compute_data_type)
            .set_implementation(implementation)
            .set_name(name);

    // Score modification callbacks
    if (fn.has_value()) {
        attributes.set_score_mod(wrapper_function);
        callback_fn = fn;
    }
    if (fn_bprop.has_value()) {
        attributes.set_score_mod_bprop(wrapper_function_bprop);
        callback_fn_bprop = fn_bprop;
    }

    if (sink_token) {
        attributes.set_sink_token(sink_token);
    }
    if (dSink_token) {
        attributes.set_dsink_token(dSink_token);
    }

    py::object cudnn_tensor_type = py::module_::import_("cudnn").attr("tensor");

    if (!attn_scale.is_none()) {
        if (py::isinstance<py::float_>(attn_scale)) {
            auto const attn_scale_value = py::cast<float>(attn_scale);
            attributes.set_attn_scale(attn_scale_value);
        } else {
            auto const attn_scale_tensor =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(attn_scale);
            if (!attn_scale_tensor) {
                throw std::runtime_error("attn_scale must be a cudnn_tensor or float.");
            }
            attributes.set_attn_scale(attn_scale_tensor);
        }
    }

    if (!max_total_seq_len_q.is_none()) {
        int64_t const max_total_seq_len_q_value = py::cast<int64_t>(max_total_seq_len_q);
        attributes.set_max_total_seq_len_q(max_total_seq_len_q_value);
    }

    if (!max_total_seq_len_kv.is_none()) {
        int64_t const max_total_seq_len_kv_value = py::cast<int64_t>(max_total_seq_len_kv);
        attributes.set_max_total_seq_len_kv(max_total_seq_len_kv_value);
    }

    if (!sliding_window.is_none()) {
        if (py::isinstance<py::int_>(sliding_window)) {
            int sliding_window_value = py::cast<int64_t>(sliding_window);
            attributes.set_diagonal_band_left_bound(sliding_window_value);
        } else {
            throw std::runtime_error("sliding window must be an int (or None)");
        }
    }

    if (!left_bound.is_none()) {
        if (py::isinstance<py::int_>(left_bound)) {
            attributes.set_diagonal_band_left_bound(py::cast<int64_t>(left_bound));
        } else {
            throw std::runtime_error("diagonal_band_left_bound must be an int (or None)");
        }
    }

    if (!right_bound.is_none()) {
        if (py::isinstance<py::int_>(right_bound)) {
            attributes.set_diagonal_band_right_bound(py::cast<int64_t>(right_bound));
        } else {
            throw std::runtime_error("diagonal_band_right_bound must be an int (or None)");
        }
    }

    if (!dropout.is_none()) {
        if (!py::isinstance<py::tuple>(dropout)) {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }
        py::tuple dropout_tuple = py::cast<py::tuple>(dropout);
        if (dropout_tuple.size() != 3) {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }

        if (py::isinstance<py::float_>(dropout_tuple[0]) && py::isinstance(dropout_tuple[1], cudnn_tensor_type) &&
            py::isinstance(dropout_tuple[2], cudnn_tensor_type)) {
            auto const probability = py::cast<float>(dropout_tuple[0]);
            auto const seed   = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            auto const offset = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[2]);
            attributes.set_dropout(probability, seed, offset);
            if (rng_dump) {
                attributes.set_rng_dump(rng_dump);
            }
        } else if (py::isinstance(dropout_tuple[0], cudnn_tensor_type) &&
                   py::isinstance(dropout_tuple[1], cudnn_tensor_type) &&
                   py::isinstance(dropout_tuple[2], cudnn_tensor_type)) {
            auto const mask  = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[0]);
            auto const scale = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            auto const scale_inv =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[2]);
            attributes.set_dropout(mask, scale, scale_inv);
        } else {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }
    }

    auto [dQ, dK, dV] = graph->sdpa_backward(q, k, v, o, dO, stats, attributes);
    return {dQ, dK, dV};
}

std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 4>
PyGraph::sdpa_fp8(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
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
                  bool const stats_use_log2) {
    validate_causal_alignment(use_causal_mask, diagonal_alignment);

    cudnn_frontend::DataType_t mma_core_mode                             = cudnn_frontend::DataType_t::FP8_E4M3;
    std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> block_mask = nullptr;

    // Handle sliding_window to left_bound mapping for backward compatibility
    py::object actual_left_bound = left_bound;
    if (!sliding_window.is_none() && !left_bound.is_none()) {
        throw std::runtime_error("sliding window and left_bound cannot be set at the same time");
    }
    if (!sliding_window.is_none()) {
        actual_left_bound = sliding_window;
    }

    // Handle is_inference/generate_stats conversion for backward compatibility
    py::object actual_generate_stats = generate_stats;
    if (generate_stats.is_none() == is_inference.is_none()) {
        throw std::runtime_error("Exactly one of {generate_stats, is_inference} must be set (prefer generate_stats).");
    }
    if (!is_inference.is_none()) {
        if (py::isinstance<py::bool_>(is_inference)) {
            actual_generate_stats = py::bool_(!py::cast<bool>(is_inference));
        } else {
            throw std::runtime_error("is_inference must be a bool.");
        }
    }

    // Handle deprecated causal mask conversion for backward compatibility
    cudnn_frontend::DiagonalAlignment_t actual_diagonal_alignment = diagonal_alignment;
    py::object actual_right_bound                                 = right_bound;

    if (use_causal_mask && use_causal_mask_bottom_right) {
        throw std::runtime_error("use_causal_mask and use_causal_mask_bottom_right cannot both be true");
    }

    if (use_causal_mask && !right_bound.is_none()) {
        throw std::runtime_error("use_causal_mask and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask_bottom_right && !right_bound.is_none()) {
        throw std::runtime_error(
            "use_causal_mask_bottom_right and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT;
        actual_right_bound        = py::int_(0);
    }

    if (use_causal_mask_bottom_right) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::BOTTOM_RIGHT;
        actual_right_bound        = py::int_(0);
    }

    auto internal_result = sdpa_internal(q,
                                         k,
                                         v,
                                         attn_scale,
                                         bias,
                                         block_mask,
                                         use_alibi_mask,
                                         use_padding_mask,
                                         seq_len_q,
                                         seq_len_kv,
                                         cu_seq_len_q,
                                         cu_seq_len_kv,
                                         actual_diagonal_alignment,
                                         actual_left_bound,
                                         actual_right_bound,
                                         dropout,
                                         rng_dump,
                                         paged_attention_k_table,
                                         paged_attention_v_table,
                                         paged_attention_max_seq_len_kv,
                                         max_total_seq_len_q,
                                         max_total_seq_len_kv,
                                         compute_data_type,
                                         name,
                                         fn,
                                         actual_generate_stats,
                                         score_max,
                                         score_sum_exp,
                                         sink_token,
                                         mma_core_mode,
                                         descale_q,
                                         descale_k,
                                         descale_v,
                                         descale_s,
                                         scale_s,
                                         scale_o,
                                         implementation,
                                         unfuse_fma,
                                         stats_use_log2);

    // Return all 4 outputs as array for backward compatibility
    return {internal_result.O, internal_result.Stats, internal_result.Amax_S, internal_result.Amax_O};
}

// MXFP8 SDPA forward - uses block-wise scale factors (E8M0 with F8_128x4 reordering)
std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 3>
PyGraph::sdpa_mxfp8(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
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
                    py::object const& paged_attention_max_seq_len_kv) {
    validate_causal_alignment(use_causal_mask, diagonal_alignment);

    auto attributes =
        cudnn_frontend::graph::SDPA_fp8_attributes().set_name(name).set_compute_data_type(compute_data_type);

    // Padding mask (per-batch valid lengths, or their (B+1,) cu prefix-sum
    // form). Also the length carrier for THD/ragged graphs (ragged offsets
    // are set on the tensors themselves).
    attributes.set_padding_mask(use_padding_mask);
    if (seq_len_q) {
        attributes.set_seq_len_q(seq_len_q);
    }
    if (seq_len_kv) {
        attributes.set_seq_len_kv(seq_len_kv);
    }
    if (cu_seq_len_q) {
        attributes.set_cu_seq_len_q(cu_seq_len_q);
    }
    if (cu_seq_len_kv) {
        attributes.set_cu_seq_len_kv(cu_seq_len_kv);
    }

    if (!max_total_seq_len_q.is_none()) {
        attributes.set_max_total_seq_len_q(py::cast<int64_t>(max_total_seq_len_q));
    }

    if (!max_total_seq_len_kv.is_none()) {
        attributes.set_max_total_seq_len_kv(py::cast<int64_t>(max_total_seq_len_kv));
    }

    if (paged_attention_k_table) {
        attributes.set_paged_attention_k_table(paged_attention_k_table);
    }
    if (paged_attention_v_table) {
        attributes.set_paged_attention_v_table(paged_attention_v_table);
    }
    if (!paged_attention_max_seq_len_kv.is_none()) {
        if (py::isinstance<py::int_>(paged_attention_max_seq_len_kv)) {
            attributes.set_paged_attention_max_seq_len_kv(py::cast<int>(paged_attention_max_seq_len_kv));
        } else {
            throw std::runtime_error("paged_attention_max_seq_len_kv must be an int (or None)");
        }
    }

    // Handle causal mask settings
    cudnn_frontend::DiagonalAlignment_t actual_diagonal_alignment = diagonal_alignment;
    py::object actual_right_bound                                 = right_bound;

    if (use_causal_mask && use_causal_mask_bottom_right) {
        throw std::runtime_error("use_causal_mask and use_causal_mask_bottom_right cannot both be true");
    }

    if (use_causal_mask && !right_bound.is_none()) {
        throw std::runtime_error("use_causal_mask and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask_bottom_right && !right_bound.is_none()) {
        throw std::runtime_error(
            "use_causal_mask_bottom_right and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT;
        actual_right_bound        = py::int_(0);
    }

    if (use_causal_mask_bottom_right) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::BOTTOM_RIGHT;
        actual_right_bound        = py::int_(0);
    }

    attributes.set_diagonal_alignment(actual_diagonal_alignment);

    // Set diagonal masking bounds
    if (!left_bound.is_none()) {
        if (py::isinstance<py::int_>(left_bound)) {
            attributes.set_diagonal_band_left_bound(py::cast<int64_t>(left_bound));
        } else {
            throw std::runtime_error("diagonal_band_left_bound must be an int (or None)");
        }
    }

    if (!actual_right_bound.is_none()) {
        if (py::isinstance<py::int_>(actual_right_bound)) {
            attributes.set_diagonal_band_right_bound(py::cast<int64_t>(actual_right_bound));
        } else {
            throw std::runtime_error("diagonal_band_right_bound must be an int (or None)");
        }
    }

    // Set generate_stats
    if (!generate_stats.is_none()) {
        if (py::isinstance<py::bool_>(generate_stats)) {
            attributes.set_generate_stats(py::cast<bool>(generate_stats));
        } else {
            throw std::runtime_error("generate_stats must be a bool.");
        }
    } else {
        throw std::runtime_error("generate_stats must be provided.");
    }

    // Set attn_scale
    if (!attn_scale.is_none()) {
        if (py::isinstance<py::float_>(attn_scale)) {
            auto const attn_scale_value = py::cast<float>(attn_scale);
            attributes.set_attn_scale(attn_scale_value);
        } else {
            auto const attn_scale_tensor =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(attn_scale);
            if (!attn_scale_tensor) {
                throw std::runtime_error("attn_scale must be a cudnn_tensor or float.");
            }
            attributes.set_attn_scale(attn_scale_tensor);
        }
    }

    // Set sink_token
    if (sink_token) {
        attributes.set_sink_token(sink_token);
    }
    attributes.set_unfuse_fma(unfuse_fma);
    attributes.set_implementation(implementation);

    // Call the MXFP8 6-parameter overload of sdpa_fp8
    // This uses block scale factors (E8M0 + F8_128x4) instead of regular scalar descales
    auto result_array = graph->sdpa_fp8(q, k, v, descale_q, descale_k, descale_v, attributes);

    // Return [O, Stats, Amax_O]
    return {result_array[0], result_array[1], result_array[2]};
}

std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 7>
PyGraph::sdpa_fp8_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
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
                           cudnn_frontend::AttentionImplementation_t const& implementation) {
    validate_causal_alignment(use_causal_mask, diagonal_alignment);

    cudnn_frontend::DiagonalAlignment_t actual_diagonal_alignment = diagonal_alignment;
    py::object actual_right_bound                                 = right_bound;

    if (use_causal_mask && use_causal_mask_bottom_right) {
        throw std::runtime_error("use_causal_mask and use_causal_mask_bottom_right cannot both be true");
    }

    if (use_causal_mask && !right_bound.is_none()) {
        throw std::runtime_error("use_causal_mask and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask_bottom_right && !right_bound.is_none()) {
        throw std::runtime_error(
            "use_causal_mask_bottom_right and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT;
        actual_right_bound        = py::int_(0);
    }

    if (use_causal_mask_bottom_right) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::BOTTOM_RIGHT;
        actual_right_bound        = py::int_(0);
    }

    auto attributes = cudnn_frontend::graph::SDPA_fp8_backward_attributes()
                          .set_padding_mask(use_padding_mask)
                          .set_seq_len_q(seq_len_q)
                          .set_seq_len_kv(seq_len_kv)
                          .set_diagonal_alignment(actual_diagonal_alignment)
                          .set_deterministic_algorithm(use_deterministic_algorithm)
                          .set_implementation(implementation)
                          .set_compute_data_type(compute_data_type)
                          .set_name(name);

    if (!left_bound.is_none()) {
        if (py::isinstance<py::int_>(left_bound)) {
            attributes.set_diagonal_band_left_bound(py::cast<int64_t>(left_bound));
        } else {
            throw std::runtime_error("left_bound must be an int (or None)");
        }
    }

    if (!actual_right_bound.is_none()) {
        if (py::isinstance<py::int_>(actual_right_bound)) {
            attributes.set_diagonal_band_right_bound(py::cast<int64_t>(actual_right_bound));
        } else {
            throw std::runtime_error("right_bound must be an int (or None)");
        }
    }

    if (!attn_scale.is_none()) {
        if (py::isinstance<py::float_>(attn_scale)) {
            auto const attn_scale_value = py::cast<float>(attn_scale);
            attributes.set_attn_scale(attn_scale_value);
        } else {
            auto const attn_scale_tensor =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(attn_scale);
            if (!attn_scale_tensor) {
                throw std::runtime_error("attn_scale must be a cudnn_tensor or float.");
            }
            attributes.set_attn_scale(attn_scale_tensor);
        }
    }

    py::object cudnn_tensor_type = py::module_::import_("cudnn").attr("tensor");

    if (!dropout.is_none()) {
        if (!py::isinstance<py::tuple>(dropout)) {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }
        py::tuple dropout_tuple = py::cast<py::tuple>(dropout);
        if (dropout_tuple.size() != 3) {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }

        if (py::isinstance<py::float_>(dropout_tuple[0]) && py::isinstance(dropout_tuple[1], cudnn_tensor_type) &&
            py::isinstance(dropout_tuple[2], cudnn_tensor_type)) {
            auto const probability = py::cast<float>(dropout_tuple[0]);
            auto const seed   = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            auto const offset = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[2]);
            attributes.set_dropout(probability, seed, offset);
        } else if (py::isinstance(dropout_tuple[0], cudnn_tensor_type) &&
                   py::isinstance(dropout_tuple[1], cudnn_tensor_type) &&
                   py::isinstance(dropout_tuple[2], cudnn_tensor_type)) {
            auto const mask  = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[0]);
            auto const scale = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            auto const scale_inv =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[2]);
            attributes.set_dropout(mask, scale, scale_inv);
        } else {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }
    }

    if (sink_token) {
        attributes.set_sink_token(sink_token);
    }
    if (dSink_token) {
        attributes.set_dsink_token(dSink_token);
    }

    if (!max_total_seq_len_q.is_none()) {
        attributes.set_max_total_seq_len_q(py::cast<int64_t>(max_total_seq_len_q));
    }
    if (!max_total_seq_len_kv.is_none()) {
        attributes.set_max_total_seq_len_kv(py::cast<int64_t>(max_total_seq_len_kv));
    }

    auto [dQ, dK, dV, amax_dQ, amax_dK, amax_dV, amax_dP] = graph->sdpa_fp8_backward(q,
                                                                                     k,
                                                                                     v,
                                                                                     o,
                                                                                     dO,
                                                                                     stats,
                                                                                     descale_q,
                                                                                     descale_k,
                                                                                     descale_v,
                                                                                     descale_o,
                                                                                     descale_dO,
                                                                                     descale_s,
                                                                                     descale_dP,
                                                                                     scale_s,
                                                                                     scale_dQ,
                                                                                     scale_dK,
                                                                                     scale_dV,
                                                                                     scale_dP,
                                                                                     attributes);
    return {dQ, dK, dV, amax_dQ, amax_dK, amax_dV, amax_dP};
}

// MXFP8 SDPA backward - uses block-wise scale factors (E8M0 with F8_128x4 reordering)
std::array<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>, 6>
PyGraph::sdpa_mxfp8_backward(std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& q_T,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& k_T,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& v,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& o_f16,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO_f16,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO,
                             std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>& dO_T,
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
                             cudnn_frontend::AttentionImplementation_t const& implementation) {
    validate_causal_alignment(use_causal_mask, diagonal_alignment);

    cudnn_frontend::DiagonalAlignment_t actual_diagonal_alignment = diagonal_alignment;
    py::object actual_right_bound                                 = right_bound;

    if (use_causal_mask && use_causal_mask_bottom_right) {
        throw std::runtime_error("use_causal_mask and use_causal_mask_bottom_right cannot both be true");
    }

    if (use_causal_mask && !right_bound.is_none()) {
        throw std::runtime_error("use_causal_mask and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask_bottom_right && !right_bound.is_none()) {
        throw std::runtime_error(
            "use_causal_mask_bottom_right and diagonal_band_right_bound cannot be set at the same time");
    }

    if (use_causal_mask) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT;
        actual_right_bound        = py::int_(0);
    }

    if (use_causal_mask_bottom_right) {
        actual_diagonal_alignment = cudnn_frontend::DiagonalAlignment_t::BOTTOM_RIGHT;
        actual_right_bound        = py::int_(0);
    }

    auto attributes = cudnn_frontend::graph::SDPA_fp8_backward_attributes()
                          .set_padding_mask(use_padding_mask)
                          .set_seq_len_q(seq_len_q)
                          .set_seq_len_kv(seq_len_kv)
                          .set_diagonal_alignment(actual_diagonal_alignment)
                          .set_deterministic_algorithm(use_deterministic_algorithm)
                          .set_implementation(implementation)
                          .set_compute_data_type(compute_data_type)
                          .set_name(name);

    if (!left_bound.is_none()) {
        if (py::isinstance<py::int_>(left_bound)) {
            attributes.set_diagonal_band_left_bound(py::cast<int64_t>(left_bound));
        } else {
            throw std::runtime_error("left_bound must be an int (or None)");
        }
    }

    if (!actual_right_bound.is_none()) {
        if (py::isinstance<py::int_>(actual_right_bound)) {
            attributes.set_diagonal_band_right_bound(py::cast<int64_t>(actual_right_bound));
        } else {
            throw std::runtime_error("right_bound must be an int (or None)");
        }
    }

    // Set attn_scale
    if (!attn_scale.is_none()) {
        if (py::isinstance<py::float_>(attn_scale)) {
            auto const attn_scale_value = py::cast<float>(attn_scale);
            attributes.set_attn_scale(attn_scale_value);
        } else {
            auto const attn_scale_tensor =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(attn_scale);
            if (!attn_scale_tensor) {
                throw std::runtime_error("attn_scale must be a cudnn_tensor or float.");
            }
            attributes.set_attn_scale(attn_scale_tensor);
        }
    }

    py::object cudnn_tensor_type = py::module_::import_("cudnn").attr("tensor");

    if (!dropout.is_none()) {
        if (!py::isinstance<py::tuple>(dropout)) {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }
        py::tuple dropout_tuple = py::cast<py::tuple>(dropout);
        if (dropout_tuple.size() != 3) {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }

        if (py::isinstance<py::float_>(dropout_tuple[0]) && py::isinstance(dropout_tuple[1], cudnn_tensor_type) &&
            py::isinstance(dropout_tuple[2], cudnn_tensor_type)) {
            auto const probability = py::cast<float>(dropout_tuple[0]);
            auto const seed   = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            auto const offset = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[2]);
            attributes.set_dropout(probability, seed, offset);
        } else if (py::isinstance(dropout_tuple[0], cudnn_tensor_type) &&
                   py::isinstance(dropout_tuple[1], cudnn_tensor_type) &&
                   py::isinstance(dropout_tuple[2], cudnn_tensor_type)) {
            auto const mask  = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[0]);
            auto const scale = py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[1]);
            auto const scale_inv =
                py::cast<std::shared_ptr<cudnn_frontend::graph::Tensor_attributes>>(dropout_tuple[2]);
            attributes.set_dropout(mask, scale, scale_inv);
        } else {
            throw std::runtime_error(
                "dropout must be a tuple of (float probability, a seed tensor"
                ", and an offset tensor) or (mask tensor, scale tensor, inverse-scale tensor)");
        }
    }

    // Set sink_token and dSink_token
    if (sink_token) {
        attributes.set_sink_token(sink_token);
    }
    if (dSink_token) {
        attributes.set_dsink_token(dSink_token);
    }

    if (!max_total_seq_len_q.is_none()) {
        attributes.set_max_total_seq_len_q(py::cast<int64_t>(max_total_seq_len_q));
    }
    if (!max_total_seq_len_kv.is_none()) {
        attributes.set_max_total_seq_len_kv(py::cast<int64_t>(max_total_seq_len_kv));
    }

    // Call the MXFP8 backward
    // This uses block scale factors (E8M0 + F8_128x4) instead of regular scalar descales
    auto result_array = graph->sdpa_fp8_backward(q,
                                                 q_T,
                                                 k,
                                                 k_T,
                                                 v,
                                                 o_f16,
                                                 dO_f16,
                                                 dO,
                                                 dO_T,
                                                 stats,
                                                 descale_q,
                                                 descale_q_T,
                                                 descale_k,
                                                 descale_k_T,
                                                 descale_v,
                                                 descale_dO,
                                                 descale_dO_T,
                                                 attributes);

    // Return [dQ, dK, dV, amax_dQ, amax_dK, amax_dV]
    return {result_array[0], result_array[1], result_array[2], result_array[3], result_array[4], result_array[5]};
}

void
init_pygraph_sdpa_submodule(PyGraphClass& m) {
    m.def("sdpa",
          &PyGraph::sdpa,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("is_inference")                   = py::none(),
          py::arg("attn_scale")                     = py::none(),
          py::arg("bias")                           = py::none(),
          py::arg("block_mask")                     = py::none(),
          py::arg("use_alibi_mask")                 = false,
          py::arg("use_padding_mask")               = false,
          py::arg("seq_len_q")                      = py::none(),
          py::arg("seq_len_kv")                     = py::none(),
          py::arg("use_causal_mask")                = false,
          py::arg("use_causal_mask_bottom_right")   = false,
          py::arg("sliding_window_length")          = py::none(),
          py::arg("diagonal_alignment")             = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT,
          py::arg("diagonal_band_left_bound")       = py::none(),
          py::arg("diagonal_band_right_bound")      = py::none(),
          py::arg("dropout")                        = py::none(),
          py::arg("rng_dump")                       = py::none(),
          py::arg("paged_attention_k_table")        = py::none(),
          py::arg("paged_attention_v_table")        = py::none(),
          py::arg("paged_attention_max_seq_len_kv") = py::none(),
          py::arg("max_total_seq_len_q")            = py::none(),
          py::arg("max_total_seq_len_kv")           = py::none(),
          py::arg("compute_data_type")              = cudnn_frontend::DataType_t::NOT_SET,
          py::arg("name")                           = "",
          py::arg("score_mod")                      = std::nullopt,
          py::arg("generate_stats")                 = py::none(),
          py::arg("implementation")                 = cudnn_frontend::AttentionImplementation_t::AUTO,
          py::arg("score_max")                      = py::none(),
          py::arg("score_sum_exp")                  = py::none(),
          py::arg("sink_token")                     = py::none(),
          py::arg("unfuse_fma")                     = false,
          py::arg("cu_seq_len_q")                   = py::none(),
          py::arg("cu_seq_len_kv")                  = py::none(),
          py::arg("stats_use_log2")                 = false,
          R"pbdoc(
                Perform scaled dot product attention.

                Args:
                    q (cudnn_tensor): The query data.
                    k (cudnn_tensor): The key data. When page_table_k is provided, 'k' is a container of non-contiguous key data.
                    v (cudnn_tensor): The value data. When page_table_v is provided, 'v' is a container of non-contiguous value data.
                    attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
                    bias (Optional[cudnn_tensor]): The bias data for attention. Default is None.
                    use_alibi_mask (Optional[bool]): Whether to use alibi mask. Default is False.
                    use_padding_mask (Optional[bool]): Whether to use padding mask. Default is False.
                    seq_len_q (Optional[cudnn_tensor]): The sequence length of the query. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    seq_len_kv (Optional[cudnn_tensor]): The sequence length of the key. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    dropout (Optional[Union[Tuple[(probability: float, seed: cudnn_tensor, offset: cudnn_tensor)], Tuple[mask: cudnn_tensor, scale: cudnn_tensor]]]): Whether to do dropout. Default is None.
                    rng_dump (Optional[cudnn_tensor]): Debug tensor to dump the Philox RNG dropout mask. Default is None.
                    paged_attention_k_table (Optional[cudnn_tensor]): The page table to look up offsets into 'k'
                    paged_attention_v_table (Optional[cudnn_tensor]): The page table to look up offsets into 'v'
                    paged_attention_max_seq_len_kv (Optional[integer]): The maximum sequence length for k/v caches when paged attention is active.
                    max_total_seq_len_q (Optional[int]): Packed token total of the ragged Q (and the O/Stats sharing its token axis).
                    Ragged layouts declare (B, H, S_max, D) plus a device ragged-offset tensor, so the packed total is not otherwise
                    expressible; supplying it bounds the token axis exactly instead of inferring it from buffer extents. Ragged only. Default is None.
                    max_total_seq_len_kv (Optional[int]): Packed token total of the ragged K/V. Only valid on a ragged layout. Default is None.
                    compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
                    name (Optional[str]): The name of the operation.
                    generate_stats (Optional[bool]): If true, compute and output softmax stats (useful at training time). Default is None, but one of {generate_stats, is_inference} must be set.
                    implementation (Optional[cudnn.attention_implementation]): Which underlying implementation to use in the cuDNN backend. Default is AUTO (recommended).
                    score_max (Optional[cudnn_tensor]): The max of attention score.
                    score_sum_exp (Optional[cudnn_tensor]): The numerically stable sum of exponents using normalized values wrt max score.
                    sink_token (Optional[cudnn_tensor]): The sink attention token tensor. Shape is (1, h_q, 1, 1), type is float32.
                    unfuse_fma (Optional[bool]): For SM100: use unfused __fmul_rn + __fadd_rn instead of ffma2 in softmax. Default is False.
                    cu_seq_len_q (Optional[cudnn_tensor]): Cumulative sequence length of the query, shape (b+1, 1, 1, 1) or 1-D (b+1,) (promoted automatically), int32 or int64. Mutually exclusive with seq_len_q; pair with a KV-side tensor (seq_len_kv or cu_seq_len_kv) and set use_padding_mask=True. Requires cuDNN 9.24+ and UNIFIED (9.25+ if the two sides use different forms).
                    cu_seq_len_kv (Optional[cudnn_tensor]): Cumulative sequence length of the key, shape (b+1, 1, 1, 1) or 1-D (b+1,) (promoted automatically), int32 or int64. Mutually exclusive with seq_len_kv; pair with a Q-side tensor (seq_len_q or cu_seq_len_q) and set use_padding_mask=True. Requires cuDNN 9.24+ and UNIFIED (9.25+ if the two sides use different forms).
                    stats_use_log2 (Optional[bool]): If true, the returned stats are in base 2 ((max + ln(sum_exp)) * log2(e)) instead of cuDNN's default natural-log convention (max + ln(sum_exp)). Matches flash-attention-style kernels that fold log2(e) into the softmax scale. Only affects stats; score_max and score_sum_exp are unchanged. Requires a FROST engine, or cuDNN 9.27.0+ for the UNIFIED and COMPOSITE implementations. Default is False.
                Preferred masking Args:
                    diagonal_alignment (Optional[cudnn.diagonal_alignment]): One of {"TOP_LEFT", "BOTTOM_RIGHT"}. E.g., causal masking can be performed by setting diagonal_alignment=TOP_LEFT, and diagonal_band_right_bound=0. Default is TOP_LEFT.
                    diagonal_band_left_bound (Optional[int]): An integer >= 1 specifying the offset to the left of the main diagonal to attend to. Default is None, implying +Inf.
                    diagonal_band_right_bound (Optional[int]): An integer >= 0 specifying the offset to the right of the main diagonal to attend to. Default is None, implying +Inf.
                Deprecated masking Args (can cause undetermined behavior when combined with the Preferred masking args):
                    sliding_window_length (Optional[int]): A positive int specifying the left bound sliding window length
                    use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
                    use_causal_mask_bottom_right (Optional[bool]): Whether to use bottom right aligned causal mask. Default is False.
                Other deprecated Args:
                    is_inference (Optional[bool]): If false, compute and output softmax stats. Prefer generate_stats instead (NOTE: generate_stats takes the negation of the argument to is_inference).
                Experimental Args:
                    implementation (Optional[cudnn.attention_implementation]): One of {"AUTO", "COMPOSITE", "UNIFIED"}. Almost all users should use "AUTO" (the default).

                Returns:
                    o (cudnn_tensor): The output data.
                    stats (Optional[cudnn_tensor]): The softmax statistics in case the operation is in a training step.
            )pbdoc");
    m.def("sdpa_backward",
          &PyGraph::sdpa_backward,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("o"),
          py::arg("dO"),
          py::arg("stats"),
          py::arg("attn_scale")                   = py::none(),
          py::arg("bias")                         = py::none(),
          py::arg("dBias")                        = py::none(),
          py::arg("use_alibi_mask")               = false,
          py::arg("use_padding_mask")             = false,
          py::arg("seq_len_q")                    = py::none(),
          py::arg("seq_len_kv")                   = py::none(),
          py::arg("max_total_seq_len_q")          = py::none(),
          py::arg("max_total_seq_len_kv")         = py::none(),
          py::arg("use_causal_mask")              = false,
          py::arg("use_causal_mask_bottom_right") = false,
          py::arg("sliding_window_length")        = py::none(),
          py::arg("diagonal_alignment")           = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT,
          py::arg("diagonal_band_left_bound")     = py::none(),
          py::arg("diagonal_band_right_bound")    = py::none(),
          py::arg("dropout")                      = py::none(),
          py::arg("rng_dump")                     = py::none(),
          py::arg("use_deterministic_algorithm")  = false,
          py::arg("compute_data_type")            = cudnn_frontend::DataType_t::NOT_SET,
          py::arg("name")                         = "",
          py::arg("score_mod")                    = std::nullopt,
          py::arg("score_mod_bprop")              = std::nullopt,
          py::arg("sink_token")                   = py::none(),
          py::arg("dSink_token")                  = py::none(),
          py::arg("implementation")               = cudnn_frontend::AttentionImplementation_t::AUTO,
          py::arg("cu_seq_len_q")                 = py::none(),
          py::arg("cu_seq_len_kv")                = py::none(),
          R"pbdoc(
                Compute the key, query, value gradients of scaled dot product attention.

                Args:
                    q (cudnn_tensor): The query data.
                    k (cudnn_tensor): The key data.
                    v (cudnn_tensor): The value data.
                    o (cudnn_tensor): The output data.
                    dO (cudnn_tensor): The output loss gradient.
                    stats (cudnn_tensor): The softmax statistics from the forward pass.
                    attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
                    bias (Optional[cudnn_tensor]): The bias data for attention. Default is None.
                    dBias (Optional[cudnn_tensor]): The dBias data for attention. Default is None.
                    use_alibi_mask (Optional[bool]): Whether to use alibi mask. Default is False.
                    use_padding_mask (Optional[bool]): Whether to use padding mask. Default is False.
                    seq_len_q (Optional[cudnn_tensor]): The sequence length of the query. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    seq_len_kv (Optional[cudnn_tensor]): The sequence length of the key. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    max_total_seq_len_q (Optional[int]): The maximum number of query sequence tokens for all batches, used for workspace allocation,
                    max_total_seq_len_kv (Optional[int]): The maximum number of key/value sequence tokens for all batches, used for workspace allocation,
                    dropout (Optional[Union[Tuple[(probability: float, seed: cudnn_tensor, offset: cudnn_tensor)], Tuple[mask: cudnn_tensor, scale: cudnn_tensor, scale_inv: cudnn_tensor]]]): Whether to do dropout. Default is None.
                    rng_dump (Optional[cudnn_tensor]): Debug tensor to dump the Philox RNG dropout mask. Default is None.
                    use_deterministic_algorithm (Optional[bool]): Whether to always use deterministic algorithm. Default is False.
                    compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
                    name (Optional[str]): The name of the operation.
                    score_mod (Optional[callable]): An optional callback function for attention score modification during forward recomputation in the backward pass. Default is None.
                    score_mod_bprop (Optional[callable]): An optional callback function for the backward pass of the attention score modification. Default is None.
                    sink_token (Optional[cudnn_tensor]): The sink attention token tensor for backward. Shape is (1, h_q, 1, 1), type is float32.
                    dSink_token (Optional[cudnn_tensor]): The sink attention token gradient tensor. Shape is (1, h_q, 1, 1), type is float32.
                    implementation (Optional[cudnn.attention_implementation]): One of {"AUTO", "COMPOSITE", "UNIFIED"}. Almost all users should use "AUTO" (the default), which picks UNIFIED when the requested features are supported by it and COMPOSITE otherwise.
                    cu_seq_len_q (Optional[cudnn_tensor]): Cumulative sequence length of the query, shape (b+1, 1, 1, 1) or 1-D (b+1,) (promoted automatically), int32 or int64. Mutually exclusive with seq_len_q; pair with a KV-side tensor (seq_len_kv or cu_seq_len_kv) and set use_padding_mask=True. Requires UNIFIED (cuDNN 9.30+).
                    cu_seq_len_kv (Optional[cudnn_tensor]): Cumulative sequence length of the key, shape (b+1, 1, 1, 1) or 1-D (b+1,) (promoted automatically), int32 or int64. Mutually exclusive with seq_len_kv; pair with a Q-side tensor (seq_len_q or cu_seq_len_q) and set use_padding_mask=True. Requires UNIFIED (cuDNN 9.30+).
                Preferred masking Args:
                    diagonal_alignment (Optional[cudnn.diagonal_alignment]): One of {"TOP_LEFT", "BOTTOM_RIGHT"}. E.g., causal masking can be performed by setting diagonal_alignment=TOP_LEFT, and diagonal_band_right_bound=0. Default is TOP_LEFT.
                    diagonal_band_left_bround (Optional[int]): An integer >= 1 specifying the offset to the left of the main diagonal to attend to. Default is None, implying +Inf.
                    diagonal_band_right_bound (Optional[int]): An integer >= 0 specifying the offset to the right of the main diagonal to attend to. Default is None, implying +Inf.
                Deprecated masking Args (can cause undetermined behavior when combined with the Preferred masking args):
                    sliding_window_length (Optional[int]): A positive int specifying the left bound sliding window length
                    use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
                    use_causal_mask_bottom_right (Optional[bool]): Whether to use bottom right aligned causal mask. Default is False.

                Returns:
                    dQ (cudnn_tensor): The query gradient data.
                    dK (cudnn_tensor): The key gradient data.
                    dV (cudnn_tensor): The value gradient data.
            )pbdoc");
    m.def("sdpa_fp8",
          &PyGraph::sdpa_fp8,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("descale_q"),
          py::arg("descale_k"),
          py::arg("descale_v"),
          py::arg("descale_s"),
          py::arg("scale_s"),
          py::arg("scale_o"),
          py::arg("is_inference")                   = py::none(),
          py::arg("attn_scale")                     = py::none(),
          py::arg("bias")                           = py::none(),
          py::arg("use_alibi_mask")                 = false,
          py::arg("use_padding_mask")               = false,
          py::arg("seq_len_q")                      = py::none(),
          py::arg("seq_len_kv")                     = py::none(),
          py::arg("use_causal_mask")                = false,
          py::arg("use_causal_mask_bottom_right")   = false,
          py::arg("sliding_window")                 = py::none(),
          py::arg("diagonal_alignment")             = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT,
          py::arg("left_bound")                     = py::none(),
          py::arg("right_bound")                    = py::none(),
          py::arg("dropout")                        = py::none(),
          py::arg("rng_dump")                       = py::none(),
          py::arg("paged_attention_k_table")        = py::none(),
          py::arg("paged_attention_v_table")        = py::none(),
          py::arg("paged_attention_max_seq_len_kv") = py::none(),
          py::arg("max_total_seq_len_q")            = py::none(),
          py::arg("max_total_seq_len_kv")           = py::none(),
          py::arg("compute_data_type")              = cudnn_frontend::DataType_t::NOT_SET,
          py::arg("name")                           = "",
          py::arg("fn")                             = std::nullopt,
          py::arg("generate_stats")                 = py::none(),
          py::arg("score_max")                      = py::none(),
          py::arg("score_sum_exp")                  = py::none(),
          py::arg("sink_token")                     = py::none(),
          py::arg("unfuse_fma")                     = false,
          py::arg("implementation")                 = cudnn_frontend::AttentionImplementation_t::AUTO,
          py::arg("cu_seq_len_q")                   = py::none(),
          py::arg("cu_seq_len_kv")                  = py::none(),
          py::arg("stats_use_log2")                 = false,
          R"pbdoc(
                Perform scaled dot product attention with fp8 datatype inputs and outputs.

                Args:
                    q (cudnn_tensor): The query data.
                    k (cudnn_tensor): The key data. When paged_attention_k_table is provided, 'k' is a container of non-contiguous key data.
                    v (cudnn_tensor): The value data. When paged_attention_v_table is provided, 'v' is a container of non-contiguous value data.
                    descale_q (cudnn_tensor): Descale factor for query.
                    descale_k (cudnn_tensor): Descale factor for key.
                    descale_v (cudnn_tensor): Descale factor for value.
                    descale_s (cudnn_tensor): Descale factor for S tensor.
                    scale_s (cudnn_tensor): Scale factor for S tensor.
                    scale_o (cudnn_tensor): Scale factor for output.
                    attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
                    bias (Optional[cudnn_tensor]): The bias data for attention. Default is None.
                    use_alibi_mask (Optional[bool]): Whether to use alibi mask. Default is False.
                    use_padding_mask (Optional[bool]): Whether to use padding mask. Default is False.
                    seq_len_q (Optional[cudnn_tensor]): The sequence length of the query. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    seq_len_kv (Optional[cudnn_tensor]): The sequence length of the key. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    dropout (Optional[Union[Tuple[(probability: float, seed: cudnn_tensor, offset: cudnn_tensor)], Tuple[mask: cudnn_tensor, scale: cudnn_tensor]]]): Whether to do dropout. Default is None.
                    rng_dump (Optional[cudnn_tensor]): Debug tensor to dump the Philox RNG dropout mask. Default is None.
                    paged_attention_k_table (Optional[cudnn_tensor]): The page table to look up offsets into 'k'. Default is None.
                    paged_attention_v_table (Optional[cudnn_tensor]): The page table to look up offsets into 'v'. Default is None.
                    paged_attention_max_seq_len_kv (Optional[int]): The maximum sequence length for k/v caches when paged attention is active. Default is None.
                    max_total_seq_len_q (Optional[int]): Packed token total of the ragged Q. Ragged layouts declare (B, H, S_max, D) plus a
                    device ragged-offset tensor, so the packed total is not otherwise expressible; supplying it bounds the token axis exactly
                    instead of inferring it from buffer extents. Ragged only. Default is None.
                    max_total_seq_len_kv (Optional[int]): Packed token total of the ragged K/V. Ragged only. Default is None.
                    compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
                    name (Optional[str]): The name of the operation.
                    fn (Optional[callable]): An optional callback function for attention score modification. Default is None.
                    generate_stats (Optional[bool]): If true, compute and output softmax stats (useful at training time). Default is None, but one of {generate_stats, is_inference} must be set.
                    score_max (Optional[cudnn_tensor]): The max of attention score.
                    score_sum_exp (Optional[cudnn_tensor]): The numerically stable sum of exponents using normalized values wrt max score.
                    sink_token (Optional[cudnn_tensor]): Sink token bias for streaming attention. Default is None.
                    unfuse_fma (Optional[bool]): For SM100: use unfused __fmul_rn + __fadd_rn instead of ffma2 in softmax. Default is False.
                    implementation (Optional[cudnn.attention_implementation]): Which underlying implementation to use in the cuDNN backend. Default is AUTO (recommended).
                    cu_seq_len_q (Optional[cudnn_tensor]): Cumulative sequence length of the query, shape (b+1, 1, 1, 1) or 1-D (b+1,) (promoted automatically), int32 or int64. Mutually exclusive with seq_len_q; pair with a KV-side tensor (seq_len_kv or cu_seq_len_kv) and set use_padding_mask=True. The two sides may use different forms. Requires cuDNN 9.25+ and UNIFIED.
                    cu_seq_len_kv (Optional[cudnn_tensor]): Cumulative sequence length of the key, shape (b+1, 1, 1, 1) or 1-D (b+1,) (promoted automatically), int32 or int64. Mutually exclusive with seq_len_kv; pair with a Q-side tensor (seq_len_q or cu_seq_len_q) and set use_padding_mask=True. The two sides may use different forms. Requires cuDNN 9.25+ and UNIFIED.
                    stats_use_log2 (Optional[bool]): Return Stats as natural-log LSE multiplied by log2(e). Only Stats changes; SDPA backward expects natural-log Stats. Requires a FROST engine, or cuDNN 9.27.0+ (UNIFIED and COMPOSITE). Default is False.
                Preferred masking Args:
                    diagonal_alignment (Optional[cudnn.diagonal_alignment]): One of {"TOP_LEFT", "BOTTOM_RIGHT"}. E.g., causal masking can be performed by setting diagonal_alignment=TOP_LEFT, and right_bound=0. Default is TOP_LEFT.
                    left_bound (Optional[int]): An integer >= 1 specifying the offset to the left of the main diagonal to attend to. Default is None, implying +Inf.
                    right_bound (Optional[int]): An integer >= 0 specifying the offset to the right of the main diagonal to attend to. Default is None, implying +Inf.
                Deprecated masking Args (can cause undetermined behavior when combined with the Preferred masking args):
                    sliding_window (Optional[int]): A positive int specifying the left bound sliding window length. Default is None.
                    use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
                    use_causal_mask_bottom_right (Optional[bool]): Whether to use bottom right aligned causal mask. Default is False.
                Deprecated Args:
                    is_inference (Optional[bool]): If false, compute and output softmax stats. Prefer generate_stats instead (NOTE: generate_stats takes the negation of the argument to is_inference).

                Returns:
                    o (cudnn_tensor): The output data.
                    stats (Optional[cudnn_tensor]): The softmax statistics in case the operation is in a training step.
                    amax_s (cudnn_tensor): Deprecated; leave it virtual and set scale_s from the bounds in docs/operations/Attention.md, "Amax S" (448 for E4M3 without dropout). Declaring it as an output restricts the graph to backend engines.
                    amax_o (cudnn_tensor): The absolute maximum of output tensor.
            )pbdoc");
    m.def("sdpa_mxfp8",
          &PyGraph::sdpa_mxfp8,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("descale_q"),
          py::arg("descale_k"),
          py::arg("descale_v"),
          py::arg("attn_scale")                   = py::none(),
          py::arg("use_causal_mask")              = false,
          py::arg("use_causal_mask_bottom_right") = false,
          py::arg("diagonal_alignment")           = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT,
          py::arg("diagonal_band_left_bound")     = py::none(),
          py::arg("diagonal_band_right_bound")    = py::none(),
          py::arg("compute_data_type")            = cudnn_frontend::DataType_t::NOT_SET,
          py::arg("name")                         = "",
          py::arg("generate_stats"),
          py::arg("sink_token")                     = py::none(),
          py::arg("unfuse_fma")                     = false,
          py::arg("implementation")                 = cudnn_frontend::AttentionImplementation_t::AUTO,
          py::arg("use_padding_mask")               = false,
          py::arg("seq_len_q")                      = py::none(),
          py::arg("seq_len_kv")                     = py::none(),
          py::arg("max_total_seq_len_q")            = py::none(),
          py::arg("max_total_seq_len_kv")           = py::none(),
          py::arg("cu_seq_len_q")                   = py::none(),
          py::arg("cu_seq_len_kv")                  = py::none(),
          py::arg("paged_attention_k_table")        = py::none(),
          py::arg("paged_attention_v_table")        = py::none(),
          py::arg("paged_attention_max_seq_len_kv") = py::none(),
          R"pbdoc(
                Perform MXFP8 (Microscaling FP8) scaled dot product attention.

                MXFP8 uses block-wise scale factors with E8M0 data type and F8_128x4 reordering.
                This is different from regular FP8 which uses scalar descale factors.

                Requirements:
                - cuDNN 9.21.0 or later
                - Blackwell GPU architecture or newer
                - Scale factor tensors must have:
                  - Data type: FP8_E8M0
                  - Reordering type: F8_128x4
                  - descale_q/descale_k: d dimension scaled (block size 32), stride[3]=1
                  - descale_v: s dimension scaled (block size 32), stride[2]=1

                Args:
                    q (cudnn_tensor): The query data (FP8_E4M3), shape [B, H, S_q, D].
                    k (cudnn_tensor): The key data (FP8_E4M3), shape [B, H, S_kv, D].
                    v (cudnn_tensor): The value data (FP8_E4M3), shape [B, H, S_kv, D].
                    descale_q (cudnn_tensor): Block scale factor for Q (E8M0, F8_128x4).
                        Shape [B, H, S_q_padded, D_scale] where D_scale = ceil(D/32), padded to multiple of 4.
                        Must have d_scale dimension contiguous (stride[3]=1).
                    descale_k (cudnn_tensor): Block scale factor for K (E8M0, F8_128x4).
                        Shape [B, H, S_kv_padded, D_scale] where S_kv_padded is multiple of 128.
                        Must have d_scale dimension contiguous (stride[3]=1).
                    descale_v (cudnn_tensor): Block scale factor for V (E8M0, F8_128x4).
                        Shape [B, H, S_scale, D_padded] where S_scale = ceil(S_kv/32), padded to multiple of 4.
                        Must have s_scale dimension contiguous (stride[2]=1).
                    attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
                    use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
                    use_causal_mask_bottom_right (Optional[bool]): Whether to use bottom right aligned causal mask. Default is False.
                    diagonal_alignment (Optional[cudnn.diagonal_alignment]): One of {"TOP_LEFT", "BOTTOM_RIGHT"}. Default is TOP_LEFT.
                    diagonal_band_left_bound (Optional[int]): Offset to the left of main diagonal to attend to. Default is None (+Inf).
                    diagonal_band_right_bound (Optional[int]): Offset to the right of main diagonal to attend to. Default is None (+Inf).
                    compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
                    name (Optional[str]): The name of the operation.
                    generate_stats (bool): If true, compute and output softmax stats (required for training).
                    sink_token (Optional[cudnn_tensor]): Sink token bias for streaming attention. Shape is (1, h_q, 1, 1), type is float32. Default is None.
                    unfuse_fma (Optional[bool]): For SM100: use unfused __fmul_rn + __fadd_rn instead of ffma2 in softmax. Default is False.
                    implementation (Optional[cudnn.attention_implementation]): Which underlying implementation to use in the cuDNN backend. Default is AUTO (recommended).
                    use_padding_mask (Optional[bool]): Whether per-batch valid lengths mask the attention. Default is False.
                    seq_len_q (Optional[cudnn_tensor]): The per-batch valid sequence lengths of Q (int32, shape (B, 1, 1, 1)). Required with use_padding_mask and for THD/ragged inputs. Default is None.
                    seq_len_kv (Optional[cudnn_tensor]): The per-batch valid sequence lengths of K/V (int32, shape (B, 1, 1, 1)). Required with use_padding_mask and for THD/ragged inputs. Default is None.
                    cu_seq_len_q (Optional[cudnn_tensor]): Cumulative sequence length of Q, shape (B+1, 1, 1, 1), int32. Mutually exclusive with seq_len_q; pair with a KV-side length tensor and set use_padding_mask=True. Requires cuDNN 9.24 or above. Default is None.
                    cu_seq_len_kv (Optional[cudnn_tensor]): Cumulative sequence length of K/V, shape (B+1, 1, 1, 1), int32. Mutually exclusive with seq_len_kv; pair with a Q-side length tensor and set use_padding_mask=True. Requires cuDNN 9.24 or above. Default is None.
                    paged_attention_k_table (Optional[cudnn_tensor]): The page table to look up offsets into 'k' (then a [num_pages, H_kv, page_size, D] page pool; descale_k is the matching [num_pages, H_kv, page_size, D_scale] pool; page_size a multiple of 128, whole F8_128x4 scale atom sets per page). Default is None.
                    paged_attention_v_table (Optional[cudnn_tensor]): The page table to look up offsets into 'v' (descale_v is the matching [num_pages, H_kv, page_size/32, D_padded] pool; for D > 128 the D/128 planes of one page's 128-row tile sit a whole plane of num_pages * H_kv * page_size/128 atoms apart, plane-major across the pool). The pools are served by the FROST MXFP8 engines on the SM100 line and, for d128 / d256 with dense queries, on cc 10.7. Default is None.
                    paged_attention_max_seq_len_kv (Optional[int]): The maximum sequence length for k/v caches when paged attention is active. Default is None.

                Returns:
                    o (cudnn_tensor): The output data.
                    stats (Optional[cudnn_tensor]): The softmax statistics if generate_stats is True.
                    amax_o (cudnn_tensor): The absolute maximum of output tensor.
            )pbdoc");
    m.def("sdpa_fp8_backward",
          &PyGraph::sdpa_fp8_backward,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("o"),
          py::arg("dO"),
          py::arg("stats"),
          py::arg("descale_q"),
          py::arg("descale_k"),
          py::arg("descale_v"),
          py::arg("descale_o"),
          py::arg("descale_dO"),
          py::arg("descale_s"),
          py::arg("descale_dP"),
          py::arg("scale_s"),
          py::arg("scale_dQ"),
          py::arg("scale_dK"),
          py::arg("scale_dV"),
          py::arg("scale_dP"),
          py::arg("attn_scale")                   = py::none(),
          py::arg("use_padding_mask")             = false,
          py::arg("seq_len_q")                    = py::none(),
          py::arg("seq_len_kv")                   = py::none(),
          py::arg("use_causal_mask")              = false,
          py::arg("use_causal_mask_bottom_right") = false,
          py::arg("diagonal_alignment")           = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT,
          py::arg("left_bound")                   = py::none(),
          py::arg("right_bound")                  = py::none(),
          py::arg("use_deterministic_algorithm")  = false,
          py::arg("dropout")                      = py::none(),
          py::arg("compute_data_type")            = cudnn_frontend::DataType_t::NOT_SET,
          py::arg("name")                         = "",
          py::arg("sink_token")                   = py::none(),
          py::arg("dSink_token")                  = py::none(),
          py::arg("max_total_seq_len_q")          = py::none(),
          py::arg("max_total_seq_len_kv")         = py::none(),
          py::arg("implementation")               = cudnn_frontend::AttentionImplementation_t::AUTO,
          R"pbdoc(
                Compute the key, query, value gradients of scaled dot product attention with fp8 datatype inputs and outputs.

                Args:
                    q (cudnn_tensor): The query data.
                    k (cudnn_tensor): The key data.
                    v (cudnn_tensor): The value data.
                    o (cudnn_tensor): The output data.
                    dO (cudnn_tensor): The output gradient data.
                    stats (cudnn_tensor): The softmax statistics in case the operation is in a training step.
                    descale_q (cudnn_tensor): Descale factor for query.
                    descale_k (cudnn_tensor): Descale factor for key.
                    descale_v (cudnn_tensor): Descale factor for value.
                    descale_o (cudnn_tensor): Descale factor for output.
                    descale_dO (cudnn_tensor): Descale factor for output gradient.
                    descale_s (cudnn_tensor): Descale factor for S tensor.
                    descale_dP (cudnn_tensor): Descale factor for P gradient tensor.
                    scale_s (cudnn_tensor): Scale factor for S tensor.
                    scale_dQ (cudnn_tensor): Scale factor for query gradient.
                    scale_dK (cudnn_tensor): Scale factor for key gradient.
                    scale_dV (cudnn_tensor): Scale factor for value gradient.
                    scale_dP (cudnn_tensor): Scale factor for dP gradient.
                    attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
                    use_padding_mask (bool): Whether it is an inference step or training step.
                    seq_len_q (Optional[cudnn_tensor]): The sequence length of the query. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    seq_len_kv (Optional[cudnn_tensor]): The sequence length of the key. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                    use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
                    use_causal_mask_bottom_right (Optional[bool]): Whether to use bottom right aligned causal mask. Default is False.
                    diagonal_alignment (Optional[cudnn.diagonal_alignment]): One of {"TOP_LEFT", "BOTTOM_RIGHT"}. Default is TOP_LEFT.
                    left_bound (Optional[int]): Offset to the left of the main diagonal to attend to. Default is None (+Inf).
                    right_bound (Optional[int]): Offset to the right of the main diagonal to attend to. Default is None (+Inf).
                    use_deterministic_algorithm (Optional[bool]): Whether to always use deterministic algorithm. Default is False.
                    dropout (Optional[Union[Tuple[(probability: float, seed: cudnn_tensor, offset: cudnn_tensor)], Tuple[mask: cudnn_tensor, scale: cudnn_tensor, scale_inv: cudnn_tensor]]]): Whether to do dropout. Default is None.
                    compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
                    name (Optional[str]): The name of the operation.
                    sink_token (Optional[cudnn_tensor]): Sink token bias for streaming attention. Default is None.
                    dSink_token (Optional[cudnn_tensor]): Output tensor for sink token gradient. Default is None.
                    max_total_seq_len_q (Optional[int]): Packed token total of the ragged Q (and the O / dO / Stats / dQ sharing its token axis). Only valid on a ragged layout. Default is None.
                    max_total_seq_len_kv (Optional[int]): Packed token total of the ragged K/V (and dK / dV). Only valid on a ragged layout. Default is None.
                    implementation (Optional[cudnn.attention_implementation]): AUTO (the default) and COMPOSITE lower through the composite FP8 backward; UNIFIED lowers to one cuDNN SDPA backward operation (the unified backward engine, cuDNN 9.30.0 or newer).

                Returns:
                    dQ (cudnn_tensor): The query gradient data.
                    dK (cudnn_tensor): The key gradient data.
                    dV (cudnn_tensor): The value gradient data.
                    amax_dQ (cudnn_tensor): The absolute maximum of query gradient tensor.
                    amax_dK (cudnn_tensor): The absolute maximum of key gradient tensor.
                    amax_dV (cudnn_tensor): The absolute maximum of value gradient tensor.
                    amax_dP (cudnn_tensor): The absolute maximum of dP tensor.
                    dSink_token (Optional[cudnn_tensor]): The sink token gradient if sink_token was provided.
            )pbdoc");
    m.def("sdpa_mxfp8_backward",
          &PyGraph::sdpa_mxfp8_backward,
          py::arg("q"),
          py::arg("q_T"),
          py::arg("k"),
          py::arg("k_T"),
          py::arg("v"),
          py::arg("o_f16"),
          py::arg("dO_f16"),
          py::arg("dO"),
          py::arg("dO_T"),
          py::arg("stats"),
          py::arg("descale_q"),
          py::arg("descale_q_T"),
          py::arg("descale_k"),
          py::arg("descale_k_T"),
          py::arg("descale_v"),
          py::arg("descale_dO"),
          py::arg("descale_dO_T"),
          py::arg("attn_scale")                   = py::none(),
          py::arg("use_padding_mask")             = false,
          py::arg("seq_len_q")                    = py::none(),
          py::arg("seq_len_kv")                   = py::none(),
          py::arg("use_causal_mask")              = false,
          py::arg("use_causal_mask_bottom_right") = false,
          py::arg("diagonal_alignment")           = cudnn_frontend::DiagonalAlignment_t::TOP_LEFT,
          py::arg("left_bound")                   = py::none(),
          py::arg("right_bound")                  = py::none(),
          py::arg("use_deterministic_algorithm")  = false,
          py::arg("dropout")                      = py::none(),
          py::arg("compute_data_type")            = cudnn_frontend::DataType_t::NOT_SET,
          py::arg("name")                         = "",
          py::arg("sink_token")                   = py::none(),
          py::arg("dSink_token")                  = py::none(),
          py::arg("max_total_seq_len_q")          = py::none(),
          py::arg("max_total_seq_len_kv")         = py::none(),
          py::arg("implementation")               = cudnn_frontend::AttentionImplementation_t::AUTO,
          R"pbdoc(
                      Compute the key, query, value gradients of scaled dot product attention with mxfp8 (Microscaling FP8) datatype inputs and outputs.

                      Args:
                          Every FP8 operand is [b, h, s, d] in its natural layout (none is transposed); the
                          rowwise copies (q, k, v, dO) carry one E8M0 scale per 32 elements along d, the
                          columnwise copies (q_T, k_T, dO_T) one per 32 tokens along s.

                          q (cudnn_tensor): The query data, quantized along d.
                          q_T (cudnn_tensor): The query data, quantized along s.
                          k (cudnn_tensor): The key data, quantized along d.
                          k_T (cudnn_tensor): The key data, quantized along s.
                          v (cudnn_tensor): The value data, quantized along d (dP = dO V^T contracts over d). This is
                              not the forward's V, which is quantized along s.
                          o_f16 (cudnn_tensor): The output data (FP16).
                          dO_f16 (cudnn_tensor): The output gradient data (FP16).
                          dO (cudnn_tensor): The output gradient data, quantized along d.
                          dO_T (cudnn_tensor): The output gradient data, quantized along s.
                          stats (cudnn_tensor): The softmax statistics in case the operation is in a training step.
                          descale_q (cudnn_tensor): E8M0 scales of q, F8_128x4, [b, h_q, round_up(s_q, 128), round_up(ceil(d_qk / 32), 4)].
                          descale_q_T (cudnn_tensor): E8M0 scales of q_T, F8_128x4, [b, h_q, round_up(ceil(s_q / 32), 4), round_up(d_qk, 128)].
                          descale_k (cudnn_tensor): E8M0 scales of k, F8_128x4, [b, h_k, round_up(s_kv, 128), round_up(ceil(d_qk / 32), 4)].
                          descale_k_T (cudnn_tensor): E8M0 scales of k_T, F8_128x4, [b, h_k, round_up(ceil(s_kv / 32), 4), round_up(d_qk, 128)].
                          descale_v (cudnn_tensor): E8M0 scales of v, F8_128x4, [b, h_v, round_up(s_kv, 128), round_up(ceil(d_v / 32), 4)]
                              (rowwise; the forward's columnwise V scale is refused).
                          descale_dO (cudnn_tensor): E8M0 scales of dO, F8_128x4, [b, h_q, round_up(s_q, 128), round_up(ceil(d_v / 32), 4)].
                          descale_dO_T (cudnn_tensor): E8M0 scales of dO_T, F8_128x4, [b, h_q, round_up(ceil(s_q / 32), 4), round_up(d_v, 128)].
                          attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
                          use_padding_mask (bool): Whether it is an inference step or training step.
                          seq_len_q (Optional[cudnn_tensor]): The sequence length of the query. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                          seq_len_kv (Optional[cudnn_tensor]): The sequence length of the key. Accepts shape (b, 1, 1, 1) or 1-D (b,) (promoted automatically).
                          use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
                          use_causal_mask_bottom_right (Optional[bool]): Whether to use bottom right aligned causal mask. Default is False.
                          diagonal_alignment (Optional[cudnn.diagonal_alignment]): Alignment of the diagonal band. Default is TOP_LEFT.
                          left_bound (Optional[int]): Left bound for sliding window attention. Default is None (no left bound).
                          right_bound (Optional[int]): Right bound for sliding window attention. Default is None (no right bound).
                          use_deterministic_algorithm (Optional[bool]): Whether to always use deterministic algorithm. Default is False.
                          dropout (Optional[Union[Tuple[(probability: float, seed: cudnn_tensor, offset: cudnn_tensor)], Tuple[mask: cudnn_tensor, scale: cudnn_tensor, scale_inv: cudnn_tensor]]]): Whether to do dropout. Default is None.
                          compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
                          name (Optional[str]): The name of the operation.
                          sink_token (Optional[cudnn_tensor]): Sink token bias for streaming attention. Shape is (1, h_q, 1, 1), type is float32. Default is None.
                          dSink_token (Optional[cudnn_tensor]): Output tensor for sink token gradient. Shape is (1, h_q, 1, 1), type is float32. Default is None.
                          max_total_seq_len_q (Optional[int]): Packed token total of the ragged Q (and the O / dO / Stats / dQ sharing its token axis). Only valid on a ragged layout. Default is None.
                          max_total_seq_len_kv (Optional[int]): Packed token total of the ragged K/V (and dK / dV). Only valid on a ragged layout. Default is None.
                    implementation (Optional[cudnn.attention_implementation]): AUTO (the default) and COMPOSITE lower through the composite FP8 backward; UNIFIED lowers to one cuDNN SDPA backward operation (the unified backward engine, cuDNN 9.30.0 or newer).

                      Returns:
                          dQ (cudnn_tensor): The query gradient data.
                          dK (cudnn_tensor): The key gradient data.
                          dV (cudnn_tensor): The value gradient data.
                          amax_dQ (cudnn_tensor): The absolute maximum of query gradient tensor.
                          amax_dK (cudnn_tensor): The absolute maximum of key gradient tensor.
                          amax_dV (cudnn_tensor): The absolute maximum of value gradient tensor.
                  )pbdoc");
    m.attr("scaled_dot_product_flash_attention")          = m.attr("sdpa");
    m.attr("scaled_dot_product_flash_attention_backward") = m.attr("sdpa_backward");
}

}  // namespace cudnn_frontend::python_bindings
