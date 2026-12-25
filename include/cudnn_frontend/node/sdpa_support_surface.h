/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <unordered_set>

#include "../../cudnn_frontend_Heuristics.h"
#include "../../cudnn_frontend_Logging.h"
#include "../graph_helpers.h"
#include "../node_interface.h"

namespace cudnn_frontend::graph {

// Native SDPA kernels move Q/K/V/O with 16-byte vector loads and TMA, and the backend does not check the
// caller's strides or pointers against the declared alignment: SM90/SM100 return wrong output, SM80/SM89
// fault on a misaligned address (#1571). The frontend enforces the alignment it declares.
inline error_t
validate_sdpa_operand_stride_alignment(std::shared_ptr<Tensor_attributes> const& tensor, std::string const& name) {
    if (tensor == nullptr) {
        return {error_code_t::OK, ""};
    }
    auto const element_bytes = static_cast<int64_t>(detail::get_data_type_size(tensor->get_data_type()));
    auto const alignment     = tensor->get_alignment();
    if (element_bytes == 0 || alignment <= 1) {
        return {error_code_t::OK, ""};
    }
    auto const& stride = tensor->get_stride();
    auto const i       = misaligned_stride_dimension(
        tensor->get_dim(), stride, element_bytes, alignment, tensor->get_ragged_offset() != nullptr);
    RETURN_CUDNN_FRONTEND_ERROR_IF(i >= 0,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   name + ": stride " + std::to_string(stride[i]) + " of dimension " +
                                       std::to_string(i) + " times element size " + std::to_string(element_bytes) +
                                       " bytes is not a multiple of the tensor's " + std::to_string(alignment) +
                                       "-byte alignment");
    return {error_code_t::OK, ""};
}

inline void
add_sdpa_aligned_operand(std::shared_ptr<Tensor_attributes> const& tensor, AlignedOperands& aligned_operands) {
    if (tensor && !tensor->get_is_virtual() && tensor->get_alignment() > 1) {
        aligned_operands[tensor->get_uid()] = {
            tensor->get_alignment(), static_cast<int64_t>(detail::get_data_type_size(tensor->get_data_type()))};
    }
}

inline error_t
SDPA_attributes::validate_sdpa_support_surface(const detail::Context& context,
                                               int64_t s_kv,
                                               bool is_paged_k,
                                               bool is_paged_v) const {
    // Extract dimensions from tensors
    int64_t s_q = inputs.at(SDPA_attributes::input_names::Q)->get_dim()[2];
    // s_kv is passed in from the caller
    int64_t h_q  = inputs.at(SDPA_attributes::input_names::Q)->get_dim()[1];
    int64_t h_k  = inputs.at(SDPA_attributes::input_names::K)->get_dim()[1];
    int64_t h_v  = inputs.at(SDPA_attributes::input_names::V)->get_dim()[1];
    int64_t d_qk = inputs.at(SDPA_attributes::input_names::Q)->get_dim()[3];
    int64_t d_v  = inputs.at(SDPA_attributes::input_names::V)->get_dim()[3];

    bool const is_ragged = inputs.at(SDPA_attributes::input_names::Q)->get_ragged_offset() ||
                           inputs.at(SDPA_attributes::input_names::K)->get_ragged_offset() ||
                           inputs.at(SDPA_attributes::input_names::V)->get_ragged_offset() ||
                           outputs.at(SDPA_attributes::output_names::O)->get_ragged_offset();

    auto const& output_tensor    = outputs.at(SDPA_attributes::output_names::O);
    auto const& output_data_type = output_tensor->get_data_type();

    auto const& bias_mask = inputs.find(SDPA_attributes::input_names::Bias);
    bool const is_bias    = (bias_mask != inputs.end() && bias_mask->second != nullptr);

    auto const& dropout_mask     = inputs.find(SDPA_attributes::input_names::Dropout_mask);
    bool const is_dropout_custom = (dropout_mask != inputs.end()) && (dropout_mask->second != nullptr);
    bool const is_dropout        = dropout_probability.has_value() || is_dropout_custom;

    bool const is_paged = is_paged_k || is_paged_v;

    auto const& rng_tensor = outputs.find(SDPA_attributes::output_names::RNG_DUMP);
    bool const is_rng      = (rng_tensor != outputs.end() && rng_tensor->second != nullptr);

    bool const max_seq_kv_explicit = max_seq_len_kv.has_value();

    auto const& attn_scale    = inputs.find(SDPA_attributes::input_names::Attn_scale);
    bool const has_attn_scale = (attn_scale != inputs.end()) && (attn_scale->second != nullptr);

    auto const& seq_len_q     = inputs.find(SDPA_attributes::input_names::SEQ_LEN_Q);
    bool const has_seq_len_q  = (seq_len_q != inputs.end()) && (seq_len_q->second != nullptr);
    auto const& seq_len_kv    = inputs.find(SDPA_attributes::input_names::SEQ_LEN_KV);
    bool const has_seq_len_kv = (seq_len_kv != inputs.end()) && (seq_len_kv->second != nullptr);

    auto const& cu_seq_len_q     = inputs.find(SDPA_attributes::input_names::CU_SEQ_LEN_Q);
    bool const has_cu_seq_len_q  = (cu_seq_len_q != inputs.end()) && (cu_seq_len_q->second != nullptr);
    auto const& cu_seq_len_kv    = inputs.find(SDPA_attributes::input_names::CU_SEQ_LEN_KV);
    bool const has_cu_seq_len_kv = (cu_seq_len_kv != inputs.end()) && (cu_seq_len_kv->second != nullptr);

    // validation TODO:
    //    - validate stats has valid dims

    // Get device SM version from context
    CHECK_CUDNN_FRONTEND_ERROR(context.populate_sm_version_from_device());
    int32_t const sm_version = context.get_sm_version();
    int32_t const prop_major = sm_version / 10;

    // Older unified SM10x kernels can rescale uninitialized TMEM when the
    // first KV block is masked out. Mask contents are runtime data, so reject
    // this native support surface rather than restricting unrelated engines.
    auto const block_mask = inputs.find(input_names::Block_mask);
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        implementation == AttentionImplementation_t::UNIFIED && prop_major == 10 && block_mask != inputs.end() &&
            block_mask->second != nullptr && detail::get_backend_version() < 92600,
        error_code_t::GRAPH_NOT_SUPPORTED,
        "Unified SDPA with Block_mask on SM10x requires cuDNN 9.26.0 or newer due to a masked-tile initialization "
        "bug in older backends. Please upgrade cuDNN.");

    // Common FP16 and FP8 validation
    // validate basic dimension requirements
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        (h_q % h_k != 0) || (h_q % h_v != 0),
        error_code_t::GRAPH_NOT_SUPPORTED,
        "For group-query attention, number of heads for key and query must be a factor of number of heads for query");

    // validate options for attn_scale
    RETURN_CUDNN_FRONTEND_ERROR_IF(has_attn_scale && attn_scale_value.has_value(),
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "attn_scale with tensor and value cannot be set at the same time.");

    // validate options for bias mask
    RETURN_CUDNN_FRONTEND_ERROR_IF(is_bias && (bias_mask->second->get_data_type() == DataType_t::BOOLEAN),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Bias mask data type cannot be boolean");

    // validate options for padding mask: padding requires a per-sequence length
    // tensor on each side. Each side independently uses exactly one
    // representation -- per-batch (seq_len_*) or cumulative (cu_seq_len_*) --
    // and the two sides may use different forms, e.g. cumulative Q lengths
    // with per-batch KV lengths.
    bool const has_any_seq_len_q  = has_seq_len_q || has_cu_seq_len_q;
    bool const has_any_seq_len_kv = has_seq_len_kv || has_cu_seq_len_kv;
    RETURN_CUDNN_FRONTEND_ERROR_IF(padding_mask && !(has_any_seq_len_q && has_any_seq_len_kv),
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Padding mask requires seq_len_q/seq_len_kv (or cu_seq_len_q/cu_seq_len_kv) "
                                   "to be set.");
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        (!padding_mask && !attention_score_modifier) && (has_any_seq_len_q || has_any_seq_len_kv),
        error_code_t::ATTRIBUTE_NOT_SET,
        "seq_len_q/seq_len_kv (or cu_seq_len_q/cu_seq_len_kv) needs to be set only if padding mask is enabled.");

    RETURN_CUDNN_FRONTEND_ERROR_IF(has_seq_len_q && has_cu_seq_len_q,
                                   error_code_t::INVALID_VALUE,
                                   "seq_len_q and cu_seq_len_q cannot both be set.");
    RETURN_CUDNN_FRONTEND_ERROR_IF(has_seq_len_kv && has_cu_seq_len_kv,
                                   error_code_t::INVALID_VALUE,
                                   "seq_len_kv and cu_seq_len_kv cannot both be set.");
    RETURN_CUDNN_FRONTEND_ERROR_IF(has_any_seq_len_q != has_any_seq_len_kv,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "A Q-side and a KV-side sequence length tensor must be provided together "
                                   "(each side may independently use seq_len_* or cu_seq_len_*).");

    RETURN_CUDNN_FRONTEND_ERROR_IF(is_ragged && ((padding_mask == false) && (attention_score_modifier == nullptr)),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Ragged offsets are only supported with padding mask.");

    // validate options for dropout mask
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        dropout_probability.has_value() && is_dropout_custom,
        error_code_t::ATTRIBUTE_NOT_SET,
        "Using both, custom dropout mask and internal-mask generation using dropout probability, is ill-formed.");

    RETURN_CUDNN_FRONTEND_ERROR_IF(dropout_probability.has_value() && dropout_probability.value() == 1.0,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Dropout probability cannot be 1 as corresponding scale wont be well formed.");

    // validate options for causal mask and bottom right causal mask
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        has_causal_mask_bottom_right() && (!padding_mask) && s_q > s_kv,
        error_code_t::GRAPH_NOT_SUPPORTED,
        "Bottom right causal mask does not support max_s_q > max_s_kv. Please virtually slice the Q tensor and pass it "
        "as max_s_q == max_s_kv");

    RETURN_CUDNN_FRONTEND_ERROR_IF(
        has_causal_mask_bottom_right() && (is_bias || alibi_mask || is_dropout),
        error_code_t::GRAPH_NOT_SUPPORTED,
        "Bottom right causal mask is only supported with is_bias=False, is_alibi=False, is_dropout=False.");

    RETURN_CUDNN_FRONTEND_ERROR_IF(has_causal_mask_bottom_right() && (detail::get_backend_version() < 90600) &&
                                       ((s_q % 64 != 0) || (s_kv % 64 != 0)),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Bottom right causal mask is only supported with s_q multiple of 64, and s_kv "
                                   "multiple of 64, for cudnn version below 9.6.0");

    RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 90600 && left_bound.has_value() &&
                                       has_causal_mask_bottom_right() && s_q != s_kv,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Sliding window attention with bottom right causal mask requires s_q == s_kv "
                                   "for cuDNN version below 9.6.0");

    // validate that datatype is set for the graph
    RETURN_CUDNN_FRONTEND_ERROR_IF(context.get_intermediate_data_type() == DataType_t::NOT_SET,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Intermediate tensor data type needs to be set as internal tensors require it.");

    if (mma_core_mode == DataType_t::FP8_E4M3 || mma_core_mode == DataType_t::FP8_E5M2) {
        // FP8 specific validation

        // version specific validation
        RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 90100,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "sdpa fp8 forward operation is only supported starting cudnn 9.1.0. Please "
                                       "consider upgrading your current version.");
        RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() == 91000,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "sdpa fp8 forward operation is not supported on cudnn 9.10.0. Please "
                                       "consider upgrading your current version.");
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            prop_major < 9,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "sdpa fp8 forward operation is only supported on Hopper architecture and newer. Please "
            "consider using a newer architecture.");

        // FP8 does not support bias (TE constraint)
        RETURN_CUDNN_FRONTEND_ERROR_IF(is_bias, error_code_t::GRAPH_NOT_SUPPORTED, "SDPA FP8 does not support bias");

        // validate basic dimension requirements
        // Extended native FP8 shapes are enabled only with backend versions
        // that expose the corresponding graph surface.
        bool const d192_v128_supported = (detail::get_backend_version() >= 91900);
        // Head dims in (256, 512] on BOTH sides are served by the frontend-only
        // FROST SM100 per-tensor FP8 prefill engine
        // (sdpa_fwd_prefill_sm100_fp8, the d512 kernel flavor), which runs the
        // band through its native d = 512 tile with TMA zero-padding. The floor
        // is the engine's: below it the flavor would pad by more than 2x, and
        // no smaller FP8 flavor reaches above 192/128. The cuDNN backend itself
        // has no plan for the band, so a graph that does not select that engine
        // still fails at plan creation.
        bool const d512_supported =
            (d_qk > 256) && (d_qk <= 512) && (d_v > 256) && (d_v <= 512) && (d_qk % 16 == 0) && (d_v % 16 == 0);
        bool const d256_v256_supported = (detail::get_backend_version() >= 92600);
        if (prop_major >= 10) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                ((d_qk > 128) || (d_qk % 16 != 0)) && !(d192_v128_supported && d_qk == 192 && d_v == 128) &&
                    !(d256_v256_supported && d_qk == 256 && d_v == 256) && !d512_supported,
                error_code_t::GRAPH_NOT_SUPPORTED,
                "hidden_dim d_qk should be less than or equal to 128 and hidden_dim d_qk "
                "should be multiple of 16 unless d_qk == 192 and d_v == 128 (requires cuDNN 9.19+) "
                "or d_qk == d_v == 256 (requires cuDNN 9.26+) or both head dims are in (256, 512] and multiples of 16");
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                ((d_v > 128) || (d_v % 16 != 0)) && !(d256_v256_supported && d_qk == 256 && d_v == 256) &&
                    !d512_supported,
                error_code_t::GRAPH_NOT_SUPPORTED,
                "hidden_dim d_v should be less than or equal to 128 and hidden_dim d_v should be multiple of 16 "
                "unless d_qk == d_v == 256 (requires cuDNN 9.26+) or both head dims are in (256, 512] and multiples of "
                "16");
        } else {
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                (d_qk > 256) || (d_qk % 16 != 0) || (d_v > 256) || (d_v % 16 != 0),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "hidden_dim shoud be less than or equal to 256 and hidden_dim should be multiple of 16");
        }

        // Validate options for causal_mask_bottom_right
        RETURN_CUDNN_FRONTEND_ERROR_IF(has_causal_mask_bottom_right() && detail::get_backend_version() < 90700,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "For cuDNN version below 9.7.0, bottom right causal masking is not supported.");

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            has_causal_mask_bottom_right() && prop_major < 10,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "sdpa fp8 forward operation is only supported on Blackwell architecture and newer. Please "
            "consider using a newer architecture.");

        // if output data type is half or bfloat16, and version is below 9.13 or is not blackwell, return NOT_SUPPORTED
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            (output_data_type == DataType_t::HALF || output_data_type == DataType_t::BFLOAT16) &&
                (detail::get_backend_version() < 91300 || prop_major < 10),
            error_code_t::GRAPH_NOT_SUPPORTED,
            "sdpa fp8 forward with HALF/BFLOAT16 output is only supported on Blackwell architecture "
            "with cuDNN version 9.13.0 and newer.");
    } else if (mma_core_mode == DataType_t::HALF) {
        // FP16 specific validation

        // Bug workarounds for known problematic versions
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            detail::get_backend_version() == 91000 || detail::get_backend_version() == 91001,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "SDPA FP16/BF16 forward is not supported on cuDNN 9.10.0/9.10.1 due to known bugs. "
            "Please consider upgrading to 9.10.2 or newer.");

        // 9.14.0 sliding window bug: non-causal + s_kv > 1024 + sliding window
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            detail::get_backend_version() == 91400 && s_kv > 1024 && left_bound.has_value() &&
                !has_causal_like_masking(),
            error_code_t::GRAPH_NOT_SUPPORTED,
            "cuDNN 9.14.0 has a known bug with non-causal + s_kv > 1024 + sliding window attention. "
            "Please consider upgrading to 9.14.1 or newer.");

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            (attention_score_modifier != nullptr) &&
                (alibi_mask || has_causal_like_masking() || padding_mask || left_bound.has_value()),
            error_code_t::GRAPH_NOT_SUPPORTED,
            "Attention score mod enabled and hence other subgraphs are disabled.");

        // validate basic dimension requirements
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            (d_qk % 8 != 0) || (d_v % 8 != 0), error_code_t::GRAPH_NOT_SUPPORTED, "hidden_dim should be multiple of 8");

        // validate alibi requirements
        RETURN_CUDNN_FRONTEND_ERROR_IF(alibi_mask && !(right_bound.has_value() && right_bound.value() == 0),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "When alibi mask is used, diagonal_band_right_bound needs to be set to 0.");

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            left_bound.has_value() && left_bound.value() <= 0 && detail::get_backend_version() < 91000,
            error_code_t::INVALID_VALUE,
            "Left bound (Sliding window length) should be greater than zero when set.");

        RETURN_CUDNN_FRONTEND_ERROR_IF(left_bound.has_value() && (!padding_mask) && s_q > s_kv,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "Sliding window attention is only supported with max_s_q <= max_s_kv.");

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            left_bound.has_value() && (s_q * left_bound.value() == s_kv * left_bound.value()) &&
                (detail::get_backend_version() <= 90900) && (prop_major == 9) && has_causal_mask_bottom_right(),
            error_code_t::GRAPH_NOT_SUPPORTED,
            "On Hopper architecture, this specific combination of s_q, s_kv, and left_bound + right_bound + bottom "
            "right diagonal alignment is not supported for backend version 9.9 or below");

        if ((detail::get_backend_version() < 91002)) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                left_bound.has_value() && (!has_causal_like_masking() || is_dropout || is_bias),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "Left and right bounds are only supported with is_dropout=False, is_bias=False. And the diagonal "
                "alignment must be set.");
        }

        RETURN_CUDNN_FRONTEND_ERROR_IF(right_bound.has_value() && right_bound.value() < 0,
                                       error_code_t::INVALID_VALUE,
                                       "Right bound needs to be larger than or equal to zero");

        // Validate options for s_q == 1
        const bool is_decode_only = (s_q == 1);
        RETURN_CUDNN_FRONTEND_ERROR_IF(is_decode_only && (prop_major == 10) && (d_qk > 128 || d_v > 128) &&
                                           (detail::get_backend_version() <= 90900),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "decode only mode, i.e. s_q == 1 not supported for blackwell architecture with "
                                       "d_qk or d_v > 128 for backend version 9.9 or below");

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            is_decode_only && (detail::get_backend_version() <= 90900) && (right_bound.has_value()),
            error_code_t::GRAPH_NOT_SUPPORTED,
            "decode only mode, i.e. s_q == 1, not supported with masking (right_bound is set) for backend version 9.9 "
            "or below");

        RETURN_CUDNN_FRONTEND_ERROR_IF(is_decode_only && has_sink_token(),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "decode only mode, i.e. s_q == 1, not supported with sink_token");

        // validate options for paged attention
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            is_paged && (d_qk > 128 || d_v > 128) && detail::get_backend_version() <= 90900,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "Paged attention only supported with d_qk and d_v <= 128 for backend version 9.9 or below");

        RETURN_CUDNN_FRONTEND_ERROR_IF(is_paged && is_ragged && detail::get_backend_version() < 90700,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "Paged caches are not supported in combination with ragged offsets.");

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            is_paged && !(has_any_seq_len_q && has_any_seq_len_kv),
            error_code_t::GRAPH_NOT_SUPPORTED,
            "Paged caches can only be used in combination with padding mask and variable sequence lengths "
            "for both Q and KV (each side independently via seq_len_* or cu_seq_len_*).");

        RETURN_CUDNN_FRONTEND_ERROR_IF(
            !is_paged && max_seq_kv_explicit,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "When not using paged attention, there is no need to explicitly set max kv sequence length.");

        if (max_seq_kv_explicit) {
            auto max_seq_kv = max_seq_len_kv.value();

            RETURN_CUDNN_FRONTEND_ERROR_IF(is_bias && (bias_mask->second->get_dim()[3] != max_seq_kv),
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "Value set through set_paged_attention_max_seq_len_kv is incompatible with "
                                           "the sequence length of the bias");

            RETURN_CUDNN_FRONTEND_ERROR_IF(is_rng && rng_tensor->second->get_dim()[3] != max_seq_kv,
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "Value set through set_paged_attention_max_seq_len_kv is incompatible with "
                                           "the sequence length of the RNG_DUMP");
        }

        // Additional validation for paged attention with packed page tables
        RETURN_CUDNN_FRONTEND_ERROR_IF(
            ((is_paged_k && inputs.at(SDPA_attributes::input_names::Page_table_K)->get_ragged_offset()) ||
             (is_paged_v && inputs.at(SDPA_attributes::input_names::Page_table_V)->get_ragged_offset())) &&
                detail::get_backend_version() < 91002,
            error_code_t::GRAPH_NOT_SUPPORTED,
            "Paged attention with packed page tables only supported with cudnn version 9.10.2 and above");

        // SM version check for SDPA
        RETURN_CUDNN_FRONTEND_ERROR_IF(prop_major < 8,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "SDPA FP16/BF16 requires SM80 (Ampere) or newer architecture");

        // version specific validation by architecture
        if (prop_major == 8) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                detail::get_backend_version() <= 90900 && ((d_qk > 128) || (d_v > 128)),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "head_dim should be less than or equal to 128 for backend version 9.9 or below on ampere architecture");
        }
        if (prop_major == 9) {
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                detail::get_backend_version() <= 90900 && ((d_qk > 256) || (d_v > 256)),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "head_dim should be less than or equal to 256 for backend version 9.9 or below on hopper architecture");
        }
        if (prop_major == 10) {
            RETURN_CUDNN_FRONTEND_ERROR_IF((detail::get_backend_version() < 90900) && ((d_qk > 128) || (d_v > 128)),
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "head_dim should be less than or equal to 128 for backend version 9.8 or "
                                           "below on blackwell architecture");
        }

        RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 90500 && is_paged,
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "For cuDNN version below 9.5.0, paged caches are not supported");

        if (is_ragged) {
            RETURN_CUDNN_FRONTEND_ERROR_IF((context.get_sm_version() > 0 && context.get_sm_version() < 90 &&
                                            detail::get_backend_version() < 91801),
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "THD (ragged offset) is only supported in Hopper and above : " +
                                               std::to_string(context.get_sm_version()));
        }
    } else {
        RETURN_CUDNN_FRONTEND_ERROR_IF(true, error_code_t::GRAPH_NOT_SUPPORTED, "Unsupported mma core mode");
    }

    // Check whether the selected implementation supports the requested features.
    CHECK_CUDNN_FRONTEND_ERROR(verify_sdpa_support_surface_for_implementation(context, implementation));

    return {error_code_t::OK, ""};
}

// Verify that the underlying implementation supports all the features in these attributes.
// Unlike `validate_sdpa_support_surface()`, this may be called before validation, so:
//   * don't assume any particular keys already exist in `inputs` or `outputs`
//   * don't assume any tensor dims or strides are already set
// We return error codes directly instead of using `RETURN_CUDNN_FRONTEND_ERROR_IF`
// to avoid unneeded logging when this function is being called in a non-error-generating
// situation (e.g. during auto-select of SDPA implementation).
inline error_t
SDPA_attributes::verify_sdpa_support_surface_for_implementation(const detail::Context& context,
                                                                AttentionImplementation_t impl) const {
    auto const has_input = [this](input_names name) {
        auto const it = inputs.find(name);
        return it != inputs.end() && it->second != nullptr;
    };
    auto const has_output = [this](output_names name) {
        auto const it = outputs.find(name);
        return it != outputs.end() && it->second != nullptr;
    };

    // Whether every present Q/K/V/O I/O tensor uses a dtype within `allowed`. NOT_SET
    // passes: the dtype is resolved from the graph default before real validation
    // re-runs this check.
    auto const io_dtypes_within = [this, &has_input, &has_output](std::unordered_set<DataType_t> const& allowed) {
        auto const ok = [&allowed](DataType_t dt) {
            return dt == DataType_t::NOT_SET || allowed.find(dt) != allowed.end();
        };
        for (auto const name : {input_names::Q, input_names::K, input_names::V}) {
            if (has_input(name) && !ok(inputs.at(name)->get_data_type())) {
                return false;
            }
        }
        if (has_output(output_names::O) && !ok(outputs.at(output_names::O)->get_data_type())) {
            return false;
        }
        return true;
    };

    // Base-2 Stats live on the unified softmax operation descriptor (cuDNN 9.27.0+), which both the
    // UNIFIED and the COMPOSITE node spell their softmax with (cuDNN 9.21+), so both backend
    // implementations honor the flag from 9.27.0 on. The attribute must also exist in the compiled
    // headers. Below that there is no servable backend path (an appended pointwise on Stats has no
    // engine): reject for both so auto-select routes such graphs to a FROST engine.
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        stats_use_log2 && generate_stats.value_or(false) &&
            std::min(detail::get_compiled_version(), detail::get_backend_version()) < 92700,
        error_code_t::GRAPH_NOT_SUPPORTED,
        "stats_use_log2 requires cuDNN 9.27.0+ (headers and library) for the UNIFIED and COMPOSITE "
        "implementations, or a FROST engine");

    switch (impl) {
        case AttentionImplementation_t::AUTO:
            // This function should not be called with AUTO.
            return {error_code_t::INVALID_VALUE,
                    "Can't call verify_sdpa_support_surface_for_implementation with impl=AUTO"};
        case AttentionImplementation_t::COMPOSITE:
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                !io_dtypes_within({DataType_t::HALF,
                                   DataType_t::BFLOAT16,
                                   DataType_t::FP8_E4M3,
                                   DataType_t::FP8_E5M2,
                                   DataType_t::FLOAT}),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "Composite SDPA node supports only FP16/BF16/FP8/FP32 Q/K/V/O I/O; the requested "
                "I/O data type is not supported.");
            RETURN_CUDNN_FRONTEND_ERROR_IF(has_input(input_names::Block_mask),
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "Composite SDPA node doesn't support Block_mask input");
            RETURN_CUDNN_FRONTEND_ERROR_IF(
                has_input(input_names::CU_SEQ_LEN_Q) || has_input(input_names::CU_SEQ_LEN_KV),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "Composite SDPA node doesn't support CU_SEQ_LEN_Q / CU_SEQ_LEN_KV inputs");
            // The ragged offset multiplier is only supported by the unified forward engine.
            // Reject it here so auto-select routes such graphs to the unified implementation.
            for (const auto& [key, value] : inputs) {
                RETURN_CUDNN_FRONTEND_ERROR_IF(value != nullptr && value->has_ragged_offset_multiplier(),
                                               error_code_t::GRAPH_NOT_SUPPORTED,
                                               "Composite SDPA node doesn't support a ragged offset multiplier");
            }
            for (const auto& [key, value] : outputs) {
                RETURN_CUDNN_FRONTEND_ERROR_IF(value != nullptr && value->has_ragged_offset_multiplier(),
                                               error_code_t::GRAPH_NOT_SUPPORTED,
                                               "Composite SDPA node doesn't support a ragged offset multiplier");
            }
            break;
        case AttentionImplementation_t::UNIFIED: {
            auto effective_cudnn_ver = std::min(detail::get_backend_version(), detail::get_compiled_version());
            RETURN_CUDNN_FRONTEND_ERROR_IF(effective_cudnn_ver < 91301,
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "Unified SDPA node requires cuDNN 9.13.1");

            RETURN_CUDNN_FRONTEND_ERROR_IF(
                context.get_dynamic_shape_enabled(),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "Unified SDPA node doesn't support dynamic shape. Use override shape instead.");

            RETURN_CUDNN_FRONTEND_ERROR_IF(
                !io_dtypes_within({DataType_t::HALF, DataType_t::BFLOAT16, DataType_t::FP8_E4M3, DataType_t::FP8_E5M2}),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "Unified SDPA node supports only FP16/BF16/FP8 Q/K/V/O I/O; the requested I/O data "
                "type is not supported by the unified implementation. (FP32 I/O is available via the "
                "composite implementation, e.g. AttentionImplementation_t::AUTO.)");

            // TODO: Provide smarter error messages that provide the required cuDNN version for each input.
            std::unordered_set<SDPA_attributes::input_names> allowed_input_names{
                input_names::Q, input_names::K, input_names::V, input_names::Attn_scale};
            std::string allowed_input_msg =
                "Unified SDPA node doesn't yet support inputs other than Q, K, V, Attn_scale";

            if (effective_cudnn_ver >= 91400) {
                allowed_input_names.insert({input_names::Block_mask});
                allowed_input_msg += ", Block_mask";
            }

            if (effective_cudnn_ver >= 91500) {
                allowed_input_names.insert({input_names::Page_table_K,
                                            input_names::Page_table_V,
                                            input_names::SEQ_LEN_Q,
                                            input_names::SEQ_LEN_KV});
                allowed_input_msg += ", Page_table_K, Page_table_V, SEQ_LEN_Q, SEQ_LEN_KV";
            }

            if (effective_cudnn_ver >= 92100) {
                // NOTE: For unified engine, we support dropout via Seed and Offset only.
                // Custom dropout mask (via Dropout_mask, Dropout_scale) is not supported.
                allowed_input_names.insert(
                    {input_names::Bias, input_names::Seed, input_names::Offset, input_names::SINK_TOKEN});
                allowed_input_msg += ", Bias, Seed, Offset, SINK_TOKEN";
            }

            if (effective_cudnn_ver >= 92400) {
                allowed_input_names.insert({input_names::CU_SEQ_LEN_Q, input_names::CU_SEQ_LEN_KV});
                allowed_input_msg += ", CU_SEQ_LEN_Q, CU_SEQ_LEN_KV";
            }

            if (effective_cudnn_ver < 92500) {
                RETURN_CUDNN_FRONTEND_ERROR_IF(
                    has_input(input_names::CU_SEQ_LEN_Q) != has_input(input_names::CU_SEQ_LEN_KV),
                    error_code_t::GRAPH_NOT_SUPPORTED,
                    "Mixed-form sequence lengths (cu_seq_len on one side with seq_len on the other) "
                    "require cuDNN 9.25.0 or above");
            }

            if (effective_cudnn_ver >= 92500) {
                allowed_input_names.insert({input_names::Descale_Q,
                                            input_names::Descale_K,
                                            input_names::Descale_V,
                                            input_names::Descale_S,
                                            input_names::Scale_S,
                                            input_names::Scale_O});
                allowed_input_msg += ", Descale_Q, Descale_K, Descale_V, Descale_S, Scale_S, Scale_O";
            }

            for (const auto& [key, value] : inputs) {
                if (allowed_input_names.find(key) == allowed_input_names.end() && value != nullptr) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED, allowed_input_msg};
                }
            }

            std::unordered_set<SDPA_attributes::output_names> allowed_output_names{output_names::O,
                                                                                   output_names::Stats};
            std::string allowed_output_msg = "Unified SDPA node doesn't yet support outputs other than O, Stats";

            if (effective_cudnn_ver >= 92100) {
                allowed_output_names.insert({output_names::RNG_DUMP, output_names::Max, output_names::Sum_exp});
                allowed_output_msg += ", RNG_DUMP, Max, Sum_exp";
            }

            if (effective_cudnn_ver >= 92500) {
                allowed_output_names.insert({output_names::Amax_S, output_names::Amax_O});
                allowed_output_msg += ", Amax_S, Amax_O";
            }

            for (const auto& [key, value] : outputs) {
                if (allowed_output_names.find(key) == allowed_output_names.end() && value != nullptr) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED, allowed_output_msg};
                }
            }

            if (alibi_mask && effective_cudnn_ver < 92100) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Alibi mask for unified SDPA node requires cuDNN 9.21.0 or above"};
            }

            if (padding_mask && effective_cudnn_ver < 91500) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Padding mask for unified SDPA node requires cuDNN 9.15.0 or above"};
            }

            if ((left_bound.has_value() || right_bound.has_value()) && effective_cudnn_ver < 92100) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Left bound or right bound for unified SDPA node requires cuDNN 9.21.0 or above"};
            }

            if (diagonal_alignment != DiagonalAlignment_t::TOP_LEFT && effective_cudnn_ver < 92100) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Diagonal alignment for unified SDPA node requires cuDNN 9.21.0 or above"};
            }

            if (dropout_probability.has_value() && effective_cudnn_ver < 92200) {
                return {error_code_t::GRAPH_NOT_SUPPORTED, "Dropout for unified SDPA node requires cuDNN 9.22.0"};
            }

            // Dropout with generated stats is the training forward: the backward regenerates the dropout mask
            // from the seed and offset, so the forward has to draw that same mask. Before cuDNN 9.28.0 the unified
            // forward could draw a different one on SM100 class devices (a graph its native kernel declined was
            // served by a kernel with another mask layout), which gives wrong gradients without any error.
            if (dropout_probability.has_value() && generate_stats.value_or(false) && effective_cudnn_ver < 92800) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Dropout for unified SDPA node with generated stats requires cuDNN 9.28.0"};
            }

            // Unified engine in cuDNN < 9.15 can't meaningfully support max sequence length,
            // while versions >= 9.15 "support" it by ignoring it (unified engine doesn't need it).
            if (max_seq_len_kv.has_value() && effective_cudnn_ver < 91500) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Max sequence length for unified SDPA node cannot be set in cuDNN < 9.15.0"};
            }

            if (attention_score_modifier != nullptr && effective_cudnn_ver < 92100) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Attention score modifier for unified SDPA node requires cuDNN 9.21.0 or above"};
            }

            if (mma_core_mode == DataType_t::FP8_E4M3 || mma_core_mode == DataType_t::FP8_E5M2) {
                // Per-tensor FP8 and MXFP8 (block-scaled, E8M0 descales) are supported by the
                // unified node starting from cuDNN 9.25.0.
                if (effective_cudnn_ver < 92500) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "FP8/MXFP8 for the unified SDPA node requires cuDNN 9.25.0 or above"};
                }
            }
        } break;
    }

    return {error_code_t::OK, ""};
}

// Implementation-independent validation of the SDPA backward attributes, shared by the composite and
// unified backward nodes. Runs from SDPABackwardNodeBase::pre_validate_node() after the dim/stride
// checks (so every tensor below has 4-D dims/strides) and after the derived node's own hook.
// `deterministic` is the caller's is_deterministic_algorithm, or true where the node can only build a deterministic
// plan (the composite node's d256 on Blackwell).
inline error_t
SDPA_backward_attributes::validate_sdpa_backward_support_surface(const detail::Context& context,
                                                                 bool deterministic) const {
    // clang-format off
    int64_t s_q  = inputs.at(input_names::Q)->get_dim()[2];
    int64_t s_kv = inputs.at(input_names::V)->get_dim()[2];
    int64_t h_q  = inputs.at(input_names::Q)->get_dim()[1];
    int64_t h_k  = inputs.at(input_names::K)->get_dim()[1];
    int64_t h_v  = inputs.at(input_names::V)->get_dim()[1];
    int64_t d_qk = inputs.at(input_names::Q)->get_dim()[3];
    int64_t d_v  = inputs.at(input_names::V)->get_dim()[3];

    bool const is_ragged = inputs.at(input_names::Q)->get_ragged_offset() ||
                           inputs.at(input_names::K)->get_ragged_offset() ||
                           inputs.at(input_names::V)->get_ragged_offset() ||
                           inputs.at(input_names::O)->get_ragged_offset();

    auto const& bias_mask = inputs.find(input_names::Bias);
    bool const is_bias    = (bias_mask != inputs.end() && bias_mask->second != nullptr);
    auto const& dbias_mask = outputs.find(output_names::dBias);
    bool const is_dbias    = (dbias_mask != outputs.end() && dbias_mask->second != nullptr);

    auto const& dropout_mask     = inputs.find(input_names::Dropout_mask);
    bool const is_dropout_custom = (dropout_mask != inputs.end()) && (dropout_mask->second != nullptr);
    bool const is_dropout        = dropout_probability.has_value() || is_dropout_custom;

    auto const& rng_tensor = outputs.find(output_names::RNG_DUMP);
    bool const is_rng      = (rng_tensor != outputs.end() && rng_tensor->second != nullptr);

    // validation TODO:
    //    - validate stats has valid dims
    //    - validate Q and dQ have the same dims

    // Stop s_q = S_kv = 1 from running
    RETURN_CUDNN_FRONTEND_ERROR_IF(s_q == 1 && s_kv == 1,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "s_q = s_kv = 1 is not supported.");

    // Bug workarounds for known problematic versions (TE constraint)
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        detail::get_backend_version() == 91000 || detail::get_backend_version() == 91001,
        error_code_t::GRAPH_NOT_SUPPORTED,
        "SDPA FP16/BF16 backward is not supported on cuDNN 9.10.0/9.10.1 due to known bugs. "
        "Please consider upgrading to 9.10.2 or newer.");

    // 9.14.0 sliding window bug: non-causal + s_kv > 1024 + sliding window
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        detail::get_backend_version() == 91400 && s_kv > 1024 && left_bound.has_value() &&
            !has_causal_like_masking(),
        error_code_t::GRAPH_NOT_SUPPORTED,
        "cuDNN 9.14.0 has a known bug with non-causal + s_kv > 1024 + sliding window attention. "
        "Please consider upgrading to 9.14.1 or newer.");

    // Pre-9.26 backward bug on ragged graphs with a sink token
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        is_ragged && has_sink_token() && detail::get_backend_version() < 92600,
        error_code_t::GRAPH_NOT_SUPPORTED,
        "SDPA backward with ragged offsets and a sink token requires cuDNN 9.26.0 or newer "
        "(older versions hit an out-of-bounds read in the compute_dot_do_o pre-pass).");

    // cuDNN 9.26.0 up to (not including) 9.30.0 reads a padded (non-ragged) Stats at the ragged batch offset of Q/O
    // in the dSink reduction, so dSink is wrong for every sequence whose ragged offset is nonzero while dQ/dK/dV stay
    // right. Offsets are device data, so even B == 1 is declined: its first offset need not be zero.
    auto const& dsink_token  = outputs.find(output_names::DSINK_TOKEN);
    bool const has_dsink     = (dsink_token != outputs.end() && dsink_token->second != nullptr);
    bool const is_ragged_q_o = inputs.at(input_names::Q)->get_ragged_offset() ||
                               inputs.at(input_names::O)->get_ragged_offset() ||
                               inputs.at(input_names::dO)->get_ragged_offset();
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        has_dsink && is_ragged_q_o && !inputs.at(input_names::Stats)->get_ragged_offset() &&
            detail::get_backend_version() >= 92600 && detail::get_backend_version() < 93000,
        error_code_t::GRAPH_NOT_SUPPORTED,
        "SDPA backward with ragged Q/O, a padded Stats and a dSink_token output returns a wrong dSink on cuDNN "
        "9.26.0 to 9.29.x for every sequence whose ragged offset is nonzero. Upgrade to cuDNN 9.30.0, declare Stats ragged, or "
        "omit dSink_token and reduce dSink = -sum(exp(sink - Stats) * rowsum(O * dO)) over the valid tokens.");

    // Before cuDNN 9.30.0 the backend's dSink reduction adds in hardware order under every engine, so a
    // deterministic request with a dSink output would repeat dQ/dK/dV but not dSink.
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        has_dsink && is_deterministic_algorithm && detail::get_backend_version() < 93000,
        error_code_t::GRAPH_NOT_SUPPORTED,
        "Deterministic SDPA backward with a dSink_token output requires cuDNN 9.30.0 or newer: older versions "
        "reduce dSink in a nondeterministic order. Upgrade cuDNN or omit dSink_token.");

    CHECK_CUDNN_FRONTEND_ERROR(context.populate_sm_version_from_device());
    int32_t const sm_version = context.get_sm_version();
    int32_t const prop_major = sm_version / 10;

    if (prop_major == 9) {
        // validate basic dimension requirements

        if ((detail::get_backend_version() >= 91100) && (detail::get_backend_version() < 91300)) {

            if ((128 < d_qk) && (d_qk <= 192) && (64 < d_v) && (d_v <= 128)) {

                // DeepSeek case, 9.11 only supports 192 hidden dim
                    RETURN_CUDNN_FRONTEND_ERROR_IF( (d_v != 128) && (d_qk != 192),
                                            error_code_t::GRAPH_NOT_SUPPORTED,
                                            "Num hidden_dim d_v should be equal to 128 if d_qk is 192");
            }
        }

        RETURN_CUDNN_FRONTEND_ERROR_IF((d_qk > 256) || (d_qk % 8 != 0) || (d_v > 256) || (d_v % 8 != 0),
                    error_code_t::GRAPH_NOT_SUPPORTED,
                    "Num hidden_dim should be less than or equal to 256 and hidden_dim should be multiple of 8");

    } else if (prop_major == 10 && detail::get_backend_version() >= 91100) {
        // validate basic dimension requirements
        if (d_qk == 192) { // special case for 192 hidden dim
            RETURN_CUDNN_FRONTEND_ERROR_IF( (d_v != 128),
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Num hidden_dim d_v should be equal to 128 if d_qk is 192");
        } else if (detail::get_backend_version() >= 92300 && d_qk == 256 && d_v == 256) {
            // d256 on Blackwell: served by the deterministic multi-kernel engine option; the composite
            // node records that routing in its pre_validate_node_derived().
        } else {
            // Head dims in (256, 512] on BOTH sides are served by the
            // frontend-only FROST SM100 backward engine (sdpa_bwd_sm100),
            // which runs the band through its native d = 512 tiles: the TMA
            // descriptors carry the real extent and the overshoot is
            // hardware zero-filled, so the padded lanes contribute nothing.
            // The floor is the engine's -- below it the d256 flavors are the
            // right kernel and this one would pad by more than 2x. Multiple
            // of 8 rather than the forward surface's 16: the backward's
            // stage-3 epilogue narrows its store vector from 32 B to 16 B
            // when d is not also a multiple of 16, which the forward has no
            // equivalent lever for. As on the forward path, the cuDNN
            // backend itself has no plan for the band, so a graph that does
            // not select that engine still fails at plan creation.
            bool const d512_supported =
                (d_qk > 256) && (d_qk <= 512) && (d_v > 256) && (d_v <= 512) && (d_qk % 8 == 0) && (d_v % 8 == 0);
            RETURN_CUDNN_FRONTEND_ERROR_IF(((d_qk > 128) || (d_qk % 8 != 0) || (d_v > 128) || (d_v % 8 != 0)) && !d512_supported,
                                        error_code_t::GRAPH_NOT_SUPPORTED,
                                        "Num hidden_dim should be less than or equal to 128 and hidden_dim should be multiple of 8 when d_qk != d_v, "
                                        "unless both head dims are in (256, 512] and multiples of 8");
        }
    } else {
        // validate basic dimension requirements
        RETURN_CUDNN_FRONTEND_ERROR_IF((d_qk > 128) || (d_qk % 8 != 0) || (d_v > 128) || (d_v % 8 != 0),
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Num hidden_dim should be less than or equal to 128 and hidden_dim should be multiple of 8");
    }

    RETURN_CUDNN_FRONTEND_ERROR_IF((attention_score_modifier != nullptr) &&
                (alibi_mask || padding_mask || has_causal_like_masking() ||
                 left_bound.has_value()), error_code_t::GRAPH_NOT_SUPPORTED,"Attention score mod enabled and hence other subgraphs are disabled.");

    RETURN_CUDNN_FRONTEND_ERROR_IF((h_q % h_k != 0) || (h_q % h_v != 0),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "For group-query attention, number of heads for key and query must be a factor of number of heads for query");

    // validate options for attn_scale
    auto const& attn_scale    = inputs.find(input_names::Attn_scale);
    bool const has_attn_scale = (attn_scale != inputs.end()) && (attn_scale->second != nullptr);
    RETURN_CUDNN_FRONTEND_ERROR_IF(has_attn_scale && attn_scale_value.has_value(),
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "attn_scale with tensor and value cannot be set at the same time.");

    // validate alibi requirements
    RETURN_CUDNN_FRONTEND_ERROR_IF(alibi_mask && !(right_bound.has_value() && right_bound.value() == 0),
                    error_code_t::GRAPH_NOT_SUPPORTED,
                    "When alibi mask is used, diagonal_band_right_bound needs to be set to 0.");

    // validate options for bias mask
    RETURN_CUDNN_FRONTEND_ERROR_IF(is_bias && (bias_mask->second->get_data_type() == DataType_t::BOOLEAN),
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Bias mask data type cannot be boolean");

    // validate options for padding mask: padding requires a per-sequence length tensor on each side. Each side
    // independently uses exactly one representation -- per-batch (seq_len_*) or cumulative (cu_seq_len_*) -- and
    // the two sides may use different forms.
    auto const has = [&](input_names name) {
        auto it = inputs.find(name);
        return it != inputs.end() && it->second != nullptr;
    };
    bool const has_seq_len_q     = has(input_names::SEQ_LEN_Q);
    bool const has_seq_len_kv    = has(input_names::SEQ_LEN_KV);
    bool const has_cu_seq_len_q  = has(input_names::CU_SEQ_LEN_Q);
    bool const has_cu_seq_len_kv = has(input_names::CU_SEQ_LEN_KV);
    RETURN_CUDNN_FRONTEND_ERROR_IF(has_seq_len_q && has_cu_seq_len_q,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "SEQ_LEN_Q and CU_SEQ_LEN_Q are mutually exclusive");
    RETURN_CUDNN_FRONTEND_ERROR_IF(has_seq_len_kv && has_cu_seq_len_kv,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "SEQ_LEN_KV and CU_SEQ_LEN_KV are mutually exclusive");
    bool const has_any_seq_len_q  = has_seq_len_q || has_cu_seq_len_q;
    bool const has_any_seq_len_kv = has_seq_len_kv || has_cu_seq_len_kv;
    RETURN_CUDNN_FRONTEND_ERROR_IF(padding_mask && !(has_any_seq_len_q && has_any_seq_len_kv),
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Padding mask requires seq_len_q/seq_len_kv (or cu_seq_len_q/cu_seq_len_kv) "
                                   "to be set.");
    RETURN_CUDNN_FRONTEND_ERROR_IF(
        (!padding_mask && !attention_score_modifier) && (has_any_seq_len_q || has_any_seq_len_kv),
        error_code_t::ATTRIBUTE_NOT_SET,
        "seq_len_q/seq_len_kv (or cu_seq_len_q/cu_seq_len_kv) needs to be set only if padding mask is enabled.");

    // validate options for max_total_seq_len
    // Ragged (THD) layouts need the per-sequence lengths to bound the packed rows: the backward engines' dQ downcast
    // and full-head reductions take their ragged paths only when the lengths are present (same rule as the forward).
    RETURN_CUDNN_FRONTEND_ERROR_IF(is_ragged && (padding_mask == false) && (attention_score_modifier == nullptr),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Ragged offsets are only supported with padding mask.");

    RETURN_CUDNN_FRONTEND_ERROR_IF((max_total_seq_len_q.has_value() || max_total_seq_len_kv.has_value()) && !is_ragged,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "max_total_seq_len_q is only supported with packed layout");

    // validate options for bottom right causal mask
    RETURN_CUDNN_FRONTEND_ERROR_IF(has_causal_mask_bottom_right() && (!padding_mask) && s_q > s_kv,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Bottom right causal mask does not support max_s_q > max_s_kv. Please virtually slice the Q tensor and pass it as max_s_q == max_s_kv");

    RETURN_CUDNN_FRONTEND_ERROR_IF(has_causal_mask_bottom_right() && (is_bias || alibi_mask || (is_ragged && !padding_mask) || is_dropout),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Bottom right causal mask is only supported with is_bias=False, is_alibi=False, is_dropout=False. Further is_ragged==True is only allowed when padding_mask=True.");

    RETURN_CUDNN_FRONTEND_ERROR_IF(has_causal_mask_bottom_right() && (detail::get_backend_version() < 90600) && ((s_q % 64 != 0) || (s_kv % 64 != 0)),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Bottom right causal mask is only supported with s_q multiple of 64, and s_kv multiple of 64, for cudnn version below 9.6.0");

    // validate options for sliding window length
    RETURN_CUDNN_FRONTEND_ERROR_IF(left_bound.has_value() && left_bound.value() <= 0,
                                   error_code_t::INVALID_VALUE,
                                   "Left bound (Sliding window length) should be greater than or equals to zero when set.");

    RETURN_CUDNN_FRONTEND_ERROR_IF(left_bound.has_value() && (s_q * left_bound.value() == s_kv * left_bound.value()) && (detail::get_backend_version() <= 90900) && (prop_major == 9) && has_causal_mask_bottom_right(),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "On Hopper architecture, this specific combination of s_q, s_kv, and left_bound + right_bound + bottom right diagonal alignment is not supported for backend version 9.9 or below");

    RETURN_CUDNN_FRONTEND_ERROR_IF(left_bound.has_value() && (!padding_mask) && s_q > s_kv,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "Sliding window attention is only supported with max_s_q <= max_s_kv.");

    if ((detail::get_backend_version() >= 91002)) {
         RETURN_CUDNN_FRONTEND_ERROR_IF((left_bound.has_value() || right_bound.has_value()) && ((is_ragged && !padding_mask)),
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Left and right bounds with is_ragged==True is only allowed when padding_mask=True. And the diagonal alignment must be set.");
    } else {
        RETURN_CUDNN_FRONTEND_ERROR_IF(left_bound.has_value() && (! has_causal_like_masking() || is_dropout || is_bias || (is_ragged && !padding_mask)),
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Left and right bounds are only supported with is_dropout=False, is_bias=False. Further is_ragged==True is only allowed when padding_mask=True. Lastly the diagonal alignment must be set.");
    }

    RETURN_CUDNN_FRONTEND_ERROR_IF(right_bound.has_value() && right_bound.value() < 0,
                                   error_code_t::INVALID_VALUE,
                                   "Right bound needs to be larger than or equal to zero");

    // validate options for dropout mask
    RETURN_CUDNN_FRONTEND_ERROR_IF(dropout_probability.has_value() && is_dropout_custom,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Using both, custom dropout mask and internal-mask generation using dropout probability, is ill-formed.");

    RETURN_CUDNN_FRONTEND_ERROR_IF(dropout_probability.has_value() && dropout_probability.value() == 1.0,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Dropout probability cannot be 1 as corresponding scale wont be well formed.");

    // validate options for deterministic algorithm
    if(deterministic && (prop_major == 10)) {
        RETURN_CUDNN_FRONTEND_ERROR_IF( (detail::get_backend_version() < 91800),
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Deterministic algorithm is not supported on blackwell architecture with cudnn version below 9.18.0");

        // dbias bias rng/dropout alibi
        RETURN_CUDNN_FRONTEND_ERROR_IF(is_dbias || is_rng || is_dropout || alibi_mask,
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Deterministic algorithm is not supported on blackwell architecture when dbias, rng/dropout, alibi is enabled");
    }

    if (detail::get_backend_version() >= 91801) {
        RETURN_CUDNN_FRONTEND_ERROR_IF(is_ragged && (8 == prop_major || 12 == prop_major) && deterministic,
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "Deterministic algorithm is not supported for bprop thd on SM8X and SM12X GPUs");

        // The composite (legacy) SM8X/SM12X kernels need a dense Stats tensor for THD; the unified backward
        // engine requires the packed one, so this rule only applies when the composite path is selected.
        RETURN_CUDNN_FRONTEND_ERROR_IF(implementation != AttentionImplementation_t::UNIFIED && is_ragged &&
                                           (8 == prop_major || 12 == prop_major) &&
                                           inputs.at(input_names::Stats)->get_ragged_offset(),
                                       error_code_t::GRAPH_NOT_SUPPORTED,
                                       "Packed/ragged LSE is not supported for bprop thd on SM8X and SM12X GPUs");
    }

    // Non-ragged layouts other than BHSD are not correctly supported prior to 9.26.0.
    if (detail::get_backend_version() < 92600 && !inputs.at(input_names::Stats)->get_ragged_offset()) {
        auto const& stats_dim    = inputs.at(input_names::Stats)->get_dim();
        auto const& stats_stride = inputs.at(input_names::Stats)->get_stride();
        bool const stats_is_packed_bhsd = stats_stride[3] == 1 &&
                                          stats_stride[2] == stats_dim[3] &&
                                          stats_stride[1] == stats_dim[2] * stats_dim[3] &&
                                          stats_stride[0] == stats_dim[1] * stats_dim[2] * stats_dim[3];
        RETURN_CUDNN_FRONTEND_ERROR_IF(!stats_is_packed_bhsd,
                                    error_code_t::GRAPH_NOT_SUPPORTED,
                                    "For cuDNN version below 9.26.0, a non-ragged Stats input of sdpa_backward must be "
                                    "a packed BHSD tensor.");
    }

    // version specific validation
    RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 90500 && is_dbias && padding_mask,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "For cuDNN version below 9.5.0, dBias with variable sequence lengths is not supported");

    RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 90500 && is_dbias && ((s_q % 64 != 0) || (s_kv % 64 != 0)),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "For cuDNN version below 9.5.0, dBias not support s_q/s_kv which aren't multiple of 64");

    RETURN_CUDNN_FRONTEND_ERROR_IF(detail::get_backend_version() < 90600 && is_ragged && ((h_q != h_k) || (h_q != h_v)),
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "For cuDNN version below 9.6.0, group-query attention with raggged offset is not supported");

    // TODO add version check once fixed
    RETURN_CUDNN_FRONTEND_ERROR_IF(prop_major == 10 && is_ragged && is_dbias,
                                   error_code_t::GRAPH_NOT_SUPPORTED,
                                   "dbias with ragged is not supported for SM Major version 10");

    // validate that datatype is set for the graph
    RETURN_CUDNN_FRONTEND_ERROR_IF(context.get_intermediate_data_type() == DataType_t::NOT_SET,
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "Intermediate tensor data type needs to be set as internal tensors require it.");
    // If dsink is set, sink also needs to be set
    RETURN_CUDNN_FRONTEND_ERROR_IF(outputs.find(output_names::DSINK_TOKEN) != outputs.end() && inputs.find(input_names::SINK_TOKEN) == inputs.end(),
                                   error_code_t::ATTRIBUTE_NOT_SET,
                                   "If dsink is set, sink also needs to be set.");
    // clang-format on

    // Check whether the selected implementation supports the requested features.
    CHECK_CUDNN_FRONTEND_ERROR(verify_sdpa_backward_support_surface_for_implementation(context, implementation));

    return {error_code_t::OK, ""};
}

// Verify that the underlying backward implementation supports all the features in these attributes.
// Unlike `validate_sdpa_backward_support_surface()`, this may be called before validation, so:
//   * don't assume any particular keys already exist in `inputs` or `outputs`
//   * don't assume any tensor dims or strides are already set
// We return error codes directly instead of using `RETURN_CUDNN_FRONTEND_ERROR_IF`
// to avoid unneeded logging when this function is being called in a non-error-generating
// situation (e.g. during auto-select of the SDPA backward implementation).
inline error_t
SDPA_backward_attributes::verify_sdpa_backward_support_surface_for_implementation(
    const detail::Context& context,
    AttentionImplementation_t impl) const {
    auto const has_input = [this](input_names name) {
        auto const it = inputs.find(name);
        return it != inputs.end() && it->second != nullptr;
    };
    auto const has_output = [this](output_names name) {
        auto const it = outputs.find(name);
        return it != outputs.end() && it->second != nullptr;
    };

    // Whether every present Q/K/V/O/dO/dQ/dK/dV I/O tensor uses a dtype within `allowed`. NOT_SET
    // passes: the dtype is resolved from the graph default before real validation re-runs this check.
    auto const io_dtypes_within = [this, &has_input, &has_output](std::unordered_set<DataType_t> const& allowed) {
        auto const ok = [&allowed](DataType_t dt) {
            return dt == DataType_t::NOT_SET || allowed.find(dt) != allowed.end();
        };
        for (auto const name : {input_names::Q, input_names::K, input_names::V, input_names::O, input_names::dO}) {
            if (has_input(name) && !ok(inputs.at(name)->get_data_type())) {
                return false;
            }
        }
        for (auto const name : {output_names::dQ, output_names::dK, output_names::dV}) {
            if (has_output(name) && !ok(outputs.at(name)->get_data_type())) {
                return false;
            }
        }
        return true;
    };

    // Whether every present Q/K/V/O/dO/dQ/dK/dV I/O tensor with a resolved dtype uses the same one.
    auto const io_dtypes_match = [this, &has_input, &has_output]() {
        DataType_t seen = DataType_t::NOT_SET;
        auto const ok   = [&seen](DataType_t dt) {
            if (dt == DataType_t::NOT_SET) {
                return true;
            }
            if (seen == DataType_t::NOT_SET) {
                seen = dt;
            }
            return dt == seen;
        };
        for (auto const name : {input_names::Q, input_names::K, input_names::V, input_names::O, input_names::dO}) {
            if (has_input(name) && !ok(inputs.at(name)->get_data_type())) {
                return false;
            }
        }
        for (auto const name : {output_names::dQ, output_names::dK, output_names::dV}) {
            if (has_output(name) && !ok(outputs.at(name)->get_data_type())) {
                return false;
            }
        }
        return true;
    };

    switch (impl) {
        case AttentionImplementation_t::AUTO:
            // This function should not be called with AUTO.
            return {error_code_t::INVALID_VALUE,
                    "Can't call verify_sdpa_backward_support_surface_for_implementation with impl=AUTO"};
        case AttentionImplementation_t::COMPOSITE:
            // The composite backward node is the historical default and accepts the full attribute
            // surface; its remaining limits are enforced by validate_sdpa_backward_support_surface().
            // Cumulative sequence lengths are a unified-only feature.
            for (auto key : {input_names::CU_SEQ_LEN_Q, input_names::CU_SEQ_LEN_KV}) {
                auto it = inputs.find(key);
                if (it != inputs.end() && it->second != nullptr) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Composite SDPA backward node doesn't support cumulative sequence lengths (CU_SEQ_LEN_Q / "
                            "CU_SEQ_LEN_KV)"};
                }
            }
            // The composite engines convert dQ with Q's 16-bit type on their non-deterministic plans, so a dQ of the
            // other 16-bit type comes out wrong. The deterministic plan on SM10x converts it correctly.
            if (has_input(input_names::Q) && has_output(output_names::dQ)) {
                auto const is_16bit = [](DataType_t dt) {
                    return dt == DataType_t::HALF || dt == DataType_t::BFLOAT16;
                };
                DataType_t const q_type        = inputs.at(input_names::Q)->get_data_type();
                DataType_t const dq_type       = outputs.at(output_names::dQ)->get_data_type();
                bool const sm10x_deterministic = context.get_sm_version() / 10 == 10 && is_deterministic_algorithm;
                if (is_16bit(q_type) && is_16bit(dq_type) && q_type != dq_type && !sm10x_deterministic) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Composite SDPA backward node doesn't support a dQ of the other 16-bit data type than Q "
                            "(FP16 vs BF16), except with the deterministic algorithm on SM10x"};
                }
            }
            break;
        case AttentionImplementation_t::UNIFIED: {
            // The unified SDPA backward is supported from cuDNN 9.30, the release with its full feature set
            // (masks, bias / dBias, score modifiers, dropout, sink, padded and ragged layouts, the deterministic
            // algorithm, FP8 / MXFP8). Earlier releases have parts of it but are not targeted. The backend, not this
            // surface, decides per-architecture availability beyond the layout rule below.
            auto effective_cudnn_ver = std::min(detail::get_backend_version(), detail::get_compiled_version());
            RETURN_CUDNN_FRONTEND_ERROR_IF(effective_cudnn_ver < 93000,
                                           error_code_t::GRAPH_NOT_SUPPORTED,
                                           "Unified SDPA backward node requires cuDNN 9.30.0");

            RETURN_CUDNN_FRONTEND_ERROR_IF(
                context.get_dynamic_shape_enabled(),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "Unified SDPA backward node doesn't support dynamic shape. Use override shape instead.");

            RETURN_CUDNN_FRONTEND_ERROR_IF(
                !io_dtypes_within({DataType_t::HALF, DataType_t::BFLOAT16}),
                error_code_t::GRAPH_NOT_SUPPORTED,
                "Unified SDPA backward node supports only FP16/BF16 Q/K/V/O/dO/dQ/dK/dV I/O; "
                "the requested I/O data type is not supported by the unified implementation.");

            // Padded (per-batch sequence lengths, cu_seqlens) and ragged (THD) layouts reach the unified engine on
            // SM80, SM90, SM100 and SM107.
            int32_t const unified_sm_major = context.get_sm_version() / 10;
            bool const unified_layouts_ok  = unified_sm_major == 10 || unified_sm_major == 9 || unified_sm_major == 8;
            std::unordered_set<SDPA_backward_attributes::input_names> allowed_input_names{input_names::Q,
                                                                                          input_names::K,
                                                                                          input_names::V,
                                                                                          input_names::O,
                                                                                          input_names::dO,
                                                                                          input_names::Stats,
                                                                                          input_names::Attn_scale,
                                                                                          input_names::SINK_TOKEN,
                                                                                          input_names::Bias,
                                                                                          input_names::Seed,
                                                                                          input_names::Offset};
            if (unified_layouts_ok) {
                allowed_input_names.insert(input_names::SEQ_LEN_Q);
                allowed_input_names.insert(input_names::SEQ_LEN_KV);
                allowed_input_names.insert(input_names::CU_SEQ_LEN_Q);
                allowed_input_names.insert(input_names::CU_SEQ_LEN_KV);
            }
            for (const auto& [key, value] : inputs) {
                if (allowed_input_names.find(key) == allowed_input_names.end() && value != nullptr) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Unified SDPA backward node doesn't yet support inputs other than Q, K, V, O, dO, Stats, "
                            "Attn_scale, the sequence lengths, the sink token, the bias and the dropout seed / offset"};
                }
            }

            // dSink and dBias (the gradient of the additive bias applied to the recomputed scores).
            std::unordered_set<SDPA_backward_attributes::output_names> allowed_output_names{
                output_names::dQ, output_names::dK, output_names::dV, output_names::DSINK_TOKEN, output_names::dBias};
            for (const auto& [key, value] : outputs) {
                if (allowed_output_names.find(key) == allowed_output_names.end() && value != nullptr) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Unified SDPA backward node doesn't yet support outputs other than dQ, dK, dV, dSink, "
                            "dBias"};
                }
            }

            if (padding_mask && !unified_layouts_ok) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Unified SDPA backward node doesn't yet support padding masks on this device"};
            }
            // ALiBi, diagonal-band masks (causal, bottom-right causal, sliding window) and the forward score modifier
            // are lowered as a score-modifier subgraph and replayed on the recomputed scores inside the backend
            // kernel; a user-provided backward modifier (score_mod_bprop) has no backend counterpart.
            if (attention_score_modifier_bprop != nullptr) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Unified SDPA backward node doesn't yet support attention_score_modifier_bprop "
                        "(score_mod_bprop); use the composite implementation"};
            }
            // Dropout: the backward regenerates the forward's Philox mask from the seed / offset.
            // Deterministic dQ: via the engine's STAGES knob pinned by the node (kv-ordered workspace reduction on
            // SM90, split dK/dV and dQ kernels on SM10x, the dS workspace with a post-kernel dQ matmul on SM8x /
            // SM12x).
            if (!unified_layouts_ok && (max_total_seq_len_q.has_value() || max_total_seq_len_kv.has_value())) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Unified SDPA backward node doesn't yet support max_total_seq_len_q/kv on this device"};
            }
            for (const auto& [key, value] : inputs) {
                if (!unified_layouts_ok && value != nullptr && value->get_ragged_offset() != nullptr) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Unified SDPA backward node doesn't yet support ragged (packed) layouts on this device"};
                }
            }
            for (const auto& [key, value] : outputs) {
                if (!unified_layouts_ok && value != nullptr && value->get_ragged_offset() != nullptr) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Unified SDPA backward node doesn't yet support ragged (packed) layouts on this device"};
                }
            }

            // The unified engine carries one 16-bit type, Q's, for the kernels and their helper kernels, so a port of
            // the other 16-bit type would be read or written as Q's type. AUTO sends such graphs to the composite node.
            if (!io_dtypes_match()) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Unified SDPA backward node needs Q, K, V, O, dO, dQ, dK and dV to share one data type (all "
                        "FP16 or all BF16)"};
            }

            // The unified engine computes dBias after the main kernel, with the bias's shape, Q's data type and a
            // packed row-major layout. AUTO sends other graphs with dBias to the composite node.
            if (has_output(output_names::dBias)) {
                auto const& dbias        = outputs.at(output_names::dBias);
                auto const& dbias_dim    = dbias->get_dim();
                auto const& dbias_stride = dbias->get_stride();
                DataType_t const io_dtype =
                    has_input(input_names::Q) ? inputs.at(input_names::Q)->get_data_type() : DataType_t::NOT_SET;
                bool const same_dtype = dbias->get_data_type() == DataType_t::NOT_SET ||
                                        io_dtype == DataType_t::NOT_SET || dbias->get_data_type() == io_dtype;
                // The layout may not be configured yet when AUTO is resolved; validation re-runs this check.
                bool const same_shape = dbias_dim.empty() || !has_input(input_names::Bias) ||
                                        inputs.at(input_names::Bias)->get_dim() == dbias_dim;
                bool packed = true;
                if (dbias_stride.size() == dbias_dim.size()) {
                    int64_t expected = 1;
                    for (size_t i = dbias_dim.size(); i-- > 0;) {
                        packed = packed && (dbias_dim[i] == 1 || dbias_stride[i] == expected);
                        expected *= dbias_dim[i];
                    }
                }
                if (!same_dtype || !same_shape || !packed) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Unified SDPA backward node needs dBias to have the shape of the bias, the data type of Q "
                            "and a packed row-major layout"};
                }
            }

            // Ragged (THD) layouts on the unified engine: every one of Q, K, V, O, dO, dQ, dK and dV is ragged or none
            // is, Stats is packed like Q, and the kernels that compute dQ outside the main kernel do not serve a
            // ragged dQ. Those are the deterministic plans on SM10x (and on SM9x when dBias is requested, which keeps
            // the dS workspace) and the d = 256 plan on SM10x. The composite node serves these graphs where it can.
            bool any_ragged = false;
            bool all_ragged = true;
            for (auto const name : {input_names::Q, input_names::K, input_names::V, input_names::O, input_names::dO}) {
                if (has_input(name)) {
                    bool const ragged = inputs.at(name)->get_ragged_offset() != nullptr;
                    any_ragged        = any_ragged || ragged;
                    all_ragged        = all_ragged && ragged;
                }
            }
            for (auto const name : {output_names::dQ, output_names::dK, output_names::dV}) {
                // An output's layout may not be configured yet when AUTO is resolved; validation re-runs this check.
                if (has_output(name) && !outputs.at(name)->get_dim().empty()) {
                    bool const ragged = outputs.at(name)->get_ragged_offset() != nullptr;
                    any_ragged        = any_ragged || ragged;
                    all_ragged        = all_ragged && ragged;
                }
            }
            if (any_ragged && !all_ragged) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Unified SDPA backward node needs ragged (packed) layouts on all of Q, K, V, O, dO, dQ, dK and "
                        "dV, or on none of them"};
            }
            bool const q_ragged =
                has_input(input_names::Q) && inputs.at(input_names::Q)->get_ragged_offset() != nullptr;
            if (q_ragged && has_input(input_names::Stats) &&
                inputs.at(input_names::Stats)->get_ragged_offset() == nullptr) {
                return {error_code_t::GRAPH_NOT_SUPPORTED,
                        "Unified SDPA backward node needs a ragged (packed) Stats tensor for ragged layouts"};
            }
            if (q_ragged) {
                int64_t const d_qk =
                    inputs.at(input_names::Q)->get_dim().size() == 4 ? inputs.at(input_names::Q)->get_dim()[3] : 0;
                if (unified_sm_major == 10 && (is_deterministic_algorithm || d_qk == 256)) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Unified SDPA backward node doesn't yet support ragged (packed) layouts with the "
                            "deterministic algorithm or d = 256 on SM10x"};
                }
                if (unified_sm_major == 9 && is_deterministic_algorithm && has_output(output_names::dBias)) {
                    return {error_code_t::GRAPH_NOT_SUPPORTED,
                            "Unified SDPA backward node doesn't yet support ragged (packed) layouts with the "
                            "deterministic algorithm and dBias on SM9x"};
                }
            }

        } break;
    }

    return {error_code_t::OK, ""};
}

}  // namespace cudnn_frontend::graph
