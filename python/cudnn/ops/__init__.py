# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuDNN operations for PyTorch and JAX.

Public symbols resolve on first attribute access so importing ``cudnn.ops``
requires neither PyTorch nor JAX.
"""

import importlib
import sys
from types import ModuleType
from typing import Any

_OPTIONAL_DEPENDENCY_INSTALL_HINT = "Install with 'pip install nvidia-cudnn-frontend[cutedsl]'"

_LAZY_EXPORTS = {
    "moe_prepare_weights": ("cudnn.moe.batch_invariant.api", "moe_prepare_weights"),
    "moe_forward": ("cudnn.moe.batch_invariant.api", "moe_forward"),
    "gated_delta_net_forward": ("cudnn.linear_attention.batch_invariant.gdn.api", "gated_delta_net_forward"),
    "kimi_delta_attention_forward": ("cudnn.linear_attention.batch_invariant.kda.api", "kimi_delta_attention_forward"),
    "kimi_delta_attention_extend_forward": ("cudnn.linear_attention.batch_invariant.kda.api", "kimi_delta_attention_extend_forward"),
    "kimi_delta_attention_verify_forward": ("cudnn.linear_attention.batch_invariant.kda.api", "kimi_delta_attention_verify_forward"),
    "kimi_delta_attention_accept_tokens": ("cudnn.linear_attention.batch_invariant.kda.api", "kimi_delta_attention_accept_tokens"),
    "kimi_delta_attention_reset_state": ("cudnn.linear_attention.batch_invariant.kda.api", "kimi_delta_attention_reset_state"),
    "sdpa_forward_jax": ("cudnn.sdpa.jax_api", "sdpa_forward_jax"),
    "sdpa_backward_jax": ("cudnn.sdpa.jax_api", "sdpa_backward_jax"),
    "dense_indexer_kl_forward": ("cudnn.simplified_sparse_attention.api", "dense_indexer_kl_forward"),
    "sparse_mla_forward": ("cudnn.sparse_mla.api", "sparse_mla_forward"),
    "simplified_sparse_attention_forward": ("cudnn.simplified_sparse_attention.api", "simplified_sparse_attention_forward"),
    "simplified_sparse_attention_forward_jax": ("cudnn.simplified_sparse_attention.jax_api", "simplified_sparse_attention_forward_jax"),
    "SimplifiedSparseAttentionMetadata": ("cudnn.simplified_sparse_attention.api", "SimplifiedSparseAttentionMetadata"),
    "simplified_sparse_attention_reserve": ("cudnn.simplified_sparse_attention.api", "simplified_sparse_attention_reserve"),
    "simplified_sparse_attention_selected_forward": ("cudnn.simplified_sparse_attention.api", "simplified_sparse_attention_selected_forward"),
    "ragged_grouped_gemm_forward": ("cudnn.gemm.cake.grouped", "ragged_grouped_gemm_forward"),
    "ragged_grouped_gemm_backward": ("cudnn.gemm.cake.grouped", "ragged_grouped_gemm_backward"),
    "dense_gemm_forward": ("cudnn.gemm.cake.dense", "dense_gemm_forward"),
    "dense_gemm_backward": ("cudnn.gemm.cake.dense", "dense_gemm_backward"),
    "gemm_glu_forward": ("cudnn.gemm.cutedsl.dense.swiglu.api", "gemm_glu_forward"),
    "deco_attention_prepare_forward": ("cudnn.deco_attention.api", "deco_attention_prepare_forward"),
    "deco_attention_forward": ("cudnn.deco_attention.api", "deco_attention_forward"),
    "gemm_glu_forward_jax": ("cudnn.gemm.cutedsl.dense.swiglu.jax_api", "gemm_glu_forward_jax"),
    "shared_expert_gemm_forward": ("cudnn.gemm.cutedsl.dense.shared_expert.api", "shared_expert_gemm_forward"),
    "shared_expert_gemm_dglu_backward": ("cudnn.gemm.cutedsl.dense.shared_expert.api", "shared_expert_gemm_dglu_backward"),
    "shared_expert_gemm_workspace_size": ("cudnn.gemm.cutedsl.dense.shared_expert.api", "shared_expert_gemm_workspace_size"),
    "grouped_gemm_dglu_backward": ("cudnn.gemm.cutedsl.grouped.dglu.api", "grouped_gemm_dglu_backward"),
    "grouped_gemm_wgrad_backward": ("cudnn.gemm.cutedsl.grouped.wgrad.api", "grouped_gemm_wgrad_backward"),
    "swiglu_quantize_forward": ("cudnn.gemm.cake.gated_act_mxfp8", "swiglu_quantize_forward"),
    "swiglu_quantize_backward": ("cudnn.gemm.cake.gated_act_mxfp8", "swiglu_quantize_backward"),
    "gated_rmsnorm_forward": ("cudnn.norm.cake.gated_rmsnorm", "gated_rmsnorm_forward"),
    "gated_rmsnorm_backward": ("cudnn.norm.cake.gated_rmsnorm", "gated_rmsnorm_backward"),
    "zero_centered_rmsnorm_forward": ("cudnn.norm.cake.zero_centered_rmsnorm", "zero_centered_rmsnorm_forward"),
    "zero_centered_rmsnorm_backward": ("cudnn.norm.cake.zero_centered_rmsnorm", "zero_centered_rmsnorm_backward"),
    "gqa_attention_forward": ("cudnn.sdpa.cake.api", "gqa_attention_forward"),
    "gqa_attention_backward": ("cudnn.sdpa.cake.api", "gqa_attention_backward"),
    "gqa_attention_workspace_size": ("cudnn.sdpa.cake.api", "gqa_attention_workspace_size"),
    "dsa_sparse_forward": ("cudnn.deepseek_sparse_attention.cake.sparse", "dsa_sparse_forward"),
    "dsa_sparse_backward": ("cudnn.deepseek_sparse_attention.cake.sparse", "dsa_sparse_backward"),
    "dsa_sparse_workspace_size": ("cudnn.deepseek_sparse_attention.cake.sparse", "dsa_sparse_workspace_size"),
    "dsa_prepare_segments": ("cudnn.deepseek_sparse_attention.cake.deterministic", "dsa_prepare_segments"),
    "dsa_det_workspace_size": ("cudnn.deepseek_sparse_attention.cake.deterministic", "dsa_det_workspace_size"),
    "dsa_det_forward": ("cudnn.deepseek_sparse_attention.cake.deterministic", "dsa_det_forward"),
    "dsa_det_backward": ("cudnn.deepseek_sparse_attention.cake.deterministic", "dsa_det_backward"),
    "dsa_indexer_logits": ("cudnn.deepseek_sparse_attention.cake.deterministic", "dsa_indexer_logits"),
    "dsa_indexer_backward": ("cudnn.deepseek_sparse_attention.cake.deterministic", "dsa_indexer_backward"),
    "LmHeadLogprobPlan": ("cudnn.lm_head", "LmHeadLogprobPlan"),
    "lm_head_logprob_jax": ("cudnn.lm_head.jax_api", "lm_head_logprob_jax"),
    "lm_head_logprob_forward_jax": ("cudnn.lm_head.jax_api", "lm_head_logprob_forward_jax"),
    "lm_head_logprob_backward_jax": ("cudnn.lm_head.jax_api", "lm_head_logprob_backward_jax"),
    "prepare_mok_training": ("cudnn.moe_ep.cake", "prepare_mok_training"),
    "create_mok_workspace": ("cudnn.moe_ep.cake", "create_mok_workspace"),
    "quantize_mok_weights": ("cudnn.moe_ep.cake", "quantize_mok_weights"),
    "cutemok_prepare": ("cudnn.moe_ep.cutemok", "cutemok_prepare"),
    "cutemok_forward": ("cudnn.moe_ep.cutemok", "cutemok_forward"),
    "cutemok_backward": ("cudnn.moe_ep.cutemok", "cutemok_backward"),
    "cutemok_quantize_weights": ("cudnn.moe_ep.cutemok", "cutemok_quantize_weights"),
    "cutemok_quantize_input": ("cudnn.moe_ep.cutemok", "cutemok_quantize_input"),
    "CuteMoKConfig": ("cudnn.moe_ep.cutemok", "CuteMoKConfig"),
    "CuteMoKPlan": ("cudnn.moe_ep.cutemok", "CuteMoKPlan"),
    "CuteMoKSplitWeight": ("cudnn.moe_ep.cutemok", "CuteMoKSplitWeight"),
    "qsa_select_forward": ("cudnn.QSA.selection", "qsa_select_forward"),
    "qsa_select_decode_forward": ("cudnn.QSA.selection", "qsa_select_decode_forward"),
    "qsa_select_decode_paged_forward": ("cudnn.QSA.selection_paged", "qsa_select_decode_paged_forward"),
    "qsa_indexed_forward": ("cudnn.QSA.indexed", "qsa_indexed_forward"),
    "qsa_indexed_backward": ("cudnn.QSA.indexed", "qsa_indexed_backward"),
    "qsa_forward": ("cudnn.QSA.api", "qsa_forward"),
    "qsa_backward": ("cudnn.QSA.api", "qsa_backward"),
    "causal_conv1d": (".causal_conv1d", "causal_conv1d"),
    "causal_conv1d_nwh": (".causal_conv1d", "causal_conv1d_nwh"),
    "b2b_causal_conv1d": (".causal_conv1d", "b2b_causal_conv1d"),
    "causal_conv1d_update": ("._causal_conv1d_update", "causal_conv1d_update"),
    "fft_causal_conv1d": (".fft_causal_conv1d", "fft_causal_conv1d"),
    "nvfp4_block_scale_quantize_forward": (".nvfp4", "nvfp4_block_scale_quantize_forward"),
    "nvfp4_block_scale_dequantize_forward": (".nvfp4", "nvfp4_block_scale_dequantize_forward"),
    "mxfp8_quantize_forward": ("cudnn.quantize.batch_invariant", "mxfp8_quantize_forward"),
    "mxfp4_quantize_forward": ("cudnn.quantize.batch_invariant", "mxfp4_quantize_forward"),
    "nvfp4_quantize_forward": ("cudnn.quantize.batch_invariant", "nvfp4_quantize_forward"),
    "nvfp4_qdq_forward": ("cudnn.quantize.nvfp4_qdq", "nvfp4_qdq_forward"),
    "nvfp4_qdq_grouped_forward": ("cudnn.quantize.nvfp4_qdq", "nvfp4_qdq_grouped_forward"),
    "nvfp4_training_quantize_forward": ("cudnn.quantize.nvfp4_training", "nvfp4_training_quantize_forward"),
    "nvfp4_weight_2d_quantize_forward": ("cudnn.quantize.nvfp4_training", "nvfp4_weight_2d_quantize_forward"),
    "rmsnorm_rht_nvfp4_quantize_forward": ("cudnn.quantize.nvfp4_training", "rmsnorm_rht_nvfp4_quantize_forward"),
    "swiglu_nvfp4_quantize_forward": ("cudnn.quantize.nvfp4_training", "swiglu_nvfp4_quantize_forward"),
    "swiglu_nvfp4_quantize_backward": ("cudnn.quantize.nvfp4_training", "swiglu_nvfp4_quantize_backward"),
    "nvfp4_adamw_step_forward": ("cudnn.quantize.nvfp4_training", "nvfp4_adamw_step_forward"),
    "block_sparse_attention_forward": ("cudnn.block_sparse_attention", "block_sparse_attention_forward"),
    "block_sparse_attention_backward": ("cudnn.block_sparse_attention", "block_sparse_attention_backward"),
    "block_sparse_attention_fp8_forward": ("cudnn.block_sparse_attention", "block_sparse_attention_fp8_forward"),
    "block_sparse_attention_backward_metadata": ("cudnn.block_sparse_attention", "block_sparse_attention_backward_metadata"),
    "kpage_prepare_layout": ("cudnn.block_sparse_attention", "kpage_prepare_layout"),
    "KPageLayout": ("cudnn.block_sparse_attention", "KPageLayout"),
    "BsaBackwardMetadata": ("cudnn.block_sparse_attention", "BsaBackwardMetadata"),
    "prepare_kda_cp": ("cudnn.linear_attention.api", "prepare_kda_cp"),
    "kda_cp_forward": ("cudnn.linear_attention.api", "kda_cp_forward"),
    "kda_cp_backward": ("cudnn.linear_attention.api", "kda_cp_backward"),
    "kimi_delta_attention_forward_jax": ("cudnn.linear_attention.jax_api", "kimi_delta_attention_fwd"),
    "kimi_delta_attention_backward_jax": ("cudnn.linear_attention.jax_api", "kimi_delta_attention_bwd"),
    "kimi_delta_attention_summary_forward_jax": ("cudnn.linear_attention.jax_api", "kimi_delta_attention_summary"),
    "kimi_delta_attention_summary_backward_jax": ("cudnn.linear_attention.jax_api", "kimi_delta_attention_summary_bwd"),
    "gated_delta_net_forward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_fwd"),
    "gated_delta_net_backward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_bwd"),
    "gated_delta_net_summary_forward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_summary"),
    "gated_delta_net_summary_backward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_summary_bwd"),
    "gated_delta_net_v2_forward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_v2_fwd"),
    "gated_delta_net_v2_backward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_v2_bwd"),
    "gated_delta_net_v2_summary_forward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_v2_summary"),
    "gated_delta_net_v2_summary_backward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_net_v2_summary_bwd"),
    "gated_delta_product_forward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_product_fwd"),
    "gated_delta_product_backward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_product_bwd"),
    "gated_delta_product_summary_forward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_product_summary"),
    "gated_delta_product_summary_backward_jax": ("cudnn.linear_attention.jax_api", "gated_delta_product_summary_bwd"),
    "mamba2_forward_jax": ("cudnn.linear_attention.jax_api", "mamba2_fwd"),
    "mamba2_backward_jax": ("cudnn.linear_attention.jax_api", "mamba2_bwd"),
    "mamba2_summary_forward_jax": ("cudnn.linear_attention.jax_api", "mamba2_summary"),
    "mamba2_summary_backward_jax": ("cudnn.linear_attention.jax_api", "mamba2_summary_bwd"),
    "block_sparse_attention_forward_jax": ("cudnn.block_sparse_attention.jax_api", "block_sparse_attention_forward"),
    "block_sparse_attention_backward_jax": ("cudnn.block_sparse_attention.jax_api", "block_sparse_attention_backward"),
    "hstu_attention_forward": ("cudnn.hstu.hstu_attention", "hstu_attention_forward"),
    "hstu_attention_backward": ("cudnn.hstu.hstu_attention", "hstu_attention_backward"),
    "hstu_lmsd_forward": ("cudnn.hstu.hstu_lmsd", "hstu_lmsd_forward"),
    "hstu_lmsd_backward": ("cudnn.hstu.hstu_lmsd", "hstu_lmsd_backward"),
    "hstu_attention_forward_jax": ("cudnn.hstu.hstu_attention.jax_api", "hstu_attention_forward"),
    "hstu_attention_backward_jax": ("cudnn.hstu.hstu_attention.jax_api", "hstu_attention_backward"),
    "hstu_lmsd_forward_jax": ("cudnn.hstu.hstu_lmsd.jax_api", "hstu_lmsd_forward"),
    "hstu_lmsd_backward_jax": ("cudnn.hstu.hstu_lmsd.jax_api", "hstu_lmsd_backward"),
    "layer_norm_forward_jax": ("cudnn.norm.jax_api", "layer_norm_forward_jax"),
    "rms_norm_forward_jax": ("cudnn.norm.jax_api", "rms_norm_forward_jax"),
}

# Op families are subpackages; they resolve lazily like the ops above.
_FAMILIES = ("dsa", "mhc", "nsa")

__all__ = [*_LAZY_EXPORTS, *_FAMILIES]


def __getattr__(name: str) -> Any:
    if name in _FAMILIES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module

    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = target
    try:
        value = getattr(importlib.import_module(module_name, __name__), attr_name)
    except ImportError as error:
        from cudnn import _optional_dependency_message

        raise ImportError(_optional_dependency_message(name, error)) from error

    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


class _OpsModule(ModuleType):
    """Keep callable exports stable after importing a same-named implementation."""

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        target = _LAZY_EXPORTS.get(name)
        if target is not None and isinstance(value, ModuleType):
            module_name, attr_name = target
            if value.__name__ == __name__ + module_name:
                value = getattr(value, attr_name)
                super().__setattr__(name, value)
        return value


# Python binds submodules on their parent package, bypassing __getattr__. Resolve
# those bindings on attribute access without importing any optional dependency.
sys.modules[__name__].__class__ = _OpsModule
