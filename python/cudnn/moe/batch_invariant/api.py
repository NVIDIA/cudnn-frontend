# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant expert FFNs for logits or precomputed routing, on SM100, SM103 and SM107."""

import torch

from cudnn._tupledict import TupleDict
from cudnn.quantize.batch_invariant.api import _check_device, _require_cutedsl

_ARCHS = ((10, 0), (10, 3), (10, 7))


def _device(device):
    _check_device(device, "batch-invariant MoE", _ARCHS)
    _require_cutedsl("batch-invariant MoE", device)
    return torch.cuda.device(device)


def prepare_batch_invariant_moe_weights(fc1, fc2, *, recipe, gated=True, activation=None, activation_params=(), **recipe_options):
    """Prepare expert weights for reuse across batches. fc1 is [E, 2I, H] (up then gate) or [E, I, H], fc2 is [E, H, I].

    recipe is bf16, fp8_per_tensor, nvfp4, mxfp4, or mxfp4_mxfp8 (weight then activation).
    FP8 requires hidden_states_scale_global and intermediate_scale_global, both encoding multipliers.
    NVFP4 accepts global_scales=(fc1_scales, fc2_scales), intermediate="per_token" or "static", and
    intermediate_scales for the static recipe. FP4 weights may be packed onto an explicit CUDA device.
    The returned weight object belongs to its forward entry and fixes the activation and numerical recipe.
    """
    if recipe not in ("bf16", "fp8_per_tensor", "nvfp4", "mxfp4", "mxfp4_mxfp8"):
        raise ValueError(f"unsupported MoE recipe {recipe!r}")
    if fc1.ndim != 3 or fc2.ndim != 3 or min(fc1.shape) <= 0 or min(fc2.shape) <= 0:
        raise ValueError("fc1 and fc2 must be nonempty rank-three expert weights")
    if gated and fc1.shape[1] % 2:
        raise ValueError("gated fc1 must have an even number of up and gate rows")
    fp4 = recipe in ("nvfp4", "mxfp4", "mxfp4_mxfp8")
    if fc1.device != fc2.device:
        raise ValueError("fc1 and fc2 must be on the same device")
    device = recipe_options.get("device", fc1.device) if fp4 else fc1.device
    with _device(device):
        common = dict(gated=gated, act=activation, params=activation_params)
        if recipe == "bf16":
            from ._bf16 import MoEWeights

            return MoEWeights.prepare(fc1, fc2, **common, **recipe_options)
        if recipe == "fp8_per_tensor":
            from .api_fp8 import MoEWeightsE4M3

            return MoEWeightsE4M3.prepare(fc1, fc2, **common, **recipe_options)
        from .api_fp4 import MoEWeightsFp4, MXFP4, MXFP4W8A, NVFP4

        pair = {"nvfp4": NVFP4, "mxfp4": MXFP4, "mxfp4_mxfp8": MXFP4W8A}[recipe]
        if not pair.scaled and {"intermediate", "intermediate_scales", "global_scales"}.intersection(recipe_options):
            raise ValueError("intermediate and global scales apply only to NVFP4")
        return MoEWeightsFp4.prepare(pair, fc1, fc2, **common, **recipe_options)


def _route_logits(logits, k, method, bias, factor, weights, offset):
    """For decode, build the expert row map in the routing CTA using the GEMMs' scale packing."""
    from ._bf16 import route, route_plan
    from .route_plan import ROUTE_PLAN_MAX_TOKENS, ROUTE_PLAN_MAX_SLOTS

    tokens = logits.shape[0]
    method = "softmax_renorm" if method is None else method
    if not 0 < tokens <= ROUTE_PLAN_MAX_TOKENS or tokens * k > ROUTE_PLAN_MAX_SLOTS:
        ids, scales = route(logits, k, method, bias, factor)
        return ids, scales, None

    pair = getattr(weights, "pair", None)
    dual, align = pair is not None, 1
    if pair is not None and pair.mixed:
        from ._hardware import part_of
        from .api_fp4 import GROUP_ALIGN
        from .api_mxfp4w8a import mx_class_of
        from .schedule_mxfp4w8a import default_configs_mx
        from .schedule_mxfp8 import packing_for

        configs = default_configs_mx(
            tokens,
            k,
            weights.hidden_size,
            weights.intermediate_size,
            weights.num_experts,
            weights.chain1_quant,
            mx_class_of(logits.device),
            *part_of(logits.device),
        )
        dual = packing_for(*configs) == "dense"
        align = 1 if dual else GROUP_ALIGN

    ids, scales, *plan = route_plan(logits, k, method, bias, factor, align=align, dual=dual, local=(offset, weights.num_experts))
    return ids, scales, plan


def _inputs(x, weights, kind, ids, scales, packed, logits, k, method, bias, factor, offset=0, num_experts=None):
    from .blocks.scheduler import MAX_E
    from .spec import MAX_TOP_K

    if not isinstance(weights, kind):
        raise TypeError("weights must be prepared for this MoE entry")
    tensor = x[0] if isinstance(x, tuple) else x
    w2 = weights.w2 if hasattr(weights, "w2") else weights.w2q
    if tensor.ndim != 2 or tensor.device != w2.device:
        raise ValueError("input must be a matrix on the prepared weights' device")
    hidden = tensor.shape[1] * (2 if tensor.dtype == torch.uint8 else 1)
    if hidden != weights.hidden_size:
        raise ValueError("input hidden size must match the prepared weights")
    if isinstance(x, tuple) and any(t is not None and t.device != tensor.device for t in x):
        raise ValueError("activation scales must be on the input device")
    if num_experts is None:
        num_experts = weights.num_experts
    if offset < 0 or offset + weights.num_experts > num_experts or num_experts > MAX_E:
        raise ValueError("invalid local_expert_offset or num_experts")
    plan = None
    if logits is not None:
        if ids is not None or scales is not None or packed or k is None:
            raise ValueError("routing_logits requires top_k and excludes precomputed routing")
        if logits.shape != (tensor.shape[0], num_experts) or logits.device != tensor.device:
            raise ValueError("routing_logits must be [T, num_experts] on the input device")
        if not 1 <= k <= min(MAX_TOP_K, num_experts):
            raise ValueError(f"top_k must be in [1, {min(MAX_TOP_K, num_experts)}]")
        ids, scales, plan = _route_logits(logits, k, method, bias, factor, weights, offset)
    else:
        if any(v is not None for v in (method, bias, factor, k)):
            raise ValueError("routing method, bias, scaling factor and top_k require routing_logits")
        if ids is None or scales is None or ids.dtype != torch.int32 or scales.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("precomputed routing requires int32 topk_ids and bf16 or fp32 topk_weights")
        if ids.ndim != 2 or ids.shape != scales.shape or ids.shape[0] != tensor.shape[0] or not 1 <= ids.shape[1] <= min(MAX_TOP_K, num_experts):
            raise ValueError("topk_ids and topk_weights must be [T, k] with supported k")
        if ids.device != tensor.device or scales.device != tensor.device:
            raise ValueError("topk_ids and topk_weights must be on the input device")
    if offset:
        ids = ids - offset
    dtype = torch.bfloat16 if packed else scales.dtype
    return ids.contiguous(), scales.float().contiguous(), dtype, plan


def batch_invariant_moe_bf16_forward(
    input,
    weights,
    topk_ids=None,
    topk_weights=None,
    *,
    packed=False,
    routing_logits=None,
    top_k=None,
    routing_method=None,
    routing_bias=None,
    routing_scale=None,
    finalize=True,
    local_expert_offset=0,
    num_experts=None,
):
    """Run BF16 expert FFNs on [T,H]. Supply [T,k] ids and weights or routing_logits=[T,E] and top_k.
    packed=True uses BF16 routing-weight rounding. local_expert_offset and num_experts select a local shard.
    Return output [T,H], or with finalize=False return GEMM2 rows, expert weights and the flat token-slot map (-1 for dropped slots).
    """
    with _device(input.device):
        from ._bf16 import fused_moe, MoEWeights

        ids, scales, dtype, plan = _inputs(
            input,
            weights,
            MoEWeights,
            topk_ids,
            topk_weights,
            packed,
            routing_logits,
            top_k,
            routing_method,
            routing_bias,
            routing_scale,
            local_expert_offset,
            num_experts,
        )
        if input.dtype != torch.bfloat16:
            raise TypeError("input must have dtype bfloat16")
        if input.shape[0] == 0:
            output = input.new_empty(input.shape)
            if finalize:
                return TupleDict(output=output)
            return TupleDict(gemm2_output=output, expert_weights=scales.to(dtype), expanded_idx_to_permuted_idx=ids.reshape(-1))
        res = fused_moe(input, ids, scales, weights, finalize=finalize, return_intermediates=not finalize, w_round=packed, plan=plan)
        if finalize:
            return TupleDict(output=res)
        _, state = res
        return TupleDict(gemm2_output=state["y"], expert_weights=scales.to(dtype), expanded_idx_to_permuted_idx=state["dest"].reshape(-1))


def batch_invariant_moe_fp8_per_tensor_forward(
    input,
    weights,
    topk_ids=None,
    topk_weights=None,
    *,
    packed=False,
    routing_logits=None,
    top_k=None,
    routing_method=None,
    routing_bias=None,
    routing_scale=None,
):
    """Run E4M3 W8A8 expert FFNs with prepared static scales. input is the encoded E4M3 [T,H] matrix.
    Routing arguments have the BF16 forward semantics. Returns the finalized BF16 output [T,H] for a full expert set.
    """
    with _device(input.device):
        from .api_fp8 import fused_moe_fp8, MoEWeightsE4M3

        ids, scales, _, plan = _inputs(
            input, weights, MoEWeightsE4M3, topk_ids, topk_weights, packed, routing_logits, top_k, routing_method, routing_bias, routing_scale
        )
        return TupleDict(output=fused_moe_fp8(input, ids, scales, weights, w_round=packed, plan=plan))


def batch_invariant_moe_fp4_forward(
    input,
    weights,
    topk_ids=None,
    topk_weights=None,
    *,
    packed=False,
    routing_logits=None,
    top_k=None,
    routing_method=None,
    routing_bias=None,
    routing_scale=None,
    sf_layout=None,
):
    """Run NVFP4, MXFP4 or MXFP4-weight/MXFP8-activation FFNs. input is BF16 [T,H] or a prepared activation tuple
    (codes, block_scales[, per_token_scale]). sf_layout disambiguates linear and 128x4 FP4 block scales.
    Routing arguments have the BF16 forward semantics. Returns the finalized BF16 output [T,H] for a full expert set.
    """
    if isinstance(input, tuple):
        if len(input) not in (2, 3):
            raise ValueError("input pack must contain codes, block scales and optionally per-token scales")
        tensor = input[0]
    else:
        if sf_layout is not None:
            raise ValueError("sf_layout applies to prequantized input")
        tensor = input
    with _device(tensor.device):
        from .api_fp4 import fused_moe_fp4, MoEWeightsFp4

        ids, scales, _, plan = _inputs(
            input, weights, MoEWeightsFp4, topk_ids, topk_weights, packed, routing_logits, top_k, routing_method, routing_bias, routing_scale
        )
        if isinstance(input, tuple):
            if weights.pair.scaled and len(input) == 2:
                input = (*input, None)
            elif not weights.pair.scaled and len(input) != 2:
                raise ValueError("MX input pack must contain exactly codes and block scales")
        if weights.pair.mixed:
            from .api_mxfp4w8a import fused_moe_mxfp4w8a

            if sf_layout not in (None, "linear"):
                raise ValueError("the mixed pair requires linear activation scales")
            out = fused_moe_mxfp4w8a(input, ids, scales, weights, w_round=packed, plan=plan)
        else:
            out = fused_moe_fp4(input, ids, scales, weights, round_scales=packed, sf_layout=sf_layout, plan=plan)
        return TupleDict(output=out)
