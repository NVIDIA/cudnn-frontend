# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant expert FFNs for logits or precomputed routing, on SM100, SM103 and SM107."""

from contextlib import nullcontext

import torch

from cudnn._tupledict import TupleDict
from cudnn.quantize.batch_invariant.api import _check_device, _require_cutedsl

_ARCHS = ((10, 0), (10, 3), (10, 7))


def _device(device):
    _check_device(device, "batch-invariant MoE", _ARCHS)
    _require_cutedsl("batch-invariant MoE", device)
    return torch.cuda.device(device)


def _is_strict_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def require_batch_invariant(batch_invariant):
    if batch_invariant is not True:
        raise ValueError(f"unsupported batch_invariant={batch_invariant!r}; expected batch_invariant=True")


def moe_prepare_weights(
    fc1,
    fc2,
    *,
    recipe,
    batch_invariant=False,
    gated=True,
    activation=None,
    activation_params=(),
    hidden_states_scale_global=None,
    intermediate_scale_global=None,
    global_scales=None,
    intermediate="per_token",
    intermediate_scales=None,
    device=None,
    block_scales=None,
    checkpoint_layout=None,
    weight_scales=None,
    input_scales=None,
    intermediate_scales_inv=None,
    gate_first=False,
    inplace=False,
    out=None,
):
    """Prepare expert weights for reuse across batches. fc1 is [E, 2I, H] (up then gate) or [E, I, H], fc2 is [E, H, I].

    recipe is bf16, fp8_per_tensor, nvfp4, mxfp4, mxfp4_mxfp8 or mxfp4_bf16 (weight then activation).
    For mxfp4_bf16 supply floating weights (converted to BF16 per expert) or packed uint8 weights with the last dimension halved
    and block_scales=(fc1_scales, fc2_scales), uint8 UE8M0 with one byte per 32 elements along K.
    For mxfp4_bf16, H and I must be multiples of 128 and at most 65536 for floating weights. Gated FC1 stores up rows first, then gate rows.
    Quantizing floating weights to FP8 requires hidden_states_scale_global and intermediate_scale_global, both encoding multipliers.
    NVFP4 accepts global_scales=(fc1_scales, fc2_scales), intermediate="per_token" or "static", and
    intermediate_scales for the static recipe. FP4 weights may be packed onto an explicit CUDA device.

    Use checkpoint_layout="linear" for prequantized fp8_per_tensor, nvfp4, mxfp4 or mxfp4_mxfp8.
    FP8 takes E4M3 weights, weight_scales (one FP32 dequantization factor per expert for each matrix) and
    input_scales (one dequantization factor per layer input). NVFP4 takes weight_scales and block_scales.
    Both MXFP4 recipes take only block_scales. FP4 codes are packed uint8 and linear scale bytes have one
    entry per 16 (NV) or 32 (MX) K elements. Set gate_first for gate/up order or inplace to consume FC1.
    Use checkpoint_layout="prepared" for trusted interleaved weights and already swizzled FP4 scales.
    Supply both FP8 encoding multipliers or the static NVFP4 intermediate_scales_inv to reuse them directly.
    out reuses the scale buffers of an earlier pack. Use pack.restore_weights() to recover linear weights.
    The returned weight object fixes the activation and numerical recipe of moe_forward. Only batch_invariant=True is served.
    """
    require_batch_invariant(batch_invariant)
    if recipe not in ("bf16", "fp8_per_tensor", "nvfp4", "mxfp4", "mxfp4_mxfp8", "mxfp4_bf16"):
        raise ValueError(f"unsupported MoE recipe {recipe!r}")
    if not isinstance(fc1, torch.Tensor) or not isinstance(fc2, torch.Tensor):
        raise TypeError("fc1 and fc2 must be torch.Tensor expert weights")
    if fc1.ndim != 3 or fc2.ndim != 3 or min(fc1.shape) <= 0 or min(fc2.shape) <= 0:
        raise ValueError("fc1 and fc2 must be nonempty rank-three expert weights")
    if gated and fc1.shape[1] % 2:
        raise ValueError("gated fc1 must have an even number of up and gate rows")
    fp4 = recipe in ("nvfp4", "mxfp4", "mxfp4_mxfp8", "mxfp4_bf16")
    checkpoint = checkpoint_layout is not None
    if checkpoint:
        if recipe in ("bf16", "mxfp4_bf16"):
            raise ValueError(f"checkpoint_layout does not apply to {recipe}")
        if global_scales is not None:
            raise ValueError("checkpoints take weight_scales (dequantization factors), not global_scales")
    elif any(v is not None for v in (weight_scales, input_scales, intermediate_scales_inv, out)) or gate_first or inplace:
        raise ValueError("checkpoint options require checkpoint_layout='linear' or 'prepared'")
    elif block_scales is not None and recipe != "mxfp4_bf16":
        raise ValueError("block_scales applies only to mxfp4_bf16")
    if fc1.device != fc2.device:
        raise ValueError("fc1 and fc2 must be on the same device")
    if not checkpoint and not fp4 and device is not None:
        raise ValueError("device option applies only to FP4 recipes")
    if recipe != "fp8_per_tensor" and (hidden_states_scale_global is not None or intermediate_scale_global is not None):
        raise ValueError("hidden_states_scale_global and intermediate_scale_global apply only to fp8_per_tensor")
    if recipe != "nvfp4" and (
        intermediate != "per_token" or intermediate_scales is not None or global_scales is not None or intermediate_scales_inv is not None
    ):
        raise ValueError("intermediate, intermediate_scales, intermediate_scales_inv and global_scales apply only to nvfp4")
    if not checkpoint and recipe == "fp8_per_tensor" and (hidden_states_scale_global is None or intermediate_scale_global is None):
        raise ValueError("fp8_per_tensor requires hidden_states_scale_global and intermediate_scale_global")
    pack_device = fc1.device if device is None else torch.device(device)
    fc1, fc2 = fc1.detach(), fc2.detach()
    # A packed checkpoint only needs a layout change and can stay on the host.
    host_checkpoint = (checkpoint or block_scales is not None) and pack_device.type == "cpu"
    if host_checkpoint:
        from cudnn.frost.buffers import cutedsl_requirement_error

        error = cutedsl_requirement_error("batch-invariant MoE", require_installed=True)
        if error is not None:
            raise ImportError(error)
    with torch.no_grad(), nullcontext() if host_checkpoint else _device(pack_device):
        common = dict(gated=gated, act=activation, params=activation_params)
        if checkpoint:
            from ._checkpoint import prepare_checkpoint

            return prepare_checkpoint(
                fc1,
                fc2,
                recipe,
                checkpoint_layout,
                pack_device,
                **common,
                gate_first=gate_first,
                inplace=inplace,
                out=out,
                weight_scales=weight_scales,
                input_scales=input_scales,
                block_scales=block_scales,
                hidden_states_scale_global=hidden_states_scale_global,
                intermediate_scale_global=intermediate_scale_global,
                intermediate=intermediate,
                intermediate_scales=intermediate_scales,
                intermediate_scales_inv=intermediate_scales_inv,
            )
        if recipe == "mxfp4_bf16":
            from .api_w4a16 import MoEWeightsW4A16

            return MoEWeightsW4A16.prepare(fc1, fc2, block_scales=block_scales, device=pack_device, **common)
        if recipe == "bf16":
            from ._bf16 import MoEWeights

            return MoEWeights.prepare(fc1, fc2, **common)
        if recipe == "fp8_per_tensor":
            from .api_fp8 import MoEWeightsE4M3

            return MoEWeightsE4M3.prepare(fc1, fc2, hidden_states_scale_global, intermediate_scale_global, **common)
        from .api_fp4 import MoEWeightsFp4, MXFP4, MXFP4W8A, NVFP4

        pair = {"nvfp4": NVFP4, "mxfp4": MXFP4, "mxfp4_mxfp8": MXFP4W8A}[recipe]
        return MoEWeightsFp4.prepare(
            pair,
            fc1,
            fc2,
            **common,
            global_scales=global_scales,
            intermediate=intermediate,
            intermediate_scales=intermediate_scales,
            device=device,
        )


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
    if isinstance(x, tuple) and any(t is not None and (not isinstance(t, torch.Tensor) or t.device != tensor.device) for t in x):
        raise ValueError("activation scales must be tensors on the input device")
    if num_experts is None:
        num_experts = weights.num_experts
    elif not _is_strict_int(num_experts):
        raise TypeError("num_experts must be an integer")
    if not _is_strict_int(offset):
        raise TypeError("local_expert_offset must be an integer")
    if offset < 0 or offset + weights.num_experts > num_experts or num_experts > MAX_E:
        raise ValueError("invalid local_expert_offset or num_experts")
    plan = None
    if logits is not None:
        if ids is not None or scales is not None or packed or k is None:
            raise ValueError("routing_logits requires top_k and excludes precomputed routing")
        if not isinstance(logits, torch.Tensor) or logits.shape != (tensor.shape[0], num_experts) or logits.device != tensor.device:
            raise ValueError("routing_logits must be [T, num_experts] on the input device")
        if not _is_strict_int(k):
            raise TypeError("top_k must be an integer")
        if not 1 <= k <= min(MAX_TOP_K, num_experts):
            raise ValueError(f"top_k must be in [1, {min(MAX_TOP_K, num_experts)}]")
        ids, scales, plan = _route_logits(logits, k, method, bias, factor, weights, offset)
    else:
        if any(v is not None for v in (method, bias, factor, k)):
            raise ValueError("routing method, bias, scaling factor and top_k require routing_logits")
        if (
            not isinstance(ids, torch.Tensor)
            or not isinstance(scales, torch.Tensor)
            or ids.dtype != torch.int32
            or scales.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError("precomputed routing requires int32 topk_ids and bf16 or fp32 topk_weights")
        if ids.ndim != 2 or ids.shape != scales.shape or ids.shape[0] != tensor.shape[0] or not 1 <= ids.shape[1] <= min(MAX_TOP_K, num_experts):
            raise ValueError("topk_ids and topk_weights must be [T, k] with supported k")
        if ids.device != tensor.device or scales.device != tensor.device:
            raise ValueError("topk_ids and topk_weights must be on the input device")
    if offset:
        ids = ids - offset
    dtype = torch.bfloat16 if packed else scales.dtype
    return ids.contiguous(), scales.float().contiguous(), dtype, plan


def moe_forward(
    input,
    weights,
    topk_ids=None,
    topk_weights=None,
    *,
    batch_invariant=False,
    packed=False,
    routing_logits=None,
    top_k=None,
    routing_method=None,
    routing_bias=None,
    routing_scale=None,
    finalize=True,
    local_expert_offset=0,
    num_experts=None,
    sf_layout=None,
):
    """Run the expert FFNs of a routed MoE layer on [T,H] with weights from moe_prepare_weights, whose recipe selects the path.
    Supply [T,k] ids and weights or routing_logits=[T,E] and top_k. packed=True uses BF16 routing-weight rounding.
    bf16 and mxfp4_bf16: BF16 input; local_expert_offset and num_experts select a local shard, and finalize=False returns GEMM2 rows,
    expert weights and the flat token-slot map (-1 for dropped slots).
    fp8_per_tensor: the encoded E4M3 [T,H] matrix.
    nvfp4, mxfp4, mxfp4_mxfp8: BF16 [T,H] or a prepared activation tuple (codes, block_scales[, per_token_scale]);
    sf_layout disambiguates linear and 128x4 FP4 block scales.
    Returns the finalized BF16 output [T,H]. Only batch_invariant=True is served.
    """
    require_batch_invariant(batch_invariant)
    routing = dict(
        packed=packed, routing_logits=routing_logits, top_k=top_k, routing_method=routing_method, routing_bias=routing_bias, routing_scale=routing_scale
    )
    kind = type(weights).__name__
    if kind in ("MoEWeights", "MoEWeightsW4A16"):
        if sf_layout is not None:
            raise ValueError("sf_layout applies only to FP4 or MXFP8 activation packs")
        return bf16_forward(
            input, weights, topk_ids, topk_weights, finalize=finalize, local_expert_offset=local_expert_offset, num_experts=num_experts, **routing
        )
    if kind not in ("MoEWeightsE4M3", "MoEWeightsFp4"):
        raise TypeError("weights must come from moe_prepare_weights")
    if finalize is not True or local_expert_offset != 0 or num_experts is not None:
        raise ValueError("finalize, local_expert_offset and num_experts apply only to bf16 and mxfp4_bf16 weights")
    if kind == "MoEWeightsFp4":
        return fp4_forward(input, weights, topk_ids, topk_weights, sf_layout=sf_layout, **routing)
    if sf_layout is not None:
        raise ValueError("sf_layout applies only to FP4 weights")
    return fp8_per_tensor_forward(input, weights, topk_ids, topk_weights, **routing)


def bf16_forward(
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
    if not isinstance(input, torch.Tensor):
        raise TypeError("input must be a torch.Tensor")
    with _device(input.device):
        from ._bf16 import _check_fused_inputs, fused_moe, MoEWeights

        kind = MoEWeights
        if not isinstance(weights, MoEWeights):
            from .api_w4a16 import MoEWeightsW4A16, fused_moe_w4a16

            if not isinstance(weights, MoEWeightsW4A16):
                raise TypeError("weights must come from moe_prepare_weights")
            weights.validate()
            # Raw device pointers do not carry PyTorch's lazy sign bit.
            for operand in (input, topk_ids, topk_weights, routing_logits, routing_bias, routing_scale):
                if isinstance(operand, torch.Tensor) and operand.is_neg():
                    raise ValueError("mxfp4_bf16 requires resolved inputs, call resolve_neg() on negative views")
            kind = MoEWeightsW4A16
        ids, scales, dtype, plan = _inputs(
            input,
            weights,
            kind,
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
        T, _, _, _, _, output = _check_fused_inputs("fused_moe", input, ids, scales, None, weights.hidden_size, torch.bfloat16, 8, "bf16")
        if T == 0:
            if finalize:
                return TupleDict(output=output)
            return TupleDict(gemm2_output=output, expert_weights=scales.to(dtype), expanded_idx_to_permuted_idx=ids.reshape(-1))
        if kind is MoEWeights:
            res = fused_moe(input, ids, scales, weights, out=output, finalize=finalize, return_intermediates=not finalize, w_round=packed, plan=plan)
        else:
            res = fused_moe_w4a16(
                input, ids, scales, weights, output, plan=plan, finalize=finalize, w_round=packed, num_experts=num_experts or weights.num_experts
            )
        if finalize:
            return TupleDict(output=res)
        _, state = res
        return TupleDict(gemm2_output=state["y"], expert_weights=scales.to(dtype), expanded_idx_to_permuted_idx=state["dest"].reshape(-1))


def fp8_per_tensor_forward(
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
    if not isinstance(input, torch.Tensor):
        raise TypeError("input must be a torch.Tensor")
    with _device(input.device):
        from .api_fp8 import fused_moe_fp8, MoEWeightsE4M3

        ids, scales, _, plan = _inputs(
            input, weights, MoEWeightsE4M3, topk_ids, topk_weights, packed, routing_logits, top_k, routing_method, routing_bias, routing_scale
        )
        return TupleDict(output=fused_moe_fp8(input, ids, scales, weights, w_round=packed, plan=plan))


def fp4_forward(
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
        if not isinstance(tensor, torch.Tensor) or not isinstance(input[1], torch.Tensor):
            raise TypeError("input pack codes and block scales must be torch.Tensor")
    else:
        if sf_layout is not None:
            raise ValueError("sf_layout applies to prequantized input")
        if not isinstance(input, torch.Tensor):
            raise TypeError("input must be a torch.Tensor or an activation pack tuple")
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
