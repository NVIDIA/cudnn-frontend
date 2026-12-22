# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Numerical contract of the MXFP8 MegaMoE rollout and training forward kernels."""

from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute

from ..api import ImplDesc, ProblemDesc
from ..communication.token_protocol import TokenSrcMetadata
from ..kernel_src.schedulers.fc12_scheduler import minimum_phase_interleave_hint
from .bi_arithmetic.activation import ActivationVariant
from .bi_arithmetic.mxfp4_spec import block_amax
from .bi_arithmetic.mxfp8_device import ScalarF32
from .bi_arithmetic.mxfp8_spec import (
    legacy_quantize_block_precast,
    quantization_encoding_scale,
    quantization_scale_value,
)
from .bi_arithmetic.quantized_combine_device import quantize_combine_wire
from .ptx_helpers import cvt_f32x4_to_f8x4_pack_i32


class StaticTrainingFwd:
    """Preserve the 17-argument TVM-FFI ABI for non-persistent MXFP8 kernels.

    Raw loaded functions require every positional argument, even an optional
    tensor that was None at compile time. Only the persistent reducer takes
    a caller-owned live token count.
    """

    def __init__(self, kernel):
        self.kernel = kernel

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_indices: cute.Tensor,
        topk_scores: cute.Tensor,
        fc1_weight,
        fc1_weight_sf,
        fc2_weight,
        fc2_weight_sf,
        output_activation: cute.Tensor,
        fc1_c: Optional[cute.Tensor],
        col_quant_data: Optional[cute.Tensor],
        col_quant_sf: Optional[cute.Tensor],
        overflow_flag: cute.Tensor,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
    ):
        self.kernel(
            activation,
            activation_sf,
            topk_indices,
            topk_scores,
            fc1_weight,
            fc1_weight_sf,
            fc2_weight,
            fc2_weight_sf,
            output_activation,
            fc1_c,
            col_quant_data,
            col_quant_sf,
            overflow_flag,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host,
            stream,
        )


def training_fwd_activation(problem_desc: ProblemDesc, family: str):
    """Resolve only specialized BI recipes, keeping ordinary SwiGLU unchanged."""
    options = {key: problem_desc.get(key) for key in ("swiglu_alpha", "swiglu_beta", "situ_beta", "situ_linear_beta")}
    custom = any(value is not None for value in options.values())
    clamp = problem_desc["gate_up_clamp"]
    legacy = problem_desc.get("legacy_activation", False)
    early = problem_desc.get("apply_topk_at_fc1", True)
    if not problem_desc.get("batch_invariant", False):
        if legacy or custom or not early:
            raise ValueError("MXFP8 custom activations and late routing require batch_invariant=True.")
        return None
    if legacy:
        if family != "next100" or not early or problem_desc["combine_format"].name not in ("bf16", "32e4m3xe8m0"):
            raise ValueError("Legacy MXFP8 requires Blackwell, early routing and BF16 or MXFP8 combine.")
        family = "mxfp8_legacy"
    elif not custom and clamp is None:
        return None
    return ActivationVariant(
        family, "situ" if options["situ_beta"] is not None else "swiglu", gate_up_clamp=clamp, **options
    )


def activation_suffix(variant):
    """Preserve distinct signed zeros and derived FP32 constants in AOT identities."""
    if variant is None:
        return ""
    return f"_{variant.family}_{variant.activation}_" + "".join(bits for _, bits in variant.coefficients)


def _fc1_precast(src, dtype, legacy):
    kind = "mxfp8_e4m3" if dtype is cutlass.Float8E4M3FN else "mxfp8_e5m2"
    values = tuple(src[i] for i in range(32))
    if legacy:
        # The legacy maximum propagates NaNs and its reciprocal has no soft mask.
        return legacy_quantize_block_precast(ScalarF32, values, quant_kind=kind)
    scale = quantization_scale_value(ScalarF32, block_amax(ScalarF32, values), kind)
    encoding = quantization_encoding_scale(ScalarF32, scale)
    return tuple(ScalarF32.mul(value, encoding) for value in values), scale


@cute.jit
def quantize_fc1(src, dst, *, legacy: cutlass.Constexpr[bool]):
    """Quantize a complete logical block32 with the selected MXFP8 arithmetic."""
    scaled, scale = _fc1_precast(src, dst.element_type, legacy)
    packed = cute.recast_tensor(dst, cutlass.Int32)
    for i in cutlass.range_constexpr(0, 32, 4):
        group = cute.make_rmem_tensor(4, cutlass.Float32)
        for j in cutlass.range_constexpr(4):
            group[j] = scaled[i + j]
        packed[i // 4] = cutlass.Int32(cvt_f32x4_to_f8x4_pack_i32(group, dst.element_type))
    return ScalarF32.cvt_out(scale, "ue8m0")


@cute.jit
def store_quantized_combine(acc, args, pool_row, hidden_start, *, wire: cutlass.Constexpr[str]):
    """Round FC2 to BF16, then encode one 32-column group and its local scales."""
    bf16 = cute.make_rmem_tensor((32,), cutlass.BFloat16)
    bf16.store(cute.make_tensor(acc.iterator, cute.make_layout(32)).load().to(cutlass.BFloat16))
    codes, scales = quantize_combine_wire(bf16, combine_dtype=wire)
    if cutlass.const_expr(args.fc2_output_workspace is not None):
        row = cute.slice_(args.fc2_output_workspace, (cutlass.Int64(pool_row), 0, None))
        base = row.iterator
    else:
        metadata = TokenSrcMetadata.load(
            args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_row) * cutlass.Int64(TokenSrcMetadata.nbytes)
        )
        row = cute.slice_(args.combine_output, (cutlass.Int64(metadata.src_token), metadata.src_topk, None))
        base = args.peer_rank_ptr_mapper.map_pointer(row.iterator, metadata.src_rank)
    dst = cute.make_ptr(codes.element_type, (base + hidden_start).toint(), cute.AddressSpace.gmem, assumed_align=16)
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), codes.element_type, num_bits_per_copy=128)
    cute.copy(atom, codes, cute.make_tensor(dst, cute.make_layout(32)))
    # The transport consumes the scale plane on the receiver, even when the
    # epilogue writes the codes directly to the source rank.
    block = 16 if cutlass.const_expr(wire == "nvfp4") else 32
    for i in cutlass.range_constexpr(cute.size(scales)):
        args.fc2_output_sf[cutlass.Int64(pool_row), 0, (0, hidden_start // block + i)] = scales[i]


def validate_training_fwd_batch_invariant(problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
    """Validate the MXFP8 forward arithmetic shared by rollout and training."""
    if problem_desc["quant_kind"] not in ("mxfp8_e4m3", "mxfp8_e5m2"):
        raise ValueError("batch_invariant requires MXFP8 E4M3 or E5M2 operands.")
    if impl_desc.get("skip_topk_reduce", False) and problem_desc["combine_format"].is_quantized:
        raise ValueError("batch_invariant deferred output requires BF16 combine.")
    hidden, gateup = problem_desc["hidden_size"], problem_desc["intermediate_gateup_size"]
    if hidden <= 0 or hidden % 128 or gateup <= 0 or gateup % 256:
        raise ValueError("batch_invariant requires positive hidden and intermediate sizes divisible by 128.")
    world_size, topk = problem_desc["world_size"], problem_desc["topk"]
    if not 1 <= world_size <= TokenSrcMetadata.MAX_RANKS:
        raise ValueError(f"batch_invariant requires world_size in [1, {TokenSrcMetadata.MAX_RANKS}].")
    experts = problem_desc["expert_count"]
    if experts % world_size or not 1 <= topk <= min(32, experts):
        raise ValueError("batch_invariant requires equally sharded experts and 1 <= topk <= min(32, expert_count).")
    route_capacity = world_size * problem_desc["max_tokens_per_rank"] * topk
    # The token router validates the padded pool size when physical capacity is specified.
    if problem_desc.get("data_token_capacity") is None:
        logical_capacity = problem_desc.get("max_recv_size_per_rank")
        if logical_capacity is None or logical_capacity < route_capacity:
            raise ValueError(
                "batch_invariant requires receive capacity for every route (world_size * max_tokens_per_rank * topk)."
            )

    tile = impl_desc["mma_tiler_mnk"]
    if tile not in ((256, 256, 128), (256, 128, 128), (256, 128, 256)):
        raise ValueError("batch_invariant requires a validated MXFP8 MMA tile.")
    if tile[2] == 256 and (hidden % 256 or gateup % 512 or problem_desc["combine_format"].is_quantized):
        raise ValueError("batch_invariant K=256 requires H and I divisible by 256 and BF16 combine.")
    if impl_desc["load_balance_mode"] not in ("static", "atomic_counter"):
        raise ValueError("batch_invariant requires static or atomic_counter load balancing.")
    if impl_desc["token_back_mode"] not in ("epi_warps", "reuse_dispatch_warps", "standalone_warps"):
        raise ValueError("batch_invariant requires a validated token return mode.")
    if impl_desc["epi_flag_batch"] not in ((1, 1), (4, 2)):
        raise ValueError("batch_invariant requires epi_flag_batch=(1, 1) or (4, 2).")
    schedule = impl_desc.get("schedule_mode", "grouped")
    clusters = impl_desc["launch_cluster_count"]
    if schedule == "phase_interleave":
        if impl_desc["load_balance_mode"] != "atomic_counter":
            raise ValueError("phase_interleave requires atomic_counter load balancing.")
        minimum = minimum_phase_interleave_hint(
            blocks_fc1=(gateup + tile[1] - 1) // tile[1],
            blocks_fc2=(hidden + tile[1] - 1) // tile[1],
            launch_cluster_cnt_merge_as_preferred=clusters,
        )
        batch = impl_desc["epi_flag_batch"][0]
        if impl_desc["group_hint"] < (minimum + batch - 1) // batch * batch:
            raise ValueError("phase_interleave group_hint does not cover the FC2 claim wave.")
    elif schedule != "grouped" or impl_desc["group_hint"] != clusters:
        raise ValueError("batch_invariant requires grouped scheduling with group_hint=launch_cluster_count.")
    fixed = {
        "cluster_shape_mnk": (2, 1, 1),
        "use_2cta_instrs": True,
        "acc_dtype": cutlass.Float32,
        "sf_vec_size": 32,
        "token_padding_block": 128,
        "sf_padding_block": 128,
        "force_static_sched": True,
        "clc_bundle_size": None,
        "num_sched_stages": None,
        "fallback_cluster_shape_mn": None,
        "flag_batch": 1,
        "fc2_in_kernel_topk_reduce": False,
        "act_func": "swiglu",
        "use_stg_fc1": False,
        # The fused column store and ring both require use_stg_fc1=True.
        "fuse_routed_col_quant": False,
        "use_stg_fc1_c": False,
        "fc2_use_bulk": False,
        "fc2_tma_stages": None,
        "gate_up_interleaved": True,
    }
    for name, value in fixed.items():
        if impl_desc.get(name, value) != value:
            raise ValueError(f"batch_invariant requires {name}={value!r}, got {impl_desc[name]!r}.")
