# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JAX-native (XLA custom call) entry points for grouped GEMM GLU, built on
:func:`cudnn._jax.call`.

``grouped_gemm_glu_jax_sm100`` serves two modes. With ``b_tensor`` it is the
canonical MXFP8 forward: dense A ``(m, k)``, B ``(experts, n, k)`` and already
MMA-packed scale bytes, running the SM100 or Rubin (SM107) block-scaled GLU
kernel. With ``b_ptrs`` it is the BF16 forward in discrete weight mode. The
per-expert weight pointers travel as a regular device array whose *values* are raw
addresses — the referenced weight buffers are not visible to XLA, so the caller
must keep them alive (and unmoved) across every execution of the traced
computation. ``padded_offsets`` values cannot be host-validated under tracing;
malformed offsets are the caller's responsibility here (the eager wrapper
validates them).
"""

import math
import os
from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.nvgpu import OperandMajorMode

from cudnn.api_base import TupleDict, ceil_div, get_device_type
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.tensor_adapter import framework_dtype, get_compute_capability
from cudnn._jax import call, gemm_operand_spec, neg_inf_init
from ..canonical import kernel_facing_fp4
from ..canonical_jax import (
    check_bf16_dense_inputs,
    check_grouped_shapes,
    check_jax_inputs,
    check_packed_sf_size,
    check_rubin_dsl,
    fp8_dtypes,
    grouped_call,
    output_type,
    sf_array,
    sf_shape,
)
from ..moe_utils import MoEWeightMode
from ..unfused.jax_api import _pointer_count, _prob_spec
from .moe_blockscaled_grouped_gemm_glu_bias import BlockScaledMoEGroupedGemmGluBiasKernel
from .moe_grouped_gemm_glu_bias import MoEGroupedGemmGluBiasBf16Kernel

# cache_key -> (kernel instance, max_active_clusters, workspace_bytes); reusing the
# instance keeps cutlass_call's compile cache warm (its FunctionSpec keys on the
# constexpr kwargs).
_kernel_cache: dict = {}

_output_dtypes = (cutlass.BFloat16, cutlass.Float16, cutlass.Float32)

_JAX_BLOCK_SCALED_ERROR = (
    "the block-scaled grouped GEMM GLU backend is not expressible as JAX arrays "
    "(its scale-factor tensors use an MMA-interleaved layout with no row-major equivalent); "
    "only the BF16 backend supports JAX inputs"
)


@cute.jit
def _grouped_glu_bf16_adapter(stream, a, b_ptrs, padded_offsets, alpha, prob, d, c, workspace, *, kernel, n, k, mac, linear_offset):
    # Discrete-mode b is a raw pointer to the device int64[] of per-expert base
    # addresses; the packed uint8 (or int64) input buffer recasts for free.
    b_arg = cute.recast_ptr(b_ptrs.iterator, dtype=cutlass.Int64)
    kernel(
        a=a,
        b=b_arg,
        n=cutlass.Int32(n),
        k=cutlass.Int32(k),
        b_stride_size=cutlass.Int64(k),  # uniform k-major per-expert (n, k) weights
        b_major_mode=OperandMajorMode.K,
        workspace_ptr=workspace.iterator,
        c=c,
        d=d,
        padded_offsets=padded_offsets,
        alpha=alpha,
        prob=prob,
        bias=None,
        max_active_clusters=mac,
        stream=stream,
        linear_offset=cutlass.Float32(linear_offset),
    )


def grouped_gemm_glu_jax_sm100(
    a_tensor: Any,
    padded_offsets: Any,
    alpha_tensor: Any,
    b_ptrs: Any = None,
    n: Optional[int] = None,
    prob_tensor: Any = None,
    c_dtype: Any = cutlass.BFloat16,
    d_dtype: Any = cutlass.BFloat16,
    acc_dtype: Any = cutlass.Float32,
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    vector_f32: bool = False,
    act_func: str = "swiglu",
    linear_offset: Optional[float] = None,
    generate_c: bool = False,
    use_dynamic_sched: bool = True,
    *,
    b_tensor: Any = None,
    sfa_tensor: Any = None,
    sfb_tensor: Any = None,
    norm_const_tensor: Any = None,
    discrete_col_sfd: bool = False,
    geglu_alpha: float = 1.702,
    glu_clamp_max: float = 7.0,
    glu_clamp_min: float = -7.0,
    sf_vec_size: int = 32,
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
) -> Any:
    """Grouped GEMM GLU forward as an XLA custom call.

    With ``b_tensor``: canonical block-scaled dense weights, eagerly or under
    jax.jit. A (m,k), B (experts,n,k), prob (m,) fp32/bf16, explicit alpha
    (experts,) fp32, and int32 padded_offsets (experts,). Offsets must be
    nondecreasing multiples of 256 within [0,m]; m is padded to 256. A/B are
    MXFP8, or packed FP4 as uint8 with two values per byte, so K is twice the
    array extent. SF buffers contain packed MMA-tiled bytes at any dense rank:
    E8M0 with ``sf_vec_size=32`` for MXFP8 (uint8 bit patterns also accepted),
    E8M0 or E4M3 (NVFP4, ``sf_vec_size=16``) for FP4. MXFP8 inputs take an
    FP8 ``d_dtype`` and norm_const (1,) fp32, and return D, D_col and the
    physical 6-D SFD buffers; ``discrete_col_sfd=True`` packs column scales by
    expert. FP4 inputs take a BF16/FP16 ``d_dtype`` and return D and the
    per-expert amax (experts,1). ``act_func`` is "swiglu", "geglu", or "situglu"; the
    activation scalars are compile-time constants of the traced call. Returns
    a TupleDict with the eager wrapper's keys (C None unless ``generate_c``).
    Rows at or past padded_offsets[-1] are unspecified. Runs the Rubin GLU
    kernel on SM107 and the SM100 kernel otherwise.

    For ``act_func="situglu"``, MXFP8 on SM100/SM103 is required.
    ``situ_beta1`` (gate soft cap, default 4.0) and ``situ_beta2`` (up-branch
    soft cap, default 25.0) must be finite and positive. Both are static
    arguments of the traced JAX call.

    With a BF16 ``b_tensor`` and no scale tensors: canonical BF16 dense weights,
    A (m,k) and B (experts,n,k) bfloat16 with fp32 prob (m,). Returns a
    TupleDict with C (m,n) (None unless ``generate_c``) and D (m,n/2).

    With ``b_ptrs``: BF16 discrete weights.

    Same contract as the eager wrapper's BF16 discrete mode: A ``(m, k, 1)`` k-major
    C-contiguous bfloat16, ``padded_offsets (experts,)`` int32 cumulative 256-aligned
    row offsets, ``alpha (experts,)`` float32, ``prob (m, 1, 1)`` float32, and
    ``b_ptrs`` holding per-expert ``(n, k)`` k-major bfloat16 weight base addresses
    (packed little-endian uint8, 8 bytes per pointer — or int64 with x64 mode).
    ``n`` is the full weight N before the GLU split; ``d`` comes back ``(m, n // 2, 1)``.
    ``linear_offset`` defaults per ``act_func`` (1.0 for ``"geglu"``, 0.0 for
    ``"swiglu"``) and is a compile-time constant of the traced call. Returns
    ``(d_tensor, c_tensor)`` with ``c_tensor`` None unless ``generate_c``. Rows
    at/past ``padded_offsets[-1]`` are unspecified.
    """
    if b_tensor is not None:
        unsupported = {
            "b_ptrs": b_ptrs is not None,
            "n": n is not None,
            "acc_dtype": _convert_to_cutlass_data_type(acc_dtype) is not cutlass.Float32,
            "vector_f32": vector_f32,
        }
        for name, rejected in unsupported.items():
            if rejected:
                raise ValueError(f"{name} is unsupported for the JAX MXFP8 path")
        if _convert_to_cutlass_data_type(getattr(a_tensor, "dtype", None)) is cutlass.BFloat16:
            if any(t is not None for t in (sfa_tensor, sfb_tensor, norm_const_tensor)):
                raise ValueError("BF16 weights do not take scale tensors or norm_const_tensor")
            return bf16_dense_glu_jax(
                a_tensor=a_tensor,
                b_tensor=b_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                prob_tensor=prob_tensor,
                c_dtype=c_dtype,
                d_dtype=d_dtype,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                act_func=act_func,
                linear_offset=linear_offset,
                generate_c=generate_c,
                use_dynamic_sched=use_dynamic_sched,
            )
        return blockscaled_glu_jax(
            a_tensor=a_tensor,
            b_tensor=b_tensor,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            prob_tensor=prob_tensor,
            norm_const_tensor=norm_const_tensor,
            c_dtype=c_dtype,
            d_dtype=d_dtype,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            discrete_col_sfd=discrete_col_sfd,
            act_func=act_func,
            linear_offset=linear_offset,
            geglu_alpha=geglu_alpha,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=glu_clamp_min,
            generate_c=generate_c,
            sf_vec_size=sf_vec_size,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
            use_dynamic_sched=use_dynamic_sched,
        )
    if b_ptrs is None or prob_tensor is None or any(t is not None for t in (sfa_tensor, sfb_tensor, norm_const_tensor)):
        raise ValueError("BF16 discrete weights take b_ptrs and prob_tensor and no scale tensors; pass b_tensor for canonical MXFP8")
    c_dtype = _convert_to_cutlass_data_type(c_dtype)
    d_dtype = _convert_to_cutlass_data_type(d_dtype)
    acc_dtype = _convert_to_cutlass_data_type(acc_dtype)

    if len(a_tensor.shape) != 3 or a_tensor.shape[2] != 1:
        raise ValueError(f"a_tensor must have shape (m, k, 1), got {tuple(a_tensor.shape)}")
    m, k, _ = a_tensor.shape
    if m % 256 != 0:
        raise ValueError(f"a_tensor M dimension must be 256-aligned, got {m}")
    if _convert_to_cutlass_data_type(a_tensor.dtype) is not cutlass.BFloat16:
        raise ValueError(f"a_tensor must have dtype bfloat16, got {a_tensor.dtype}; " + _JAX_BLOCK_SCALED_ERROR)
    if n is None or n <= 0 or n % 64 != 0:
        raise ValueError(f"n must be positive and divisible by 64 for paired GLU blocks, got {n}")
    if c_dtype not in _output_dtypes or d_dtype not in _output_dtypes:
        raise ValueError(f"c_dtype/d_dtype must be BF16, FP16, or FP32, got {c_dtype}/{d_dtype}; " + _JAX_BLOCK_SCALED_ERROR)
    if acc_dtype is not cutlass.Float32:
        raise ValueError(f"acc_dtype must be float32, got {acc_dtype}")
    if act_func not in ("swiglu", "geglu"):
        raise ValueError(f"act_func must be 'swiglu' or 'geglu', got {act_func}")
    if linear_offset is None:
        linear_offset = 1.0 if act_func == "geglu" else 0.0

    expert_cnt = _pointer_count(b_ptrs)
    if expert_cnt <= 0 or expert_cnt > 1024:
        raise ValueError(f"expert count must be in [1, 1024], got {expert_cnt}")
    if tuple(padded_offsets.shape) != (expert_cnt,):
        raise ValueError(f"padded_offsets must have shape ({expert_cnt},), got {tuple(padded_offsets.shape)}")
    if _convert_to_cutlass_data_type(padded_offsets.dtype) is not cutlass.Int32:
        raise ValueError(f"padded_offsets must have dtype int32, got {padded_offsets.dtype}")
    if tuple(alpha_tensor.shape) != (expert_cnt,) or _convert_to_cutlass_data_type(alpha_tensor.dtype) is not cutlass.Float32:
        raise ValueError(f"alpha_tensor must be ({expert_cnt},) float32, got {tuple(alpha_tensor.shape)} {alpha_tensor.dtype}")
    if tuple(prob_tensor.shape) != (m, 1, 1) or _convert_to_cutlass_data_type(prob_tensor.dtype) is not cutlass.Float32:
        raise ValueError(f"prob_tensor must be ({m}, 1, 1) float32, got {tuple(prob_tensor.shape)} {prob_tensor.dtype}")

    use_2cta_instrs = mma_tiler_mn[0] == 256
    cluster_shape_mn = tuple(cluster_shape_mn or ((2, 1) if use_2cta_instrs else (1, 1)))

    if not MoEGroupedGemmGluBiasBf16Kernel.can_implement(
        cutlass.BFloat16,
        c_dtype,
        d_dtype,
        acc_dtype,
        use_2cta_instrs,
        tuple(mma_tiler_mn),
        cluster_shape_mn,
        m,
        n,
        k,
        expert_cnt,
        "k",
        "k",
        "n",
        MoEGroupedGemmGluBiasBf16Kernel.FIX_PAD_SIZE,
    ):
        raise ValueError("Unsupported BF16 grouped GEMM GLU tile, cluster, alignment, or layout configuration")

    cache_key = (
        expert_cnt,
        c_dtype,
        d_dtype,
        acc_dtype,
        tuple(mma_tiler_mn),
        cluster_shape_mn,
        vector_f32,
        act_func,
        generate_c,
        use_dynamic_sched,
    )
    entry = _kernel_cache.get(cache_key)
    if entry is None:
        kernel = MoEGroupedGemmGluBiasBf16Kernel(
            acc_dtype=acc_dtype,
            use_2cta_instrs=use_2cta_instrs,
            mma_tiler_mn=tuple(mma_tiler_mn),
            cluster_shape_mn=cluster_shape_mn,
            vectorized_f32=vector_f32,
            expert_cnt=expert_cnt,
            weight_mode=MoEWeightMode.DISCRETE,
            use_dynamic_sched=use_dynamic_sched,
            act_func=act_func,
            enable_bias=False,
            generate_c=generate_c,
        )
        overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
        mac = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1]) - overlap_margin
        if mac <= 0:
            raise ValueError("max_active_clusters must be > 0 after applying CUDNNFE_CLUSTER_OVERLAP_MARGIN")
        entry = (kernel, mac, max(kernel.get_workspace_bytes(), 1))
        _kernel_cache[cache_key] = entry
    kernel, mac, workspace_bytes = entry

    n_out = n // 2
    operand = gemm_operand_spec()
    d_tensor, c_tensor, _workspace = call(
        _grouped_glu_bf16_adapter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m, n_out, 1), framework_dtype(d_dtype, "jax")),
            jax.ShapeDtypeStruct((m, n, 1), framework_dtype(c_dtype, "jax")),
            jax.ShapeDtypeStruct((workspace_bytes,), jnp.uint8),
        ),
        input_spec=(operand, None, None, None, _prob_spec()),
        output_spec=(operand, operand, None),
        # Only zero what the kernel does not write. Zero-filling an output the
        # kernel overwrites is a full-size device write on every dispatch, and it
        # scales with the output -- the dominant host-visible cost of the JAX path.
        # Nothing here qualifies: the kernel writes d/c over the addressed rows and the
        # descriptor helper writes the workspace before the kernel reads it. Rows at or
        # past padded_offsets[-1] are consequently unspecified, matching what the torch
        # wrapper has always returned from empty_strided.
        kernel=kernel,
        n=int(n),
        k=int(k),
        mac=mac,
        linear_offset=float(linear_offset),
    )(a_tensor, b_ptrs, padded_offsets, alpha_tensor, prob_tensor)

    return d_tensor, (c_tensor if generate_c else None)


kernel_cache = {}
validated_configs = set()


@cute.jit
def grouped_glu_adapter(
    stream,
    a,
    b,
    sfa,
    sfb,
    padded_offsets,
    alpha,
    prob,
    *rest,
    kernel,
    mac,
    low_precision,
    linear_offset,
    geglu_alpha,
    glu_clamp_max,
    glu_clamp_min,
    situ_beta1,
    situ_beta2,
    dynamic=False,
):
    # rest: [norm_const], c, d, then d_col, sfd_row, sfd_col for FP8 output or amax otherwise, then [sched workspace]
    norm_const = rest[0] if cutlass.const_expr(low_precision) else None
    outputs = rest[int(low_precision) :]
    # Dynamic scheduling: the last output is the XLA scratch holding the claim counter (zeroed by the kernel's helper).
    workspace_ptr = cute.make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=128)
    if cutlass.const_expr(dynamic):
        workspace_ptr = outputs[-1].iterator
    d = outputs[1]
    situ_args = {}
    if cutlass.const_expr(kernel.act_func == "situglu"):
        situ_args = dict(situ_beta1=cutlass.Float32(situ_beta1), situ_beta2=cutlass.Float32(situ_beta2))
    kernel(
        a=kernel_facing_fp4(a),
        b=kernel_facing_fp4(b),
        sfb=sfb,
        n=cutlass.Int32(0),
        k=cutlass.Int32(0),
        b_stride_size=cutlass.Int64(0),
        b_major_mode=OperandMajorMode.K,
        workspace_ptr=workspace_ptr,
        c=outputs[0],
        d=d,
        # Without quantization the kernel only needs a D_col descriptor and does not write through it.
        d_col=outputs[2] if cutlass.const_expr(low_precision) else d,
        sfa=sfa,
        sfd_row_tensor=outputs[3] if cutlass.const_expr(low_precision) else None,
        sfd_col_tensor=outputs[4] if cutlass.const_expr(low_precision) else None,
        amax_tensor=None if cutlass.const_expr(low_precision) else outputs[2],
        norm_const_tensor=norm_const,
        padded_offsets=padded_offsets,
        alpha=alpha,
        prob=prob,
        bias=None,
        max_active_clusters=mac,
        stream=stream,
        linear_offset=cutlass.Float32(linear_offset),
        geglu_alpha=cutlass.Float32(geglu_alpha),
        glu_clamp_max=cutlass.Float32(glu_clamp_max),
        glu_clamp_min=cutlass.Float32(glu_clamp_min),
        **situ_args,
    )


def glu_kernel_type():
    if get_device_type() == "rubin":
        check_rubin_dsl()
        from .moe_blockscaled_grouped_gemm_glu_rubin import BlockScaledMoEGroupedGemmGluKernel

        return BlockScaledMoEGroupedGemmGluKernel
    return BlockScaledMoEGroupedGemmGluBiasKernel


def glu_plan(inputs, outputs, mma_tiler_mn, cluster_shape_mn, discrete_col_sfd, act_func, sf_vec_size, situ_beta1=4.0, situ_beta2=25.0, dynamic=False):
    ab_dtype, sf_dtype, k = check_grouped_shapes(inputs, outputs, backward=False, sf_vec_size=sf_vec_size)
    if act_func not in ("swiglu", "geglu", "situglu"):
        raise ValueError(f"act_func must be 'swiglu', 'geglu', or 'situglu' for the JAX block-scaled path, got {act_func!r}")
    if act_func == "situglu":
        if get_compute_capability() not in ((10, 0), (10, 3)):
            raise ValueError("SiTU-GLU is supported only on SM100/SM103")
        if ab_dtype not in fp8_dtypes:
            raise ValueError("JAX SiTU-GLU requires MXFP8 inputs")
        for name, value in (("situ_beta1", situ_beta1), ("situ_beta2", situ_beta2)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
    m = inputs["a"].shape[0]
    experts, n, _ = inputs["b"].shape
    d_dtype = _convert_to_cutlass_data_type(outputs["d"].dtype)
    low_precision = d_dtype in fp8_dtypes
    use_2cta_instrs = mma_tiler_mn[0] == 256
    cluster_shape_mn = tuple(cluster_shape_mn or ((2, 1) if use_2cta_instrs else (1, 1)))
    margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
    config = (
        get_device_type(),
        experts,
        tuple(mma_tiler_mn),
        cluster_shape_mn,
        margin,
        discrete_col_sfd,
        act_func,
        sf_vec_size,
        low_precision,
        float(situ_beta1) if act_func == "situglu" else None,
        bool(dynamic),
    )
    validation_key = (config, tuple((name, tuple(t.shape), str(t.dtype)) for name, t in (*inputs.items(), *outputs.items())))
    if validation_key not in validated_configs:
        check_packed_sf_size(inputs, (("sfa", m, 1), ("sfb", n, experts)), ceil_div(ceil_div(k, sf_vec_size), 4))
        if _convert_to_cutlass_data_type(inputs["prob"].dtype) not in (cutlass.Float32, cutlass.BFloat16):
            raise ValueError("prob must be float32 or bfloat16")
        if experts > 1024:
            raise ValueError(f"expert count must be <= 1024, got {experts}")
        kernel_type = glu_kernel_type()
        if not kernel_type.can_implement(
            ab_dtype,
            sf_dtype,
            sf_vec_size,
            cutlass.Float32,
            d_dtype,
            use_2cta_instrs,
            tuple(mma_tiler_mn),
            cluster_shape_mn,
            m,
            n,
            k,
            experts,
            "k",
            "k",
            "n",
            kernel_type.FIX_PAD_SIZE,
        ):
            raise ValueError("Unsupported grouped GEMM GLU dtype, tile, cluster, alignment, or layout configuration")
        validated_configs.add(validation_key)
    if config not in kernel_cache:
        major, minor = get_compute_capability()
        if major * 10 + minor < 100:
            raise RuntimeError(f"Grouped GEMM GLU requires SM100+ compute capability, but found SM{major}{minor}")
        mac = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1]) - margin
        if mac <= 0:
            raise ValueError("CUDNNFE_CLUSTER_OVERLAP_MARGIN leaves no active clusters")
        kernel = glu_kernel_type()(
            sf_vec_size=sf_vec_size,
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=use_2cta_instrs,
            mma_tiler_mn=tuple(mma_tiler_mn),
            cluster_shape_mn=cluster_shape_mn,
            vectorized_f32=False,
            generate_sfd=low_precision,
            discrete_col_sfd=discrete_col_sfd,
            expert_cnt=experts,
            weight_mode=MoEWeightMode.DENSE,
            act_func=act_func,
            use_dynamic_sched=bool(dynamic),
            **({"situ_beta1": float(situ_beta1)} if act_func == "situglu" else {}),
        )
        kernel_cache[config] = (kernel, mac)
    return kernel_cache[config]


def blockscaled_glu_jax(
    *,
    a_tensor,
    b_tensor,
    sfa_tensor,
    sfb_tensor,
    padded_offsets,
    alpha_tensor,
    prob_tensor,
    norm_const_tensor,
    c_dtype,
    d_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    discrete_col_sfd,
    act_func,
    linear_offset,
    geglu_alpha,
    glu_clamp_max,
    glu_clamp_min,
    generate_c,
    sf_vec_size=32,
    situ_beta1=4.0,
    situ_beta2=25.0,
    use_dynamic_sched=True,
):
    dynamic = bool(use_dynamic_sched)
    low_precision = _convert_to_cutlass_data_type(d_dtype) in fp8_dtypes
    inputs = dict(a=a_tensor, b=b_tensor, sfa=sfa_tensor, sfb=sfb_tensor, padded_offsets=padded_offsets, alpha=alpha_tensor, prob=prob_tensor)
    if low_precision:
        inputs["norm_const"] = norm_const_tensor
    check_jax_inputs(inputs)
    inputs["sfa"] = sf_array(sfa_tensor)
    inputs["sfb"] = sf_array(sfb_tensor)
    m = a_tensor.shape[0]
    experts, n = b_tensor.shape[:2]
    outputs = dict(c=output_type((m, n), c_dtype), d=output_type((m, n // 2), d_dtype))
    if low_precision:
        outputs.update(
            d_col=output_type((m, n // 2), d_dtype),
            sfd_row=output_type(sf_shape(m, n // 2, sf_vec_size), cutlass.Float8E8M0FNU),
            sfd_col=output_type(sf_shape(n // 2, m, sf_vec_size), cutlass.Float8E8M0FNU),
        )
    else:
        outputs["amax"] = output_type((experts, 1), cutlass.Float32)
    kernel, mac = glu_plan(inputs, outputs, mma_tiler_mn, cluster_shape_mn, discrete_col_sfd, act_func, sf_vec_size, situ_beta1, situ_beta2, dynamic)
    if dynamic:
        # Uninitialized XLA scratch for the claim counter; the kernel's helper zeroes it on the same stream before every launch.
        outputs["sched_workspace"] = output_type((max(kernel.get_workspace_bytes(), 4),), cutlass.Uint8)
    if linear_offset is None:
        linear_offset = 1.0 if act_func == "geglu" else 0.0
    result = grouped_call(
        grouped_glu_adapter,
        kernel,
        mac,
        tuple(output_type(t.shape, t.dtype) for t in inputs.values()),
        tuple(outputs.values()),
        initialized=() if low_precision else ((2, neg_inf_init),),
        low_precision=low_precision,
        linear_offset=float(linear_offset),
        geglu_alpha=float(geglu_alpha),
        glu_clamp_max=float(glu_clamp_max),
        glu_clamp_min=float(glu_clamp_min),
        situ_beta1=float(situ_beta1),
        situ_beta2=float(situ_beta2),
        **({"dynamic": True} if dynamic else {}),
    )(*inputs.values())
    return TupleDict(
        c_tensor=result[0] if generate_c else None,
        d_tensor=result[1],
        d_col_tensor=result[2] if low_precision else None,
        amax_tensor=None if low_precision else result[2],
        sfd_row_tensor=result[3] if low_precision else None,
        sfd_col_tensor=result[4] if low_precision else None,
    )


@cute.jit
def grouped_glu_bf16_dense_adapter(stream, a, b, padded_offsets, alpha, prob, c, d, *rest, kernel, mac, linear_offset, dynamic=False):
    # Dynamic scheduling: rest[0] is the XLA scratch holding the claim counter (zeroed by the kernel's helper).
    workspace_ptr = cute.make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=128)
    if cutlass.const_expr(dynamic):
        workspace_ptr = rest[0].iterator
    kernel(
        a=a,
        b=b,
        n=cutlass.Int32(0),
        k=cutlass.Int32(0),
        b_stride_size=cutlass.Int64(0),
        b_major_mode=OperandMajorMode.K,
        workspace_ptr=workspace_ptr,
        c=c,
        d=d,
        padded_offsets=padded_offsets,
        alpha=alpha,
        prob=prob,
        bias=None,
        max_active_clusters=mac,
        stream=stream,
        linear_offset=cutlass.Float32(linear_offset),
    )


def bf16_dense_glu_jax(
    *,
    a_tensor,
    b_tensor,
    padded_offsets,
    alpha_tensor,
    prob_tensor,
    c_dtype,
    d_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    act_func,
    linear_offset,
    generate_c,
    use_dynamic_sched=True,
):
    dynamic = bool(use_dynamic_sched)
    inputs = dict(a=a_tensor, b=b_tensor, padded_offsets=padded_offsets, alpha=alpha_tensor, prob=prob_tensor)
    m, k, experts, n = check_bf16_dense_inputs(inputs)
    c_dtype = _convert_to_cutlass_data_type(c_dtype)
    d_dtype = _convert_to_cutlass_data_type(d_dtype)
    if c_dtype not in _output_dtypes or d_dtype not in _output_dtypes:
        raise ValueError(f"c_dtype/d_dtype must be BF16, FP16, or FP32, got {c_dtype}/{d_dtype}")
    if act_func not in ("swiglu", "geglu"):
        raise ValueError(f"act_func must be 'swiglu' or 'geglu', got {act_func}")
    if linear_offset is None:
        linear_offset = 1.0 if act_func == "geglu" else 0.0
    use_2cta_instrs = mma_tiler_mn[0] == 256
    cluster_shape_mn = tuple(cluster_shape_mn or ((2, 1) if use_2cta_instrs else (1, 1)))
    margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
    config = ("bf16_dense", experts, c_dtype, d_dtype, tuple(mma_tiler_mn), cluster_shape_mn, margin, act_func, generate_c, dynamic)
    if (config, m, n, k) not in validated_configs:
        if n % 64 or not MoEGroupedGemmGluBiasBf16Kernel.can_implement(
            cutlass.BFloat16,
            c_dtype,
            d_dtype,
            cutlass.Float32,
            use_2cta_instrs,
            tuple(mma_tiler_mn),
            cluster_shape_mn,
            m,
            n,
            k,
            experts,
            "k",
            "k",
            "n",
            MoEGroupedGemmGluBiasBf16Kernel.FIX_PAD_SIZE,
        ):
            raise ValueError("Unsupported BF16 grouped GEMM GLU tile, cluster, alignment, or layout configuration")
        validated_configs.add((config, m, n, k))
    if config not in kernel_cache:
        mac = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1]) - margin
        if mac <= 0:
            raise ValueError("CUDNNFE_CLUSTER_OVERLAP_MARGIN leaves no active clusters")
        kernel = MoEGroupedGemmGluBiasBf16Kernel(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=use_2cta_instrs,
            mma_tiler_mn=tuple(mma_tiler_mn),
            cluster_shape_mn=cluster_shape_mn,
            vectorized_f32=False,
            expert_cnt=experts,
            weight_mode=MoEWeightMode.DENSE,
            use_dynamic_sched=dynamic,
            act_func=act_func,
            enable_bias=False,
            generate_c=generate_c,
        )
        kernel_cache[config] = (kernel, mac)
    kernel, mac = kernel_cache[config]
    result = grouped_call(
        grouped_glu_bf16_dense_adapter,
        kernel,
        mac,
        tuple(output_type(t.shape, t.dtype) for t in inputs.values()),
        (output_type((m, n), c_dtype), output_type((m, n // 2), d_dtype))
        # Uninitialized XLA scratch for the claim counter; the kernel's helper zeroes it before every launch.
        + ((output_type((max(kernel.get_workspace_bytes(), 4),), cutlass.Uint8),) if dynamic else ()),
        linear_offset=float(linear_offset),
        **({"dynamic": True} if dynamic else {}),
    )(*inputs.values())
    return TupleDict(
        c_tensor=result[0] if generate_c else None, d_tensor=result[1], d_col_tensor=None, amax_tensor=None, sfd_row_tensor=None, sfd_col_tensor=None
    )
