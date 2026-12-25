# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage-free plan construction for dense d128 per-tensor FP8 backward."""

from functools import partial
from types import SimpleNamespace

from cudnn.frost.compiled_cache import positional_entry
from cudnn.sdpa.bwd.prepared import ATTRIBUTES, ROLES, BwdLaunchSpec, Operand
from . import thd_plan
from .d128_contract import validate_launch, workspace_layout
from .d128_thd_contract import RAGGED_ROLES
from .kernels.sm100.prepared_d128_accum_fp8_host import FP8_AMAX, FP8_SCALARS
from .kernels.sm100.quantized_contract import kernel_window

ROLES_FP8_D128 = ROLES[:9] + FP8_SCALARS + FP8_AMAX
ATTRIBUTES_FP8_D128 = ATTRIBUTES[:9] + FP8_SCALARS + FP8_AMAX
_ALIGN = 256


def grouped_workspace_layout(batch, heads_q, sq, skv, d=128):
    """Aligned-payload-relative regions for the grouped chain: the FP32 dQ accumulator and delta over the rounded S_q, then one bf16 dK and dV partial per Q head."""
    (dq_region, delta_region), _ = workspace_layout(batch, heads_q, sq, d)
    rounded = (sq + 127) // 128 * 128
    base = (4 * batch * rounded * heads_q * d + 4 * batch * heads_q * rounded + _ALIGN - 1) // _ALIGN * _ALIGN
    part_bytes = 2 * batch * skv * heads_q * d
    part_shape = (batch, skv, heads_q, d)
    part_strides = (skv * heads_q * d, heads_q * d, d, 1)
    dk_region = (base, part_shape, part_strides)
    dv_region = (base + (part_bytes + _ALIGN - 1) // _ALIGN * _ALIGN, part_shape, part_strides)
    total = dv_region[0] + part_bytes + _ALIGN - 16
    return (dq_region, delta_region, dk_region, dv_region), total


class _GuardedEntry:

    def __init__(self, entry, operands, workspace_bytes):
        self.entry = entry
        self.spans = tuple(op.span * op.itemsize for op in operands[:9])
        self.workspace_bytes = workspace_bytes

    def __call__(self, *frame):
        validate_launch(frame[:9], self.spans, frame[-3], self.workspace_bytes, frame[-2])
        self.entry(*frame)


def compile_plan(api):
    import cutlass
    import torch

    from cudnn.frost.device import compute_capability, resolve_device

    geometry, operands = [], []
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        if role == "stats":
            b, h, s, _ = desc.shape
            shape, strides = (b, h, s), tuple(desc.stride[:3])
            compact = (h * s, s, 1)
            alignment = 4
        else:
            b, h, s, d = desc.shape
            sb, sh, ss, sd = desc.stride
            shape, strides = (b, s, h, d), (sb, ss, sh, sd)
            compact = (s * h * d, h * d, d, 1)
            alignment = 16
        strides = tuple(want if n == 1 else st for n, st, want in zip(shape, strides, compact))
        geometry.append((shape, strides))
        span = 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))
        operands.append(Operand(str(desc.dtype).split(".")[-1], shape, strides, span, alignment, desc.dtype.itemsize))
    scalar = Operand("float32", (1,), (1,), 1, 4, 4)
    operands += [scalar] * len(FP8_SCALARS)
    requested = tuple(name in api.amax_requested for name in FP8_AMAX)
    operands += [scalar if flag else None for flag in requested]
    device = resolve_device(api.q_desc.device)
    cc = compute_capability(device)
    grad_dtype = {torch.float8_e4m3fn: cutlass.Float8E4M3FN, torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[api.grad_dtype]
    ratio = api.h_q // api.h_kv
    window = kernel_window(api.window_size_left, api.s_q_max, api.s_k_max)
    if api._on_pair(api.head_dim_qk):
        from .kernels.sm100.prepared_d192_fp8_host import compile_host as compile_pair_host, workspace_layout as pair_workspace_layout

        split = api._pair_split
        regions, required = pair_workspace_layout(api.batch_size, api.h_q, api.s_q_max, split, api.h_kv, api.s_k_max, api.head_dim_qk, api.head_dim_v)
        compile = partial(
            compile_pair_host,
            tuple(geometry),
            regions,
            grad_dtype,
            api.is_causal,
            cc[0] * 10 + cc[1],
            requested,
            api.head_dim_qk,
            api.head_dim_qk,
            ratio,
            window,
            split=split,
        )
    elif ratio > 1:
        from .kernels.sm100.prepared_d128_accum_fp8_grouped_host import compile_host as compile_grouped_host

        regions, required = grouped_workspace_layout(api.batch_size, api.h_q, api.s_q_max, api.s_k_max, api.head_dim_qk)
        compile = partial(compile_grouped_host, tuple(geometry), regions, grad_dtype, api.is_causal, cc[0] * 10 + cc[1], requested, ratio, window)
    else:
        from .kernels.sm100.prepared_d128_accum_fp8_host import compile_host as compile_accumulation_host

        regions, required = workspace_layout(api.batch_size, api.h_q, api.s_q_max, api.head_dim_qk)
        compile = partial(compile_accumulation_host, tuple(geometry), regions, grad_dtype, api.is_causal, cc[0] * 10 + cc[1], requested, window)
    with torch.cuda.device(device):
        entry = compile()
    fn = positional_entry(entry)
    if fn is None:
        raise NotImplementedError(f"{api._NAME} requires a positional tvm-ffi entry")
    if required != api.scratch_workspace_bytes():
        raise RuntimeError("dense d128 fp8 compiled workspace disagrees with its advertised size")
    return BwdLaunchSpec(
        SimpleNamespace(entry=entry, workspace_bytes=required, workspace_regions=regions, implementation=api._implementation),
        _GuardedEntry(fn, operands, required),
        tuple(operands),
        required,
        device,
        api.scale_softmax,
        api._NAME,
        roles=ROLES_FP8_D128,
        attributes=ATTRIBUTES_FP8_D128,
        scale_log2=False,
        native_binding=False,
    )


# ---------------------------------------------------------------------------------------------------- packed THD on the pair
THD_ROLES_FP8_D128 = ROLES[:11] + FP8_SCALARS + FP8_AMAX + RAGGED_ROLES
THD_ATTRIBUTES_FP8_D128 = ATTRIBUTES[:11] + FP8_SCALARS + FP8_AMAX + RAGGED_ROLES
THD_CCS = ((10, 0), (10, 3), (10, 7))


def thd_declaration_error(cc, d, window_left, causal, fp8_grads):
    """Why the pair does not serve this packed declaration, or None: D64 / D128 on cc 10.0 / 10.3 (E4M3 gradients at D128
    only, as the pair's dK/dV store), a left window only with top-left causal at D64 (as the dense row), and unwindowed D128
    on cc 10.7 (as the dense pair there)."""
    cc = tuple(cc or ())
    if cc not in THD_CCS:
        return f"THD is served on cc 10.0 / 10.3 / 10.7; got {cc}"
    if d not in (64, 128):
        return "THD is served at D 64 / 128"
    if fp8_grads and d != 128:
        return "THD E4M3 gradients are served at D128 only"
    if window_left is not None and (d != 64 or not causal):
        return "a THD sliding window is served at D64 with top-left causal only"
    if cc == (10, 7) and (d != 128 or window_left is not None):
        return "cc 10.7 serves THD on the unwindowed D128 pair only"
    return None


def check_support_thd(api):
    """Packed THD at D128 on the FP8 pair: per-tensor E4M3, MHA / GQA, top-left causal or unmasked, declared packed totals and
    the nine-port ragged origins (``thd_plan``).  Device sequence lengths may be zero."""
    import torch

    from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
    from cudnn.frost.device import compute_capability, resolve_device
    from .d128_contract import validate_accumulation_scale

    def require(condition, reason):
        if not condition:
            raise NotImplementedError(f"{api._NAME}: THD {reason}")

    installed, version = cutedsl_state()
    require(installed and not cutedsl_too_old(version), f"requires nvidia-cutlass-dsl >= {'.'.join(map(str, CUTEDSL_MIN_VERSION))}; found {version}")
    require(api.q_desc.device.type == "cuda", "Q must reside on CUDA")
    cc = compute_capability(resolve_device(api.q_desc.device))
    arch_error = cutedsl_arch_requirement_error(cc)
    require(arch_error is None, arch_error)
    require(not api._external_delta, "a caller-provided delta is not supported")
    require(not api.seq_q_lens_present and not api.seq_kv_lens_present, "lengths use the packed metadata path, not dense padding flags")
    require(not api.causal_bottom_right, "bottom-right causal is not supported")
    require(api.window_size_right is None, "right-band widening is not supported")
    require(
        api.window_size_left is None or (type(api.window_size_left) is int and api.window_size_left >= 0), "sliding window radius must be a nonnegative integer"
    )
    require(all(d is None for d in (api.sink_desc, api.dsink_desc, api.bias_desc, api.dbias_desc)), "sink / dSink and bias / dBias are not supported")
    require(api.tile_m is None and api.tile_n is None, "the kernel has fixed tile geometry")
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        require(desc.ndim == 4 and all(int(n) > 0 for n in desc.shape), f"{role} requires positive rank-four envelope dimensions")
        require(desc.device == api.q_desc.device, f"{role} must reside on {api.q_desc.device}")
    b, h, sq, d = map(int, api.q_desc.shape)
    bk, hk, sk, dk = map(int, api.k_desc.shape)
    require(d == dk == int(api.v_desc.shape[3]), "requires D_QK = D_V")
    reason = thd_declaration_error(cc, d, api.window_size_left, api.is_causal, api.dq_desc.dtype == torch.float8_e4m3fn)
    require(reason is None, reason)
    require(b == bk and h >= hk and h % hk == 0, "requires equal batch counts and H_q a multiple of H_kv")
    require(api.q_desc.dtype == torch.float8_e4m3fn, "Q must be an E4M3 payload")
    api.dtype, api.grad_dtype = api.q_desc.dtype, api.dq_desc.dtype
    require(api.grad_dtype in (torch.float8_e4m3fn, torch.bfloat16, torch.float16), f"dQ/dK/dV dtype {api.grad_dtype} is not served")
    api.batch_size, api.h_q, api.h_kv = b, h, hk
    api.s_q_max, api.s_k_max = sq, sk
    api.head_dim_qk = api.head_dim_v = d
    thd_plan.plan(api, require, io_dtype=api.dtype, grad_dtype=api.grad_dtype, dq_width=0)
    scale = d**-0.5 if api.scale_softmax is None else float(api.scale_softmax)
    try:
        validate_accumulation_scale(scale)
    except ValueError as error:
        require(False, str(error))
    api.scale_softmax = scale
    api._implementation = "pair_thd"
    api._is_supported = True
    return True


def compile_plan_thd(api):
    import cutlass
    import torch

    from cudnn.frost.device import compute_capability, resolve_device
    from .kernels.sm100.prepared_d192_fp8_host import compile_host_thd

    tensors, lengths, offsets = thd_plan.operands(api)
    scalar = Operand("float32", (1,), (1,), 1, 4, 4)
    requested = tuple(name in api.amax_requested for name in FP8_AMAX)
    operands = tensors + lengths + [scalar] * len(FP8_SCALARS) + [scalar if flag else None for flag in requested] + offsets
    device = resolve_device(api.q_desc.device)
    cc = compute_capability(device)
    grad_dtype = {torch.float8_e4m3fn: cutlass.Float8E4M3FN, torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[api.grad_dtype]
    config = (api.batch_size, api.h_q, api.h_kv, bool(api.thd_stats_token_major))
    with torch.cuda.device(device):
        window = kernel_window(api.window_size_left, api.s_q_max, api.s_k_max)
        entry = compile_host_thd(
            config, api._thd_origins, api._thd_origin_dtypes, grad_dtype, api.is_causal, cc[0] * 10 + cc[1], requested, api.head_dim_qk, window
        )
    fn = positional_entry(entry)
    if fn is None:
        raise NotImplementedError(f"{api._NAME} requires a positional tvm-ffi entry")
    prefix = (api._thd_t_q, api._thd_t_kv, api._thd_t_q_phys, api._thd_t_kv_phys, api.s_q_max, api.s_k_max, api._thd_head_pitch)
    required = api._thd_workspace_bytes
    return BwdLaunchSpec(
        SimpleNamespace(entry=entry, workspace_bytes=required, workspace_regions=api._thd_workspace_regions, implementation=api._implementation),
        thd_plan.GuardedFrame(partial(fn, *prefix), operands, required),
        tuple(operands),
        required,
        device,
        api.scale_softmax,
        api._NAME,
        length_form=True,
        roles=THD_ROLES_FP8_D128,
        attributes=THD_ATTRIBUTES_FP8_D128,
        scale_log2=False,
        native_binding=False,
    )
