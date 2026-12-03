# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage-free plan construction for dense d128 per-tensor FP8 backward."""

from functools import partial
from types import SimpleNamespace

from cudnn.frost.compiled_cache import positional_entry
from cudnn.sdpa.bwd.prepared import ATTRIBUTES, ROLES, BwdLaunchSpec, Operand
from .d128_contract import validate_launch, workspace_layout
from .d128_thd_contract import validate_launch as validate_thd_launch
from .kernels.sm100.prepared_d128_accum_fp8_host import FP8_AMAX, FP8_SCALARS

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
    window = 0 if api.window_size_left is None else int(api.window_size_left) + 1
    if window == 0 and api.head_dim_qk == 128:
        from .kernels.sm100.prepared_d192_fp8_host import compile_host as compile_pair_host, workspace_layout as pair_workspace_layout

        regions, required = pair_workspace_layout(api.batch_size, api.h_q, api.s_q_max)
        compile = partial(compile_pair_host, tuple(geometry), regions, grad_dtype, api.is_causal, cc[0] * 10 + cc[1], requested, 128, 128, ratio)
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
THD_LENGTH_ROLES = ("seq_q", "seq_kv")
THD_ROLES_FP8_D128 = ROLES[:9] + THD_LENGTH_ROLES + FP8_SCALARS + FP8_AMAX
THD_ATTRIBUTES_FP8_D128 = ATTRIBUTES[:9] + ("seq_len_q", "seq_len_kv") + FP8_SCALARS + FP8_AMAX
THD_CCS = ((10, 0), (10, 3))


def check_support_thd(api):
    """Packed THD at D128 on the FP8 pair: per-tensor E4M3, MHA / GQA, top-left causal or unmasked, declared packed totals, the
    nine-port ragged origins.  Device sequence lengths may be zero."""
    import torch

    from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
    from cudnn.frost.device import compute_capability, resolve_device
    from cudnn.sdpa.graph_analyzer import thd_stats_packing
    from .d128_contract import validate_accumulation_scale
    from .d128_thd_contract import KV_PORTS, ORIGIN_PORTS, Q_PORTS, validate_stats_span
    from .kernels.sm100.d192_f16_accum.thd_contract import validate_bounds
    from .kernels.sm100.prepared_d192_fp8_host import thd_workspace_layout

    def require(condition, reason):
        if not condition:
            raise NotImplementedError(f"{api._NAME}: THD {reason}")

    installed, version = cutedsl_state()
    require(installed and not cutedsl_too_old(version), f"requires nvidia-cutlass-dsl >= {'.'.join(map(str, CUTEDSL_MIN_VERSION))}; found {version}")
    require(api.q_desc.device.type == "cuda", "Q must reside on CUDA")
    cc = compute_capability(resolve_device(api.q_desc.device))
    require(tuple(cc) in THD_CCS, f"is served on cc 10.0 / 10.3; got {cc}")
    arch_error = cutedsl_arch_requirement_error(cc)
    require(arch_error is None, arch_error)
    require(not api._external_delta, "a caller-provided delta is not supported")
    require(not api.seq_q_lens_present and not api.seq_kv_lens_present, "lengths use the packed metadata path, not dense padding flags")
    require(not api.causal_bottom_right, "bottom-right causal is not supported")
    require(api.window_size_left is None and api.window_size_right is None, "sliding windows are not supported")
    require(not api.deterministic, "deterministic reductions are not claimed")
    require(all(d is None for d in (api.sink_desc, api.dsink_desc, api.bias_desc, api.dbias_desc)), "sink / dSink and bias / dBias are not supported")
    require(api.tile_m is None and api.tile_n is None, "the kernel has fixed tile geometry")
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        require(desc.ndim == 4 and all(int(n) > 0 for n in desc.shape), f"{role} requires positive rank-four envelope dimensions")
        require(desc.device == api.q_desc.device, f"{role} must reside on {api.q_desc.device}")
    b, h, sq, d = map(int, api.q_desc.shape)
    bk, hk, sk, dk = map(int, api.k_desc.shape)
    require(d == dk == 128 and int(api.v_desc.shape[3]) == 128, "is served at D_QK = D_V = 128")
    require(b == bk and h >= hk and h % hk == 0, "requires equal batch counts and H_q a multiple of H_kv")
    require(api.q_desc.dtype == torch.float8_e4m3fn, "Q must be an E4M3 payload")
    api.dtype = api.q_desc.dtype
    api.grad_dtype = api.dq_desc.dtype
    require(api.grad_dtype in (torch.float8_e4m3fn, torch.bfloat16, torch.float16), f"dQ/dK/dV dtype {api.grad_dtype} is not served")
    require(api.max_total_seq_len_q is not None and api.max_total_seq_len_kv is not None, "requires max_total_seq_len_q and max_total_seq_len_kv")
    require(api.max_total_seq_len_q > 0 and api.max_total_seq_len_kv > 0, "declared packed capacities must be positive")
    declared_q, declared_k = int(api.max_total_seq_len_q), int(api.max_total_seq_len_kv)
    tq, tk = min(b * sq, declared_q), min(b * sk, declared_k)
    ro_spec = api._thd_ro_spec
    require(not set(ro_spec) - set(ORIGIN_PORTS), "ragged offsets name an unknown port")
    tq_phys = declared_q if set(ro_spec) & Q_PORTS else tq
    tk_phys = declared_k if set(ro_spec) & KV_PORTS else tk
    try:
        validate_bounds(b, h, sq, sk, tq, tk, tq_phys, tk_phys)
    except ValueError as error:
        require(False, str(error))
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        if role == "stats":
            require(tuple(desc.shape) == (b, h, sq, 1) and desc.dtype == torch.float32, "Stats must be FP32 (B, H, S_q_max, 1)")
            continue
        kv_side = role in KV_PORTS
        heads, s = (hk, sk) if kv_side else (h, sq)
        want = api.grad_dtype if role in ("dq", "dk", "dv") else api.dtype
        require(tuple(desc.shape) == (b, heads, s, 128) and desc.dtype == want, f"{role} must have its declared envelope and dtype {want}")
        _, sh, ss, sd = map(int, desc.stride)
        require(ss == heads * 128 and (heads == 1 or sh == 128) and sd == 1, f"{role} requires compact packed BSHD rows")
    require(not (api.thd_stats_token_major and api.thd_stats_head_stride), "Stats head stride is head-major-only")
    stats_stride = tuple(map(int, api.stats_desc.stride))
    packing = thd_stats_packing(stats_stride[1], stats_stride[2], h)
    expected_packing = "token_major" if api.thd_stats_token_major else "head_major"
    require(packing == expected_packing or (h == 1 and stats_stride[2] == 1), "Stats strides disagree with the declared packed layout")
    head_pitch = 0 if api.thd_stats_token_major else int(api.thd_stats_head_stride or stats_stride[1])
    require(api.thd_stats_token_major or head_pitch >= tq_phys, "Stats head stride must cover the physical Q-token capacity")
    try:
        validate_stats_span(h, tq_phys if api.thd_stats_token_major else head_pitch)
    except ValueError as error:
        require(False, str(error))
    origin_specs, origin_dtypes = [], []
    for row, port in enumerate(ORIGIN_PORTS):
        if port not in ro_spec:
            origin_specs.append(None)
            origin_dtypes.append(None)
            continue
        item = ro_spec[port]
        require(isinstance(item, (tuple, list)) and len(item) == 2, f"{port} offsets require (dtype, multiplier)")
        dtype, multiplier = item
        require(dtype in (torch.int32, torch.int64), f"{port} ragged offset must be INT32 or INT64")
        require(type(multiplier) is int and 0 < multiplier <= 2**63 - 1, f"{port} ragged offset multiplier must be a positive Int64 integer")
        heads = hk if port in KV_PORTS else h
        token_stride = (h if api.thd_stats_token_major else 1) if port == "stats" else heads * 128
        origin_specs.append((row, multiplier, token_stride))
        origin_dtypes.append(str(dtype).split(".")[-1])
    scale = 128**-0.5 if api.scale_softmax is None else float(api.scale_softmax)
    try:
        validate_accumulation_scale(scale)
    except ValueError as error:
        require(False, str(error))
    api.batch_size, api.h_q, api.h_kv = b, h, hk
    api.s_q_max, api.s_k_max = sq, sk
    api.head_dim_qk = api.head_dim_v = 128
    api.scale_softmax = scale
    api._thd_t_q, api._thd_t_kv = tq, tk
    api._thd_t_q_phys, api._thd_t_kv_phys = tq_phys, tk_phys
    api._thd_head_pitch = head_pitch
    api._thd_origins, api._thd_origin_dtypes = tuple(origin_specs), tuple(origin_dtypes)
    api._thd_workspace_regions, api._thd_workspace_bytes = thd_workspace_layout(b, h, tq)
    api._implementation = "pair_thd"
    api._is_supported = True
    return True


class _GuardedThdEntry:
    """Pointer relationships of the packed frame (nine tensors, two lengths, twelve scalars, four amax, nine origin slots)."""

    def __init__(self, entry, operands, workspace_bytes):
        self.entry = entry
        self.spans = tuple(0 if op is None else op.span * op.itemsize for op in operands)
        self.workspace_bytes = workspace_bytes

    def __call__(self, *frame):
        n = len(self.spans)
        form = frame[n + 2]
        if form not in (0, 1, 2, 3):
            raise ValueError("fp8 pair THD length form must encode the Q and KV prefix bits")
        spans = tuple(span + (4 if i == 9 and form & 1 or i == 10 and form & 2 else 0) for i, span in enumerate(self.spans))
        keep = tuple(range(11)) + tuple(range(n - 9, n))
        validate_thd_launch(tuple(frame[i] for i in keep), tuple(spans[i] for i in keep), frame[n], self.workspace_bytes, frame[n + 1])
        self.entry(*frame)


def compile_plan_thd(api):
    import cutlass
    import torch

    from cudnn.frost.device import compute_capability, resolve_device
    from .d128_thd_contract import KV_PORTS, RAGGED_ROLES
    from .kernels.sm100.prepared_d192_fp8_host import compile_host_thd

    b, h, hk = api.batch_size, api.h_q, api.h_kv
    operands = []
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        if role == "stats":
            if api.thd_stats_token_major:
                shape, strides = (api._thd_t_q_phys, h), (h, 1)
            else:
                shape, strides = (1, h, api._thd_head_pitch), (h * api._thd_head_pitch, api._thd_head_pitch, 1)
            alignment = 4
        else:
            kv_side = role in KV_PORTS
            tokens = api._thd_t_kv_phys if kv_side else api._thd_t_q_phys
            heads = hk if kv_side else h
            shape, strides = (1, tokens, heads, 128), (tokens * heads * 128, heads * 128, 128, 1)
            alignment = 16
        span = 1 + sum((n - 1) * st for n, st in zip(shape, strides))
        operands.append(Operand(str(desc.dtype).split(".")[-1], shape, strides, span, alignment, desc.dtype.itemsize))
    operands += [Operand("int32", (b,), (1,), b, 4, 4, (b, b + 1)) for _ in THD_LENGTH_ROLES]
    scalar = Operand("float32", (1,), (1,), 1, 4, 4)
    operands += [scalar] * len(FP8_SCALARS)
    requested = tuple(name in api.amax_requested for name in FP8_AMAX)
    operands += [scalar if flag else None for flag in requested]
    for name in api._thd_origin_dtypes:
        width = 8 if name == "int64" else 4
        operands.append(None if name is None else Operand(name, (b + 1,), (1,), b + 1, width, width))
    device = resolve_device(api.q_desc.device)
    cc = compute_capability(device)
    grad_dtype = {torch.float8_e4m3fn: cutlass.Float8E4M3FN, torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[api.grad_dtype]
    config = (b, h, hk, bool(api.thd_stats_token_major))
    with torch.cuda.device(device):
        entry = compile_host_thd(config, api._thd_origins, api._thd_origin_dtypes, grad_dtype, api.is_causal, cc[0] * 10 + cc[1], requested)
    fn = positional_entry(entry)
    if fn is None:
        raise NotImplementedError(f"{api._NAME} requires a positional tvm-ffi entry")
    prefix = (api._thd_t_q, api._thd_t_kv, api._thd_t_q_phys, api._thd_t_kv_phys, api.s_q_max, api.s_k_max, api._thd_head_pitch)
    required = api._thd_workspace_bytes
    return BwdLaunchSpec(
        SimpleNamespace(entry=entry, workspace_bytes=required, workspace_regions=api._thd_workspace_regions, implementation=api._implementation),
        _GuardedThdEntry(partial(fn, *prefix), operands, required),
        tuple(operands),
        required,
        device,
        api.scale_softmax,
        api._NAME,
        length_form=True,
        roles=THD_ROLES_FP8_D128 + RAGGED_ROLES,
        attributes=THD_ATTRIBUTES_FP8_D128 + RAGGED_ROLES,
        scale_log2=False,
        native_binding=False,
    )
