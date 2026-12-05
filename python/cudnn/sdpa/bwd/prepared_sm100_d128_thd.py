# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed d128 declarations and per-call binding, separate from the dense ABI."""

import re
from functools import partial
from types import SimpleNamespace

from cudnn.frost.compiled_cache import positional_entry
from . import thd_plan
from .prepared import ATTRIBUTES, ROLES, BwdLaunchSpec
from .d128_thd_contract import IMPLEMENTATION, RAGGED_ROLES

THD_ROLES = ROLES[:11] + RAGGED_ROLES
THD_ATTRIBUTES = ATTRIBUTES[:11] + RAGGED_ROLES


def check_support(api):
    """Require positive declared storage capacities; device sequence lengths may be zero."""
    import torch

    from cudnn import _pybind_module
    from cudnn.frost.buffers import cutedsl_state
    from cudnn.frost.device import compute_capability, resolve_device
    from .d128_contract import ACCUMULATION_CCS, ACCUMULATION_PARTS, validate_accumulation_scale

    def require(condition, reason):
        if not condition:
            raise NotImplementedError(f"{api._NAME}: THD {reason}")

    installed, version = cutedsl_state()
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version[1]) if installed and version and version[0] == "nvidia-cutlass-dsl" else None
    require(match is not None and tuple(map(int, match.groups())) >= (4, 8, 0), f"requires nvidia-cutlass-dsl >= 4.8.0; found {version}")
    require(api.q_desc.device.type == "cuda", "Q must reside on CUDA")
    cc = compute_capability(resolve_device(api.q_desc.device))
    require(tuple(cc) in ACCUMULATION_CCS, f"requires {ACCUMULATION_PARTS}; got {cc}")
    require(getattr(getattr(_pybind_module, "_SdpaBwdBinder", None), "supports_zero_workspace", False), "requires prepared backward native binding support")
    require(not api.seq_q_lens_present and not api.seq_kv_lens_present, "lengths use the packed metadata path, not dense padding flags")
    require(not api.causal_bottom_right, "bottom-right causal is not supported")
    require(api.window_size_left is None and api.window_size_right is None, "sliding windows and right-band widening are not supported")
    require(not api.deterministic, "use_deterministic_algorithm is not claimed")
    require(all(d is None for d in (api.sink_desc, api.dsink_desc, api.bias_desc, api.dbias_desc)), "sink / dSink and bias / dBias are not supported")
    require(api.tile_m is None and api.tile_n is None, "the kernel has fixed tile geometry")
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        require(desc.ndim == 4 and all(int(n) > 0 for n in desc.shape), f"{role} requires positive rank-four envelope dimensions")
        require(desc.device == api.q_desc.device, f"{role} must reside on {api.q_desc.device}")
    b, h, sq, d = map(int, api.q_desc.shape)
    bk, hk, sk, dk = map(int, api.k_desc.shape)
    require(d == dk == 128, "D_QK and D_V must equal 128")
    require(b == bk and h == hk, "Q and KV require equal batch and head counts (MHA)")
    require(api.q_desc.dtype in (torch.bfloat16, torch.float16), "only BF16 and FP16 are supported")
    api.batch_size, api.h_q, api.h_kv = b, h, h
    api.s_q_max, api.s_k_max = sq, sk
    api.head_dim_qk = api.head_dim_v = 128
    thd_plan.plan(api, require, io_dtype=api.q_desc.dtype, grad_dtype=api.q_desc.dtype, dq_width=128)
    scale = 128**-0.5 if api.scale_softmax is None else float(api.scale_softmax)
    try:
        validate_accumulation_scale(scale)
    except ValueError as error:
        require(False, str(error))
    api.dtype, api.scale_softmax = api.q_desc.dtype, scale
    api._implementation = IMPLEMENTATION
    api._is_supported = True
    return True


def diag_delete_dq_reduce_add(api):
    """The adapter record's DIAGNOSTIC flag (``SdpaBwdDslSm100D128.diag_delete_dq_reduce_add``), typed: a bool or a ``ValueError``."""
    value = getattr(api, "diag_delete_dq_reduce_add", False)
    if type(value) is not bool:
        raise ValueError(f"{api._NAME}: diag_delete_dq_reduce_add must be a bool; got {type(value).__name__}")
    return value


def compile_plan(api):
    import cutlass
    import torch

    from cudnn.frost.device import compute_capability, resolve_device
    from .kernels.sm100.d128_f16_accum.prepared_host import compile_host_thd as compile_host

    tensors, lengths, offsets = thd_plan.operands(api)
    operands = tensors + lengths + offsets
    device = resolve_device(api.q_desc.device)
    cc = compute_capability(device)
    dtype = cutlass.BFloat16 if api.dtype == torch.bfloat16 else cutlass.Float16
    config = (api.batch_size, api.h_q, bool(api.thd_stats_token_major))
    with torch.cuda.device(device):
        entry = compile_host(
            config, api._thd_origins, api._thd_origin_dtypes, dtype, api.is_causal, cc[0] * 10 + cc[1], diag_delete_dq_reduce_add=diag_delete_dq_reduce_add(api)
        )
    fn = positional_entry(entry)
    if fn is None:
        raise NotImplementedError("d128 THD requires a positional tvm-ffi entry")
    prefix = (api._thd_t_q, api._thd_t_kv, api._thd_t_q_phys, api._thd_t_kv_phys, api.s_q_max, api.s_k_max, api._thd_head_pitch)
    fn = thd_plan.GuardedFrame(partial(fn, *prefix), operands, api._thd_workspace_bytes)
    owner = SimpleNamespace(entry=entry, workspace_bytes=api._thd_workspace_bytes, workspace_regions=api._thd_workspace_regions, implementation=IMPLEMENTATION)
    return BwdLaunchSpec(
        owner,
        fn,
        tuple(operands),
        api._thd_workspace_bytes,
        device,
        api.scale_softmax,
        getattr(api, "_BINDING_NAME", api._NAME),
        length_form=True,
        roles=THD_ROLES,
        attributes=THD_ATTRIBUTES,
        scale_log2=False,
        native_binding=True,
    )
