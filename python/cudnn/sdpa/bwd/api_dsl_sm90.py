# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper dense d64 / d128 / d192x128 backward: the key-owner kernel with the ordered dQ relay behind one prepared pointer entry."""

import math
from contextlib import nullcontext

import torch

from cudnn.sdpa.bwd.api_dsl import SdpaBwdDsl
from .d128_contract import RELAY, relay_group_splits, relay_workspace_layout, validate_dense_bounds, validate_relay_launch

SM90_CC = (9, 0)
SM90_DSL_FLOOR = (4, 8, 0)


class SdpaBwdDslSm90(SdpaBwdDsl):
    """Dense MHA / GQA / MQA at D64 / D128 / D_QK 192 with D_V 128 on cc 9.0, in any non-overlapping B/H/S stride order:
    unmasked or causal in either alignment, BF16 / FP16.

    The key-owner kernel accumulates dK / dV in registers and adds each step's dQ into an FP32 accumulator; a
    deterministic request adds them in a fixed per-query-tile turn order (bitwise repeatable), the default request as
    they are staged. The workspace holds the FP32 dQ accumulator, the delta rows and the turn counters, plus FP32 dK / dV
    partial planes when a default request on an under-filled GQA grid splits each query-head group across CTAs.
    """

    _NAME = "sdpa_bwd_sm90"

    def __init__(
        self,
        sample_q,
        sample_k,
        sample_v,
        sample_o,
        sample_do,
        sample_stats,
        sample_dq,
        sample_dk,
        sample_dv,
        sample_sink=None,
        sample_dsink=None,
        sample_bias=None,
        sample_dbias=None,
        is_causal=False,
        causal_bottom_right=False,
        window_size_left=None,
        window_size_right=None,
        deterministic=False,
        scale_softmax=None,
        tile_m=None,
        tile_n=None,
        seq_kv_lens_present=False,
        seq_q_lens_present=False,
        thd=False,
        max_total_seq_len_q=None,
        max_total_seq_len_kv=None,
        thd_stats_token_major=False,
        thd_stats_head_stride=None,
        thd_ragged_offsets=None,
    ):
        self._thd_ro_spec = dict(thd_ragged_offsets or {})
        super().__init__(
            sample_q,
            sample_k,
            sample_v,
            sample_o,
            sample_do,
            sample_stats,
            sample_dq,
            sample_dk,
            sample_dv,
            sample_sink,
            sample_dsink,
            sample_bias,
            sample_dbias,
            is_causal,
            causal_bottom_right,
            window_size_left,
            window_size_right,
            deterministic,
            scale_softmax,
            tile_m,
            tile_n,
            seq_kv_lens_present,
            seq_q_lens_present,
            thd,
            max_total_seq_len_q,
            max_total_seq_len_kv,
            thd_stats_token_major,
            thd_stats_head_stride,
        )

    def _initialize_implementation(self):
        self._prepared = None
        self._implementation = None

    def check_support(self):
        from cudnn import _pybind_module
        from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
        from cudnn.frost.device import compute_capability, resolve_device
        from cudnn.sdpa.layout import tma_dense_layout_ok

        from .prepared import ROLES

        def require(condition, reason):
            if not condition:
                raise NotImplementedError(f"{self._NAME}: {reason}")

        installed, version = cutedsl_state()
        require(
            installed and not cutedsl_too_old(version, floor=SM90_DSL_FLOOR),
            f"requires nvidia-cutlass-dsl >= {'.'.join(map(str, SM90_DSL_FLOOR))}; found {version}",
        )
        require(self.q_desc.device.type == "cuda", "Q must reside on CUDA")
        cc = compute_capability(resolve_device(self.q_desc.device))
        require(tuple(cc) == SM90_CC, f"requires SM90 (cc 9.0); got {cc}")
        arch_error = cutedsl_arch_requirement_error(cc)
        require(arch_error is None, arch_error)
        binder = getattr(_pybind_module, "_SdpaBwdBinder", None)
        require(getattr(binder, "supports_zero_workspace", False), "requires a frontend extension with zero-workspace backward binding support")
        require(not self.thd and not self._thd_ro_spec, "THD / ragged is not supported")
        require(not self.seq_q_lens_present and not self.seq_kv_lens_present, "padding masks are not supported")
        require(not self.causal_bottom_right or self.is_causal, "bottom-right alignment requires a causal mask")
        require(self.window_size_left is None and self.window_size_right is None, "sliding windows are not supported")
        require(all(d is None for d in (self.sink_desc, self.dsink_desc, self.bias_desc, self.dbias_desc)), "sink / dSink and bias / dBias are not supported")
        require(self.tile_m is None and self.tile_n is None, "the kernel has fixed tile geometry")
        for role in ROLES[:9]:
            desc = getattr(self, role + "_desc")
            require(desc.ndim == 4 and all(int(n) > 0 for n in desc.shape), f"{role} requires positive rank-four dimensions")
            require(desc.device == self.q_desc.device, f"{role} must reside on {self.q_desc.device}")
        b, h, sq, d = self.q_desc.shape
        bk, hk, sk, dk = self.k_desc.shape
        dv = self.v_desc.shape[3]
        require(not self.causal_bottom_right or sq <= sk, "unpadded bottom-right causal requires S_q <= S_kv")
        require(d == dk and (d, dv) in ((64, 64), (128, 128), (192, 128), (256, 256)), "(D_QK, D_V) must be (64, 64), (128, 128), (192, 128) or (256, 256)")
        require(b == bk and hk > 0 and h % hk == 0, "Q and KV require equal batch counts and an integral head ratio")
        try:
            validate_dense_bounds(b, h, sq, sk, None)
            validate_relay_launch(b, h)
        except ValueError as error:
            require(False, str(error))
        self.dtype = self.q_desc.dtype
        require(self.dtype in (torch.bfloat16, torch.float16), "only BF16 and FP16 are supported")
        for role in ROLES[:9]:
            desc = getattr(self, role + "_desc")
            if role == "stats":
                require(tuple(desc.shape) == (b, h, sq, 1) and desc.dtype == torch.float32, "Stats must be FP32 (B, H, S_q, 1)")
                require(desc.is_contiguous(), "Stats must be contiguous")
            else:
                kv = role in ("k", "v", "dk", "dv")
                s = sk if kv else sq
                width = dv if role in ("v", "o", "do", "dv") else d
                expected = (b, hk if kv else h, s, width)
                require(tuple(desc.shape) == expected and desc.dtype == self.dtype, f"{role} must have shape {expected} and Q's dtype")
                require(
                    tma_dense_layout_ok(desc.shape, desc.stride),
                    f"{role} needs non-overlapping dense strides with D stride 1 and 16-byte outer pitches; got stride {tuple(desc.stride)}",
                )
        self.batch_size, self.h_q, self.h_kv = b, h, hk
        self.s_q_max, self.s_k_max = sq, sk
        self.head_dim_qk, self.head_dim_v = d, dv
        self.scale_softmax = d**-0.5 if self.scale_softmax is None else float(self.scale_softmax)
        require(math.isfinite(self.scale_softmax), "attn_scale must be finite")
        from cudnn._device import device_info

        diagonal_offset = (sk - sq if self.causal_bottom_right else 0) if self.is_causal else None
        sms = device_info(resolve_device(self.q_desc.device)).sm_count
        # the split's dK / dV summation order follows the batch count: a deterministic request keeps one CTA per key tile
        self.group_splits = 1 if self.deterministic else relay_group_splits(b, hk, sq, sk, d, h // hk, sms, diagonal_offset)
        self._implementation = RELAY
        self._is_supported = True
        return True

    def compile(self):
        from .prepared_sm90 import compile_plan

        self._ensure_support_checked()
        self._prepared = compile_plan(self)
        self._compiled_kernel = self._prepared.artifact

    def relay_workspace(self):
        """(regions, bytes) of the chain's scratch for the declared problem."""
        self._ensure_support_checked()
        return relay_workspace_layout(self.batch_size, self.h_q, self.s_q_max, self.head_dim_qk, self.h_kv, self.s_k_max, self.head_dim_v, self.group_splits)

    def scratch_workspace_bytes(self):
        return self.relay_workspace()[1]

    def execute(
        self,
        q_tensor,
        k_tensor,
        v_tensor,
        o_tensor,
        do_tensor,
        stats_tensor,
        dq_tensor,
        dk_tensor,
        dv_tensor,
        scale_softmax=None,
        workspace=None,
        current_stream=None,
        **optional,
    ):
        from cudnn._device import ensure_current_context
        from cudnn.sdpa.fwd.prepared import facts_of_tensor
        from .prepared import ROLES, execute

        if self._prepared is None:
            raise RuntimeError(f"{self._NAME}: compile the plan before execute")
        if any(value is not None for value in optional.values()):
            raise ValueError(f"{self._NAME}: optional operands were not compiled into this plan")
        tensors = (q_tensor, k_tensor, v_tensor, o_tensor, do_tensor, stats_tensor, dq_tensor, dk_tensor, dv_tensor)
        facts = dict(zip(ROLES[:9], map(facts_of_tensor, tensors)))
        geometry = tuple((getattr(self, role + "_desc").shape, getattr(self, role + "_desc").stride) for role in ROLES[:9])
        spec = self._prepared
        ws = facts_of_tensor(workspace)
        if ws is None or ws.dtype != "uint8" or not ws.contiguous or ws.span < spec.workspace_bytes or ws.device != (2, spec.device_index):
            raise ValueError(f"{self._NAME} requires {spec.workspace_bytes} bytes of contiguous uint8 workspace on CUDA device {spec.device_index}")
        stream = int(torch.cuda.current_stream(self.q_desc.device).cuda_stream if current_stream is None else current_stream)
        context = nullcontext() if torch.cuda.current_device() == spec.device_index else torch.cuda.device(spec.device_index)
        with context:
            ensure_current_context(stream, spec.device_index)
            execute(spec, facts, ws.ptr, stream, scale=scale_softmax, geometry=geometry)
