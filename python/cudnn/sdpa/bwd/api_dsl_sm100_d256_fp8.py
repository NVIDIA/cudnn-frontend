# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense D256 per-tensor FP8 backward on the warp-specialized D256 MXFP8 chain (dQ, then fused dK/dV).

The two kernels run in per-tensor mode: ``kind::f8f6f4`` MMAs without scale-factor tiles, P and dS quantized with the
graph's scalar scales, and the contraction-major operand views taken from the row-major payloads, so the
``sdpa_fp8_backward`` port set is consumed as declared. Numerics follow ``sdpa_bwd_d512_fp8``.
"""

import math
from types import SimpleNamespace

import torch

from .api_dsl_sm100_d192_fp8 import FP8_AMAX, SdpaBwdDslSm100D192Fp8, _GRAD_DTYPES
from .d128_contract import ACCUMULATION, validate_accumulation_scale, validate_dense_bounds
from .d512_fp8_contract import launch_error

D256_FP8_CCS = ((10, 0), (10, 3))
_D = 256


# (Q/K/V/O, dO) payload dtypes: uniform E4M3, uniform E5M2, or HYBRID (E4M3 with an E5M2 dO).
_PAYLOAD_DTYPES = (
    (torch.float8_e4m3fn, torch.float8_e4m3fn),
    (torch.float8_e5m2, torch.float8_e5m2),
    (torch.float8_e4m3fn, torch.float8_e5m2),
)
_GRAD_DTYPES_D256 = _GRAD_DTYPES + (torch.float8_e5m2,)


class SdpaBwdDslSm100D256Fp8(SdpaBwdDslSm100D192Fp8):
    """D256 MHA/GQA with E4M3, E5M2 or HYBRID payloads, unmasked or top-left causal."""

    _NAME = "sdpa_bwd_sm100_d256_fp8"

    def check_support(self):
        from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
        from cudnn.frost.device import compute_capability, resolve_device
        from .prepared import ROLES, _same_geometry

        def require(condition, reason):
            if not condition:
                raise NotImplementedError(f"{self._NAME}: {reason}")

        installed, version = cutedsl_state()
        require(installed and not cutedsl_too_old(version), f"requires nvidia-cutlass-dsl >= {'.'.join(map(str, CUTEDSL_MIN_VERSION))}; found {version}")
        require(self.q_desc.device.type == "cuda", "Q must reside on CUDA")
        cc = compute_capability(resolve_device(self.q_desc.device))
        require(tuple(cc) in D256_FP8_CCS, f"requires SM100 or SM103 (cc 10.0 / 10.3); got {cc}")
        arch_error = cutedsl_arch_requirement_error(cc)
        require(arch_error is None, arch_error)
        require(not self.thd and not self._thd_ro_spec, "THD / ragged is not supported")
        require(not self._external_delta, "a caller-provided delta is not supported")
        require(not self.seq_q_lens_present and not self.seq_kv_lens_present, "padding masks are not supported")
        require(not self.causal_bottom_right, "bottom-right causal is not supported")
        require(self.window_size_left is None and self.window_size_right is None, "sliding windows are not supported")
        require(all(d is None for d in (self.sink_desc, self.dsink_desc, self.bias_desc, self.dbias_desc)), "sink / dSink and bias / dBias are not supported")
        require(self.tile_m is None and self.tile_n is None, "the kernel has fixed tile geometry")
        for role in ROLES[:9]:
            desc = getattr(self, role + "_desc")
            require(desc.ndim == 4 and all(int(n) > 0 for n in desc.shape), f"{role} requires positive rank-four dimensions")
            require(desc.device == self.q_desc.device, f"{role} must reside on {self.q_desc.device}")
        b, h, sq, d = (int(n) for n in self.q_desc.shape)
        bk, hk, sk, dk = (int(n) for n in self.k_desc.shape)
        require(d == _D and dk == _D and self.v_desc.shape[3] == _D, "D_QK and D_V must equal 256")
        require(b == bk and h >= hk and h % hk == 0, "Q/KV require equal batches and an integral positive head ratio")
        try:
            validate_dense_bounds(b, h, sq, sk)
            validate_accumulation_scale(d**-0.5 if self.scale_softmax is None else self.scale_softmax)
        except ValueError as error:
            require(False, str(error))
        self.dtype, self.do_dtype = self.q_desc.dtype, self.do_desc.dtype
        require((self.dtype, self.do_dtype) in _PAYLOAD_DTYPES, "Q/K/V/O/dO must be uniform E4M3 or E5M2, or E4M3 with an E5M2 dO")
        self.grad_dtype = self.dq_desc.dtype
        require(self.grad_dtype in _GRAD_DTYPES_D256, f"dQ/dK/dV dtype {self.grad_dtype} not in {_GRAD_DTYPES_D256}")
        require(self.dk_desc.dtype == self.grad_dtype and self.dv_desc.dtype == self.grad_dtype, "dQ/dK/dV must share one dtype")
        for role in ROLES[:9]:
            desc = getattr(self, role + "_desc")
            if role == "stats":
                require(tuple(desc.shape) == (b, h, sq, 1) and desc.dtype == torch.float32, "Stats must be FP32 (B, H, S_q, 1)")
                require(desc.is_contiguous(), "Stats must be contiguous")
                continue
            kv_side = role in ("k", "v", "dk", "dv")
            s, heads = (sk, hk) if kv_side else (sq, h)
            expected = (b, heads, s, d)
            want = self.grad_dtype if role in ("dq", "dk", "dv") else self.do_dtype if role == "do" else self.dtype
            require(tuple(desc.shape) == expected and desc.dtype == want, f"{role} must have shape {expected} and dtype {want}")
            require(_same_geometry((desc.shape, desc.stride), (expected, (s * heads * d, d, heads * d, 1))), f"{role} must use compact BSHD storage")
        self.batch_size, self.h_q, self.h_kv = b, h, hk
        self.s_q_max, self.s_k_max = sq, sk
        self.head_dim_qk, self.head_dim_v = d, d
        self.scale_softmax = d**-0.5 if self.scale_softmax is None else float(self.scale_softmax)
        require(math.isfinite(self.scale_softmax) and self.scale_softmax > 0, "attn_scale must be finite and positive")
        error = launch_error(b, h, hk, sq, sk, d)
        require(error is None, error)
        self._implementation = ACCUMULATION
        self._is_supported = True
        return True

    def _kernel_workspace_bytes(self):
        import cutlass

        from .kernels.sm100.d256_mxfp8.common import get_workspace_size

        # delta and scaled LSE only: neither kernel touches the dQ accumulator slot.
        return int(get_workspace_size(self.s_q_max, self.head_dim_qk, self.h_q, self.batch_size, cutlass.Float32, needs_dq_acc=False))

    def scratch_workspace_bytes(self):
        from cudnn.sdpa.fwd.api_dsl import ws_align

        self._ensure_support_checked()
        return ws_align(self._kernel_workspace_bytes())

    def _view_geoms(self):
        """``(S, D, H_r, H_kv, B)`` views of compact BSHD storage; Q head ``h`` reads KV head ``h // H_r``."""
        b, hq, hk, sq, sk, d = self.batch_size, self.h_q, self.h_kv, self.s_q_max, self.s_k_max, self.head_dim_qk
        hr = hq // hk
        q_geom = ((sq, d, hr, hk, b), (hq * d, 1, d, hr * d, sq * hq * d))
        kv_geom = ((sk, d, 1, hk, b), (hk * d, 1, d, d, sk * hk * d))
        lse_geom = ((sq, hr, hk, b), (1, sq, sq * hr, sq * hq))
        return q_geom, kv_geom, lse_geom

    def compile(self):
        import cutlass

        from cudnn.datatypes import _convert_to_cutlass_data_type
        from cudnn.frost.compiled_cache import positional_entry
        from cudnn.frost.device import compute_capability, resolve_device
        from .kernels.sm100.d256_mxfp8 import masks
        from .kernels.sm100.d256_mxfp8.dkdv import BlackwellFmhaBackwardDKDV256
        from .kernels.sm100.d256_mxfp8.dq import BlackwellFmhaBackwardDQ256
        from .kernels.sm100.prepared_mxfp8_host import compile_host_pertensor
        from .prepared import ROLES, BwdLaunchSpec, Operand
        from .prepared_sm100_d128_fp8 import ATTRIBUTES_FP8_D128, ROLES_FP8_D128, _GuardedEntry

        self._ensure_support_checked()
        if self._prepared is not None:
            return
        grad = _convert_to_cutlass_data_type(self.grad_dtype)
        fp8_dtypes = (_convert_to_cutlass_data_type(self.dtype), _convert_to_cutlass_data_type(self.do_dtype))
        b, hq, hk, sq, sk, d = self.batch_size, self.h_q, self.h_kv, self.s_q_max, self.s_k_max, self.head_dim_qk
        # A KV-side tail stays on the window mask (its trip count covers the partial tile); only a Q-side tail needs the residual mask.
        if self.is_causal or sq % 128 == 0:
            mt_dq, mt_dkdv = masks.MaskEnum.WINDOW_MASK, masks.MaskEnum.WINDOW_MASK_BWD
        else:
            mt_dq, mt_dkdv = masks.MaskEnum.RESIDUAL_MASK, masks.MaskEnum.RESIDUAL_MASK_BWD
        store_bits = grad.width if sq == 1 else None
        dq_kernel = BlackwellFmhaBackwardDQ256(
            grad,
            cutlass.Float32,
            (128, 128, d),
            False,
            mt_dq,
            is_persistent=False,
            online_ds_scale=False,
            store_num_bits_per_copy=store_bits,
            pertensor=True,
            fp8_dtypes=fp8_dtypes,
        )
        dkdv_kernel = BlackwellFmhaBackwardDKDV256(
            grad, cutlass.Float32, (128, 128, d), False, mt_dkdv, is_persistent=False, online_ds_scale=False, pertensor=True, fp8_dtypes=fp8_dtypes
        )
        problem = (sq, sk, d, ((hq // hk, hk), b))
        geometry = self._view_geoms()
        workspace = self.scratch_workspace_bytes()
        regions = ((0, (self._kernel_workspace_bytes(),), (1,)),)
        device = resolve_device(self.q_desc.device)
        major, minor = compute_capability(device)
        sm = major * 10 + minor
        requested = tuple(name in self.amax_requested for name in FP8_AMAX)
        key = repr((self._NAME, problem, geometry, regions, self.is_causal, str(self.grad_dtype), sm, requested, str(self.dtype), str(self.do_dtype)))
        with torch.cuda.device(device):
            entry = compile_host_pertensor(dq_kernel, dkdv_kernel, problem, geometry, regions, self.is_causal, grad, sm, requested, key, fp8_dtypes)
        fn = positional_entry(entry)
        if fn is None:
            raise NotImplementedError(f"{self._NAME} requires a positional tvm-ffi entry")
        operands = []
        for role in ROLES[:9]:
            desc = getattr(self, role + "_desc")
            shape, strides = tuple(desc.shape), tuple(desc.stride)
            span = 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))
            operands.append(Operand(str(desc.dtype).split(".")[-1], shape, strides, span, 4 if role == "stats" else 16, desc.dtype.itemsize))
        scalar = Operand("float32", (1,), (1,), 1, 4, 4)
        operands += [scalar] * 12
        operands += [scalar if flag else None for flag in requested]
        self._prepared = BwdLaunchSpec(
            SimpleNamespace(entry=entry, workspace_bytes=workspace, implementation=self._implementation),
            _GuardedEntry(fn, operands, workspace),
            tuple(operands),
            workspace,
            device,
            self.scale_softmax,
            self._NAME,
            roles=ROLES_FP8_D128,
            attributes=ATTRIBUTES_FP8_D128,
            scale_log2=False,
            native_binding=False,
        )
        self._compiled_kernel = self._prepared.artifact
