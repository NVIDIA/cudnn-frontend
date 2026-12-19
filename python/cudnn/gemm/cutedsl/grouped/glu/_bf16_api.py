# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private BF16 API for the SM100 (and SM90) grouped GEMM GLU kernel."""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from cudnn.api_base import APIBase, TensorDesc
from cudnn._torch_stream import as_torch_stream
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import launch, scratch
from cudnn.frost.workspace import Workspace
from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import _validate_pointer_tensor
from cudnn.tensor_adapter import (
    allocate_byte_workspace,
    canonicalize_unit_dim_strides,
    cuda_is_available,
    default_stream,
    detect_framework,
    get_compute_capability,
    has_tcgen05,
    has_wgmma,
    get_data_ptr,
    get_device,
    get_shape,
    is_torch_tensor,
)

from ..backend_utils import debug_validate_offsets, debug_validate_pointer_values, kernel_stream, reject_streaming_options, streaming_kernel_options
from ..canonical import canonical_b_fake, canonical_mx_fake, canonical_prob_fake, live_kernel_view, normalize_b, normalize_mx, normalize_prob, validate_once
from ..moe_kernel_helpers import check_streaming_signal_capacity, check_streaming_signal_workspace, streaming_signal_workspace_offsets
from ..moe_utils import MoEWeightMode
from ..glu_layout import validate_glu_layout
from .moe_grouped_gemm_glu_bias import MoEGroupedGemmGluBiasBf16Kernel
from .moe_grouped_gemm_glu_sm90 import MoEGroupedGemmGluBf16KernelSm90
from ..unfused.moe_grouped_gemm_sm90 import check_pingpong_tile, default_mma_tiler, use_pingpong


def _output_dtypes():
    return [cutlass.BFloat16, cutlass.Float16, cutlass.Float32]


class GroupedGemmGluBf16API(APIBase):
    """Descriptor-first lifecycle API for BF16 GLU forward."""

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_b: Optional[torch.Tensor] = None,
        sample_bias: Optional[torch.Tensor] = None,
        sample_prob: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Optional[Tuple[int, int]] = None,
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        vector_f32: bool = False,
        m_aligned: int = 256,
        generate_c: bool = False,
        act_func: str = "swiglu",
        b_major: str = "k",
        use_dynamic_sched: bool = False,
        glu_layout: str = "interleaved_32",
        arch: str = "sm100",
        situ_beta1: float = 4.0,
        streaming_signal_capacity: Optional[int] = None,
        device_layout: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
    ) -> None:
        if acc_dtype is None:
            acc_dtype = cutlass.Float32
        super().__init__()
        self._warn_experimental_api()
        self._framework = detect_framework(sample_a)
        # Streaming input options of the SM90 kernel (docs/operations/moe/streaming_signal_contract.md, section 4d).
        self.streaming_options = streaming_kernel_options(
            streaming_signal_capacity=streaming_signal_capacity,
            device_layout=device_layout,
            use_pdl=use_pdl,
            launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
        )
        check_streaming_signal_capacity(streaming_signal_capacity, sample_a)
        self.streaming_signal_capacity = streaming_signal_capacity

        if sample_b is not None and num_experts is None:
            self.weight_mode = MoEWeightMode.DENSE
        elif sample_b is None and num_experts is not None:
            self.weight_mode = MoEWeightMode.DISCRETE
            if b_shape is None or b_dtype is None:
                raise ValueError("b_shape and b_dtype are required in discrete mode")
        else:
            raise ValueError("Provide sample_b for dense mode or (num_experts, b_shape, b_dtype) " "for discrete mode, but not both")

        # execute() checks operand metadata once per distinct signature; see validate_live_operands.
        self._validated_signatures: dict = {}
        self._launch_stream_cache: dict = {}
        self.canonical_a, sample_a = normalize_mx(sample_a)
        self.canonical_c, sample_c = normalize_mx(sample_c)
        self.canonical_d, sample_d = normalize_mx(sample_d)
        self.canonical_prob, sample_prob = normalize_prob(sample_prob)
        self.canonical_b, sample_b = normalize_b(sample_b)
        self.a_desc = self._make_tensor_desc(sample_a, name="sample_a", canonical=True)
        self.c_desc = self._make_tensor_desc(sample_c, name="sample_c", canonical=True)
        self.d_desc = self._make_tensor_desc(sample_d, name="sample_d", canonical=True)
        self.padded_offsets_desc = self._make_tensor_desc(sample_padded_offsets, name="sample_padded_offsets", canonical=True)
        self.alpha_desc = self._make_tensor_desc(sample_alpha, name="sample_alpha", canonical=True)
        self.b_desc = self._make_tensor_desc(sample_b, name="sample_b", canonical=True)
        self.bias_desc = self._make_tensor_desc(sample_bias, name="sample_bias", canonical=True)
        self.prob_desc = self._make_tensor_desc(sample_prob, name="sample_prob", canonical=True)

        self._sample_data_ptrs = {
            name: get_data_ptr(tensor)
            for name, tensor in (
                ("sample_a", sample_a),
                ("sample_b", sample_b),
                ("sample_c", sample_c),
                ("sample_d", sample_d),
                ("sample_padded_offsets", sample_padded_offsets),
                ("sample_alpha", sample_alpha),
                ("sample_bias", sample_bias),
                ("sample_prob", sample_prob),
            )
            if tensor is not None
        }

        self.expert_cnt = self.b_desc.shape[2] if self.weight_mode == MoEWeightMode.DENSE and self.b_desc.ndim == 3 else int(num_experts or 0)
        self.b_shape = tuple(b_shape) if b_shape is not None else None
        self.b_dtype = _convert_to_cutlass_data_type(b_dtype) if b_dtype is not None else self.b_desc.dtype
        self.acc_dtype = _convert_to_cutlass_data_type(acc_dtype)
        # arch="sm90" (_GroupedGemmGluSm90) runs the Hopper kernel: tile M <= 128, a (2, 1) cluster by default and the
        # dynamic scheduler always.
        self._is_sm90 = arch == "sm90"
        # The SM90 schedule comes from the GEMM's (N, K) and the tile: N is the pre-activation 2I (B is (2I, K, experts)).
        dense_b = self.b_desc is not None and self.b_desc.ndim == 3
        self._pingpong = self._is_sm90 and dense_b and use_pingpong(*self.b_desc.shape[:2], mma_tiler_mn, cluster_shape_mn)
        self.mma_tiler_mn = tuple(mma_tiler_mn or (default_mma_tiler(self._pingpong) if self._is_sm90 else (256, 256)))
        self.use_2cta_instrs = self.mma_tiler_mn[0] == 256
        self.cluster_shape_mn = tuple(cluster_shape_mn or ((2, 1) if self.use_2cta_instrs or self._is_sm90 else (1, 1)))
        self.vector_f32 = vector_f32
        self.m_aligned = m_aligned
        self.generate_c = generate_c
        self.glu_layout = validate_glu_layout(glu_layout)
        self.act_func = act_func
        self.situ_beta1 = float(situ_beta1)
        if self.act_func == "situglu":
            if not math.isfinite(self.situ_beta1) or self.situ_beta1 <= 0.0:
                raise ValueError(f"situ_beta1 must be finite and positive, got {self.situ_beta1}")
        self.b_major = b_major
        # SM90's only scheduler is the dynamic one (the gmem atomic-counter claim), so it is the default there.
        self.use_dynamic_sched = True if self._is_sm90 else use_dynamic_sched
        self._has_bias = self.bias_desc is not None
        self._kernel = MoEGroupedGemmGluBf16KernelSm90 if self._is_sm90 else MoEGroupedGemmGluBiasBf16Kernel
        #: Bytes of the caller's streaming signal workspace with ``streaming_signal_capacity``; None without it.
        self.streaming_workspace_bytes = (
            None
            if streaming_signal_capacity is None
            else streaming_signal_workspace_offsets(streaming_signal_capacity=streaming_signal_capacity, num_experts=self.expert_cnt)["total_bytes"]
        )
        # device_layout: padded_offsets may be the view layout[1:] of the producer's layout buffer, 4-byte aligned.
        self._offsets_align = 4 if device_layout else 16
        self._workspace: Optional[torch.Tensor] = None
        self._scratch_nbytes = 0
        self._live_b_ptrs = None
        self._compile_b_ptrs = None
        self.num_cluster_overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))

    @staticmethod
    def _expect_shape(desc: TensorDesc, expected: Tuple[int, ...], name: str) -> None:
        if desc.shape != expected:
            raise ValueError(f"{name} shape mismatch: expected {expected}, got {desc.shape}")

    @staticmethod
    def _expect_stride(desc: TensorDesc, expected: Tuple[int, ...], name: str) -> None:
        if desc.stride != expected:
            raise ValueError(f"{name} must use the source-compatible layout with stride " f"{expected}, got {desc.stride}")

    @staticmethod
    def _expect_device(desc: TensorDesc, device: torch.device, name: str) -> None:
        if desc.device != device:
            raise ValueError(f"{name} must be on {device}, got {desc.device}")

    @staticmethod
    def _validate_data_alignment(tensor: torch.Tensor, name: str) -> None:
        if is_torch_tensor(tensor) and tensor.is_neg():
            raise ValueError(f"{name} is a negative view; call resolve_neg() first")
        if get_data_ptr(tensor) % 16 != 0:
            raise ValueError(f"{name} data pointer must be 16-byte aligned")

    @staticmethod
    def _validate_pointer_array_alignment(tensor: torch.Tensor) -> None:
        if get_data_ptr(tensor) % 8 != 0:
            raise ValueError("b_ptrs data pointer must be 8-byte aligned")

    def _record_pointer_stream(self, b_ptrs: torch.Tensor, current_stream: cuda.CUstream) -> None:
        if not is_torch_tensor(b_ptrs):
            # No record_stream equivalent for immutable frameworks (e.g. JAX): keep the
            # array referenced until the next execute so its buffer outlives the launch.
            self._live_b_ptrs = b_ptrs
            return
        import torch

        # record_stream only ever reads launch_stream.cuda_stream, which equals the handle
        # we keyed on, so any Stream object wrapping that handle behaves identically here
        # -- that is what makes caching by (device, handle) safe even though which branch
        # produced it can change. Without it every launch pays two torch stream queries.
        key = (b_ptrs.device, int(current_stream))
        launch_stream = self._launch_stream_cache.get(key)
        if launch_stream is None:
            launch_stream = as_torch_stream(int(current_stream), b_ptrs.device)
            self._launch_stream_cache[key] = launch_stream
        b_ptrs.record_stream(launch_stream)

    def _schedule_kwargs(self) -> dict:
        """The SM90 kernel's schedule flag; empty for the cooperative default and the SM100 kernels."""
        return {"pingpong": True} if self._pingpong else {}

    def check_support(self) -> bool:
        if self.a_desc.ndim != 3:
            raise ValueError(f"sample_a must be rank-3, got {self.a_desc.shape}")
        tensor_m, k, one = self.a_desc.shape
        if one != 1:
            raise ValueError(f"sample_a trailing dimension must be 1, got {one}")

        if self.weight_mode == MoEWeightMode.DENSE:
            if self.b_desc.ndim != 3:
                raise ValueError(f"sample_b must be rank-3, got {self.b_desc.shape}")
            n, b_k, experts = self.b_desc.shape
            if b_k != k:
                raise ValueError(f"sample_b K dimension ({b_k}) must match sample_a ({k})")
            if experts != self.expert_cnt:
                raise ValueError("sample_b expert dimension is inconsistent")
            self._expect_stride(self.b_desc, (k, 1, n * k), "sample_b")
        else:
            if len(self.b_shape) not in (2, 3):
                raise ValueError(f"b_shape must be rank-2 or rank-3, got {self.b_shape}")
            n, b_k = self.b_shape[:2]
            if len(self.b_shape) == 3 and self.b_shape[2] != 1:
                raise ValueError(f"b_shape trailing dimension must be 1, got {self.b_shape}")
            if b_k != k:
                raise ValueError(f"b_shape K dimension ({b_k}) must match sample_a ({k})")
        if n % 64 != 0:
            raise ValueError(f"N must be divisible by 64 for paired GLU blocks, got {n}")

        n_out = n // 2
        self._expect_shape(self.c_desc, (tensor_m, n, 1), "sample_c")
        self._expect_shape(self.d_desc, (tensor_m, n_out, 1), "sample_d")
        self._expect_shape(self.padded_offsets_desc, (self.expert_cnt,), "sample_padded_offsets")
        self._expect_shape(self.alpha_desc, (self.expert_cnt,), "sample_alpha")
        if self.prob_desc is None:
            raise ValueError("sample_prob is required")
        self._expect_shape(self.prob_desc, (tensor_m, 1, 1), "sample_prob")

        self._expect_stride(self.a_desc, (k, 1, tensor_m * k), "A tensor")
        self._expect_stride(self.c_desc, (n, 1, tensor_m * n), "sample_c")
        self._expect_stride(self.d_desc, (n_out, 1, tensor_m * n_out), "sample_d")
        self._expect_stride(self.padded_offsets_desc, (1,), "sample_padded_offsets")
        self._expect_stride(self.alpha_desc, (1,), "sample_alpha")
        self._expect_stride(self.prob_desc, canonicalize_unit_dim_strides((tensor_m, 1, 1), (1, 1, 1)), "sample_prob")

        self._check_dtype(self.a_desc, cutlass.BFloat16, "sample_a")
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_dtype(self.b_desc, cutlass.BFloat16, "sample_b")
        self._check_dtype(self.b_dtype, cutlass.BFloat16, "b_dtype")
        self._check_dtype(self.c_desc, _output_dtypes(), "sample_c")
        self._check_dtype(self.d_desc, _output_dtypes(), "sample_d")
        self._check_dtype(self.padded_offsets_desc, [cutlass.Int32, cutlass.Int64], "sample_padded_offsets")
        self._check_dtype(self.alpha_desc, cutlass.Float32, "sample_alpha")
        self._check_dtype(self.prob_desc, cutlass.Float32, "sample_prob")

        device = self.a_desc.device
        for desc, name in (
            (self.c_desc, "sample_c"),
            (self.d_desc, "sample_d"),
            (self.padded_offsets_desc, "sample_padded_offsets"),
            (self.alpha_desc, "sample_alpha"),
            (self.prob_desc, "sample_prob"),
        ):
            self._expect_device(desc, device, name)
        if self.b_desc is not None:
            self._expect_device(self.b_desc, device, "sample_b")

        if self.bias_desc is not None:
            self._expect_shape(self.bias_desc, (n, self.expert_cnt), "sample_bias")
            self._expect_stride(self.bias_desc, (1, n), "sample_bias")
            self._check_dtype(self.bias_desc, _output_dtypes(), "sample_bias")
            self._expect_device(self.bias_desc, device, "sample_bias")

        for name, data_ptr in self._sample_data_ptrs.items():
            align = self._offsets_align if name == "sample_padded_offsets" else 16
            if data_ptr % align != 0:
                raise ValueError(f"{name} data pointer must be {align}-byte aligned")
        if not self._is_sm90:
            reject_streaming_options(self.streaming_options, "by the SM100 BF16 GLU backend")

        if self.acc_dtype is not cutlass.Float32:
            raise ValueError(f"acc_dtype must be torch.float32, got {self.acc_dtype}")
        check_pingpong_tile(self._pingpong, self.mma_tiler_mn, self.cluster_shape_mn)
        if self._is_sm90:
            if self.weight_mode != MoEWeightMode.DENSE:
                raise NotImplementedError("SM90 grouped GEMM GLU supports dense weights (sample_b) only, not discrete b_ptrs")
            if self._has_bias:
                raise NotImplementedError("SM90 grouped GEMM GLU does not support bias")
            for desc, name in ((self.c_desc, "sample_c"), (self.d_desc, "sample_d")):
                if _convert_to_cutlass_data_type(desc.dtype) not in (cutlass.BFloat16, cutlass.Float16):
                    raise NotImplementedError(f"SM90 grouped GEMM GLU {name} must be BF16 or FP16, got {desc.dtype}")
        if self.m_aligned != self._kernel.FIX_PAD_SIZE:
            raise ValueError(f"m_aligned must be 256, got {self.m_aligned}")
        if self.act_func not in ("swiglu", "geglu", "situglu"):
            raise ValueError(f"act_func must be 'swiglu', 'geglu', or 'situglu', got {self.act_func}")
        if self.b_major not in ("k", "n"):
            raise ValueError(f"b_major must be 'k' or 'n', got {self.b_major}")
        if self.expert_cnt <= 0 or self.expert_cnt > 1024:
            raise ValueError(f"expert count must be in [1, 1024], got {self.expert_cnt}")
        if tensor_m % 256 != 0:
            raise ValueError(f"sample_a M dimension must be 256-aligned, got {tensor_m}")

        if not self._kernel.can_implement(
            cutlass.BFloat16,
            _convert_to_cutlass_data_type(self.c_desc.dtype),
            _convert_to_cutlass_data_type(self.d_desc.dtype),
            _convert_to_cutlass_data_type(self.acc_dtype),
            self.use_2cta_instrs,
            self.mma_tiler_mn,
            self.cluster_shape_mn,
            tensor_m,
            n,
            k,
            self.expert_cnt,
            "k",
            self.b_major,
            "n",
            self.m_aligned,
            **self._schedule_kwargs(),
        ):
            raise ValueError("Unsupported BF16 grouped GEMM GLU tile, cluster, alignment, " "or layout configuration")

        if not cuda_is_available():
            raise RuntimeError("CUDA is not available")
        major, minor = get_compute_capability()
        compute_capability = major * 10 + minor
        if self._is_sm90:
            if not has_wgmma(major):
                raise RuntimeError(f"The SM90 grouped GEMM GLU requires SM90 (WGMMA), found SM{compute_capability}")
        elif not has_tcgen05(major):
            raise RuntimeError(f"GroupedGemmGluSm100 requires SM100+ with tcgen05 (not cc 12.x), found SM{compute_capability}")

        if self.act_func == "situglu":
            self._not_implemented_error_if(
                compute_capability not in (100, 103),
                f"Grouped GEMM GLU does not support situglu on SM{compute_capability} (requires SM100/SM103)",
            )

        if self.glu_layout == "gate_then_up" and self._is_sm90:
            # SM90 loads each tile's gate and up weight rows as two TMA boxes: any SM90 tile and schedule, both activations.
            self._not_implemented_error_if(n % 256 != 0, "gate_then_up GLU requires each gate/up branch N divisible by 128; padding is not implicit")
        elif self.glu_layout == "gate_then_up":
            self._not_implemented_error_if(compute_capability not in (100, 103, 107), "gate_then_up GLU requires SM100/103/107")
            self._not_implemented_error_if(
                compute_capability == 107 and self.act_func != "swiglu",
                "gate_then_up BF16 GLU on SM107 currently supports swiglu only",
            )
            self._not_implemented_error_if(n % 256 != 0 or self.mma_tiler_mn[1] != 256, "gate_then_up GLU requires N divisible by 256 and tile_N=256")
            self._not_implemented_error_if(self.b_major != "k", "gate_then_up GLU requires K-major weights")
            self._not_implemented_error_if(
                self.c_desc.dtype != cutlass.BFloat16 or self.d_desc.dtype != cutlass.BFloat16,
                "gate_then_up BF16 GLU requires BF16 C/D",
            )
        self._is_supported = True
        return True

    def compile(self) -> None:
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return

        kernel = self._kernel(
            acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
            use_2cta_instrs=self.use_2cta_instrs,
            mma_tiler_mn=self.mma_tiler_mn,
            cluster_shape_mn=self.cluster_shape_mn,
            vectorized_f32=self.vector_f32,
            expert_cnt=self.expert_cnt,
            weight_mode=self.weight_mode,
            use_dynamic_sched=self.use_dynamic_sched,
            act_func=self.act_func,
            enable_bias=self._has_bias,
            generate_c=self.generate_c,
            glu_layout=self.glu_layout,
            **self._schedule_kwargs(),
            **self.streaming_options,
            **({} if self._is_sm90 else {"situ_beta1": self.situ_beta1}),
        )

        hardware_info = cutlass.utils.HardwareInfo()
        max_active_clusters = hardware_info.get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1]) - self.num_cluster_overlap_margin
        if max_active_clusters <= 0:
            raise ValueError("max_active_clusters must be > 0 after applying " "CUDNNFE_CLUSTER_OVERLAP_MARGIN")

        workspace_bytes = kernel.get_workspace_bytes()
        # Bytes the wrappers allocate per call on the launch stream: overlapping calls must not share the counter or descriptors.
        self._scratch_nbytes = workspace_bytes
        if self.streaming_workspace_bytes is not None:
            # The caller's signal workspace: the claim counter, signal[] and the scheduler state (dense weights).
            assert workspace_bytes <= self.streaming_workspace_bytes, (workspace_bytes, self.streaming_workspace_bytes)
            self._scratch_nbytes = self.streaming_workspace_bytes
        # Internal scratch in the caller's framework allocator; kernels write through its
        # raw pointer and it is never surfaced as a framework array.
        self._workspace = allocate_byte_workspace(self._framework, workspace_bytes, self.a_desc.device)
        if get_data_ptr(self._workspace) % 128 != 0:
            raise RuntimeError("workspace allocation must be 128-byte aligned")
        workspace_ptr = from_dlpack(self._workspace, assumed_align=128).iterator
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)

        valid_m = cute.sym_int(divisibility=256)
        a_fake = self._make_fake_cute_compact_tensor(
            self.a_desc.dtype,
            self.a_desc.shape,
            self.a_desc.stride_order,
            dynamic_mode=0,
            divisibility=256,
        )
        c_fake = self._make_fake_cute_compact_tensor(
            self.c_desc.dtype,
            self.c_desc.shape,
            self.c_desc.stride_order,
            dynamic_mode=0,
            divisibility=256,
        )
        d_fake = self._make_fake_cute_compact_tensor(
            self.d_desc.dtype,
            self.d_desc.shape,
            self.d_desc.stride_order,
            dynamic_mode=0,
            divisibility=256,
        )
        prob_fake = self._make_fake_cute_tensor(self.prob_desc.dtype, (valid_m, 1, 1), self.prob_desc.stride)

        if self.weight_mode == MoEWeightMode.DENSE:
            b_fake = self._make_fake_cute_tensor_from_desc(self.b_desc)
            n_value = cutlass.Int32(0)
            k_value = cutlass.Int32(0)
            b_stride = cutlass.Int64(0)
            b_major_mode = OperandMajorMode.K
        else:
            # Compile-time placeholder for the pointer-array argument: real device bytes
            # (fake tensors have dummy iterators) allocated in the caller's framework,
            # retyped to Int64 via the element_type override.
            self._compile_b_ptrs = allocate_byte_workspace(self._framework, 8 * self.expert_cnt, self.a_desc.device)
            self._validate_pointer_array_alignment(self._compile_b_ptrs)
            placeholder = from_dlpack(self._compile_b_ptrs, assumed_align=8)
            placeholder.element_type = cutlass.Int64
            b_fake = placeholder.iterator
            n, k = self.b_shape[:2]
            n_value = cutlass.Int32(n)
            k_value = cutlass.Int32(k)
            b_stride = cutlass.Int64(k if self.b_major == "k" else n)
            b_major_mode = OperandMajorMode.K if self.b_major == "k" else OperandMajorMode.MN

        raw_compiled = cute.compile(
            kernel,
            a=canonical_mx_fake(a_fake, self.canonical_a),
            b=canonical_b_fake(b_fake, self.canonical_b),
            n=n_value,
            k=k_value,
            b_stride_size=b_stride,
            b_major_mode=b_major_mode,
            workspace_ptr=workspace_ptr,
            c=canonical_mx_fake(c_fake, self.canonical_c),
            d=canonical_mx_fake(d_fake, self.canonical_d),
            padded_offsets=self._make_fake_cute_tensor_from_desc(self.padded_offsets_desc, assumed_align=self._offsets_align),
            alpha=self._make_fake_cute_tensor_from_desc(self.alpha_desc),
            prob=canonical_prob_fake(prob_fake, self.canonical_prob),
            bias=self._make_fake_cute_tensor_from_desc(self.bias_desc),
            max_active_clusters=max_active_clusters,
            stream=fake_stream,
            linear_offset=cutlass.Float32(0.0),
            **(
                {}
                if self._is_sm90
                else dict(
                    geglu_alpha=cutlass.Float32(1.702),
                    glu_clamp_max=cutlass.Float32(7.0),
                    glu_clamp_min=cutlass.Float32(-7.0),
                    situ_beta1=cutlass.Float32(self.situ_beta1),
                    situ_beta2=cutlass.Float32(25.0),
                )
            ),
            options="--enable-tvm-ffi",
        )

        cached_n = n_value
        cached_k = k_value
        cached_b_stride = b_stride

        def tensor_api(
            a_tensor: torch.Tensor,
            c_tensor: torch.Tensor,
            d_tensor: torch.Tensor,
            padded_offsets: torch.Tensor,
            alpha_tensor: torch.Tensor,
            b_tensor: Optional[torch.Tensor],
            b_ptrs: Optional[torch.Tensor],
            bias_tensor: Optional[torch.Tensor],
            prob_tensor: torch.Tensor,
            stream: cuda.CUstream,
            linear_offset: float,
            geglu_alpha: float = 1.702,
            glu_clamp_max: float = 7.0,
            glu_clamp_min: float = -7.0,
            situ_beta1: float = 4.0,
            situ_beta2: float = 25.0,
            workspace=None,
        ) -> None:
            if workspace is None:
                scratch(self._workspace)
            b_arg = b_tensor if self.weight_mode == MoEWeightMode.DENSE else int(get_data_ptr(b_ptrs))
            launch(
                raw_compiled,
                a_tensor,
                b_arg,
                cached_n,
                cached_k,
                cached_b_stride,
                workspace_ptr if workspace is None else workspace,
                c_tensor,
                d_tensor,
                padded_offsets,
                alpha_tensor,
                prob_tensor,
                bias_tensor,
                kernel_stream(stream),
                cutlass.Float32(linear_offset),
                *(
                    ()
                    if self._is_sm90
                    else (
                        cutlass.Float32(geglu_alpha),
                        cutlass.Float32(glu_clamp_max),
                        cutlass.Float32(glu_clamp_min),
                        cutlass.Float32(situ_beta1),
                        cutlass.Float32(situ_beta2),
                    )
                ),
            )

        self._compiled_kernel = tensor_api

    def _validate_live_tensor(
        self,
        tensor: torch.Tensor,
        sample: TensorDesc,
        name: str,
        *,
        dynamic_m: bool = False,
        normalize=None,
        canonical: bool = False,
    ) -> TensorDesc:
        if normalize is not None:
            tensor = live_kernel_view(tensor, normalize, canonical, name)
        desc = self._make_tensor_desc(tensor, name=name, canonical=True)
        if desc.dtype != sample.dtype:
            raise ValueError(f"{name} dtype mismatch: expected {sample.dtype}, got {desc.dtype}")
        if desc.device != sample.device:
            raise ValueError(f"{name} device mismatch: expected {sample.device}, got {desc.device}")
        if dynamic_m:
            if desc.shape[1:] != sample.shape[1:]:
                raise ValueError(f"{name} shape suffix mismatch: expected {sample.shape[1:]}, " f"got {desc.shape[1:]}")
            if desc.stride_order != sample.stride_order:
                raise ValueError(f"{name} layout mismatch: expected stride order " f"{sample.stride_order}, got {desc.stride_order}")
        elif desc.shape != sample.shape or desc.stride != sample.stride:
            raise ValueError(f"{name} descriptor mismatch: expected shape/stride " f"{sample.shape}/{sample.stride}, got {desc.shape}/{desc.stride}")
        return desc

    def validate_live_operands(self, a_tensor, c_tensor, d_tensor, padded_offsets, alpha_tensor, b_tensor, b_ptrs, bias_tensor, prob_tensor) -> None:
        """Every metadata-only execute check; execute() memoizes it on the operands' metadata."""
        a_desc = self._validate_live_tensor(a_tensor, self.a_desc, "a_tensor", dynamic_m=True, normalize=normalize_mx, canonical=self.canonical_a)
        c_desc = self._validate_live_tensor(c_tensor, self.c_desc, "c_tensor", dynamic_m=True, normalize=normalize_mx, canonical=self.canonical_c)
        d_desc = self._validate_live_tensor(d_tensor, self.d_desc, "d_tensor", dynamic_m=True, normalize=normalize_mx, canonical=self.canonical_d)
        self._validate_live_tensor(padded_offsets, self.padded_offsets_desc, "padded_offsets")
        self._validate_live_tensor(alpha_tensor, self.alpha_desc, "alpha_tensor")
        prob_desc = self._validate_live_tensor(
            prob_tensor, self.prob_desc, "prob_tensor", dynamic_m=True, normalize=normalize_prob, canonical=self.canonical_prob
        )

        tensor_m, k, _ = a_desc.shape
        n = c_desc.shape[1]
        n_out = n // 2
        if tensor_m % 256 != 0:
            raise ValueError(f"a_tensor M dimension must be 256-aligned, got {tensor_m}")
        self._expect_shape(c_desc, (tensor_m, n, 1), "c_tensor")
        self._expect_shape(d_desc, (tensor_m, n_out, 1), "d_tensor")
        self._expect_shape(prob_desc, (tensor_m, 1, 1), "prob_tensor")
        self._expect_stride(a_desc, (k, 1, tensor_m * k), "a_tensor")
        self._expect_stride(c_desc, (n, 1, tensor_m * n), "c_tensor")
        self._expect_stride(d_desc, (n_out, 1, tensor_m * n_out), "d_tensor")
        self._expect_stride(prob_desc, canonicalize_unit_dim_strides((tensor_m, 1, 1), (1, 1, 1)), "prob_tensor")

        if self._has_bias:
            if bias_tensor is None:
                raise ValueError("bias_tensor is required because the API was compiled " "with sample_bias")
            self._validate_live_tensor(bias_tensor, self.bias_desc, "bias_tensor")
        elif bias_tensor is not None:
            raise ValueError("bias_tensor must be omitted because the API was compiled " "without sample_bias")

        if self.weight_mode == MoEWeightMode.DENSE:
            if b_tensor is None or b_ptrs is not None:
                raise ValueError("Dense execution requires b_tensor and forbids b_ptrs")
            self._validate_live_tensor(b_tensor, self.b_desc, "b_tensor", normalize=normalize_b, canonical=self.canonical_b)
        else:
            if b_tensor is not None or b_ptrs is None:
                raise ValueError("Discrete execution requires b_ptrs and forbids b_tensor")
            _validate_pointer_tensor(b_ptrs, "b_ptrs", self.expert_cnt)
            if get_device(b_ptrs) != self.a_desc.device:
                raise ValueError(f"b_ptrs must be on the same device as a_tensor " f"({self.a_desc.device}), got {get_device(b_ptrs)}")

    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_tensor: torch.Tensor,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        b_ptrs: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
        prob_tensor: Optional[torch.Tensor] = None,
        linear_offset: Optional[float] = None,
        geglu_alpha: float = 1.702,
        glu_clamp_max: float = 7.0,
        glu_clamp_min: float = -7.0,
        situ_beta1: Optional[float] = None,
        situ_beta2: float = 25.0,
        current_stream: Optional[cuda.CUstream] = None,
        _workspace=None,
    ) -> None:
        # A cached plan may be executed with a larger A than its sample: check the capacity against this call's rows.
        check_streaming_signal_capacity(self.streaming_signal_capacity, a_tensor)
        if current_stream is None:
            # torch inputs stay ordered with the caller's current torch stream;
            # other frameworks (e.g. JAX) default to the CUDA legacy default stream.
            current_stream = default_stream(detect_framework(a_tensor))
        if self._compiled_kernel is None:
            raise RuntimeError("Kernel not compiled; call compile() first")
        if prob_tensor is None:
            raise ValueError("prob_tensor is required")

        if linear_offset is None:
            linear_offset = 1.0 if self.act_func == "geglu" else 0.0
        if self._is_sm90 and (geglu_alpha, glu_clamp_max, glu_clamp_min) != (1.702, 7.0, -7.0):
            raise ValueError("geglu_alpha, glu_clamp_max and glu_clamp_min are fixed at 1.702, 7.0 and -7.0 on SM90")
        situ_beta1_val = self.situ_beta1 if situ_beta1 is None else float(situ_beta1)
        if self.act_func == "situglu":
            if not math.isfinite(situ_beta1_val) or situ_beta1_val <= 0.0:
                raise ValueError(f"situ_beta1 must be finite and positive, got {situ_beta1}")
            if not math.isfinite(situ_beta2) or situ_beta2 <= 0.0:
                raise ValueError(f"situ_beta2 must be finite and positive, got {situ_beta2}")
            if situ_beta1_val != self.situ_beta1:
                raise ValueError(f"situ_beta1 is specialized at compile time; construct and compile the API with situ_beta1={situ_beta1}")

        operands = (a_tensor, c_tensor, d_tensor, padded_offsets, alpha_tensor, b_tensor, b_ptrs, bias_tensor, prob_tensor)
        validate_once(self._validated_signatures, self.validate_live_operands, operands)

        # Per call: data pointers change even when the metadata does not.
        for tensor, name in (
            (a_tensor, "a_tensor"),
            (c_tensor, "c_tensor"),
            (d_tensor, "d_tensor"),
            (alpha_tensor, "alpha_tensor"),
            (prob_tensor, "prob_tensor"),
            (bias_tensor, "bias_tensor"),
            (b_tensor, "b_tensor"),
        ):
            if tensor is not None:
                self._validate_data_alignment(tensor, name)
        if is_torch_tensor(padded_offsets) and padded_offsets.is_neg():
            raise ValueError("padded_offsets is a negative view; call resolve_neg() first")
        if get_data_ptr(padded_offsets) % self._offsets_align != 0:
            raise ValueError(f"padded_offsets data pointer must be {self._offsets_align}-byte aligned")
        if not self.streaming_options.get("device_layout"):
            # With device_layout the producer writes the offsets while the GEMM runs.
            debug_validate_offsets(padded_offsets, expert_cnt=self.expert_cnt, limit=get_shape(a_tensor)[0], mode="padded", stream=current_stream)
        if b_ptrs is not None:
            if get_data_ptr(b_ptrs) % 8 != 0:
                raise ValueError("b_ptrs data pointer must be 8-byte aligned")
            debug_validate_pointer_values(b_ptrs, "b_ptrs", stream=current_stream)
            self._record_pointer_stream(b_ptrs, current_stream)
        if self.streaming_workspace_bytes is not None:
            check_streaming_signal_workspace(_workspace, self.streaming_workspace_bytes, a_tensor, "streaming_signal_capacity")
        workspace_ptr = None
        if _workspace is not None and self._scratch_nbytes:
            nbytes = self._scratch_nbytes
            workspace_ptr = Workspace(_workspace, nbytes, type(self).__name__, device=self.a_desc.device.index).take(nbytes, "uint8").data_ptr()

        self._compiled_kernel(
            a_tensor,
            c_tensor,
            d_tensor,
            padded_offsets,
            alpha_tensor,
            b_tensor,
            b_ptrs,
            bias_tensor,
            prob_tensor,
            current_stream,
            linear_offset,
            geglu_alpha,
            glu_clamp_max,
            glu_clamp_min,
            situ_beta1_val,
            situ_beta2,
            workspace_ptr,
        )
