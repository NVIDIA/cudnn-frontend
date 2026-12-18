# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private descriptor-first BF16 API for SM100 grouped GEMM dGLU."""

from __future__ import annotations

import os
import math
from functools import partial
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    import torch

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import make_fake_stream, make_ptr

from cudnn.api_base import APIBase, TensorDesc
from cudnn._torch_stream import as_torch_stream
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import launch
from cudnn.frost import buffers
from cudnn.frost.workspace import Workspace, align_up
from ._workspace import validate_workspace_aliases
from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import _validate_pointer_tensor
from cudnn.tensor_adapter import (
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
    get_strides,
    is_torch_tensor,
)

from ..backend_utils import debug_validate_offsets, debug_validate_pointer_values, kernel_stream, streaming_kernel_options
from ..moe_kernel_helpers import check_streaming_signal_capacity, check_streaming_signal_workspace, streaming_signal_workspace_offsets
from ..canonical import canonical_b_fake, canonical_mx_fake, canonical_prob_fake, live_kernel_view, normalize_b, normalize_mx, normalize_prob, validate_once
from ..moe_utils import MoEWeightMode
from .moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
from .moe_grouped_gemm_dglu_sm90 import MoEGroupedGemmDgluBf16KernelSm90
from ..glu_layout import GLU_LAYOUTS, validate_glu_layout


def _output_dtypes():
    return [cutlass.BFloat16, cutlass.Float16, cutlass.Float32]


class GroupedGemmDgluBf16API(APIBase):
    """Descriptor-first lifecycle API for the source BF16 dGLU kernel."""

    #: Bytes of the caller's streaming signal workspace with ``streaming_signal_capacity``; None without it (also for
    #: instances that skip ``__init__``).
    streaming_workspace_bytes: Optional[int] = None
    #: The declared ``streaming_signal_capacity`` (None without it, also for instances that skip ``__init__``).
    streaming_signal_capacity: Optional[int] = None

    supports_glu_layouts = GLU_LAYOUTS

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d_row: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_beta: torch.Tensor,
        sample_prob: torch.Tensor,
        sample_dprob: torch.Tensor,
        sample_b: Optional[torch.Tensor] = None,
        sample_dbias: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Optional[Tuple[int, int]] = None,
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        vector_f32: bool = False,
        m_aligned: int = 256,
        act_func: str = "dswiglu",
        b_major: str = "k",
        use_dynamic_sched: bool = False,
        geglu_alpha: float = 1.702,
        glu_clamp_max: float = 7.0,
        glu_clamp_min: float = -7.0,
        round_dgrad_to_input_dtype: bool = False,
        sample_activation: Optional[torch.Tensor] = None,
        glu_layout: str = "interleaved_32",
        _deterministic: bool = False,
        streaming_signal_capacity: Optional[int] = None,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        arch: str = "sm100",
        producer_is_pdl_primary: bool = False,
        situ_beta1: float = 4.0,
        situ_beta2: float = 25.0,
    ) -> None:
        if acc_dtype is None:
            acc_dtype = cutlass.Float32
        super().__init__()
        self._warn_experimental_api()
        self._framework = detect_framework(sample_a)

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
        self.canonical_a, sample_a = normalize_mx(sample_a)
        self.canonical_c, sample_c = normalize_mx(sample_c)
        self.canonical_d_row, sample_d_row = normalize_mx(sample_d_row)
        self.canonical_activation, sample_activation = normalize_mx(sample_activation)
        self.canonical_prob, sample_prob = normalize_prob(sample_prob)
        self.canonical_dprob, sample_dprob = normalize_prob(sample_dprob)
        self.normalize_b = partial(normalize_b, n_major=b_major == "n")
        self.canonical_b, sample_b = self.normalize_b(sample_b)
        self.canonical_b_n_major = self.canonical_b and b_major == "n"
        self.a_desc = self._make_tensor_desc(sample_a, name="sample_a", canonical=True)
        self.b_desc = self._make_tensor_desc(sample_b, name="sample_b", canonical=True)
        self.c_desc = self._make_tensor_desc(sample_c, name="sample_c", canonical=True)
        self.d_row_desc = self._make_tensor_desc(sample_d_row, name="sample_d_row", canonical=True)
        self.padded_offsets_desc = self._make_tensor_desc(sample_padded_offsets, name="sample_padded_offsets", canonical=True)
        self.alpha_desc = self._make_tensor_desc(sample_alpha, name="sample_alpha", canonical=True)
        self.beta_desc = self._make_tensor_desc(sample_beta, name="sample_beta", canonical=True)
        self.prob_desc = self._make_tensor_desc(sample_prob, name="sample_prob", canonical=True)
        self.dprob_desc = self._make_tensor_desc(sample_dprob, name="sample_dprob", canonical=True)
        self.dbias_desc = self._make_tensor_desc(sample_dbias, name="sample_dbias", canonical=True)
        self.activation_desc = self._make_tensor_desc(sample_activation, name="sample_activation", canonical=True)
        if sample_activation is not None:
            self._validate_activation_aliases(
                sample_activation,
                {
                    "sample_a": sample_a,
                    "sample_b": sample_b,
                    "sample_c": sample_c,
                    "sample_d_row": sample_d_row,
                    "sample_padded_offsets": sample_padded_offsets,
                    "sample_alpha": sample_alpha,
                    "sample_beta": sample_beta,
                    "sample_prob": sample_prob,
                    "sample_dprob": sample_dprob,
                    "sample_dbias": sample_dbias,
                },
            )

        self._sample_data_ptrs = {
            name: get_data_ptr(tensor)
            for name, tensor in (
                ("sample_a", sample_a),
                ("sample_b", sample_b),
                ("sample_c", sample_c),
                ("sample_d_row", sample_d_row),
                ("sample_padded_offsets", sample_padded_offsets),
                ("sample_alpha", sample_alpha),
                ("sample_beta", sample_beta),
                ("sample_prob", sample_prob),
                ("sample_dprob", sample_dprob),
                ("sample_dbias", sample_dbias),
                ("sample_activation", sample_activation),
            )
            if tensor is not None and not isinstance(tensor, TensorDesc)
        }

        self.expert_cnt = self.b_desc.shape[2] if self.weight_mode == MoEWeightMode.DENSE and self.b_desc.ndim == 3 else int(num_experts or 0)
        self.b_shape = tuple(b_shape) if b_shape is not None else None
        self.b_dtype = _convert_to_cutlass_data_type(b_dtype) if b_dtype is not None else self.b_desc.dtype
        self.acc_dtype = _convert_to_cutlass_data_type(acc_dtype)
        # arch="sm90" (_GroupedGemmDgluSm90) runs the Hopper kernel: a (128, 256) tile, a (2, 1) cluster by default and the
        # dynamic scheduler always.
        self._is_sm90 = arch == "sm90"
        self.mma_tiler_mn = tuple(mma_tiler_mn or ((128, 256) if self._is_sm90 else (256, 256)))
        self.use_2cta_instrs = self.mma_tiler_mn[0] == 256
        self.cluster_shape_mn = tuple(cluster_shape_mn or ((2, 1) if self.use_2cta_instrs or self._is_sm90 else (1, 1)))
        self.vector_f32 = vector_f32
        self.m_aligned = m_aligned
        self.glu_layout = validate_glu_layout(glu_layout)
        self.act_func = act_func
        self.situ_beta1 = float(situ_beta1)
        self.situ_beta2 = float(situ_beta2)
        self.geglu_alpha = float(geglu_alpha)
        self.glu_clamp_max = float(glu_clamp_max)
        self.glu_clamp_min = float(glu_clamp_min)
        self.round_dgrad_to_input_dtype = round_dgrad_to_input_dtype
        self.b_major = b_major
        # SM90's only scheduler is the dynamic one (the gmem atomic-counter claim), so it is the default there.
        self.use_dynamic_sched = True if self._is_sm90 else use_dynamic_sched
        self._has_dbias = self.dbias_desc is not None
        # Internal (set by grouped_gemm_dglu_wrapper_sm100): dprob is one slot per N-tile, (valid_m, n_slots, 1).
        self._deterministic = _deterministic
        self._dprob_slots = 1
        self._kernel = MoEGroupedGemmDgluBf16KernelSm90 if self._is_sm90 else MoEGroupedGemmDgluDbiasBf16Kernel
        self._kernel_obj = None
        self.streaming_options = streaming_kernel_options(
            streaming_signal_capacity=streaming_signal_capacity,
            use_pdl=use_pdl,
            launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
            producer_is_pdl_primary=producer_is_pdl_primary,
        )
        self.streaming_workspace_bytes = (
            None
            if streaming_signal_capacity is None
            else streaming_signal_workspace_offsets(streaming_signal_capacity=streaming_signal_capacity, num_experts=self.expert_cnt)["total_bytes"]
        )
        check_streaming_signal_capacity(streaming_signal_capacity, sample_a)
        self.streaming_signal_capacity = streaming_signal_capacity
        self._live_b_ptrs = None
        self.num_cluster_overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))

    @staticmethod
    def _validate_activation_aliases(activation, operands) -> None:
        """Reject overlapping byte spans using host metadata only, including views."""
        if isinstance(activation, TensorDesc):
            # Plan-time declarations have no address; execute checks live aliases.
            return
        if not is_torch_tensor(activation):
            raise ValueError("activation output currently requires torch tensors")

        def span(tensor):
            if not is_torch_tensor(tensor):
                raise ValueError("activation output currently requires torch tensors")
            begin = get_data_ptr(tensor)
            elements = 1 + sum((extent - 1) * stride for extent, stride in zip(get_shape(tensor), get_strides(tensor))) if tensor.numel() else 0
            return begin, begin + elements * tensor.element_size()

        begin, end = span(activation)
        if begin % 32:
            raise ValueError("activation output must be 32-byte aligned")
        for name, tensor in operands.items():
            if tensor is not None and not isinstance(tensor, TensorDesc):
                if name == "workspace":
                    # Preserve the parent API's framework-neutral workspace contract.
                    other_begin, shape, strides, dtype, _ = buffers.probe(tensor)
                    elements = (
                        math.prod(shape) if strides is None else (0 if 0 in shape else 1 + sum((extent - 1) * stride for extent, stride in zip(shape, strides)))
                    )
                    other_end = other_begin + elements * buffers.DTYPE_ITEMSIZE[dtype]
                else:
                    other_begin, other_end = span(tensor)
                if begin < other_end and other_begin < end:
                    raise ValueError(f"activation output must not overlap {name}")

    def _dprob_stride(self, tensor_m: int) -> Tuple[int, ...]:
        return canonicalize_unit_dim_strides((tensor_m, self._dprob_slots, 1), (self._dprob_slots, 1, 1))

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

    def _record_pointer_stream(self, b_ptrs: torch.Tensor, stream: cuda.CUstream) -> None:
        if not is_torch_tensor(b_ptrs):
            # No record_stream equivalent for immutable frameworks (e.g. JAX): keep the
            # array referenced until the next execute so its buffer outlives the launch.
            self._live_b_ptrs = b_ptrs
            return
        import torch

        launch_stream = as_torch_stream(int(stream), b_ptrs.device)
        b_ptrs.record_stream(launch_stream)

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
            self._expect_stride(self.b_desc, (1, n, n * k) if self.canonical_b_n_major else (k, 1, n * k), "sample_b")
        else:
            if len(self.b_shape) not in (2, 3):
                raise ValueError(f"b_shape must be rank-2 or rank-3, got {self.b_shape}")
            n, b_k = self.b_shape[:2]
            if len(self.b_shape) == 3 and self.b_shape[2] != 1:
                raise ValueError(f"b_shape trailing dimension must be 1, got {self.b_shape}")
            if b_k != k:
                raise ValueError(f"b_shape K dimension ({b_k}) must match sample_a ({k})")
        if n <= 0 or n % 32 != 0:
            raise ValueError(f"N must be positive and divisible by 32, got {n}")

        two_n = 2 * n
        if self._deterministic:
            from ..dsrelu.api import _dprob_n_slots

            self._dprob_slots = _dprob_n_slots(n, self.mma_tiler_mn, self.cluster_shape_mn, True)
        self._expect_shape(self.c_desc, (tensor_m, two_n, 1), "sample_c")
        self._expect_shape(self.d_row_desc, (tensor_m, two_n, 1), "sample_d_row")
        self._expect_shape(self.padded_offsets_desc, (self.expert_cnt,), "sample_padded_offsets")
        self._expect_shape(self.alpha_desc, (self.expert_cnt,), "sample_alpha")
        self._expect_shape(self.beta_desc, (self.expert_cnt,), "sample_beta")
        self._expect_shape(self.prob_desc, (tensor_m, 1, 1), "sample_prob")
        self._expect_shape(self.dprob_desc, (tensor_m, self._dprob_slots, 1), "sample_dprob")

        self._expect_stride(self.a_desc, (k, 1, tensor_m * k), "A tensor")
        self._expect_stride(self.c_desc, (two_n, 1, tensor_m * two_n), "sample_c")
        self._expect_stride(self.d_row_desc, (two_n, 1, tensor_m * two_n), "sample_d_row")
        self._expect_stride(self.padded_offsets_desc, (1,), "sample_padded_offsets")
        self._expect_stride(self.alpha_desc, (1,), "sample_alpha")
        self._expect_stride(self.beta_desc, (1,), "sample_beta")
        self._expect_stride(self.prob_desc, canonicalize_unit_dim_strides((tensor_m, 1, 1), (1, 1, 1)), "sample_prob")
        self._expect_stride(self.dprob_desc, self._dprob_stride(tensor_m), "sample_dprob")

        self._check_dtype(self.a_desc, cutlass.BFloat16, "sample_a")
        if self.b_desc is not None:
            self._check_dtype(self.b_desc, cutlass.BFloat16, "sample_b")
        self._check_dtype(self.b_dtype, cutlass.BFloat16, "b_dtype")
        self._check_dtype(self.c_desc, _output_dtypes(), "sample_c")
        self._check_dtype(self.d_row_desc, _output_dtypes(), "sample_d_row")
        self._check_dtype(self.padded_offsets_desc, [cutlass.Int32, cutlass.Int64], "sample_padded_offsets")
        self._check_dtype(self.alpha_desc, cutlass.Float32, "sample_alpha")
        self._check_dtype(self.beta_desc, cutlass.Float32, "sample_beta")
        self._check_dtype(self.prob_desc, cutlass.Float32, "sample_prob")
        self._check_dtype(self.dprob_desc, cutlass.Float32, "sample_dprob")

        device = self.a_desc.device
        for desc, name in (
            (self.c_desc, "sample_c"),
            (self.d_row_desc, "sample_d_row"),
            (self.padded_offsets_desc, "sample_padded_offsets"),
            (self.alpha_desc, "sample_alpha"),
            (self.beta_desc, "sample_beta"),
            (self.prob_desc, "sample_prob"),
            (self.dprob_desc, "sample_dprob"),
        ):
            self._expect_device(desc, device, name)
        if self.b_desc is not None:
            self._expect_device(self.b_desc, device, "sample_b")

        if self.dbias_desc is not None:
            self._expect_shape(self.dbias_desc, (self.expert_cnt, two_n, 1), "sample_dbias")
            self._expect_stride(self.dbias_desc, canonicalize_unit_dim_strides((self.expert_cnt, two_n, 1), (two_n, 1, 1)), "sample_dbias")
            self._check_dtype(self.dbias_desc, cutlass.BFloat16, "sample_dbias")
            self._expect_device(self.dbias_desc, device, "sample_dbias")

        if self.activation_desc is not None:
            if self.c_desc.dtype != cutlass.BFloat16 or self.d_row_desc.dtype != cutlass.BFloat16:
                raise ValueError("activation output requires BF16 C/D")
            self._expect_shape(self.activation_desc, (tensor_m, n, 1), "sample_activation")
            self._expect_stride(self.activation_desc, (n, 1, tensor_m * n), "sample_activation")
            self._check_dtype(self.activation_desc, cutlass.BFloat16, "sample_activation")
            self._expect_device(self.activation_desc, device, "sample_activation")

        for name, pointer in self._sample_data_ptrs.items():
            if pointer % 16 != 0:
                raise ValueError(f"{name} data pointer must be 16-byte aligned")

        if self.acc_dtype is not cutlass.Float32:
            raise ValueError(f"acc_dtype must be torch.float32, got {self.acc_dtype}")
        if self.m_aligned != 256:
            raise ValueError(f"m_aligned must be 256, got {self.m_aligned}")
        if tensor_m % 256 != 0:
            raise ValueError(f"sample_a M dimension must be 256-aligned, got {tensor_m}")
        if self.act_func not in ("dswiglu", "dgeglu", "dsituglu"):
            raise ValueError(f"act_func must be 'dswiglu', 'dgeglu', or 'dsituglu', got {self.act_func}")
        if self.act_func == "dsituglu":
            for name, value in (("situ_beta1", self.situ_beta1), ("situ_beta2", self.situ_beta2)):
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{name} must be finite and positive, got {value}")
            if self._framework != "torch":
                raise NotImplementedError("BF16 dsituglu requires torch tensors")
        if self.act_func == "dgeglu" and (
            not all(math.isfinite(value) for value in (self.geglu_alpha, self.glu_clamp_min, self.glu_clamp_max))
            or self.geglu_alpha <= 0
            or self.glu_clamp_min >= self.glu_clamp_max
        ):
            raise ValueError("dGeGLU requires finite positive alpha and ordered finite clamp bounds")
        if self.b_major not in ("k", "n"):
            raise ValueError(f"b_major must be 'k' or 'n', got {self.b_major}")
        if self._is_sm90:
            if self.weight_mode != MoEWeightMode.DENSE:
                raise NotImplementedError("SM90 grouped GEMM dGLU supports dense weights (sample_b) only, not discrete b_ptrs")
            if self._has_dbias or self.activation_desc is not None:
                raise NotImplementedError("SM90 grouped GEMM dGLU writes neither dbias nor the activation output")
            for desc, name in ((self.c_desc, "sample_c"), (self.d_row_desc, "sample_d_row")):
                if _convert_to_cutlass_data_type(desc.dtype) not in (cutlass.BFloat16, cutlass.Float16):
                    raise NotImplementedError(f"SM90 grouped GEMM dGLU {name} must be BF16 or FP16, got {desc.dtype}")
        if self.expert_cnt <= 0 or self.expert_cnt > 1024:
            raise ValueError(f"expert count must be in [1, 1024], got {self.expert_cnt}")
        self._not_implemented_error_if(
            self._deterministic and (self._has_dbias or self._framework != "torch"),
            "deterministic dprob is implemented only for torch tensors without dbias",
        )

        if not self._kernel.can_implement(
            cutlass.BFloat16,
            _convert_to_cutlass_data_type(self.c_desc.dtype),
            _convert_to_cutlass_data_type(self.d_row_desc.dtype),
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
            self.act_func,
        ):
            raise ValueError("Unsupported BF16 grouped GEMM dGLU configuration")

        if not cuda_is_available():
            raise RuntimeError("CUDA is not available")
        major, minor = get_compute_capability()
        capability = major * 10 + minor
        if self.act_func == "dsituglu" and (major, minor) not in ((10, 0), (10, 3)):
            raise NotImplementedError(f"BF16 dsituglu requires SM100/SM103, found SM{capability}")
        if self.glu_layout == "gate_then_up" and self._is_sm90:
            # SM90 moves only C loads and D stores to the branch columns: both activations, any SM90 dGLU tile.
            if self.c_desc.shape[1] % 256 != 0:
                raise ValueError("gate_then_up BF16 dGLU requires each gate/up branch N divisible by 128")
        elif self.glu_layout == "gate_then_up":
            if (major, minor) not in ((10, 0), (10, 3), (10, 7)) or self._framework != "torch":
                raise NotImplementedError("gate_then_up BF16 dGLU requires torch tensors on SM100/103/107")
            if (major, minor) == (10, 7) and self.act_func != "dswiglu":
                raise NotImplementedError("gate_then_up BF16 dGLU on SM107 currently supports dswiglu only")
            if self.c_desc.dtype != cutlass.BFloat16 or self.d_row_desc.dtype != cutlass.BFloat16:
                raise NotImplementedError("gate_then_up BF16 dGLU requires BF16 C/D")
            if self.c_desc.shape[1] % 256 != 0:
                raise ValueError("gate_then_up BF16 dGLU requires each gate/up branch N divisible by 128")
        if self._is_sm90:
            if not has_wgmma(major):
                raise RuntimeError(f"The SM90 grouped GEMM dGLU requires SM90 (WGMMA), found SM{capability}")
        elif not has_tcgen05(major):
            raise RuntimeError(f"GroupedGemmDgluSm100 requires SM100+ with tcgen05 (not cc 12.x), found SM{capability}")
        self._is_supported = True
        return True

    def _kernel_instance(self):
        if self._kernel_obj is None:
            self._kernel_obj = self._kernel(
                acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
                use_2cta_instrs=self.use_2cta_instrs,
                mma_tiler_mn=self.mma_tiler_mn,
                cluster_shape_mn=self.cluster_shape_mn,
                vectorized_f32=self.vector_f32,
                expert_cnt=self.expert_cnt,
                weight_mode=self.weight_mode,
                use_dynamic_sched=self.use_dynamic_sched,
                act_func=self.act_func,
                **({} if self._is_sm90 else {"situ_beta1": self.situ_beta1, "situ_beta2": self.situ_beta2}),
                geglu_alpha=self.geglu_alpha,
                glu_clamp_max=self.glu_clamp_max,
                glu_clamp_min=self.glu_clamp_min,
                round_dgrad_to_input_dtype=self.round_dgrad_to_input_dtype,
                glu_layout=self.glu_layout,
                **({"deterministic": True} if self._deterministic else {}),
                **self.streaming_options,
            )
        return self._kernel_obj

    def scratch_workspace_bytes(self) -> int:
        """Caller-provided scratch ``execute(workspace=)`` carves (recipe R2): the per-expert
        TMA-descriptor slots and the dynamic-scheduler counter, 128-byte aligned, never 0."""
        self._ensure_support_checked()
        if not hasattr(self, "_scratch_nbytes"):
            # With streaming_signal_capacity the workspace is the caller's signal workspace, exactly the kernel's bytes.
            self._scratch_nbytes = (
                self.streaming_workspace_bytes
                if self.streaming_workspace_bytes is not None
                else max(align_up(self._kernel_instance().get_workspace_bytes(), 128), 128)
            )
        return self._scratch_nbytes

    def compile(self) -> None:
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return

        kernel = self._kernel_instance()
        hardware_info = cutlass.utils.HardwareInfo()
        max_active_clusters = hardware_info.get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1]) - self.num_cluster_overlap_margin
        if max_active_clusters <= 0:
            raise ValueError("max_active_clusters must be > 0 after applying CUDNNFE_CLUSTER_OVERLAP_MARGIN")

        # Compile-time stand-ins carry type and alignment only (R11); the live addresses
        # arrive at execute as plain ints.
        gmem = cute.AddressSpace.gmem
        workspace_fake = make_ptr(cutlass.Uint8, 128, gmem, assumed_align=128)
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)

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
            self.d_row_desc.dtype,
            self.d_row_desc.shape,
            self.d_row_desc.stride_order,
            dynamic_mode=0,
            divisibility=256,
        )
        valid_m = cute.sym_int(divisibility=256)
        activation_fake = (
            self._make_fake_cute_compact_tensor(
                self.activation_desc.dtype, self.activation_desc.shape, self.activation_desc.stride_order, dynamic_mode=0, divisibility=256
            )
            if self.activation_desc is not None
            else None
        )
        prob_fake = self._make_fake_cute_tensor(self.prob_desc.dtype, (valid_m, 1, 1), self.prob_desc.stride)
        dprob_fake = self._make_fake_cute_tensor(self.dprob_desc.dtype, (valid_m, *self.dprob_desc.shape[1:]), self.dprob_desc.stride)

        if self.weight_mode == MoEWeightMode.DENSE:
            b_fake = self._make_fake_cute_tensor_from_desc(self.b_desc)
            n_value = cutlass.Int32(0)
            k_value = cutlass.Int32(0)
            b_stride = cutlass.Int64(0)
            b_major_mode = OperandMajorMode.MN if self.canonical_b_n_major else OperandMajorMode.K
        else:
            b_fake = make_ptr(cutlass.Int64, 16, gmem, assumed_align=8)
            n, k = self.b_shape[:2]
            n_value = cutlass.Int32(n)
            k_value = cutlass.Int32(k)
            b_stride = cutlass.Int64(k if self.b_major == "k" else n)
            b_major_mode = OperandMajorMode.K if self.b_major == "k" else OperandMajorMode.MN

        raw_compiled = cute.compile(
            kernel,
            a=canonical_mx_fake(a_fake, self.canonical_a),
            b=canonical_b_fake(b_fake, self.canonical_b, self.canonical_b_n_major),
            n=n_value,
            k=k_value,
            b_stride_size=b_stride,
            b_major_mode=b_major_mode,
            workspace_ptr=workspace_fake,
            c=canonical_mx_fake(c_fake, self.canonical_c),
            d=canonical_mx_fake(d_fake, self.canonical_d_row),
            padded_offsets=self._make_fake_cute_tensor_from_desc(self.padded_offsets_desc),
            alpha=self._make_fake_cute_tensor_from_desc(self.alpha_desc),
            beta=self._make_fake_cute_tensor_from_desc(self.beta_desc),
            prob=canonical_prob_fake(prob_fake, self.canonical_prob),
            dprob=canonical_prob_fake(dprob_fake, self.canonical_dprob),
            linear_offset=cutlass.Float32(0.0),
            dbias_tensor=self._make_fake_cute_tensor_from_desc(self.dbias_desc),
            max_active_clusters=max_active_clusters,
            stream=fake_stream,
            activation=canonical_mx_fake(activation_fake, self.canonical_activation),
            options="--enable-tvm-ffi",
        )
        cached_n, cached_k, cached_b_stride = n_value, k_value, b_stride

        def tensor_api(
            a_tensor,
            c_tensor,
            d_row_tensor,
            padded_offsets,
            alpha_tensor,
            beta_tensor,
            prob_tensor,
            dprob_tensor,
            b_tensor,
            b_ptrs,
            dbias_tensor,
            workspace_ptr,
            stream,
            linear_offset,
            activation_tensor=None,
        ) -> None:
            b_arg = b_tensor if self.weight_mode == MoEWeightMode.DENSE else int(get_data_ptr(b_ptrs))
            launch(
                raw_compiled,
                a_tensor,
                b_arg,
                cached_n,
                cached_k,
                cached_b_stride,
                workspace_ptr,
                c_tensor,
                d_row_tensor,
                padded_offsets,
                alpha_tensor,
                beta_tensor,
                prob_tensor,
                dprob_tensor,
                cutlass.Float32(linear_offset),
                dbias_tensor,
                kernel_stream(stream),
                activation_tensor,
            )

        self._compiled_kernel = tensor_api

    def _validate_live_tensor(
        self, tensor: torch.Tensor, sample: TensorDesc, name: str, *, dynamic_m: bool = False, normalize=None, canonical: bool = False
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
                raise ValueError(f"{name} shape suffix mismatch: expected {sample.shape[1:]}, got {desc.shape[1:]}")
            if desc.stride_order != sample.stride_order:
                raise ValueError(f"{name} layout mismatch: expected stride order {sample.stride_order}, got {desc.stride_order}")
        elif desc.shape != sample.shape or desc.stride != sample.stride:
            raise ValueError(f"{name} descriptor mismatch: expected shape/stride {sample.shape}/{sample.stride}, " f"got {desc.shape}/{desc.stride}")
        return desc

    def validate_live_operands(
        self,
        a_tensor,
        c_tensor,
        d_row_tensor,
        padded_offsets,
        alpha_tensor,
        beta_tensor,
        prob_tensor,
        dprob_tensor,
        b_tensor,
        b_ptrs,
        dbias_tensor,
        activation_tensor,
    ) -> None:
        """Every metadata-only execute check; execute() memoizes it on the operands' metadata."""
        a_desc = self._validate_live_tensor(a_tensor, self.a_desc, "a_tensor", dynamic_m=True, normalize=normalize_mx, canonical=self.canonical_a)
        tensor_m, k, _ = a_desc.shape
        if tensor_m % 256 != 0:
            raise ValueError(f"a_tensor M dimension must be 256-aligned, got {tensor_m}")
        c_desc = self._validate_live_tensor(c_tensor, self.c_desc, "c_tensor", dynamic_m=True, normalize=normalize_mx, canonical=self.canonical_c)
        d_desc = self._validate_live_tensor(
            d_row_tensor, self.d_row_desc, "d_row_tensor", dynamic_m=True, normalize=normalize_mx, canonical=self.canonical_d_row
        )
        prob_desc = self._validate_live_tensor(
            prob_tensor, self.prob_desc, "prob_tensor", dynamic_m=True, normalize=normalize_prob, canonical=self.canonical_prob
        )
        dprob_desc = self._validate_live_tensor(
            dprob_tensor, self.dprob_desc, "dprob_tensor", dynamic_m=True, normalize=normalize_prob, canonical=self.canonical_dprob
        )
        self._validate_live_tensor(padded_offsets, self.padded_offsets_desc, "padded_offsets")
        self._validate_live_tensor(alpha_tensor, self.alpha_desc, "alpha_tensor")
        self._validate_live_tensor(beta_tensor, self.beta_desc, "beta_tensor")

        two_n = c_desc.shape[1]
        self._expect_shape(c_desc, (tensor_m, two_n, 1), "c_tensor")
        self._expect_shape(d_desc, (tensor_m, two_n, 1), "d_row_tensor")
        self._expect_shape(prob_desc, (tensor_m, 1, 1), "prob_tensor")
        self._expect_shape(dprob_desc, (tensor_m, self._dprob_slots, 1), "dprob_tensor")
        self._expect_stride(a_desc, (k, 1, tensor_m * k), "a_tensor")
        self._expect_stride(c_desc, (two_n, 1, tensor_m * two_n), "c_tensor")
        self._expect_stride(d_desc, (two_n, 1, tensor_m * two_n), "d_row_tensor")
        self._expect_stride(prob_desc, canonicalize_unit_dim_strides((tensor_m, 1, 1), (1, 1, 1)), "prob_tensor")
        self._expect_stride(dprob_desc, self._dprob_stride(tensor_m), "dprob_tensor")

        if self._has_dbias:
            if dbias_tensor is None:
                raise ValueError("dbias_tensor is required because the API was compiled with sample_dbias")
            self._validate_live_tensor(dbias_tensor, self.dbias_desc, "dbias_tensor")
        elif dbias_tensor is not None:
            raise ValueError("dbias_tensor must be omitted because the API was compiled without sample_dbias")

        if self.activation_desc is not None:
            if activation_tensor is None:
                raise ValueError("activation_tensor is required because the API was compiled with sample_activation")
            activation_desc = self._validate_live_tensor(
                activation_tensor, self.activation_desc, "activation_tensor", dynamic_m=True, normalize=normalize_mx, canonical=self.canonical_activation
            )
            self._expect_shape(activation_desc, (tensor_m, two_n // 2, 1), "activation_tensor")
            self._expect_stride(activation_desc, (two_n // 2, 1, tensor_m * (two_n // 2)), "activation_tensor")
        elif activation_tensor is not None:
            raise ValueError("activation_tensor must be omitted because the API was compiled without sample_activation")

        if self.weight_mode == MoEWeightMode.DENSE:
            if b_tensor is None or b_ptrs is not None:
                raise ValueError("Dense execution requires b_tensor and forbids b_ptrs")
            self._validate_live_tensor(b_tensor, self.b_desc, "b_tensor", normalize=self.normalize_b, canonical=self.canonical_b)
        else:
            if b_tensor is not None or b_ptrs is None:
                raise ValueError("Discrete execution requires b_ptrs and forbids b_tensor")
            _validate_pointer_tensor(b_ptrs, "b_ptrs", self.expert_cnt)
            if get_device(b_ptrs) != self.a_desc.device:
                raise ValueError(f"b_ptrs must be on the same device as a_tensor ({self.a_desc.device}), got {get_device(b_ptrs)}")

    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_row_tensor: torch.Tensor,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        beta_tensor: torch.Tensor,
        prob_tensor: torch.Tensor,
        dprob_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        b_ptrs: Optional[torch.Tensor] = None,
        dbias_tensor: Optional[torch.Tensor] = None,
        linear_offset: float = 0.0,
        current_stream: Optional[cuda.CUstream] = None,
        activation_tensor: Optional[torch.Tensor] = None,
        *,
        workspace=None,
    ) -> None:
        """``workspace``: caller-owned, 128-byte-aligned, contiguous device buffer of at least
        ``scratch_workspace_bytes()`` bytes (torch tensor or any DLPack buffer); never allocated here."""
        # A cached plan may be executed with a larger A than its sample: check the capacity against this call's rows.
        check_streaming_signal_capacity(self.streaming_signal_capacity, a_tensor)
        if current_stream is None:
            # torch inputs stay ordered with the caller's current torch stream;
            # other frameworks (e.g. JAX) default to the CUDA legacy default stream.
            current_stream = default_stream(detect_framework(a_tensor))
        if self._compiled_kernel is None:
            raise RuntimeError("Kernel not compiled; call compile() first")

        operands = (
            a_tensor,
            c_tensor,
            d_row_tensor,
            padded_offsets,
            alpha_tensor,
            beta_tensor,
            prob_tensor,
            dprob_tensor,
            b_tensor,
            b_ptrs,
            dbias_tensor,
            activation_tensor,
        )
        validate_once(self._validated_signatures, self.validate_live_operands, operands)

        # Per call: data pointers change even when the metadata does not.
        for tensor, name in (
            (a_tensor, "a_tensor"),
            (c_tensor, "c_tensor"),
            (d_row_tensor, "d_row_tensor"),
            (padded_offsets, "padded_offsets"),
            (alpha_tensor, "alpha_tensor"),
            (beta_tensor, "beta_tensor"),
            (prob_tensor, "prob_tensor"),
            (dprob_tensor, "dprob_tensor"),
            (dbias_tensor, "dbias_tensor"),
            (b_tensor, "b_tensor"),
        ):
            if tensor is not None:
                self._validate_data_alignment(tensor, name)
        debug_validate_offsets(padded_offsets, expert_cnt=self.expert_cnt, limit=get_shape(a_tensor)[0], mode="padded", stream=current_stream)
        if activation_tensor is not None:
            self._validate_activation_aliases(
                activation_tensor,
                {
                    "a_tensor": a_tensor,
                    "b_tensor": b_tensor,
                    "c_tensor": c_tensor,
                    "d_row_tensor": d_row_tensor,
                    "padded_offsets": padded_offsets,
                    "alpha_tensor": alpha_tensor,
                    "beta_tensor": beta_tensor,
                    "prob_tensor": prob_tensor,
                    "dprob_tensor": dprob_tensor,
                    "dbias_tensor": dbias_tensor,
                    "b_ptrs": b_ptrs,
                },
            )
        if b_ptrs is not None:
            if get_data_ptr(b_ptrs) % 8 != 0:
                raise ValueError("b_ptrs data pointer must be 8-byte aligned")
            debug_validate_pointer_values(b_ptrs, "b_ptrs", stream=current_stream)
            self._record_pointer_stream(b_ptrs, current_stream)

        if self.streaming_workspace_bytes is not None:
            check_streaming_signal_workspace(workspace, self.streaming_workspace_bytes, a_tensor, "streaming_signal_capacity")
        nbytes = self.scratch_workspace_bytes()
        ws_view = Workspace(workspace, nbytes, type(self).__name__, device=self.a_desc.device.index).take(nbytes, "uint8")
        validate_workspace_aliases(
            ws_view.data_ptr(),
            nbytes,
            a_tensor=a_tensor,
            c_tensor=c_tensor,
            d_row_tensor=d_row_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            beta_tensor=beta_tensor,
            prob_tensor=prob_tensor,
            dprob_tensor=dprob_tensor,
            b_tensor=b_tensor,
            b_ptrs=b_ptrs,
            dbias_tensor=dbias_tensor,
            activation_tensor=activation_tensor,
        )
        self._compiled_kernel(
            a_tensor,
            c_tensor,
            d_row_tensor,
            padded_offsets,
            alpha_tensor,
            beta_tensor,
            prob_tensor,
            dprob_tensor,
            b_tensor,
            b_ptrs,
            dbias_tensor,
            ws_view.data_ptr(),
            current_stream,
            linear_offset,
            activation_tensor,
        )
