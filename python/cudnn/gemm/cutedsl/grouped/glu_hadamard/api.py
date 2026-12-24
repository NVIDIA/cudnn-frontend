# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FE API for grouped GEMM GLU + Hadamard forward fusion."""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Optional, Tuple

from cuda.bindings import driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from cudnn.api_base import APIBase, TupleDict, ceil_div, is_power_of_2
from cudnn.datatypes import _convert_to_cutlass_data_type

from ..backend_utils import row_major_layout
from ..canonical import (
    b_nkl,
    canonical_b_fake,
    canonical_mx_fake,
    canonical_prob_fake,
    check_canonical_contiguous,
    check_packed_sf,
    check_sf_shape,
    is_flat_sf,
    layout_desc,
    make_flat_sf_fake,
    normalize_b,
    normalize_mx,
    normalize_prob,
)
from ..moe_utils import MoEWeightMode
from ..glu_layout import GLU_LAYOUTS, validate_glu_layout
from ..moe_glu_activations import resolve_hadamard_geglu
from .hadamard_utils import HADAMARD_SIZE, hadamard_matrix
from .moe_blockscaled_grouped_gemm_glu_hadamard import BlockScaledMoEGroupedGemmGluHadamardKernel

# The GLU + Hadamard fusion is block-scaled only: its mandatory scale-factor inputs
# (sfa/sfb) use an MMA-interleaved 6-D layout with no row-major equivalent, so they
# are not expressible as JAX arrays and the API stays torch-only.
_JAX_ERROR = (
    "grouped GEMM GLU hadamard is not supported for JAX arrays: the block-scaled "
    "scale-factor tensors (sfa/sfb) use an MMA-interleaved layout that is not expressible as JAX arrays; "
    "pass torch tensors"
)


def _require_torch_inputs(sample: Any, api_name: str) -> None:
    from cudnn.tensor_adapter import detect_framework

    framework = detect_framework(sample)
    if framework == "jax":
        raise ValueError(_JAX_ERROR)
    if framework != "torch":
        raise ValueError(f"Unsupported tensor framework '{framework}' for {api_name}; pass torch tensors")


def _reinterpret_raw_grouped_fp4_tensor(tensor: torch.Tensor) -> torch.Tensor:
    import torch

    if tensor.dtype == torch.uint8:
        cute_tensor = from_dlpack(tensor, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=1)
        cute_tensor.element_type = cutlass.Float4E2M1FN
        return cute_tensor
    return tensor


class GroupedGemmGluHadamardSm100(APIBase):
    """Grouped GEMM GLU forward kernel with fused Hadamard transform."""

    supports_glu_layouts = GLU_LAYOUTS
    supports_gate_then_up_precisions = ("nvfp4",)
    supports_gate_then_up_activations = ("swiglu", "geglu", "situglu")
    supports_gate_then_up_archs = ((10, 0), (10, 3), (10, 7))
    supports_gate_then_up_mma_tilers = ((256, 256),)

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d: torch.Tensor,
        sample_sfa: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_prob: torch.Tensor,
        sample_b: Optional[torch.Tensor] = None,
        sample_sfb: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        b_major: str = "k",
        sample_amax: Optional[torch.Tensor] = None,
        sample_post_rht_amax: Optional[torch.Tensor] = None,
        sample_bias: Optional[torch.Tensor] = None,
        sample_hadamard: Optional[torch.Tensor] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Tuple[int, int] = (256, 256),
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        sf_vec_size: int = 16,
        vector_f32: bool = False,
        m_aligned: int = 256,
        act_func: str = "swiglu",
        situ_beta1: float = 4.0,
        situ_beta2: float = 25.0,
        use_dynamic_sched: bool = False,
        use_tmem_post_rht_amax: bool = False,
        tanh_clamp_scale: Optional[float] = None,
        rht_sign_mask: int = 0,
        glu_layout: str = "interleaved_32",
        geglu_alpha: float = 1.702,
        linear_offset: Optional[float] = None,
        glu_clamp_min: Optional[float] = None,
        glu_clamp_max: Optional[float] = None,
    ):
        if sample_a is not None:
            _require_torch_inputs(sample_a, "GroupedGemmGluHadamardSm100")
        import torch

        if acc_dtype is None:
            acc_dtype = torch.float32
        super().__init__()

        self.glu_layout = validate_glu_layout(glu_layout)
        self._warn_experimental_api()
        self._interpret_uint8_as_fp4x2 = True
        self._sample_a_tensor = sample_a
        self._sample_b_tensor = sample_b

        if sample_b is not None and num_experts is None:
            self.weight_mode = MoEWeightMode.DENSE
            if sample_sfb is None:
                raise ValueError("sample_sfb is required when sample_b is provided")
        elif num_experts is not None and sample_b is None:
            self.weight_mode = MoEWeightMode.DISCRETE
            if b_shape is None or b_dtype is None:
                raise ValueError("b_shape and b_dtype are required in discrete mode")
        else:
            raise ValueError("Provide either (sample_b, sample_sfb) or (num_experts, b_shape, b_dtype)")

        self.canonical_a, sample_a = normalize_mx(sample_a)
        self.canonical_c, sample_c = normalize_mx(sample_c)
        self.canonical_d, sample_d = normalize_mx(sample_d)
        self.canonical_prob, sample_prob = normalize_prob(sample_prob)
        self.canonical_b, sample_b = normalize_b(sample_b)
        self.sfa_is_flat = is_flat_sf(sample_sfa)
        self.sfb_is_flat = is_flat_sf(sample_sfb)
        if (self.canonical_a or self.canonical_b) and sample_a.dtype == torch.uint8:
            raise ValueError("Canonical layouts require torch.float4_e2m1fn_x2 operands")

        def operand_desc(tensor, name, canonical, **kwargs):
            return layout_desc(self, tensor, name) if canonical else self._make_tensor_desc(tensor, name=name, **kwargs)

        self.a_desc = operand_desc(sample_a, "sample_a", self.canonical_a, interpret_uint8_as_fp4x2=False)
        self.c_desc = operand_desc(sample_c, "sample_c", self.canonical_c)
        self.d_desc = operand_desc(sample_d, "sample_d", self.canonical_d)
        self.sfa_desc = self._make_tensor_desc(sample_sfa, name="sample_sfa")
        self.padded_offsets_desc = self._make_tensor_desc(sample_padded_offsets, name="sample_padded_offsets")
        self.alpha_desc = self._make_tensor_desc(sample_alpha, name="sample_alpha")
        self.prob_desc = operand_desc(sample_prob, "sample_prob", self.canonical_prob)
        self.bias_desc = self._make_tensor_desc(sample_bias, name="sample_bias")
        if self.weight_mode == MoEWeightMode.DENSE:
            self.b_desc = operand_desc(sample_b, "sample_b", self.canonical_b, interpret_uint8_as_fp4x2=False)
            self.sfb_desc = self._make_tensor_desc(sample_sfb, name="sample_sfb")
            self.expert_cnt = self.padded_offsets_desc.shape[0]
            self.b_shape = None
            self.b_dtype = None
            self.b_major = b_major
        else:
            self.b_desc = None
            self.sfb_desc = None
            self.expert_cnt = num_experts
            self.b_shape = b_shape
            self.b_dtype = b_dtype
            self.b_major = b_major
            self._value_error_if(
                self.padded_offsets_desc.shape[0] != self.expert_cnt,
                f"padded_offsets length ({self.padded_offsets_desc.shape[0]}) must equal num_experts ({self.expert_cnt})",
            )
        if sample_amax is None:
            sample_amax = torch.empty((self.expert_cnt, 1), dtype=torch.float32, device=sample_a.device)
        self.amax_desc = self._make_tensor_desc(sample_amax, name="sample_amax")
        if sample_post_rht_amax is None:
            sample_post_rht_amax = torch.empty((self.expert_cnt, 1), dtype=torch.float32, device=sample_a.device)
        self.post_rht_amax_desc = self._make_tensor_desc(sample_post_rht_amax, name="sample_post_rht_amax")
        # Random sign mask of the consumer's randomized Hadamard transform (bit i negates
        # input element i of each 16-token block). The post-RHT amax is computed for that
        # transform; the plain Hadamard amax can be off by the sign pattern and either clip
        # or waste range when the consumer quantizes with it.
        if not isinstance(rht_sign_mask, int) or not 0 <= rht_sign_mask < (1 << HADAMARD_SIZE):
            raise ValueError(f"rht_sign_mask must be a {HADAMARD_SIZE}-bit integer, got {rht_sign_mask!r}")
        self.rht_sign_mask = int(rht_sign_mask)
        if sample_hadamard is None:
            self.hadamard_tensor = self._make_hadamard_tensor(sample_a.device, self.rht_sign_mask)
        else:
            if self.rht_sign_mask != 0:
                raise ValueError("rht_sign_mask cannot be combined with sample_hadamard; fold the signs into the tensor instead")
            self.hadamard_tensor = self._normalize_hadamard_tensor(
                sample_hadamard,
                device=sample_a.device,
                name="sample_hadamard",
            )

        self.acc_dtype = acc_dtype
        self.mma_tiler_mn = mma_tiler_mn
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn if cluster_shape_mn is not None else ((2, 1) if self.use_2cta_instrs else (1, 1))
        self.sf_vec_size = sf_vec_size
        self.vector_f32 = vector_f32
        self.m_aligned = m_aligned
        self.act_func = act_func
        self.geglu_alpha, self.linear_offset, self.glu_clamp_min, self.glu_clamp_max = resolve_hadamard_geglu(
            act_func, geglu_alpha, linear_offset, glu_clamp_min, glu_clamp_max
        )
        if act_func == "geglu" and self.glu_clamp_max is None:
            self.glu_clamp_min, self.glu_clamp_max = -7.0, 7.0
        self.situ_beta1 = float(situ_beta1)
        self.situ_beta2 = float(situ_beta2)
        # Soft-clamp scale for act_func='srelu': (s * tanh(relu(x) / s))^2 instead of
        # relu(x)^2. Must match the dsrelu kernel's tanh_clamp_scale in the backward.
        if tanh_clamp_scale is not None:
            self._value_error_if(
                act_func != "srelu",
                f"tanh_clamp_scale is only supported with act_func='srelu', got {act_func}",
            )
            self._value_error_if(
                not math.isfinite(tanh_clamp_scale) or tanh_clamp_scale <= 0.0,
                f"tanh_clamp_scale must be finite and positive, got {tanh_clamp_scale}",
            )
        self.tanh_clamp_scale = float(tanh_clamp_scale) if tanh_clamp_scale is not None else None
        if self.act_func == "situglu":
            self._value_error_if(
                not math.isfinite(self.situ_beta1) or self.situ_beta1 <= 0.0,
                f"situ_beta1 must be finite and positive, got {self.situ_beta1}",
            )
            self._value_error_if(
                not math.isfinite(self.situ_beta2) or self.situ_beta2 <= 0.0,
                f"situ_beta2 must be finite and positive, got {self.situ_beta2}",
            )
        self.use_dynamic_sched = use_dynamic_sched
        self.use_tmem_post_rht_amax = use_tmem_post_rht_amax
        self._kernel = BlockScaledMoEGroupedGemmGluHadamardKernel
        self.num_cluster_overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
        self._workspace = None

    @staticmethod
    def _make_hadamard_tensor(device: torch.device, rht_sign_mask: int = 0) -> torch.Tensor:
        import torch

        hadamard = hadamard_matrix(HADAMARD_SIZE, dtype=torch.bfloat16, device=device)
        if rht_sign_mask:
            # Input-side random signs: negate the rows the mask selects (row k is the weight
            # of input element k), matching the smem FWHT path and the consumer's RHT.
            signs = torch.tensor([-1.0 if (rht_sign_mask >> k) & 1 else 1.0 for k in range(HADAMARD_SIZE)], dtype=torch.bfloat16, device=device)
            hadamard = hadamard * signs[:, None]
        return hadamard.t().contiguous()

    @classmethod
    def _normalize_hadamard_tensor(
        cls,
        hadamard_tensor: torch.Tensor,
        *,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        import torch

        expected_shape = (HADAMARD_SIZE, HADAMARD_SIZE)
        if tuple(hadamard_tensor.shape) != expected_shape:
            raise ValueError(f"{name} tensor shape mismatch: expected {expected_shape}, got {tuple(hadamard_tensor.shape)}")
        if hadamard_tensor.dtype != torch.bfloat16 or hadamard_tensor.device != device:
            hadamard_tensor = hadamard_tensor.to(device=device, dtype=torch.bfloat16)
        if not hadamard_tensor.is_contiguous():
            hadamard_tensor = hadamard_tensor.contiguous()
        return hadamard_tensor

    def check_support(self) -> bool:
        import torch

        tensor_m, k, _ = self._tensor_shape(self.a_desc, name="sample_a")
        if self.weight_mode == MoEWeightMode.DENSE:
            n, _, l = self._tensor_shape(self.b_desc, name="sample_b")
        else:
            if len(self.b_shape) == 2:
                n, b_k = self.b_shape
            else:
                n, b_k, _ = self.b_shape
            self._value_error_if(b_k != k, f"B K dimension ({b_k}) must match A K dimension ({k})")
            l = self.expert_cnt
        _, n_c, _ = self._tensor_shape(self.c_desc, name="sample_c")
        _, n_d, _ = self._tensor_shape(self.d_desc, name="sample_d")
        n_out = n if self.act_func == "srelu" else n // 2

        self._value_error_if(l != self.expert_cnt, f"B L dimension ({l}) must match expert_cnt ({self.expert_cnt})")
        self._value_error_if(n % 64 != 0, f"N must be divisible by 64, got {n}")
        self._value_error_if(n_out % HADAMARD_SIZE != 0, f"D N dimension must be divisible by {HADAMARD_SIZE}, got {n_out}")

        self._check_tensor_shape(self.a_desc, (tensor_m, k, 1), "A")
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_tensor_shape(self.b_desc, (n, k, l), "B")
        self._check_tensor_shape(self.c_desc, (tensor_m, n, 1), "C")
        self._check_tensor_shape(self.d_desc, (tensor_m, n_out, 1), "D")
        check_sf_shape(self, self.sfa_desc, self.sfa_is_flat, (32, 4, ceil_div(tensor_m, 128), 4, ceil_div(ceil_div(k, self.sf_vec_size), 4), 1), "SFA")
        if self.weight_mode == MoEWeightMode.DENSE:
            check_sf_shape(self, self.sfb_desc, self.sfb_is_flat, (32, 4, ceil_div(n, 128), 4, ceil_div(ceil_div(k, self.sf_vec_size), 4), l), "SFB")
        self._check_tensor_shape(self.padded_offsets_desc, (l,), "padded_offsets")
        self._check_tensor_shape(self.alpha_desc, (l,), "alpha")
        self._check_tensor_shape(self.prob_desc, (tensor_m, 1, 1), "prob")
        self._check_tensor_shape(self.bias_desc, (n, l), "bias")
        self._check_tensor_shape(self.amax_desc, (l, 1), "amax")
        self._check_tensor_shape(self.post_rht_amax_desc, (l, 1), "post_rht_amax")
        self._check_tensor_shape(self.hadamard_tensor, (HADAMARD_SIZE, HADAMARD_SIZE), "hadamard")

        self._check_tensor_stride(self.a_desc, stride=[(k, 1, tensor_m * k)], name="A", extra_error_msg="A must have k-major layout")
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_tensor_stride(self.b_desc, stride=[(k, 1, n * k)], name="B", extra_error_msg="B must have k-major layout")
        self._check_tensor_stride(self.c_desc, stride=[(n_c, 1, tensor_m * n_c)], name="C", extra_error_msg="C must have n-major layout")
        self._check_tensor_stride(self.d_desc, stride=[(n_d, 1, tensor_m * n_d)], name="D", extra_error_msg="D must have n-major layout")
        self._check_tensor_stride(self.bias_desc, stride=[(1, n)], name="bias")

        self.ab_dtype = self._check_dtype(
            self.a_desc,
            dtype=[torch.float4_e2m1fn_x2, torch.uint8],
            name="A",
        )
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_dtype(self.b_desc, dtype=self.ab_dtype, name="B", extra_error_msg="B must match A dtype")
        else:
            self._value_error_if(self.b_dtype != self.ab_dtype, f"b_dtype ({self.b_dtype}) must match A dtype ({self.ab_dtype})")
            self._value_error_if(self.b_major not in ["k", "n"], f"b_major must be 'k' or 'n', got {self.b_major}")
            self._value_error_if(self._is_fp4x2(self.ab_dtype) and self.b_major != "k", "b_major must be 'k' when ab_dtype is fp4")
        self.sf_dtype = self._check_dtype(self.sfa_desc, dtype=[torch.float8_e8m0fnu, torch.float8_e4m3fn], name="SFA")
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_dtype(self.sfb_desc, dtype=self.sf_dtype, name="SFB", extra_error_msg="SFB must match SFA dtype")
        self.c_dtype = self._check_dtype(self.c_desc, dtype=[torch.float16, torch.bfloat16], name="C")
        self.d_dtype = self._check_dtype(self.d_desc, dtype=[torch.float16, torch.bfloat16], name="D")
        self._check_dtype(self.alpha_desc, dtype=torch.float32, name="alpha")
        self._check_dtype(self.prob_desc, dtype=torch.float32, name="prob")
        self._check_dtype(self.bias_desc, dtype=[torch.float16, torch.bfloat16, torch.float32], name="bias")
        self._check_dtype(self.amax_desc, dtype=torch.float32, name="amax")
        self._check_dtype(self.post_rht_amax_desc, dtype=torch.float32, name="post_rht_amax")
        self._check_dtype(self.hadamard_tensor, dtype=torch.bfloat16, name="hadamard")
        self._check_dtype(self.acc_dtype, dtype=torch.float32, name="acc_dtype")

        self._value_error_if(self.sf_vec_size not in [16, 32], f"sf_vec_size must be 16 or 32, got {self.sf_vec_size}")
        self._value_error_if(
            self.act_func not in ["swiglu", "geglu", "situglu", "srelu"],
            f"act_func must be 'swiglu', 'geglu', 'situglu', or 'srelu', got {self.act_func}",
        )
        self._value_error_if(
            not self.use_2cta_instrs or self.mma_tiler_mn != (256, 256), f"Hadamard fusion requires mma_tiler_mn=(256, 256), got {self.mma_tiler_mn}"
        )
        self._value_error_if(self.cluster_shape_mn[0] % 2 != 0, f"cluster_shape_mn[0] must be divisible by 2, got {self.cluster_shape_mn[0]}")
        self._value_error_if(
            not (
                self.cluster_shape_mn[0] * self.cluster_shape_mn[1] <= 16
                and self.cluster_shape_mn[0] > 0
                and self.cluster_shape_mn[1] > 0
                and self.cluster_shape_mn[0] <= 4
                and self.cluster_shape_mn[1] <= 4
                and is_power_of_2(self.cluster_shape_mn[0])
                and is_power_of_2(self.cluster_shape_mn[1])
            ),
            f"Invalid cluster shape: {self.cluster_shape_mn}",
        )
        self._value_error_if(
            self.m_aligned != BlockScaledMoEGroupedGemmGluHadamardKernel.FIX_PAD_SIZE,
            f"m_aligned must be {BlockScaledMoEGroupedGemmGluHadamardKernel.FIX_PAD_SIZE}, got {self.m_aligned}",
        )
        self._value_error_if(self.expert_cnt > 1024, f"expert_cnt must be <= 1024, got {self.expert_cnt}")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        from cudnn.tensor_adapter import has_tcgen05

        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        compute_capability = major * 10 + minor
        if not has_tcgen05(major):
            raise RuntimeError(f"GroupedGemmGluHadamardSm100 requires SM100+ with tcgen05 (not cc 12.x), found SM{compute_capability}")

        if self.glu_layout == "gate_then_up":
            if compute_capability not in (100, 103, 107):
                raise NotImplementedError("gate_then_up requires SM100, SM103, or SM107")
            if self.act_func not in self.supports_gate_then_up_activations or n % 256:
                raise NotImplementedError("gate_then_up requires a gated activation and full N divisible by 256 (F divisible by 128)")
            if self.mma_tiler_mn != (256, 256) or self.cluster_shape_mn != (2, 1):
                raise NotImplementedError("gate_then_up Hadamard requires mma_tiler_mn=(256, 256), cluster_shape_mn=(2, 1)")
            if self.sf_dtype != torch.float8_e4m3fn or self.sf_vec_size != 16 or self.c_dtype != torch.bfloat16 or self.d_dtype != torch.bfloat16:
                raise NotImplementedError("gate_then_up Hadamard supports NVFP4 E2M1/E4M3, sf_vec_size=16, BF16 C/D")
            if self.weight_mode == MoEWeightMode.DISCRETE and self.use_tmem_post_rht_amax:
                raise NotImplementedError(
                    "gate_then_up with discrete weights and use_tmem_post_rht_amax=True is unsupported by the current compiler; "
                    "select use_tmem_post_rht_amax=False for the existing SMEM RHT path"
                )

        if not self._kernel.can_implement(
            _convert_to_cutlass_data_type(self.ab_dtype, interpret_uint8_as_fp4x2=self._interpret_uint8_as_fp4x2),
            _convert_to_cutlass_data_type(self.sf_dtype),
            self.sf_vec_size,
            _convert_to_cutlass_data_type(self.acc_dtype),
            _convert_to_cutlass_data_type(self.d_dtype),
            self.use_2cta_instrs,
            self.mma_tiler_mn,
            self.cluster_shape_mn,
            self.m_aligned,
            n,
            k,
            l,
            "k",
            self.b_major,
            "n",
            self.m_aligned,
        ):
            raise RuntimeError("Unsupported grouped GEMM GLU hadamard configuration")

        self._is_supported = True
        return True

    def compile(self) -> None:
        import torch

        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return
        if self.a_desc.shape[0] == 0:
            return

        kernel = self._kernel(
            sf_vec_size=self.sf_vec_size,
            acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
            use_2cta_instrs=self.use_2cta_instrs,
            mma_tiler_mn=self.mma_tiler_mn,
            cluster_shape_mn=self.cluster_shape_mn,
            vectorized_f32=self.vector_f32,
            expert_cnt=self.expert_cnt,
            weight_mode=self.weight_mode,
            use_dynamic_sched=self.use_dynamic_sched,
            act_func=self.act_func,
            geglu_alpha=self.geglu_alpha,
            glu_clamp_min=self.glu_clamp_min,
            glu_clamp_max=self.glu_clamp_max,
            situ_beta1=self.situ_beta1,
            enable_bias=self.bias_desc is not None,
            use_tmem_post_rht_amax=self.use_tmem_post_rht_amax,
            tanh_clamp_scale=self.tanh_clamp_scale,
            rht_sign_mask=self.rht_sign_mask,
            glu_layout=self.glu_layout,
            num_tmem_alloc_cols=cute.arch.get_max_tmem_alloc_cols(
                "sm_107" if self.glu_layout == "gate_then_up" and torch.cuda.get_device_capability() == (10, 7) else "sm_100"
            ),
        )

        hardware_info = cutlass.utils.HardwareInfo()
        max_active_clusters = hardware_info.get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1])
        max_active_clusters -= self.num_cluster_overlap_margin
        self._value_error_if(max_active_clusters <= 0, "max_active_clusters must be > 0 after overlap margin")
        self._workspace = torch.empty(max(kernel.get_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        fake_workspace_ptr = cute.runtime.nullptr(dtype=cutlass.Uint8, assumed_align=128)
        cached_workspace_ptr = from_dlpack(self._workspace, assumed_align=128).iterator

        valid_m = cute.sym_int(divisibility=self.m_aligned)
        tensor_m_128 = cute.sym_int()
        stride_tensor_m_128 = cute.sym_int(divisibility=32 * 4 * 4)

        a_cute_fake = self._make_fake_cute_compact_tensor(
            dtype=self.a_desc.dtype,
            shape=(valid_m, self.a_desc.shape[1], 1),
            stride_order=self.a_desc.stride_order,
            dynamic_mode=self.a_desc.stride_order[0],
            divisibility=32 if self._is_fp4x2(self.ab_dtype) else 16,
        )
        c_cute_fake = self._make_fake_cute_compact_tensor(
            dtype=self.c_desc.dtype,
            shape=(valid_m, self.c_desc.shape[1], 1),
            stride_order=self.c_desc.stride_order,
            dynamic_mode=self.c_desc.stride_order[0],
            divisibility=8 if self._is_f16(self.c_desc) else 16,
        )
        d_cute_fake = self._make_fake_cute_compact_tensor(
            dtype=self.d_desc.dtype,
            shape=(valid_m, self.d_desc.shape[1], 1),
            stride_order=self.d_desc.stride_order,
            dynamic_mode=self.d_desc.stride_order[0],
            divisibility=8 if self._is_f16(self.d_desc) else 16,
        )
        prob_cute_fake = self._make_fake_cute_tensor(
            dtype=self.prob_desc.dtype,
            shape=(valid_m, 1, 1),
            stride=self.prob_desc.stride,
        )
        if self.sfa_is_flat:
            sfa_cute_fake = make_flat_sf_fake(self, self.sfa_desc)
        else:
            sfa_cute_fake = self._make_fake_cute_tensor(
                dtype=self.sfa_desc.dtype,
                shape=(32, 4, tensor_m_128, 4, self.sfa_desc.shape[4], 1),
                stride=(16, 4, self.sfa_desc.stride[2], 1, 512, stride_tensor_m_128),
            )
        if self.weight_mode == MoEWeightMode.DENSE:
            b_cute_arg = (
                _reinterpret_raw_grouped_fp4_tensor(self._sample_b_tensor)
                if self.b_desc.dtype == torch.uint8
                else canonical_b_fake(self._make_fake_cute_tensor_from_desc(self.b_desc, assumed_align=16), self.canonical_b)
            )
            if self.sfb_is_flat:
                sfb_cute_arg = make_flat_sf_fake(self, self.sfb_desc)
            else:
                sfb_cute_arg = self._make_fake_cute_tensor_from_desc(self.sfb_desc, assumed_align=16)
            n_arg = cutlass.Int32(0)
            k_arg = cutlass.Int32(0)
            b_stride_arg = cutlass.Int64(0)
            b_major_arg = OperandMajorMode.K
            workspace_arg = fake_workspace_ptr
        else:
            if len(self.b_shape) == 2:
                n_compile, k_compile = self.b_shape
            else:
                n_compile, k_compile, _ = self.b_shape
            b_major_arg = OperandMajorMode.K if self.b_major == "k" else OperandMajorMode.MN
            b_stride_size = k_compile if self.b_major == "k" else n_compile
            b_ptrs_placeholder = torch.empty((self.expert_cnt,), dtype=torch.int64, device="cuda")
            sfb_ptrs_placeholder = torch.empty((self.expert_cnt,), dtype=torch.int64, device="cuda")
            b_cute_arg = from_dlpack(b_ptrs_placeholder, assumed_align=8).iterator
            sfb_cute_arg = from_dlpack(sfb_ptrs_placeholder, assumed_align=8).iterator
            n_arg = cutlass.Int32(n_compile)
            k_arg = cutlass.Int32(k_compile)
            b_stride_arg = cutlass.Int64(b_stride_size)
            workspace_arg = cached_workspace_ptr
            self._n = n_compile
            self._k = k_compile
            self._b_stride_size = b_stride_size
        alpha_cute_fake = self._make_fake_cute_tensor_from_desc(self.alpha_desc, assumed_align=16)
        padded_offsets_cute_fake = self._make_fake_cute_tensor_from_desc(self.padded_offsets_desc, assumed_align=16)
        amax_cute_fake = self._make_fake_cute_tensor_from_desc(self.amax_desc, assumed_align=16)
        post_rht_amax_cute_fake = self._make_fake_cute_tensor_from_desc(self.post_rht_amax_desc, assumed_align=16)
        bias_cute_fake = self._make_fake_cute_tensor_from_desc(self.bias_desc, assumed_align=16)
        hadamard_cute_fake = self._make_fake_cute_tensor_like(self.hadamard_tensor, assumed_align=16, name="sample_hadamard")
        cached_linear_offset = cutlass.Float32(self.linear_offset)

        compiled_kernel = cute.compile(
            kernel,
            (
                _reinterpret_raw_grouped_fp4_tensor(self._sample_a_tensor)
                if self.a_desc.dtype == torch.uint8
                else canonical_mx_fake(a_cute_fake, self.canonical_a)
            ),
            b_cute_arg,
            sfa_cute_fake,
            sfb_cute_arg,
            n_arg,
            k_arg,
            b_stride_arg,
            b_major_arg,
            workspace_arg,
            canonical_mx_fake(c_cute_fake, self.canonical_c),
            canonical_mx_fake(d_cute_fake, self.canonical_d),
            amax_cute_fake,
            post_rht_amax_cute_fake,
            padded_offsets_cute_fake,
            alpha_cute_fake,
            canonical_prob_fake(prob_cute_fake, self.canonical_prob),
            hadamard_cute_fake,
            bias_cute_fake,
            max_active_clusters,
            fake_stream,
            # by keyword: __call__ has the Constexpr epilogue_op between stream and linear_offset, so positional
            # values here bound one slot early (linear_offset -> epilogue_op, situ_beta1 -> linear_offset, ...)
            linear_offset=cached_linear_offset,
            situ_beta1=cutlass.Float32(self.situ_beta1),
            situ_beta2=cutlass.Float32(self.situ_beta2),
            options="--enable-tvm-ffi",
        )

        if self.weight_mode == MoEWeightMode.DENSE:

            def tensor_api(
                a_tensor: torch.Tensor,
                b_tensor: torch.Tensor,
                c_tensor: torch.Tensor,
                d_tensor: torch.Tensor,
                sfa_tensor: torch.Tensor,
                sfb_tensor: torch.Tensor,
                padded_offsets: torch.Tensor,
                alpha_tensor: torch.Tensor,
                prob_tensor: torch.Tensor,
                hadamard_tensor: torch.Tensor,
                amax_tensor: Optional[torch.Tensor],
                post_rht_amax_tensor: Optional[torch.Tensor],
                bias_tensor: Optional[torch.Tensor],
                stream: cuda.CUstream,
                situ_beta1: float,
                situ_beta2: float,
            ) -> None:
                compiled_kernel(
                    a_tensor,
                    b_tensor,
                    sfa_tensor,
                    sfb_tensor,
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int64(0),
                    cached_workspace_ptr,
                    c_tensor,
                    d_tensor,
                    amax_tensor,
                    post_rht_amax_tensor,
                    padded_offsets,
                    alpha_tensor,
                    prob_tensor,
                    hadamard_tensor,
                    bias_tensor,
                    stream,
                    cached_linear_offset,
                    cutlass.Float32(situ_beta1),
                    cutlass.Float32(situ_beta2),
                )

            self._compiled_kernel = tensor_api
        else:
            cached_n = cutlass.Int32(self._n)
            cached_k = cutlass.Int32(self._k)
            cached_b_stride = cutlass.Int64(self._b_stride_size)

            def tensor_api(
                a_tensor: torch.Tensor,
                b_ptrs_device: torch.Tensor,
                sfb_ptrs_device: torch.Tensor,
                c_tensor: torch.Tensor,
                d_tensor: torch.Tensor,
                sfa_tensor: torch.Tensor,
                padded_offsets: torch.Tensor,
                alpha_tensor: torch.Tensor,
                prob_tensor: torch.Tensor,
                hadamard_tensor: torch.Tensor,
                amax_tensor: Optional[torch.Tensor],
                post_rht_amax_tensor: Optional[torch.Tensor],
                bias_tensor: Optional[torch.Tensor],
                stream: cuda.CUstream,
                situ_beta1: float,
                situ_beta2: float,
            ) -> None:
                compiled_kernel(
                    a_tensor,
                    int(b_ptrs_device.data_ptr()),
                    sfa_tensor,
                    int(sfb_ptrs_device.data_ptr()),
                    cached_n,
                    cached_k,
                    cached_b_stride,
                    cached_workspace_ptr,
                    c_tensor,
                    d_tensor,
                    amax_tensor,
                    post_rht_amax_tensor,
                    padded_offsets,
                    alpha_tensor,
                    prob_tensor,
                    hadamard_tensor,
                    bias_tensor,
                    stream,
                    cached_linear_offset,
                    cutlass.Float32(situ_beta1),
                    cutlass.Float32(situ_beta2),
                )

            self._compiled_kernel = tensor_api

    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_tensor: torch.Tensor,
        sfa_tensor: torch.Tensor,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        prob_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        sfb_tensor: Optional[torch.Tensor] = None,
        b_ptrs: Optional[torch.Tensor] = None,
        sfb_ptrs: Optional[torch.Tensor] = None,
        hadamard_tensor: Optional[torch.Tensor] = None,
        amax_tensor: Optional[torch.Tensor] = None,
        post_rht_amax_tensor: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
        situ_beta1: Optional[float] = None,
        situ_beta2: Optional[float] = None,
        current_stream: Optional[cuda.CUstream] = None,
    ) -> None:
        import torch

        self._ensure_support_checked()
        if self._compiled_kernel is None:
            raise RuntimeError("Kernel has not been compiled")
        if situ_beta1 is None:
            situ_beta1 = self.situ_beta1
        if situ_beta2 is None:
            situ_beta2 = self.situ_beta2
        if self.act_func == "situglu":
            self._value_error_if(
                not math.isfinite(situ_beta1) or situ_beta1 <= 0.0,
                f"situ_beta1 must be finite and positive, got {situ_beta1}",
            )
            self._value_error_if(
                not math.isfinite(situ_beta2) or situ_beta2 <= 0.0,
                f"situ_beta2 must be finite and positive, got {situ_beta2}",
            )
            self._value_error_if(
                float(situ_beta1) != self.situ_beta1,
                "situ_beta1 is specialized at compile time; construct and compile " f"the API with situ_beta1={situ_beta1}",
            )
        if self.glu_layout == "gate_then_up":
            n_full = b_nkl(b_tensor)[0] if b_tensor is not None else self.b_shape[0]
            expected_n = self.b_desc.shape[0] if self.b_desc is not None else self.b_shape[0]
            if n_full % 256 or n_full != expected_n or c_tensor.shape[1] != n_full or d_tensor.shape[1] != n_full // 2:
                raise ValueError("gate_then_up requires the compiled full N divisible by 256, matching C and D widths")
            if hadamard_tensor is not None and (
                hadamard_tensor.dtype != torch.bfloat16 or hadamard_tensor.device != a_tensor.device or not hadamard_tensor.is_contiguous()
            ):
                raise ValueError("gate_then_up requires a contiguous BF16 Hadamard tensor on the operand device")
        if a_tensor.shape[0] == 0:
            return
        if current_stream is None:
            current_stream = cuda.CUstream(torch.cuda.current_stream(a_tensor.device).cuda_stream)
        if hadamard_tensor is None:
            hadamard_tensor = self.hadamard_tensor
        else:
            hadamard_tensor = self._normalize_hadamard_tensor(
                hadamard_tensor,
                device=a_tensor.device,
                name="hadamard",
            )

        if self.weight_mode == MoEWeightMode.DENSE:
            if b_tensor is None or sfb_tensor is None:
                raise ValueError("b_tensor and sfb_tensor must be provided in dense mode")
            self._compiled_kernel(
                _reinterpret_raw_grouped_fp4_tensor(a_tensor),
                _reinterpret_raw_grouped_fp4_tensor(b_tensor),
                c_tensor,
                d_tensor,
                sfa_tensor,
                sfb_tensor,
                padded_offsets,
                alpha_tensor,
                prob_tensor,
                hadamard_tensor,
                amax_tensor,
                post_rht_amax_tensor,
                bias_tensor,
                current_stream,
                situ_beta1,
                situ_beta2,
            )
        else:
            if b_ptrs is None or sfb_ptrs is None:
                raise ValueError("b_ptrs and sfb_ptrs must be provided in discrete mode")
            self._compiled_kernel(
                _reinterpret_raw_grouped_fp4_tensor(a_tensor),
                b_ptrs,
                sfb_ptrs,
                c_tensor,
                d_tensor,
                sfa_tensor,
                padded_offsets,
                alpha_tensor,
                prob_tensor,
                hadamard_tensor,
                amax_tensor,
                post_rht_amax_tensor,
                bias_tensor,
                current_stream,
                situ_beta1,
                situ_beta2,
            )


_logger = logging.getLogger(__name__)
_cache_of_GroupedGemmGluHadamardSm100Objects = {}


def grouped_gemm_glu_hadamard_wrapper_sm100(
    a_tensor: torch.Tensor,
    sfa_tensor: torch.Tensor,
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    prob_tensor: torch.Tensor,
    b_tensor: Optional[torch.Tensor] = None,
    sfb_tensor: Optional[torch.Tensor] = None,
    b_ptrs: Optional[torch.Tensor] = None,
    sfb_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    bias_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    c_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    cd_major: str = "n",
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    vector_f32: bool = False,
    m_aligned: int = 256,
    act_func: str = "swiglu",
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    use_dynamic_sched: bool = False,
    use_tmem_post_rht_amax: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    tanh_clamp_scale: Optional[float] = None,
    rht_sign_mask: int = 0,
    glu_layout: str = "interleaved_32",
    geglu_alpha: float = 1.702,
    linear_offset: Optional[float] = None,
    glu_clamp_min: Optional[float] = None,
    glu_clamp_max: Optional[float] = None,
) -> TupleDict:
    """High-level wrapper for grouped GEMM GLU + Hadamard forward fusion."""
    from cudnn.gemm.cutedsl.discrete_grouped.discrete_kernel_utils import _require_pointer_tensor
    from cudnn.tensor_adapter import detect_framework

    glu_layout = validate_glu_layout(glu_layout)
    if glu_layout == "gate_then_up" and detect_framework(a_tensor) != "torch":
        raise NotImplementedError("gate_then_up Hadamard requires torch tensors")
    if b_tensor is not None and detect_framework(a_tensor) == "jax":
        if geglu_alpha != 1.702 or linear_offset is not None or glu_clamp_min is not None or glu_clamp_max is not None:
            raise NotImplementedError("Custom Hadamard GLU activation parameters require Torch tensors")
        from ..canonical_jax import check_jax_wrapper_options
        from .jax_api import grouped_gemm_glu_hadamard_jax_forward

        check_jax_wrapper_options(
            acc_dtype=acc_dtype,
            cd_major=cd_major,
            sf_vec_size=sf_vec_size,
            vector_f32=vector_f32,
            m_aligned=m_aligned,
            current_stream=current_stream,
            bias_tensor=bias_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=sfb_ptrs,
            b_major=b_major,
            use_dynamic_sched=use_dynamic_sched,
            sf_vec_sizes=(16, 32),
        )
        for name, rejected in (
            ("n", n is not None),
            ("b_dtype", b_dtype is not None),
            ("use_tmem_post_rht_amax", use_tmem_post_rht_amax),
            ("tanh_clamp_scale", tanh_clamp_scale is not None),
            ("rht_sign_mask", rht_sign_mask != 0),
        ):
            if rejected:
                raise ValueError(f"{name} is unsupported for the JAX block-scaled path")
        return grouped_gemm_glu_hadamard_jax_forward(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            padded_offsets,
            alpha_tensor,
            prob_tensor,
            c_dtype=c_dtype if c_dtype is not None else cutlass.BFloat16,
            d_dtype=d_dtype if d_dtype is not None else cutlass.BFloat16,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            sf_vec_size=sf_vec_size,
            act_func=act_func,
        )
    if a_tensor is not None:
        _require_torch_inputs(a_tensor, "grouped_gemm_glu_hadamard_wrapper_sm100")
    import torch

    if acc_dtype is None:
        acc_dtype = torch.float32
    if c_dtype is None:
        c_dtype = torch.bfloat16
    if d_dtype is None:
        d_dtype = torch.bfloat16
    if act_func == "situglu":
        if not math.isfinite(situ_beta1) or situ_beta1 <= 0.0:
            raise ValueError(f"situ_beta1 must be finite and positive, got {situ_beta1}")
        if not math.isfinite(situ_beta2) or situ_beta2 <= 0.0:
            raise ValueError(f"situ_beta2 must be finite and positive, got {situ_beta2}")

    valid_m = a_tensor.shape[0]
    is_dense = b_tensor is not None
    is_discrete = b_ptrs is not None
    if is_dense and is_discrete:
        raise ValueError("Provide either (b_tensor, sfb_tensor) or (b_ptrs, sfb_ptrs), not both")
    if not is_dense and not is_discrete:
        raise ValueError("Must provide either (b_tensor, sfb_tensor) or (b_ptrs, sfb_ptrs)")

    check_canonical_contiguous(a_tensor, b_tensor, prob_tensor)
    k_physical = a_tensor.shape[1]
    if is_dense:
        b_shape = None  # the discrete-mode B shape; the dense branch passes sample_b instead
        weight_mode = MoEWeightMode.DENSE
        n_full, _, l = b_nkl(b_tensor)
        if sfb_tensor is None:
            raise ValueError("sfb_tensor is required in dense mode")
    else:
        weight_mode = MoEWeightMode.DISCRETE
        _require_pointer_tensor(b_ptrs, "b_ptrs")
        l = b_ptrs.shape[0]
        _require_pointer_tensor(sfb_ptrs, "sfb_ptrs", l)
        if n is None or b_dtype is None:
            raise ValueError("n and b_dtype are required for discrete mode")
        n_full = n
        k_logical = k_physical * 2 if b_dtype in (torch.float4_e2m1fn_x2, torch.uint8) else k_physical
        b_shape = (n_full, k_logical)
    if glu_layout == "gate_then_up" and n_full % 256:
        raise ValueError("gate_then_up requires full N divisible by 256 (F divisible by 128)")
    n_out = n_full if act_func == "srelu" else n_full // 2

    if cd_major != "n":
        raise ValueError(f"cd_major must be 'n', got {cd_major}")

    logical_k = k_physical * 2 if a_tensor.dtype == torch.float4_e2m1fn_x2 else k_physical
    check_packed_sf(sfa_tensor, sfb_tensor, valid_m, n_full, l, ceil_div(ceil_div(logical_k, sf_vec_size), 4))
    canonical = a_tensor.ndim == 2
    c_tensor = torch.empty_strided(*row_major_layout(valid_m, n_full, canonical), dtype=c_dtype, device=a_tensor.device)
    d_tensor = torch.empty_strided(*row_major_layout(valid_m, n_out, canonical), dtype=d_dtype, device=a_tensor.device)
    amax_tensor = None
    post_rht_amax_tensor = None
    if d_dtype in [torch.bfloat16, torch.float16]:
        # Empty groups launch no CTAs, so initialize to the mathematically
        # correct empty amax value instead of leaving them at -inf.
        amax_tensor = torch.zeros((l, 1), dtype=torch.float32, device=a_tensor.device)
        post_rht_amax_tensor = torch.zeros((l, 1), dtype=torch.float32, device=a_tensor.device)

    if valid_m == 0:
        return TupleDict(c_tensor=c_tensor, d_tensor=d_tensor, amax_tensor=amax_tensor, post_rht_amax_tensor=post_rht_amax_tensor)

    def stride_order(tensor: torch.Tensor) -> Tuple[int, ...]:
        return tuple(i for i, _ in sorted(enumerate(tensor.stride()), key=lambda item: item[1]))

    def tensor_signature(tensor: Optional[torch.Tensor]) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]], Optional[torch.dtype]]:
        if tensor is None:
            return None, None, None
        return tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype

    def dynamic_m_tensor_signature(
        tensor: Optional[torch.Tensor], static_shape_suffix: Optional[Tuple[int, ...]], dynamic_stride_dims: Tuple[int, ...] = ()
    ) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]], Optional[torch.dtype]]:
        if tensor is None:
            return None, None, None
        stride_signature = tuple(None if idx in dynamic_stride_dims else value for idx, value in enumerate(tensor.stride()))
        return static_shape_suffix, stride_signature, tensor.dtype

    # Validate the mask before it is normalized into the cache key: int() would map an invalid
    # mask (1.5 -> 1) onto a valid entry's key, and the constructor's check only runs on a miss,
    # so whether the call is rejected would depend on what was called before.
    if not isinstance(rht_sign_mask, int) or not 0 <= rht_sign_mask < (1 << HADAMARD_SIZE):
        raise ValueError(f"rht_sign_mask must be a {HADAMARD_SIZE}-bit integer, got {rht_sign_mask!r}")
    situ_beta1_cache_signature = float(situ_beta1) if act_func == "situglu" else None
    cache_key = (
        a_tensor.device,
        glu_layout,
        weight_mode,
        act_func,
        geglu_alpha,
        linear_offset,
        glu_clamp_min,
        glu_clamp_max,
        situ_beta1_cache_signature,
        float(tanh_clamp_scale) if tanh_clamp_scale is not None else None,
        int(rht_sign_mask),
        a_tensor.shape[1:],
        tuple(b_tensor.shape) if is_dense else b_shape,
        c_tensor.shape[1:],
        a_tensor.dtype,
        b_tensor.dtype if is_dense else b_dtype,
        c_tensor.dtype,
        d_tensor.dtype,
        stride_order(a_tensor),
        stride_order(b_tensor) if is_dense else b_major,
        stride_order(c_tensor),
        *(
            (sfa_tensor.ndim, None, sfa_tensor.dtype)
            if is_flat_sf(sfa_tensor)
            else dynamic_m_tensor_signature(sfa_tensor, (sfa_tensor.shape[4], 1), dynamic_stride_dims=(5,))
        ),
        *(tensor_signature(sfb_tensor) if is_dense else (tuple(sfb_ptrs.shape), tuple(sfb_ptrs.stride()), sfb_ptrs.dtype)),
        *tensor_signature(alpha_tensor),
        *dynamic_m_tensor_signature(prob_tensor, (1, 1)),
        *tensor_signature(bias_tensor),
        *tensor_signature(padded_offsets),
        acc_dtype,
        mma_tiler_mn,
        cluster_shape_mn,
        sf_vec_size,
        vector_f32,
        m_aligned,
        use_dynamic_sched,
        use_tmem_post_rht_amax,
        is_flat_sf(sfa_tensor),
        is_flat_sf(sfb_tensor),
        *((tuple(b_ptrs.shape), tuple(b_ptrs.stride()), b_ptrs.dtype, l) if is_discrete else ()),
    )

    if cache_key in _cache_of_GroupedGemmGluHadamardSm100Objects:
        api = _cache_of_GroupedGemmGluHadamardSm100Objects[cache_key]
    else:
        # Compile where the operands live: check_support() reads the current device and compile() allocates the workspace on it.
        with torch.cuda.device(a_tensor.device):
            common_kwargs = dict(
                sample_a=a_tensor,
                sample_c=c_tensor,
                sample_d=d_tensor,
                sample_sfa=sfa_tensor,
                sample_padded_offsets=padded_offsets,
                sample_alpha=alpha_tensor,
                sample_prob=prob_tensor,
                sample_amax=amax_tensor,
                sample_post_rht_amax=post_rht_amax_tensor,
                sample_bias=bias_tensor,
                acc_dtype=acc_dtype,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                sf_vec_size=sf_vec_size,
                vector_f32=vector_f32,
                m_aligned=m_aligned,
                act_func=act_func,
                geglu_alpha=geglu_alpha,
                linear_offset=linear_offset,
                glu_clamp_min=glu_clamp_min,
                glu_clamp_max=glu_clamp_max,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
                use_dynamic_sched=use_dynamic_sched,
                use_tmem_post_rht_amax=use_tmem_post_rht_amax,
                tanh_clamp_scale=tanh_clamp_scale,
                rht_sign_mask=rht_sign_mask,
                glu_layout=glu_layout,
            )
            if is_dense:
                api = GroupedGemmGluHadamardSm100(sample_b=b_tensor, sample_sfb=sfb_tensor, **common_kwargs)
            else:
                api = GroupedGemmGluHadamardSm100(
                    num_experts=l,
                    b_shape=b_shape,
                    b_dtype=b_dtype,
                    b_major=b_major,
                    **common_kwargs,
                )
            api.check_support()
            api.compile()
            _cache_of_GroupedGemmGluHadamardSm100Objects[cache_key] = api

    if is_dense:
        api.execute(
            a_tensor=a_tensor,
            b_tensor=b_tensor,
            c_tensor=c_tensor,
            d_tensor=d_tensor,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            prob_tensor=prob_tensor,
            amax_tensor=amax_tensor,
            post_rht_amax_tensor=post_rht_amax_tensor,
            bias_tensor=bias_tensor,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
            current_stream=current_stream,
        )
    else:
        api.execute(
            a_tensor=a_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=sfb_ptrs,
            c_tensor=c_tensor,
            d_tensor=d_tensor,
            sfa_tensor=sfa_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            prob_tensor=prob_tensor,
            amax_tensor=amax_tensor,
            post_rht_amax_tensor=post_rht_amax_tensor,
            bias_tensor=bias_tensor,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
            current_stream=current_stream,
        )
    return TupleDict(c_tensor=c_tensor, d_tensor=d_tensor, amax_tensor=amax_tensor, post_rht_amax_tensor=post_rht_amax_tensor)


grouped_gemm_glu_hadamard_wrapper_sm100.supports_canonical_layouts = True

grouped_gemm_glu_hadamard_wrapper_sm100.supports_glu_layouts = GLU_LAYOUTS
grouped_gemm_glu_hadamard_wrapper_sm100.supports_gate_then_up_archs = GroupedGemmGluHadamardSm100.supports_gate_then_up_archs
grouped_gemm_glu_hadamard_wrapper_sm100.supports_gate_then_up_precisions = ("nvfp4",)
grouped_gemm_glu_hadamard_wrapper_sm100.supports_gate_then_up_activations = GroupedGemmGluHadamardSm100.supports_gate_then_up_activations
grouped_gemm_glu_hadamard_wrapper_sm100.supports_gate_then_up_mma_tilers = ((256, 256),)
