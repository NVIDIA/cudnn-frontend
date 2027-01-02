# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified FE API for grouped GEMM wgrad on SM100+."""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from cudnn.api_base import APIBase, TensorDesc, ceil_div, is_power_of_2
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import launch, scratch
from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import _validate_pointer_tensor
from cudnn.tensor_adapter import is_torch_tensor

from .moe_blockscaled_grouped_gemm_wgrad import BlockScaledMoEGroupedGemmWgradKernel, check_pdl_mode
from .moe_blockscaled_grouped_gemm_wgrad_dense import BlockScaledMoEGroupedGemmWgradDenseKernel
from .moe_blockscaled_grouped_gemm_wgrad_reuse import BlockScaledMoEGroupedGemmWgradReuseKernel
from .. import backend_utils
from ..backend_utils import kernel_stream
from ..canonical import check_sf_shape, make_flat_sf_fake
from ..moe_utils import MoEWeightMode, WGradInputOrder
from ..scheduler_counter import validate_scheduler_counter


def _get_rubin_kernel():
    from .moe_blockscaled_grouped_gemm_wgrad_rubin import (
        BlockScaledMoEGroupedGemmWgradRubinKernel,
    )

    return BlockScaledMoEGroupedGemmWgradRubinKernel


def _dense_output_variants(rubin: bool):
    """(global-descriptor, A-reuse) MXFP8 wgrad kernels for dense output: the SM100/SM103 pair, or the Rubin one."""
    if rubin:
        from .moe_blockscaled_grouped_gemm_wgrad_dense_rubin import BlockScaledMoEGroupedGemmWgradDenseRubinKernel
        from .moe_blockscaled_grouped_gemm_wgrad_reuse_rubin import BlockScaledMoEGroupedGemmWgradReuseRubinKernel

        return BlockScaledMoEGroupedGemmWgradDenseRubinKernel, BlockScaledMoEGroupedGemmWgradReuseRubinKernel
    return BlockScaledMoEGroupedGemmWgradDenseKernel, BlockScaledMoEGroupedGemmWgradReuseKernel


def dense_output_token_class(tokens: int, experts: int, rubin: bool) -> int:
    """The part of the dense-output MXFP8 kernel choice that depends on the token count, which is dynamic in the compiled
    kernel: 0 when the experts are not short on average for the A-reuse variant, else its A stages for them."""
    reuse = _dense_output_variants(rubin)[1]
    if not reuse.short_experts(tokens, experts):
        return 0
    return reuse.a_stages_for(tokens, experts)


def _is_supported_rubin_quantization(ab_dtype: torch.dtype, sf_dtype: torch.dtype, sf_vec_size: int) -> bool:
    import torch

    is_fp4 = ab_dtype in (torch.float4_e2m1fn_x2, torch.uint8)
    if is_fp4:
        return (sf_dtype == torch.float8_e4m3fn and sf_vec_size == 16) or (sf_dtype == torch.float8_e8m0fnu and sf_vec_size == 32)
    return ab_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and sf_dtype == torch.float8_e8m0fnu and sf_vec_size == 32


def _round_up(a: int, b: int) -> int:
    return ceil_div(a, b) * b


def wgrad_sf_fake(api, desc):
    if len(desc.shape) == 1:
        return make_flat_sf_fake(api, desc)
    return api._make_fake_cute_compact_tensor(
        dtype=desc.dtype,
        shape=desc.shape,
        stride_order=desc.stride_order,
        assumed_align=16,
        dynamic_mode=1,
        divisibility=4,
    )


class GroupedGemmWgradBlockScaledAPI(APIBase):
    """Unified grouped GEMM wgrad FE API for SM100+ GPUs.

    Split launches (MXFP8 dense output; see ``BlockScaledMoEGroupedGemmWgradKernel`` for the kernel side):

    :param pdl_mode: ``"wait_at_start"`` (default), ``"wait_then_trigger"`` or ``"trigger_then_wait_at_exit"``. Where
        the GEMM waits for the grid before it on the stream and where it lets its own dependent launch. ``use_pdl``
        turns PDL on and ``pdl_mode`` only moves the wait and the trigger: a non-default mode requires ``use_pdl=True``
        and excludes ``launch_pdl_dependents_at_entry`` (the mode places the trigger itself).
        ``"wait_then_trigger"`` waits as ``use_pdl`` does, then lets the dependent launch, so the dependent starts only
        once this GEMM's predecessor has ended. ``"trigger_then_wait_at_exit"`` lets the dependent launch at entry and
        waits for the predecessor only at the end: the GEMM reads its inputs while the grid right before it may still
        run, so **the caller guarantees that no input of this GEMM (A, B, scale factors, offsets, counter) is written by
        that grid**; each must come from a grid that had ended before that grid let this one launch (for example, a
        predecessor in ``"wait_then_trigger"`` mode behind the producer). It is rejected where a helper kernel would be
        that grid: when the stock kernel is selected (any configuration other than MXFP8 with E8M0 scale factors,
        dense output, float32 accumulation and no ``accumulate_on_output`` at the supported tiles), and with
        ``atomic_counter_claim`` but no ``sample_scheduler_counter`` (a counter reset would launch in front).
    :param sample_scheduler_counter: With ``atomic_counter_claim``, compile for a caller-owned contiguous 1-D CUDA int32
        counter passed to ``execute`` as ``scheduler_counter_tensor`` (same shape). The clusters claim from its first
        element and no launch resets it: the caller zeroes it once on the stream before the first of the launches that
        share it, and those launches split one tile list (each tile runs once). The global-descriptor and A-reuse
        kernels then launch nothing in front of the GEMM.
    :param persistent_grid_divisor: Divide the resident cluster budget between independent kernels.
        Values above one require persistent atomic tile claims. The default uses the entire grid.
    """

    #: Set by ``__init__`` from ``sample_scheduler_counter``; None: the clusters claim from the workspace counter.
    scheduler_counter_desc = None

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_b: torch.Tensor,
        sample_sfa: torch.Tensor,
        sample_sfb: torch.Tensor,
        sample_offsets: torch.Tensor,
        sample_wgrad: Optional[torch.Tensor] = None,
        sample_wgrad_expert: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        wgrad_shape: Optional[Tuple[int, int]] = None,
        wgrad_dtype: Optional[torch.dtype] = None,
        sample_global_scale_a: Optional[torch.Tensor] = None,
        sample_global_scale_b: Optional[torch.Tensor] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Tuple[int, int] = (256, 256),
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        sf_vec_size: int = 16,
        sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
        accumulate_on_output: bool = False,
        input_order: Union[WGradInputOrder, str] = WGradInputOrder.Tensor2D,
        atomic_counter_claim: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        pdl_mode: str = "wait_at_start",
        sample_scheduler_counter: Optional[torch.Tensor] = None,
        persistent_grid_divisor: int = 1,
    ):
        if sample_a is not None and not is_torch_tensor(sample_a):
            raise ValueError(
                "The block-scaled wgrad backend supports torch tensors only: its B operand "
                "(and fp4-packed A/B operands) require K-major (token-innermost) layouts that "
                "are not expressible as row-major JAX arrays"
            )
        import torch

        from cudnn.tensor_adapter import framework_dtype

        # This backend is torch-internal: normalize loose dtype parameters (which the
        # type-erased wrapper/facade may pass as cutlass or numpy dtypes) to torch dtypes.
        acc_dtype = framework_dtype(acc_dtype, "torch") if acc_dtype is not None else torch.float32
        wgrad_dtype = framework_dtype(wgrad_dtype, "torch") if wgrad_dtype is not None else None
        super().__init__()
        self._warn_experimental_api()
        self.input_order = WGradInputOrder(input_order)

        if sample_wgrad is not None and num_experts is None:
            self.weight_mode = MoEWeightMode.DENSE
        elif sample_wgrad is None and num_experts is not None:
            self.weight_mode = MoEWeightMode.DISCRETE
            if wgrad_shape is None or wgrad_dtype is None:
                raise ValueError("wgrad_shape and wgrad_dtype are required in discrete mode")
        else:
            raise ValueError("Provide either sample_wgrad for dense mode or " "(num_experts, wgrad_shape, wgrad_dtype) for discrete mode, but not both")

        self._interpret_uint8_as_fp4x2 = True
        # Empty packed tensors have no compact layout to infer from DLPack (and
        # torch's empty dim_order may ignore their strides). Compile their token
        # dimension symbolically from the descriptors, as for the FP8 path.
        self.sample_a_tensor = sample_a if self._is_fp4x2(sample_a) and sample_a.numel() else None
        self.sample_b_tensor = sample_b if self._is_fp4x2(sample_b) and sample_b.numel() else None
        self.a_desc = self._make_tensor_desc(sample_a, name="sample_a")
        self.b_desc = self._make_tensor_desc(sample_b, name="sample_b")
        self.sfa_desc = self._make_tensor_desc(sample_sfa, name="sample_sfa")
        self.sfb_desc = self._make_tensor_desc(sample_sfb, name="sample_sfb")
        self.offsets_desc = self._make_tensor_desc(sample_offsets, name="sample_offsets")
        self.global_scale_a_desc = self._make_tensor_desc(sample_global_scale_a, name="sample_global_scale_a")
        self.global_scale_b_desc = self._make_tensor_desc(sample_global_scale_b, name="sample_global_scale_b")
        self.sf_vec_size = sf_vec_size
        self.sf_fp8_dtype_override = sf_fp8_dtype_override
        tokens_sum_a = self.a_desc.shape[1]
        tokens_sum_b = self.b_desc.shape[0]
        self._value_error_if(
            tokens_sum_a != tokens_sum_b,
            f"sample_a and sample_b token dimensions must match, got {tokens_sum_a} and {tokens_sum_b}",
        )
        self._offset_values = self._validate_offsets(sample_offsets, tokens_sum_a, name="sample_offsets")
        self._scale_cols = _round_up(ceil_div(tokens_sum_a, self.sf_vec_size), 4)
        # Only the token count changes between calls, so the flat scale-buffer check precomputes the rest.
        self._flat_sf_rows = (_round_up(self.a_desc.shape[0], 128), _round_up(self.b_desc.shape[1], 128))
        self._tokens_per_a_col = 2 if self._is_fp4x2(sample_a) and self.a_desc.stride[1] == 1 else 1

        if self.weight_mode == MoEWeightMode.DENSE:
            self.wgrad_desc = self._make_tensor_desc(sample_wgrad, name="sample_wgrad")
            self.expert_cnt = self.wgrad_desc.shape[0]
            self.wgrad_shape = self.wgrad_desc.shape[1:]
            self.wgrad_dtype = self.wgrad_desc.dtype
            self.single_expert_wgrad_desc = TensorDesc(
                dtype=self.wgrad_desc.dtype,
                shape=self.wgrad_desc.shape[1:],
                stride=self.wgrad_desc.stride[1:],
                stride_order=tuple(i for i, s in sorted(enumerate(self.wgrad_desc.stride[1:]), key=lambda x: x[1])),
                device=self.wgrad_desc.device,
                name="single_expert_wgrad",
            )
        else:  # MoEWeightMode.DISCRETE
            self.expert_cnt = num_experts
            self.wgrad_shape = tuple(wgrad_shape)
            self.wgrad_dtype = wgrad_dtype
            self.wgrad_desc = None
            if sample_wgrad_expert is not None:
                self.single_expert_wgrad_desc = self._make_tensor_desc(
                    sample_wgrad_expert,
                    name="sample_wgrad_expert",
                )
            else:
                self.single_expert_wgrad_desc = TensorDesc(
                    dtype=wgrad_dtype,
                    shape=self.wgrad_shape,
                    stride=(self.wgrad_shape[1], 1),
                    stride_order=(1, 0),
                    device=self.a_desc.device,
                    name="single_expert_wgrad",
                )

        self.acc_dtype = acc_dtype
        self.mma_tiler_mn = mma_tiler_mn
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn or ((2, 1) if self.use_2cta_instrs else (1, 1))
        self.accumulate_on_output = accumulate_on_output
        if not isinstance(atomic_counter_claim, bool):
            raise ValueError(f"atomic_counter_claim must be a bool, got {atomic_counter_claim!r}")
        self.atomic_counter_claim = atomic_counter_claim
        if type(persistent_grid_divisor) is not int or persistent_grid_divisor < 1:
            raise ValueError("persistent_grid_divisor must be a positive integer")
        if persistent_grid_divisor > 1 and not atomic_counter_claim:
            raise ValueError("a partitioned grid requires persistent atomic tile claims")
        self.persistent_grid_divisor = persistent_grid_divisor
        self.use_pdl = use_pdl
        self.launch_pdl_dependents_at_entry = launch_pdl_dependents_at_entry
        check_pdl_mode(pdl_mode, use_pdl, launch_pdl_dependents_at_entry)
        self.pdl_mode = pdl_mode
        if sample_scheduler_counter is not None:
            self._value_error_if(not atomic_counter_claim, "sample_scheduler_counter requires atomic_counter_claim")
            validate_scheduler_counter(sample_scheduler_counter, sample_a)
        self.scheduler_counter_desc = self._make_tensor_desc(sample_scheduler_counter, name="sample_scheduler_counter")
        self._kernel = _get_rubin_kernel() if self._is_rubin_kernel else BlockScaledMoEGroupedGemmWgradKernel
        if pdl_mode == "trigger_then_wait_at_exit":
            self._value_error_if(
                atomic_counter_claim and sample_scheduler_counter is None,
                "pdl_mode='trigger_then_wait_at_exit' with atomic_counter_claim needs sample_scheduler_counter: "
                "the counter reset would launch in front of the GEMM",
            )
            self._value_error_if(
                self._select_kernel().CALL_LAUNCHES_HELPER,
                "pdl_mode='trigger_then_wait_at_exit' needs the MXFP8 global-descriptor or A-reuse kernel (E8M0 scale "
                "factors, dense output, float32 accumulation, no accumulate_on_output); this configuration selects the "
                "stock kernel, whose descriptor helper launches in front of the GEMM",
            )
        self._workspace = None
        self._workspace_bytes = None
        self._workspace_arg = None
        # Bytes the wrapper allocates per call on the launch stream (execute's private _workspace). Only the
        # atomic_counter_claim tile counter asks for it: overlapping calls must not share one counter.
        self._scratch_nbytes = 0

    def _validate_offsets(self, offsets_tensor: torch.Tensor, tokens_sum: int, name: str) -> Tuple[int, ...]:
        self._value_error_if(offsets_tensor.ndim != 1, f"{name} must be rank-1, got shape {tuple(offsets_tensor.shape)}")

        offset_values = tuple(int(offset) for offset in offsets_tensor.detach().cpu().tolist())
        prev_offset = 0
        for idx, offset in enumerate(offset_values):
            self._value_error_if(
                offset < prev_offset,
                f"{name} must be a non-decreasing cumulative sum, but index {idx} has {offset} after {prev_offset}",
            )
            prev_offset = offset

        if offset_values:
            self._value_error_if(
                offset_values[-1] > tokens_sum,
                f"{name} last value must not exceed total tokens {tokens_sum}, got {offset_values[-1]}",
            )
        else:
            self._value_error_if(tokens_sum != 0, f"{name} cannot be empty when total tokens is {tokens_sum}")

        return offset_values

    def _check_sf_block_starts(self, offset_values: Tuple[int, ...], name: str) -> None:
        """Expert e's scale factors are its own (round_up(rows, 128), ceil(tokens_e / sf_vec_size)) block of 128x4
        atoms, starting at element round_up(rows, 128) * start_e / sf_vec_size of the scale tensor. One atom spans
        4 * sf_vec_size tokens, so the blocks are disjoint and fit in the
        (round_up(rows, 128), round_up(ceil(tokens / sf_vec_size), 4)) tensor only when every non-empty expert starts
        on an atom boundary. Otherwise the last atom of an expert overlaps the next expert's scale factors, and near
        the end of the token range it is read past the end of the tensor."""
        atom_tokens = 4 * self.sf_vec_size
        for idx, (start, end) in enumerate(zip((0,) + offset_values[:-1], offset_values)):
            self._value_error_if(
                end > start and start % atom_tokens != 0,
                f"{name}: expert {idx} starts at token {start}, but block-scaled wgrad requires every non-empty expert to "
                f"start at a multiple of {atom_tokens} tokens (4 * sf_vec_size, one scale-factor atom); pad the token "
                f"count of every expert except the last to a multiple of {atom_tokens}",
            )

    def _check_rubin_quantization_support(self) -> None:
        import torch

        if not self._is_rubin_kernel:
            return

        self._value_error_if(
            self.sfa_desc.dtype != self.sfb_desc.dtype,
            "Rubin wgrad requires sample_sfa and sample_sfb to have the same dtype",
        )
        self._value_error_if(
            not _is_supported_rubin_quantization(self.a_desc.dtype, self.sfa_desc.dtype, self.sf_vec_size),
            "Rubin wgrad supports NVFP4 (E2M1/E4M3, vec16), MXFP4 " "(E2M1/E8M0, vec32), and MXFP8 (E4M3 or E5M2/E8M0, vec32)",
        )
        self._value_error_if(self.acc_dtype != torch.float32, "Rubin wgrad requires float32 accumulation")

        if self._is_fp4x2(self.a_desc):
            self._value_error_if(
                self.a_desc.stride[1] != 1 or self.b_desc.stride[0] != 1,
                "Four-bit Rubin wgrad requires K-major sample_a and sample_b layouts",
            )

    def check_support(self) -> bool:
        import torch

        m, tokens_sum = self._tensor_shape(self.a_desc, name="sample_a")
        _, n = self._tensor_shape(self.b_desc, name="sample_b")

        _ = self._check_tensor_shape(self.a_desc, (m, tokens_sum), "sample_a")
        _ = self._check_tensor_shape(self.b_desc, (tokens_sum, n), "sample_b")
        check_sf_shape(self, self.sfa_desc, len(self.sfa_desc.shape) == 1, (_round_up(m, 128), self._scale_cols), "sample_sfa")
        check_sf_shape(self, self.sfb_desc, len(self.sfb_desc.shape) == 1, (_round_up(n, 128), self._scale_cols), "sample_sfb")
        _ = self._check_tensor_shape(self.offsets_desc, (self.expert_cnt,), "sample_offsets")
        self._check_sf_block_starts(self._offset_values, "sample_offsets")

        dtype = self._check_dtype(self.a_desc, [torch.float4_e2m1fn_x2, torch.uint8, torch.float8_e5m2, torch.float8_e4m3fn], "sample_a")
        self._check_dtype(self.b_desc, dtype, "sample_b", extra_error_msg="sample_b must have the same dtype as sample_a")
        self._check_dtype(
            self.sfa_desc,
            [torch.float8_e8m0fnu, torch.float8_e4m3fn],
            "sample_sfa",
            extra_error_msg="sample_sfa must have dtype float8_e8m0fnu or float8_e4m3fn",
        )
        self._check_dtype(
            self.sfb_desc,
            [torch.float8_e8m0fnu, torch.float8_e4m3fn],
            "sample_sfb",
            extra_error_msg="sample_sfb must have dtype float8_e8m0fnu or float8_e4m3fn",
        )
        # torch has no e5m3 dtype and TVM-FFI cannot marshal FloatNV8E5M3FNU, so e5m3
        # scale factors arrive as e4m3 storage of the same width and the Rubin kernel
        # reinterprets them. That reinterpretation is the only real override; every
        # other format the kernel reads straight off sfa.element_type.

        # e5m3 is the only override currently supported
        self._value_error_if(
            self.sf_fp8_dtype_override not in (None, "e5m3"),
            f"sf_fp8_dtype_override must be None or 'e5m3', got {self.sf_fp8_dtype_override!r}",
        )
        if self.sf_fp8_dtype_override == "e5m3":
            # Only allow e5m3 to pretend to be e4m3fn
            self._value_error_if(
                self.sfa_desc.dtype != torch.float8_e4m3fn,
                f"sf_fp8_dtype_override='e5m3' requires the NVFP4 recipe -- FP4 A/B with "
                f"torch.float8_e4m3fn scale factors at sf_vec_size 16 -- but got "
                f"ab_dtype={self.a_desc.dtype}, sf_dtype={self.sfa_desc.dtype}, sf_vec_size={self.sf_vec_size}",
            )
            # Only allow e5m3 for rubin kernels
            self._value_error_if(
                not self._is_rubin_kernel,
                f"sf_fp8_dtype_override='e5m3' requires Rubin (SM107), got device type {self._device_type!r}",
            )

        self._check_rubin_quantization_support()
        self._check_dtype(self.offsets_desc, [torch.int32, torch.int64], "sample_offsets", extra_error_msg="sample_offsets must be int32 or int64")
        self._check_dtype(
            self.wgrad_dtype, [torch.bfloat16, torch.float16, torch.float32], "wgrad_dtype", extra_error_msg="wgrad_dtype must be bfloat16, float16, or float32"
        )

        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_tensor_shape(self.wgrad_desc, (self.expert_cnt, m, n), "sample_wgrad")
        else:
            self._check_tensor_shape(self.wgrad_shape, (m, n), "wgrad_shape")
            self._check_tensor_shape(self.single_expert_wgrad_desc, (m, n), "single_expert_wgrad")
            self._check_dtype(
                self.single_expert_wgrad_desc,
                self.wgrad_dtype,
                "sample_wgrad_expert",
                extra_error_msg="sample_wgrad_expert must have the same dtype as wgrad_dtype",
            )

        self._value_error_if(self.mma_tiler_mn[0] not in (128, 256), f"mma_tiler_mn[0] must be 128 or 256, got {self.mma_tiler_mn[0]}")
        self._value_error_if(self.mma_tiler_mn[1] not in (128, 256), f"mma_tiler_mn[1] must be 128 or 256, got {self.mma_tiler_mn[1]}")
        self._value_error_if(
            self.cluster_shape_mn[0] % (2 if self.use_2cta_instrs else 1) != 0,
            f"cluster_shape_mn[0] must be divisible by 2 when use_2cta_instrs=True, got {self.cluster_shape_mn[0]}",
        )
        self._value_error_if(self.cluster_shape_mn[0] * self.cluster_shape_mn[1] > 16, f"cluster shape product must be <= 16, got {self.cluster_shape_mn}")
        self._value_error_if(
            not (is_power_of_2(self.cluster_shape_mn[0]) and is_power_of_2(self.cluster_shape_mn[1])),
            f"cluster shape values must be powers of 2, got {self.cluster_shape_mn}",
        )

        has_global_scale = self.global_scale_a_desc is not None or self.global_scale_b_desc is not None
        if has_global_scale:
            self._value_error_if(
                self.global_scale_a_desc is None or self.global_scale_b_desc is None,
                "sample_global_scale_a and sample_global_scale_b must be provided together",
            )
            self._value_error_if(
                self.global_scale_a_desc.shape != (self.expert_cnt,),
                f"sample_global_scale_a must have shape {(self.expert_cnt,)}, got {self.global_scale_a_desc.shape}",
            )
            self._value_error_if(
                self.global_scale_b_desc.shape != (self.expert_cnt,),
                f"sample_global_scale_b must have shape {(self.expert_cnt,)}, got {self.global_scale_b_desc.shape}",
            )
            self._check_dtype(self.global_scale_a_desc, torch.float32, "sample_global_scale_a")
            self._check_dtype(self.global_scale_b_desc, torch.float32, "sample_global_scale_b")

        requires_global_scale = (
            self._is_fp4x2(self.a_desc) and self.sf_vec_size == 16 and self.sfa_desc.dtype == torch.float8_e4m3fn and self.sfb_desc.dtype == torch.float8_e4m3fn
        )
        self._value_error_if(requires_global_scale and not has_global_scale, "NVFP4 wgrad requires sample_global_scale_a and sample_global_scale_b")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        a_device = self.a_desc.device
        device = torch.cuda.current_device() if a_device.type != "cuda" or a_device.index is None else int(a_device.index)
        from cudnn.tensor_adapter import has_tcgen05

        major, minor = torch.cuda.get_device_capability(device)
        compute_capability = major * 10 + minor
        if not has_tcgen05(major):
            raise RuntimeError(
                f"GroupedGemmWgrad requires SM100+ compute capability with tcgen05 (not cc 12.x), but found SM{compute_capability} on device {device}"
            )

        self._is_supported = True
        return True

    def compile(self) -> None:
        import torch

        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return

        kernel_class = self._select_kernel()
        options = {}
        if hasattr(kernel_class, "a_stages_for"):
            options["a_stages"] = kernel_class.a_stages_for(self.a_desc.shape[1], self.expert_cnt)
        kernel = kernel_class(
            sf_vec_size=self.sf_vec_size,
            acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
            use_2cta_instrs=self.use_2cta_instrs,
            mma_tiler_mn=self.mma_tiler_mn,
            cluster_shape_mn=self.cluster_shape_mn,
            accumulate_on_output=self.accumulate_on_output,
            expert_cnt=self.expert_cnt,
            weight_mode=self.weight_mode,
            input_order=self.input_order,
            sf_fp8_dtype_override=self.sf_fp8_dtype_override,
            atomic_counter_claim=self.atomic_counter_claim,
            use_pdl=self.use_pdl,
            launch_pdl_dependents_at_entry=self.launch_pdl_dependents_at_entry,
            pdl_mode=self.pdl_mode,
            **options,
        )

        a_device = self.a_desc.device
        dev_idx = torch.cuda.current_device() if a_device.type != "cuda" or a_device.index is None else int(a_device.index)
        with torch.cuda.device(dev_idx):
            hardware_info = cutlass.utils.HardwareInfo(device_id=dev_idx)
            max_active_clusters = hardware_info.get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1])
            if self.persistent_grid_divisor > 1:
                max_active_clusters = max(1, max_active_clusters // self.persistent_grid_divisor)
            self._workspace_bytes = max(kernel.get_workspace_bytes(), 1)
            self._workspace = torch.empty(self._workspace_bytes, dtype=torch.uint8, device=self.a_desc.device)
            self._scratch_nbytes = self._workspace_bytes if self.atomic_counter_claim else 0
            fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)

            if self.weight_mode == MoEWeightMode.DENSE:
                self._compile_dense(kernel, max_active_clusters, fake_stream)
            else:
                self._compile_discrete(kernel, max_active_clusters, fake_stream)

        if self.sample_a_tensor is not None:
            del self.sample_a_tensor
        if self.sample_b_tensor is not None:
            del self.sample_b_tensor

    def _select_kernel(self):
        """The stock kernel, or one of its variants with the same dW bits where it applies (``_dense_output_variants``):
        the A-reuse variant when ``prefer_over_dense`` holds for the sample (short experts on average, from the token
        extent of A and the expert count, and at least 3 work units of N tiles per M tile), else the global-descriptor
        variant. SM100/SM103 and SM107 (Rubin) each have their own pair."""
        import torch

        if self.weight_mode != MoEWeightMode.DENSE:
            return self._kernel
        m, n = self.a_desc.shape[0], self.b_desc.shape[1]
        c_bits = self.wgrad_dtype.itemsize * 8
        has_global_scale = self.global_scale_a_desc is not None or self.global_scale_b_desc is not None
        fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
        if (
            self.a_desc.dtype in fp8
            and self.sfa_desc.dtype == torch.float8_e8m0fnu
            and self.sfb_desc.dtype == torch.float8_e8m0fnu
            and self.acc_dtype == torch.float32
            # The fast epilogues store 32 x 64 boxes as 128-byte rows
            # along N. The stock kernel also supports M-contiguous dW.
            and self.wgrad_desc.stride[2] == 1
            and BlockScaledMoEGroupedGemmWgradDenseKernel.supports_config(
                sf_vec_size=self.sf_vec_size,
                use_2cta_instrs=self.use_2cta_instrs,
                mma_tiler_mn=self.mma_tiler_mn,
                cluster_shape_mn=self.cluster_shape_mn,
                accumulate_on_output=self.accumulate_on_output,
                weight_mode=self.weight_mode,
                input_order=self.input_order,
                sf_fp8_dtype_override=self.sf_fp8_dtype_override,
            )
            and BlockScaledMoEGroupedGemmWgradDenseKernel.can_implement(m, n, ab_bits=8, c_bits=c_bits, has_global_scale=has_global_scale)
        ):
            dense, reuse = _dense_output_variants(self._is_rubin_kernel)
            if reuse.prefer_over_dense(m, n, ab_bits=8, c_bits=c_bits, has_global_scale=has_global_scale, tokens=self.a_desc.shape[1], experts=self.expert_cnt):
                return reuse
            return dense
        return self._kernel

    def _compile_dense(self, kernel, max_active_clusters, fake_stream) -> None:
        a_fake = (
            from_dlpack(self.sample_a_tensor, assumed_align=16, enable_tvm_ffi=True).mark_compact_shape_dynamic(
                mode=1,
                stride_order=self.sample_a_tensor.dim_order(),
                divisibility=16,
            )
            if self.sample_a_tensor is not None
            else self._make_fake_cute_compact_tensor(
                dtype=self.a_desc.dtype,
                shape=self.a_desc.shape,
                stride_order=self.a_desc.stride_order,
                assumed_align=16,
                dynamic_mode=1,
                divisibility=16,
            )
        )
        b_fake = (
            from_dlpack(self.sample_b_tensor, assumed_align=16, enable_tvm_ffi=True).mark_compact_shape_dynamic(
                mode=0,
                stride_order=self.sample_b_tensor.dim_order(),
                divisibility=16,
            )
            if self.sample_b_tensor is not None
            else self._make_fake_cute_compact_tensor(
                dtype=self.b_desc.dtype,
                shape=self.b_desc.shape,
                stride_order=self.b_desc.stride_order,
                assumed_align=16,
                dynamic_mode=0,
                divisibility=16,
            )
        )
        sfa_fake = wgrad_sf_fake(self, self.sfa_desc)
        sfb_fake = wgrad_sf_fake(self, self.sfb_desc)
        wgrad_fake = self._make_fake_cute_tensor_from_desc(self.wgrad_desc, assumed_align=16)
        offsets_fake = self._make_fake_cute_tensor_from_desc(self.offsets_desc, assumed_align=4)
        workspace_fake = from_dlpack(self._workspace, assumed_align=128, enable_tvm_ffi=True)
        gs_a_fake = self._make_fake_cute_tensor_from_desc(self.global_scale_a_desc, assumed_align=4)
        gs_b_fake = self._make_fake_cute_tensor_from_desc(self.global_scale_b_desc, assumed_align=4)
        counter_fake = self._make_fake_cute_tensor_from_desc(self.scheduler_counter_desc, assumed_align=4)

        compiled = cute.compile(
            kernel,
            a_fake,
            b_fake,
            sfa_fake,
            sfb_fake,
            wgrad_fake,
            offsets_fake,
            workspace_fake,
            max_active_clusters,
            fake_stream,
            gs_a_fake,
            gs_b_fake,
            None,
            counter_fake,
            options="--enable-tvm-ffi",
        )
        self._workspace_arg = from_dlpack(
            self._workspace,
            assumed_align=128,
            enable_tvm_ffi=True,
        )

        def tensor_api(
            a_tensor: torch.Tensor,
            b_tensor: torch.Tensor,
            sfa_tensor: torch.Tensor,
            sfb_tensor: torch.Tensor,
            wgrad_tensor: torch.Tensor,
            offsets_tensor: torch.Tensor,
            workspace,
            stream: cuda.CUstream,
            global_scale_a: Optional[torch.Tensor],
            global_scale_b: Optional[torch.Tensor],
            scheduler_counter: Optional[torch.Tensor],
        ) -> None:
            launch(
                compiled,
                a_tensor,
                b_tensor,
                sfa_tensor,
                sfb_tensor,
                wgrad_tensor,
                offsets_tensor,
                workspace,
                kernel_stream(stream),
                global_scale_a,
                global_scale_b,
                None,
                scheduler_counter,
            )

        self._compiled_kernel = tensor_api

    def _compile_discrete(self, kernel, max_active_clusters, fake_stream) -> None:
        import torch

        a_fake = (
            from_dlpack(self.sample_a_tensor, assumed_align=16, enable_tvm_ffi=True).mark_compact_shape_dynamic(
                mode=1,
                stride_order=self.sample_a_tensor.dim_order(),
                divisibility=16,
            )
            if self.sample_a_tensor is not None
            else self._make_fake_cute_compact_tensor(
                dtype=self.a_desc.dtype,
                shape=self.a_desc.shape,
                stride_order=self.a_desc.stride_order,
                assumed_align=16,
                dynamic_mode=1,
                divisibility=16,
            )
        )
        b_fake = (
            from_dlpack(self.sample_b_tensor, assumed_align=16, enable_tvm_ffi=True).mark_compact_shape_dynamic(
                mode=0,
                stride_order=self.sample_b_tensor.dim_order(),
                divisibility=16,
            )
            if self.sample_b_tensor is not None
            else self._make_fake_cute_compact_tensor(
                dtype=self.b_desc.dtype,
                shape=self.b_desc.shape,
                stride_order=self.b_desc.stride_order,
                assumed_align=16,
                dynamic_mode=0,
                divisibility=16,
            )
        )
        sfa_fake = wgrad_sf_fake(self, self.sfa_desc)
        sfb_fake = wgrad_sf_fake(self, self.sfb_desc)
        offsets_fake = self._make_fake_cute_tensor_from_desc(self.offsets_desc, assumed_align=4)
        workspace_fake = from_dlpack(self._workspace, assumed_align=128, enable_tvm_ffi=True)
        gs_a_fake = self._make_fake_cute_tensor_from_desc(self.global_scale_a_desc, assumed_align=4)
        gs_b_fake = self._make_fake_cute_tensor_from_desc(self.global_scale_b_desc, assumed_align=4)
        counter_fake = self._make_fake_cute_tensor_from_desc(self.scheduler_counter_desc, assumed_align=4)
        wgrad_ptrs_placeholder = torch.empty((self.expert_cnt,), dtype=torch.int64, device=self.a_desc.device)
        wgrad_ptrs_fake = from_dlpack(wgrad_ptrs_placeholder, assumed_align=8, enable_tvm_ffi=True).iterator
        single_expert_fake = self._make_fake_cute_tensor(
            dtype=self.single_expert_wgrad_desc.dtype,
            shape=self.single_expert_wgrad_desc.shape,
            stride=self.single_expert_wgrad_desc.stride,
            assumed_align=16,
        )

        compiled = cute.compile(
            kernel,
            a_fake,
            b_fake,
            sfa_fake,
            sfb_fake,
            wgrad_ptrs_fake,
            offsets_fake,
            workspace_fake,
            max_active_clusters,
            fake_stream,
            gs_a_fake,
            gs_b_fake,
            single_expert_fake,
            counter_fake,
            options="--enable-tvm-ffi",
        )

        self._workspace_arg = from_dlpack(
            self._workspace,
            assumed_align=128,
            enable_tvm_ffi=True,
        )
        single_expert_placeholder = torch.empty_strided(
            self.single_expert_wgrad_desc.shape,
            self.single_expert_wgrad_desc.stride,
            dtype=self.single_expert_wgrad_desc.dtype,
            # The layout sample may be a metadata-only tensor.
            device=self.a_desc.device,
        )
        cached_single_expert = from_dlpack(
            single_expert_placeholder,
            assumed_align=16,
            enable_tvm_ffi=True,
        )

        def tensor_api(
            a_tensor: torch.Tensor,
            b_tensor: torch.Tensor,
            sfa_tensor: torch.Tensor,
            sfb_tensor: torch.Tensor,
            wgrad_ptrs: torch.Tensor,
            offsets_tensor: torch.Tensor,
            workspace,
            stream: cuda.CUstream,
            global_scale_a: Optional[torch.Tensor],
            global_scale_b: Optional[torch.Tensor],
            scheduler_counter: Optional[torch.Tensor],
        ) -> None:
            launch(
                compiled,
                a_tensor,
                b_tensor,
                sfa_tensor,
                sfb_tensor,
                wgrad_ptrs.data_ptr(),
                offsets_tensor,
                workspace,
                kernel_stream(stream),
                global_scale_a,
                global_scale_b,
                cached_single_expert,
                scheduler_counter,
            )

        self._compiled_kernel = tensor_api

    def _private_workspace_arg(self, workspace: torch.Tensor):
        """The wrapper's per-call scratch (``execute_with_wrapper_workspace``) in place of the plan-owned workspace."""
        import torch

        self._value_error_if(
            workspace.dtype != torch.uint8 or not workspace.is_contiguous() or workspace.numel() < self._workspace_bytes,
            f"_workspace must be a contiguous uint8 buffer of at least {self._workspace_bytes} bytes",
        )
        return from_dlpack(workspace, assumed_align=128, enable_tvm_ffi=True)

    def execute(
        self,
        a_tensor: torch.Tensor,
        b_tensor: torch.Tensor,
        sfa_tensor: torch.Tensor,
        sfb_tensor: torch.Tensor,
        offsets_tensor: torch.Tensor,
        wgrad_tensor: Optional[torch.Tensor] = None,
        wgrad_ptrs: Optional[torch.Tensor] = None,
        descriptor_workspace: Optional[torch.Tensor] = None,
        global_scale_a: Optional[torch.Tensor] = None,
        global_scale_b: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        _workspace: Optional[torch.Tensor] = None,
        scheduler_counter_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        """Launch the compiled wgrad on ``current_stream``.

        :param scheduler_counter_tensor: The caller-owned int32 claim counter (see ``sample_scheduler_counter``);
            required exactly when the object was built with one. The caller zeroes it on the stream before the first of
            the launches that share it.
        """
        import torch

        current_stream = self._get_default_stream(current_stream)
        self._runtime_error_if(self._compiled_kernel is None, "Kernel not compiled; call compile() first")
        self._value_error_if(
            (scheduler_counter_tensor is None) != (self.scheduler_counter_desc is None),
            "scheduler_counter_tensor presence must match sample_scheduler_counter at construction",
        )
        validate_scheduler_counter(scheduler_counter_tensor, a_tensor)
        # The offsets are device data, read on the host only by the debug check (see CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES).
        if backend_utils.DEBUG_VALIDATE_DEVICE_VALUES:
            backend_utils._check_not_capturing(current_stream, "validating offsets_tensor values")
            with backend_utils._torch_stream_context(current_stream, offsets_tensor.device):
                offset_values = self._validate_offsets(offsets_tensor, a_tensor.shape[1] * self._tokens_per_a_col, name="offsets_tensor")
            self._check_sf_block_starts(offset_values, "offsets_tensor")

        # The kernel rebuilds a flat SF layout from the A/B shapes, so the buffer itself is checked on every call.
        if sfa_tensor.ndim == 1 or sfb_tensor.ndim == 1:
            scale_cols = _round_up(ceil_div(a_tensor.shape[1] * self._tokens_per_a_col, self.sf_vec_size), 4)
            for name, sf, rows in zip(("sfa_tensor", "sfb_tensor"), (sfa_tensor, sfb_tensor), self._flat_sf_rows):
                numel = rows * scale_cols
                if sf.ndim == 1 and (sf.numel() != numel or not sf.is_contiguous()):
                    raise ValueError(f"flat {name} must be a contiguous packed buffer of {numel} elements, got shape {tuple(sf.shape)} stride {sf.stride()}")

        if self.weight_mode == MoEWeightMode.DENSE:
            self._value_error_if(wgrad_tensor is None, "wgrad_tensor is required in dense mode")
            if descriptor_workspace is None:
                if _workspace is None:
                    scratch(self._workspace)
                    workspace_arg = self._workspace_arg
                else:
                    workspace_arg = self._private_workspace_arg(_workspace)
            else:
                self._value_error_if(
                    descriptor_workspace.dtype != torch.uint8,
                    f"descriptor_workspace must have dtype uint8, got {descriptor_workspace.dtype}",
                )
                self._value_error_if(
                    descriptor_workspace.device != wgrad_tensor.device,
                    "descriptor_workspace and wgrad_tensor must be on the same device",
                )
                self._value_error_if(
                    not descriptor_workspace.is_contiguous(),
                    "descriptor_workspace must be contiguous",
                )
                self._value_error_if(
                    descriptor_workspace.numel() < self._workspace_bytes,
                    f"descriptor_workspace requires at least {self._workspace_bytes} bytes, " f"got {descriptor_workspace.numel()}",
                )
                workspace_arg = from_dlpack(
                    descriptor_workspace,
                    assumed_align=128,
                    enable_tvm_ffi=True,
                )
            self._compiled_kernel(
                a_tensor,
                b_tensor,
                sfa_tensor,
                sfb_tensor,
                wgrad_tensor,
                offsets_tensor,
                workspace_arg,
                current_stream,
                global_scale_a,
                global_scale_b,
                scheduler_counter_tensor,
            )
            return

        if wgrad_ptrs is None:
            self._value_error_if(wgrad_tensor is None, "Provide wgrad_tensor or wgrad_ptrs in discrete mode")
            self._value_error_if(wgrad_tensor.ndim != 3, f"wgrad_tensor must be rank-3, got {tuple(wgrad_tensor.shape)}")
            self._value_error_if(not wgrad_tensor.is_cuda, f"wgrad_tensor must be a CUDA tensor, got {wgrad_tensor.device}")
            if wgrad_tensor.shape[0] == 0:
                wgrad_ptrs = torch.empty((0,), dtype=torch.int64, device=wgrad_tensor.device)
            else:
                expert_stride_bytes = wgrad_tensor.stride(0) * wgrad_tensor.element_size()
                ptrs = [wgrad_tensor.data_ptr() + i * expert_stride_bytes for i in range(wgrad_tensor.shape[0])]
                wgrad_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=wgrad_tensor.device)
        _validate_pointer_tensor(wgrad_ptrs, "wgrad_ptrs", self.expert_cnt)
        if descriptor_workspace is None:
            if _workspace is None:
                scratch(self._workspace)
                workspace_arg = self._workspace_arg
            else:
                workspace_arg = self._private_workspace_arg(_workspace)
        else:
            self._value_error_if(
                descriptor_workspace.dtype != torch.uint8,
                f"descriptor_workspace must have dtype uint8, got {descriptor_workspace.dtype}",
            )
            self._value_error_if(
                descriptor_workspace.device != a_tensor.device,
                "descriptor_workspace and WGrad operands must be on the same device",
            )
            self._value_error_if(
                not descriptor_workspace.is_contiguous(),
                "descriptor_workspace must be contiguous",
            )
            self._value_error_if(
                descriptor_workspace.numel() < self._workspace_bytes,
                f"descriptor_workspace requires at least {self._workspace_bytes} bytes, " f"got {descriptor_workspace.numel()}",
            )
            workspace_arg = from_dlpack(
                descriptor_workspace,
                assumed_align=128,
                enable_tvm_ffi=True,
            )
        self._compiled_kernel(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            wgrad_ptrs,
            offsets_tensor,
            workspace_arg,
            current_stream,
            global_scale_a,
            global_scale_b,
            scheduler_counter_tensor,
        )


__all__ = ["GroupedGemmWgradBlockScaledAPI"]
