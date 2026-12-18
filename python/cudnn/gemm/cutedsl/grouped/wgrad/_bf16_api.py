# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private descriptor-first BF16 API for SM90 and SM100 grouped GEMM wgrad."""

from __future__ import annotations

import os
from typing import Literal, Optional, Tuple, Union

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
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
    framework_dtype,
    get_compute_capability,
    has_tcgen05,
    has_wgmma,
    get_data_ptr,
    get_device,
    get_shape,
    get_strides,
    is_torch_tensor,
)

from ..backend_utils import _torch_stream_context, debug_validate_offsets, debug_validate_pointer_values, kernel_stream
from ..canonical import validate_once
from ..moe_utils import MoEWeightMode, WGradInputOrder
from .moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel, wgrad_pdl_release_placement
from ..scheduler_counter import validate_scheduler_counter
from ..unfused.moe_grouped_gemm_sm90 import pingpong_config_error
from .moe_blockscaled_grouped_gemm_wgrad import check_pdl_mode
from .moe_grouped_gemm_wgrad_sm90 import MoEGroupedGemmWgradBF16KernelSm90, use_pingpong
from .moe_grouped_gemm_wgrad_wide import MoEGroupedGemmWgradWideBF16Kernel


def _output_dtypes():
    return [cutlass.BFloat16, cutlass.Float16, cutlass.Float32]


class GroupedGemmWgradBf16API(APIBase):
    """Descriptor-first lifecycle API for the source BF16 wgrad kernel.

    :param pdl_mode: As for ``GroupedGemmWgradBlockScaledAPI``. ``"trigger_then_wait_at_exit"`` is rejected where a
        helper kernel would launch in front of the GEMM: discrete output, TensorRagged input, and ``atomic_counter_claim``
        without ``sample_scheduler_counter``. As for MXFP8, it is also rejected with ``accumulate_on_output``.
    :param sample_scheduler_counter: As for ``GroupedGemmWgradBlockScaledAPI`` (torch only), but with exactly one
        element; ``execute`` then takes ``scheduler_counter_tensor``.
    :param producer_is_pdl_primary: As for ``MoEGroupedGemmWgradBF16Kernel``: with ``streaming_signal_rows``,
        ``launch_pdl_dependents_at_entry`` releases after each CTA's last signal wait unless this is set.
    """

    #: Set by ``__init__`` from ``sample_scheduler_counter``; None: the clusters claim from the workspace counter.
    scheduler_counter_desc = None

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_b: torch.Tensor,
        sample_sfa: Optional[torch.Tensor],
        sample_sfb: Optional[torch.Tensor],
        sample_offsets: torch.Tensor,
        sample_wgrad: Optional[torch.Tensor] = None,
        sample_wgrad_expert: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        wgrad_shape: Optional[Tuple[int, int]] = None,
        wgrad_dtype: Optional[torch.dtype] = None,
        sample_global_scale_a: Optional[torch.Tensor] = None,
        sample_global_scale_b: Optional[torch.Tensor] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Optional[Tuple[int, int]] = None,
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        sf_vec_size: int = 16,
        sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
        accumulate_on_output: bool = False,
        input_order: Union[WGradInputOrder, str] = WGradInputOrder.Tensor2D,
        atomic_counter_claim: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        streaming_signal_rows: int = 0,
        arch: str = "sm100",
        pdl_mode: str = "wait_at_start",
        sample_scheduler_counter: Optional[torch.Tensor] = None,
        producer_is_pdl_primary: bool = False,
    ) -> None:
        if acc_dtype is None:
            acc_dtype = cutlass.Float32
        super().__init__()
        self._warn_experimental_api()
        self._framework = detect_framework(sample_a)
        self.input_order = WGradInputOrder(input_order)
        if sample_wgrad is not None and num_experts is None:
            self.weight_mode = MoEWeightMode.DENSE
        elif sample_wgrad is None and num_experts is not None:
            self.weight_mode = MoEWeightMode.DISCRETE
            if wgrad_shape is None or wgrad_dtype is None:
                raise ValueError("wgrad_shape and wgrad_dtype are required in discrete mode")
        else:
            raise ValueError("Provide either sample_wgrad for dense mode or " "(num_experts, wgrad_shape, wgrad_dtype) for discrete mode, but not both")

        self.a_desc = self._make_tensor_desc(sample_a, name="sample_a", canonical=True)
        self.b_desc = self._make_tensor_desc(sample_b, name="sample_b", canonical=True)
        self.offsets_desc = self._make_tensor_desc(sample_offsets, name="sample_offsets", canonical=True)
        self.wgrad_desc = self._make_tensor_desc(sample_wgrad, name="sample_wgrad", canonical=True)
        self.single_expert_wgrad_desc = self._make_tensor_desc(sample_wgrad_expert, name="sample_wgrad_expert", canonical=True)
        self.expert_cnt = self.wgrad_desc.shape[0] if self.weight_mode == MoEWeightMode.DENSE and self.wgrad_desc.ndim == 3 else int(num_experts or 0)
        self.wgrad_shape = self.wgrad_desc.shape[1:] if self.weight_mode == MoEWeightMode.DENSE and self.wgrad_desc.ndim == 3 else tuple(wgrad_shape or ())
        self.wgrad_dtype = self.wgrad_desc.dtype if self.weight_mode == MoEWeightMode.DENSE else _convert_to_cutlass_data_type(wgrad_dtype)
        if self.weight_mode == MoEWeightMode.DISCRETE and self.single_expert_wgrad_desc is None:
            self.single_expert_wgrad_desc = TensorDesc(
                dtype=self.wgrad_dtype,
                shape=self.wgrad_shape,
                stride=(self.wgrad_shape[1], 1),
                stride_order=(1, 0),
                device=self.a_desc.device,
                name="single_expert_wgrad",
            )

        self.acc_dtype = _convert_to_cutlass_data_type(acc_dtype)
        # arch="sm90" (_GroupedGemmWgradSm90) runs the Hopper kernel: tile M <= 128 and a (2, 1) cluster by default.
        self._is_sm90 = arch == "sm90"
        # The SM90 schedule comes from the output N (wgrad_shape is (M, N)) and the tile.
        self.pingpong = self._is_sm90 and len(self.wgrad_shape) == 2 and use_pingpong(self.wgrad_shape[1], mma_tiler_mn, cluster_shape_mn)
        default_tile = ((128, 192) if self.pingpong else (128, 256)) if self._is_sm90 else (256, 256)
        self.mma_tiler_mn = tuple(mma_tiler_mn or default_tile)
        self.use_2cta_instrs = self.mma_tiler_mn[0] == 256
        self.cluster_shape_mn = tuple(cluster_shape_mn or ((2, 1) if self.use_2cta_instrs or self._is_sm90 else (1, 1)))
        self.accumulate_on_output = accumulate_on_output
        if not isinstance(atomic_counter_claim, bool):
            raise ValueError(f"atomic_counter_claim must be a bool, got {atomic_counter_claim!r}")
        self.atomic_counter_claim = atomic_counter_claim
        self.use_pdl = use_pdl
        self.launch_pdl_dependents_at_entry = launch_pdl_dependents_at_entry
        check_pdl_mode(pdl_mode, use_pdl, launch_pdl_dependents_at_entry)
        self.pdl_mode = pdl_mode
        if sample_scheduler_counter is not None:
            self._value_error_if(not atomic_counter_claim, "sample_scheduler_counter requires atomic_counter_claim")
            self._value_error_if(tuple(get_shape(sample_scheduler_counter)) != (1,), "sample_scheduler_counter must have one element, shape (1,), for BF16")
            validate_scheduler_counter(sample_scheduler_counter, sample_a)
        self.scheduler_counter_desc = self._make_tensor_desc(sample_scheduler_counter, name="sample_scheduler_counter")
        if pdl_mode == "trigger_then_wait_at_exit":
            self._value_error_if(
                atomic_counter_claim and sample_scheduler_counter is None,
                "pdl_mode='trigger_then_wait_at_exit' with atomic_counter_claim needs sample_scheduler_counter: "
                "the counter reset would launch in front of the GEMM",
            )
            self._value_error_if(
                self.weight_mode != MoEWeightMode.DENSE or self.input_order != WGradInputOrder.Tensor2D,
                "pdl_mode='trigger_then_wait_at_exit' needs dense output and Tensor2D input: the descriptor helper kernel would launch in front of the GEMM",
            )
            self._value_error_if(
                accumulate_on_output,
                "pdl_mode='trigger_then_wait_at_exit' needs no accumulate_on_output, as for MXFP8: dW would be read beside the grid before it",
            )
        if not isinstance(streaming_signal_rows, int) or isinstance(streaming_signal_rows, bool) or streaming_signal_rows < 0:
            raise ValueError(f"streaming_signal_rows must be a non-negative int, got {streaming_signal_rows!r}")
        self.streaming_signal_rows = streaming_signal_rows
        wgrad_pdl_release_placement(streaming_signal_rows, launch_pdl_dependents_at_entry, producer_is_pdl_primary)
        self.producer_is_pdl_primary = producer_is_pdl_primary
        self.sf_vec_size = sf_vec_size
        self.sf_fp8_dtype_override = sf_fp8_dtype_override
        self._scale_controls = (
            sample_sfa,
            sample_sfb,
            sample_global_scale_a,
            sample_global_scale_b,
        )
        self._kernel = MoEGroupedGemmWgradBF16KernelSm90 if self._is_sm90 else MoEGroupedGemmWgradBF16Kernel
        self._workspace: Optional[torch.Tensor] = None
        self._scratch_nbytes = 0
        self._compile_wgrad_ptrs: Optional[torch.Tensor] = None
        self._single_expert_placeholder: Optional[torch.Tensor] = None
        self._live_wgrad_ptrs = None
        self._validated_signatures: dict = {}
        self._sample_data_ptrs = {
            name: get_data_ptr(tensor)
            for name, tensor in (
                ("sample_a", sample_a),
                ("sample_b", sample_b),
                ("sample_offsets", sample_offsets),
                ("sample_wgrad", sample_wgrad),
                ("sample_wgrad_expert", sample_wgrad_expert),
            )
            if tensor is not None
        }
        self.num_cluster_overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
        self.a_major: Optional[str] = None
        self.b_major: Optional[str] = None

    @staticmethod
    def _validate_pointer_array_alignment(tensor: torch.Tensor) -> None:
        if get_data_ptr(tensor) % 8 != 0:
            raise ValueError("wgrad_ptrs data pointer must be 8-byte aligned")

    @staticmethod
    def _validate_data_alignment(tensor: torch.Tensor, name: str, alignment: int = 16) -> None:
        if is_torch_tensor(tensor) and tensor.is_neg():
            raise ValueError(f"{name} is a negative view; call resolve_neg() first")
        if get_data_ptr(tensor) % alignment != 0:
            raise ValueError(f"{name} data pointer must be {alignment}-byte aligned")

    def _record_pointer_stream(self, pointers: torch.Tensor, current_stream: cuda.CUstream) -> None:
        if not is_torch_tensor(pointers):
            # No record_stream equivalent for immutable frameworks (e.g. JAX): keep the
            # array referenced until the next execute so its buffer outlives the launch.
            self._live_wgrad_ptrs = pointers
            return
        import torch

        launch_stream = as_torch_stream(int(current_stream), pointers.device)
        pointers.record_stream(launch_stream)

    @staticmethod
    def _infer_a_major(desc: TensorDesc) -> str:
        m, tokens = desc.shape
        stride = canonicalize_unit_dim_strides(desc.shape, desc.stride)
        # A zero-token operand has no elements; torch gives its dense layout the stride max(tokens, 1).
        if stride in {canonicalize_unit_dim_strides(desc.shape, (t, 1)) for t in (tokens, max(tokens, 1))}:
            return "k"
        if stride == canonicalize_unit_dim_strides(desc.shape, (1, m)):
            return "m"
        raise ValueError(f"A tensor must use a supported K-major or M-major layout, got stride {desc.stride}")

    @staticmethod
    def _infer_b_major(desc: TensorDesc) -> str:
        tokens, n = desc.shape
        stride = canonicalize_unit_dim_strides(desc.shape, desc.stride)
        if stride in {canonicalize_unit_dim_strides(desc.shape, (1, t)) for t in (tokens, max(tokens, 1))}:
            return "k"
        if stride == canonicalize_unit_dim_strides(desc.shape, (n, 1)):
            return "n"
        raise ValueError(f"B tensor must use a supported K-major or N-major layout, got stride {desc.stride}")

    @staticmethod
    def _expect_device(desc: TensorDesc, device: torch.device, name: str) -> None:
        if desc.device != device:
            raise ValueError(f"{name} must be on {device}, got {desc.device}")

    def check_support(self) -> bool:
        if self.a_desc.ndim != 2:
            raise ValueError(f"sample_a must be rank-2, got {self.a_desc.shape}")
        if self.b_desc.ndim != 2:
            raise ValueError(f"sample_b must be rank-2, got {self.b_desc.shape}")
        m, tokens_sum = self.a_desc.shape
        tokens_b, n = self.b_desc.shape
        if tokens_b != tokens_sum:
            raise ValueError(f"sample_a and sample_b token dimensions must match, got {tokens_sum} and {tokens_b}")
        self.a_major = self._infer_a_major(self.a_desc)
        self.b_major = self._infer_b_major(self.b_desc)
        self._check_dtype(self.a_desc, cutlass.BFloat16, "sample_a")
        self._check_dtype(self.b_desc, cutlass.BFloat16, "sample_b")
        self._check_dtype(self.offsets_desc, [cutlass.Int32, cutlass.Int64], "sample_offsets")
        self._check_dtype(self.wgrad_dtype, _output_dtypes(), "wgrad_dtype")
        if self.acc_dtype is not cutlass.Float32:
            raise ValueError(f"acc_dtype must be torch.float32, got {self.acc_dtype}")
        if any(control is not None for control in self._scale_controls):
            raise ValueError("BF16 wgrad forbids scale and global-scale tensors")
        if self.sf_vec_size != 16:
            raise ValueError(f"BF16 wgrad requires sf_vec_size=16, got {self.sf_vec_size}")
        if self.sf_fp8_dtype_override is not None:
            raise ValueError(f"BF16 wgrad forbids sf_fp8_dtype_override, got {self.sf_fp8_dtype_override!r}")
        if self.offsets_desc.shape != (self.expert_cnt,):
            raise ValueError(f"sample_offsets must have shape {(self.expert_cnt,)}, got {self.offsets_desc.shape}")
        if self.offsets_desc.stride != (1,):
            raise ValueError("sample_offsets must be contiguous")

        if self.weight_mode == MoEWeightMode.DENSE:
            if self.wgrad_desc.ndim != 3:
                raise ValueError(f"sample_wgrad must be rank-3, got {self.wgrad_desc.shape}")
            if self.wgrad_desc.shape != (self.expert_cnt, m, n):
                raise ValueError(f"sample_wgrad shape mismatch: expected {(self.expert_cnt, m, n)}, got {self.wgrad_desc.shape}")
            if self.wgrad_desc.stride != canonicalize_unit_dim_strides(self.wgrad_desc.shape, (m * n, n, 1)):
                raise ValueError("sample_wgrad must be contiguous in expert/M/N order")
            output_desc = self.wgrad_desc
        else:
            if self.wgrad_shape != (m, n):
                raise ValueError(f"wgrad_shape mismatch: expected {(m, n)}, got {self.wgrad_shape}")
            output_desc = self.single_expert_wgrad_desc
            if output_desc.shape not in ((m, n), (m, n, 1)):
                raise ValueError(f"sample_wgrad_expert shape mismatch: expected {(m, n)}, got {output_desc.shape}")
            expected_stride = (n, 1) if output_desc.ndim == 2 else canonicalize_unit_dim_strides((m, n, 1), (n, 1, 1))
            if output_desc.stride != expected_stride:
                raise ValueError("sample_wgrad_expert must be contiguous in M/N order")
            self._check_dtype(output_desc, self.wgrad_dtype, "sample_wgrad_expert")

        device = self.a_desc.device
        for desc, name in (
            (self.b_desc, "sample_b"),
            (self.offsets_desc, "sample_offsets"),
            (output_desc, "sample_wgrad"),
        ):
            self._expect_device(desc, device, name)
        for name, pointer in self._sample_data_ptrs.items():
            alignment = 4 if name == "sample_offsets" else 16
            if pointer % alignment:
                raise ValueError(f"{name} data pointer must be {alignment}-byte aligned")

        if self._is_sm90 and self.accumulate_on_output:
            raise NotImplementedError("accumulate_on_output is not supported on SM90")
        if self._is_sm90 and (self.weight_mode != MoEWeightMode.DENSE or self.input_order != WGradInputOrder.Tensor2D):
            raise NotImplementedError("SM90 wgrad supports dense output and the Tensor2D input order only")
        if self._is_sm90:
            # The SM90 kernel has no PDL and no readiness wait. It always claims tiles from its own per-call atomic counter, so
            # atomic_counter_claim is accepted either way.
            if self.pdl_mode != "wait_at_start" or self.producer_is_pdl_primary or self.scheduler_counter_desc is not None:
                raise ValueError("pdl_mode, producer_is_pdl_primary and sample_scheduler_counter are not supported by the SM90 wgrad kernel")
            for name in ("use_pdl", "launch_pdl_dependents_at_entry", "streaming_signal_rows"):
                if getattr(self, name):
                    raise ValueError(f"{name} is not supported by the SM90 wgrad kernel")

        # Per-expert token counts are device data (Rule 3); can_implement gets a split with the right total.
        groups = [tokens_sum] + [0] * (self.expert_cnt - 1)

        pingpong_error = pingpong_config_error(self.mma_tiler_mn, self.cluster_shape_mn) if self.pingpong else None
        if pingpong_error is not None:
            raise ValueError(f"SM90 wgrad: {pingpong_error}")
        if not self._kernel.can_implement(
            cutlass.BFloat16,
            _convert_to_cutlass_data_type(self.wgrad_dtype),
            _convert_to_cutlass_data_type(self.acc_dtype),
            self.use_2cta_instrs,
            self.mma_tiler_mn,
            self.cluster_shape_mn,
            m,
            n,
            list(groups),
            self.expert_cnt,
            self.a_major,
            self.b_major,
            self.weight_mode,
            self.input_order,
            **(dict(pingpong=self.pingpong) if self._is_sm90 else {}),
        ):
            raise ValueError("Unsupported BF16 grouped GEMM wgrad configuration: check mma_tiler, cluster, the SM90 schedule, and alignment")
        if not cuda_is_available():
            raise RuntimeError("CUDA is not available")
        major, minor = get_compute_capability()
        capability = major * 10 + minor
        if self._is_sm90:
            if not has_wgmma(major):
                raise RuntimeError(f"The SM90 grouped GEMM wgrad requires SM90 (WGMMA), found SM{capability}")
        elif not has_tcgen05(major):
            raise RuntimeError(f"GroupedGemmWgradSm100 requires SM100+ with tcgen05 (not cc 12.x), found SM{capability}")
        self._is_supported = True
        return True

    def _allocate_single_expert_placeholder(self) -> None:
        """Allocate the real (never read) discrete-mode single-expert template tensor."""
        desc = self.single_expert_wgrad_desc
        if self._framework == "torch":
            import torch

            self._single_expert_placeholder = torch.empty_strided(
                desc.shape,
                desc.stride,
                dtype=framework_dtype(desc.dtype, "torch"),
                device=desc.device,
            )
            return
        import jax
        import jax.numpy as jnp

        if canonicalize_unit_dim_strides(desc.shape, desc.stride) != canonicalize_unit_dim_strides(
            desc.shape, TensorDesc._compute_contiguous_stride(desc.shape)
        ):
            raise ValueError(f"single expert placeholder layout {desc.stride} is not expressible as a C-contiguous JAX array")
        self._single_expert_placeholder = jax.block_until_ready(jnp.empty(desc.shape, dtype=framework_dtype(desc.dtype, "jax")))

    # The wide kernel (256 x 512 tiles per CTA pair, the same dW bits) loads each A tile once per 512 columns instead of
    # once per 256, but each of its tiles takes about twice as long as a stock tile, so a dW with few wide tiles per
    # resident cluster loses the gain to the last, partly filled round of tiles. Measured on GB200, the ratio of the two
    # kernels' times depends on the wide tiles per resident 2-CTA cluster, not on m, n or the tokens per expert. On the
    # MoE weight gradients at 8192 tokens per rank, the wide kernel is faster at 20 or more wide tiles per cluster
    # (at parity at 20 with the atomic-counter claim) and up to 2% slower at 10; the threshold sits between them.
    # _use_wide_tiles = False always runs the stock kernel.
    _use_wide_tiles = True
    _WIDE_MIN_TILES_PER_CLUSTER = 16

    @classmethod
    def _wide_tiles_pay_off(cls, m: int, n: int, expert_cnt: int, max_active_clusters: int) -> bool:
        """Whether a dW of expert_cnt x (m, n) has enough 256 x 512 tiles for the wide kernel on max_active_clusters
        resident 2-CTA clusters. The rule uses only the static shape: the tokens per expert are device data."""
        wide_tiles = expert_cnt * (m // 256) * (n // 512)
        return max_active_clusters > 0 and wide_tiles >= cls._WIDE_MIN_TILES_PER_CLUSTER * max_active_clusters

    def _max_active_clusters(self) -> int:
        """Resident clusters of the configured shape on this device, less CUDNNFE_CLUSTER_OVERLAP_MARGIN."""
        hardware_info = cutlass.utils.HardwareInfo()
        return hardware_info.get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1]) - self.num_cluster_overlap_margin

    def _wide_applies(self) -> bool:
        """Whether the wide kernel replaces the stock one: at the default 2-CTA 256x256 tile on SM100/SM103/SM107 for
        dense output, Tensor2D input, no accumulation, no streaming signal, 16-bit dW, n % 512 == 0 and enough wide tiles for the device."""
        m, n = self.wgrad_shape
        return (
            self._use_wide_tiles
            and not self._is_sm90
            and not self.streaming_signal_rows
            and self.weight_mode == MoEWeightMode.DENSE
            and self.input_order == WGradInputOrder.Tensor2D
            and not self.accumulate_on_output
            and self.use_2cta_instrs
            and tuple(self.mma_tiler_mn) == (256, 256)
            and tuple(self.cluster_shape_mn) == (2, 1)
            and _convert_to_cutlass_data_type(self.acc_dtype) == cutlass.Float32
            and _convert_to_cutlass_data_type(self.wgrad_dtype).width == 16
            and MoEGroupedGemmWgradWideBF16Kernel.can_implement(m, n)
            and self._wide_tiles_pay_off(m, n, self.expert_cnt, self._max_active_clusters())
        )

    def compile(self) -> None:
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return
        if self._wide_applies():
            kernel = MoEGroupedGemmWgradWideBF16Kernel(
                expert_cnt=self.expert_cnt,
                atomic_counter_claim=self.atomic_counter_claim,
                use_pdl=self.use_pdl,
                launch_pdl_dependents_at_entry=self.launch_pdl_dependents_at_entry,
                pdl_mode=self.pdl_mode,
            )
        elif self._is_sm90:
            # The SM90 kernel always claims tiles from its per-call atomic counter and has no PDL (check_support).
            kernel = self._kernel(
                acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
                use_2cta_instrs=self.use_2cta_instrs,
                mma_tiler_mn=self.mma_tiler_mn,
                cluster_shape_mn=self.cluster_shape_mn,
                accumulate_on_output=self.accumulate_on_output,
                expert_cnt=self.expert_cnt,
                weight_mode=self.weight_mode,
                input_order=self.input_order,
                pingpong=self.pingpong,
            )
        else:
            kernel = self._kernel(
                acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
                use_2cta_instrs=self.use_2cta_instrs,
                mma_tiler_mn=self.mma_tiler_mn,
                cluster_shape_mn=self.cluster_shape_mn,
                accumulate_on_output=self.accumulate_on_output,
                expert_cnt=self.expert_cnt,
                weight_mode=self.weight_mode,
                input_order=self.input_order,
                atomic_counter_claim=self.atomic_counter_claim,
                use_pdl=self.use_pdl,
                launch_pdl_dependents_at_entry=self.launch_pdl_dependents_at_entry,
                pdl_mode=self.pdl_mode,
                streaming_signal_rows=self.streaming_signal_rows,
                producer_is_pdl_primary=self.producer_is_pdl_primary,
            )
        max_active_clusters = self._max_active_clusters()
        if max_active_clusters <= 0:
            raise ValueError("max_active_clusters must be > 0 after applying CUDNNFE_CLUSTER_OVERLAP_MARGIN")
        # Internal scratch in the caller's framework allocator; kernels write through its
        # raw pointer and it is never surfaced as a framework array.
        self._workspace = allocate_byte_workspace(self._framework, kernel.get_workspace_bytes(), self.a_desc.device)
        # Bytes the wrapper allocates per call on the launch stream: overlapping calls must not share the TMA descriptors,
        # the atomic_counter_claim tile counter or the SM90 tile counter.
        self._scratch_nbytes = kernel.get_workspace_bytes()
        self._validate_data_alignment(self._workspace, "workspace", 128)
        workspace_fake = from_dlpack(self._workspace, assumed_align=128, enable_tvm_ffi=True)
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        a_fake = self._make_fake_cute_compact_tensor(
            dtype=self.a_desc.dtype,
            shape=self.a_desc.shape,
            stride_order=self.a_desc.stride_order,
            assumed_align=16,
            dynamic_mode=1,
            divisibility=256,
        )
        b_fake = self._make_fake_cute_compact_tensor(
            dtype=self.b_desc.dtype,
            shape=self.b_desc.shape,
            stride_order=self.b_desc.stride_order,
            assumed_align=16,
            dynamic_mode=0,
            divisibility=256,
        )
        offsets_fake = self._make_fake_cute_tensor_from_desc(self.offsets_desc, assumed_align=4)
        if self.weight_mode == MoEWeightMode.DENSE:
            out_fake = self._make_fake_cute_tensor_from_desc(self.wgrad_desc, assumed_align=16)
            single_expert_fake = None
        else:
            # Compile-time placeholder for the pointer-array argument: real device bytes
            # (fake tensors have dummy iterators) allocated in the caller's framework,
            # retyped to Int64 via the element_type override.
            self._compile_wgrad_ptrs = allocate_byte_workspace(self._framework, 8 * self.expert_cnt, self.a_desc.device)
            self._validate_pointer_array_alignment(self._compile_wgrad_ptrs)
            placeholder = from_dlpack(self._compile_wgrad_ptrs, assumed_align=8)
            placeholder.element_type = cutlass.Int64
            out_fake = placeholder.iterator
            single_expert_fake = self._make_fake_cute_tensor_from_desc(self.single_expert_wgrad_desc, assumed_align=16)
        # The trailing scheduler_counter and streaming_signal slots, compiled and passed up to the last one in use.
        counter_fake = self._make_fake_cute_tensor_from_desc(self.scheduler_counter_desc, assumed_align=4)
        signal_fake = (
            self._make_fake_cute_compact_tensor(cutlass.Int32, (1,), (0,), assumed_align=4, dynamic_mode=0, divisibility=1)
            if self.streaming_signal_rows
            else None
        )
        tail_slots = 2 if self.streaming_signal_rows else int(counter_fake is not None)
        raw_compiled = cute.compile(
            kernel,
            a_fake,
            b_fake,
            out_fake,
            offsets_fake,
            workspace_fake,
            max_active_clusters,
            fake_stream,
            single_expert_fake,
            *(counter_fake, signal_fake)[:tail_slots],
            options="--enable-tvm-ffi",
        )
        cached_workspace = from_dlpack(self._workspace, assumed_align=128, enable_tvm_ffi=True)
        if self.weight_mode == MoEWeightMode.DISCRETE:
            self._allocate_single_expert_placeholder()
            self._validate_data_alignment(self._single_expert_placeholder, "single expert placeholder")
            cached_single_expert = from_dlpack(
                self._single_expert_placeholder,
                assumed_align=16,
                enable_tvm_ffi=True,
            )
        else:
            cached_single_expert = None

        def tensor_api(a_tensor, b_tensor, output, offsets, stream, workspace=None, streaming_signal=None, scheduler_counter=None) -> None:
            if workspace is None:
                scratch(self._workspace)
            out_arg = output if self.weight_mode == MoEWeightMode.DENSE else int(get_data_ptr(output))
            launch(
                raw_compiled,
                a_tensor,
                b_tensor,
                out_arg,
                offsets,
                cached_workspace if workspace is None else workspace,
                kernel_stream(stream),
                cached_single_expert,
                *(scheduler_counter, streaming_signal)[:tail_slots],
            )

        self._compiled_kernel = tensor_api

    def _validate_live_input(
        self,
        tensor: torch.Tensor,
        sample: TensorDesc,
        name: str,
        *,
        token_axis: int,
    ) -> TensorDesc:
        desc = self._make_tensor_desc(tensor, name=name, canonical=True)
        if desc.dtype != sample.dtype:
            raise ValueError(f"{name} dtype mismatch: expected {sample.dtype}, got {desc.dtype}")
        if desc.device != sample.device:
            raise ValueError(f"{name} device mismatch: expected {sample.device}, got {desc.device}")
        for axis, (actual, expected) in enumerate(zip(desc.shape, sample.shape)):
            if axis != token_axis and actual != expected:
                raise ValueError(f"{name} shape mismatch: expected static dimension {expected} at axis {axis}, got {actual}")
        expected_major = self.a_major if name == "a_tensor" else self.b_major
        actual_major = self._infer_a_major(desc) if name == "a_tensor" else self._infer_b_major(desc)
        if actual_major != expected_major:
            raise ValueError(f"{name} layout mismatch: expected {expected_major}-major, got {actual_major}-major")
        return desc

    def _validate_live_output(self, tensor: torch.Tensor) -> None:
        desc = self._make_tensor_desc(tensor, name="wgrad_tensor", canonical=True)
        expected = (self.expert_cnt, *self.wgrad_shape)
        if desc.shape != expected:
            raise ValueError(f"wgrad_tensor shape mismatch: expected {expected}, got {desc.shape}")
        if desc.stride != canonicalize_unit_dim_strides(
            expected,
            (
                self.wgrad_shape[0] * self.wgrad_shape[1],
                self.wgrad_shape[1],
                1,
            ),
        ):
            raise ValueError("wgrad_tensor must be contiguous in expert/M/N order")
        if desc.dtype != self.wgrad_dtype:
            raise ValueError(f"wgrad_tensor dtype mismatch: expected {self.wgrad_dtype}, got {desc.dtype}")
        if desc.device != self.a_desc.device:
            raise ValueError(f"wgrad_tensor device mismatch: expected {self.a_desc.device}, got {desc.device}")

    def _generate_wgrad_ptrs(self, wgrad_tensor: torch.Tensor, current_stream: cuda.CUstream):
        """Derive the per-expert pointer array from a rank-3 wgrad tensor."""
        element_bits = _convert_to_cutlass_data_type(self.wgrad_dtype).width
        stride_bytes = get_strides(wgrad_tensor)[0] * element_bits // 8
        base_ptr = get_data_ptr(wgrad_tensor)
        values = [base_ptr + index * stride_bytes for index in range(self.expert_cnt)]
        if is_torch_tensor(wgrad_tensor):
            import torch

            with _torch_stream_context(current_stream, wgrad_tensor.device):
                return torch.tensor(values, dtype=torch.int64, device=wgrad_tensor.device)
        import jax
        import jax.numpy as jnp
        import numpy as np

        # Packed little-endian uint8 pointer bytes: JAX truncates int64 without x64 mode.
        return jax.block_until_ready(jnp.asarray(np.asarray(values, dtype=np.int64).view(np.uint8)))

    def validate_live_operands(self, a_tensor, b_tensor, offsets_tensor, wgrad_tensor, wgrad_ptrs) -> None:
        """Every metadata-only execute check; execute() memoizes it on the operands' metadata."""
        a_desc = self._validate_live_input(a_tensor, self.a_desc, "a_tensor", token_axis=1)
        b_desc = self._validate_live_input(b_tensor, self.b_desc, "b_tensor", token_axis=0)
        if b_desc.shape[0] != a_desc.shape[1]:
            raise ValueError("a_tensor and b_tensor token dimensions must match")
        offsets_desc = self._make_tensor_desc(offsets_tensor, name="offsets_tensor", canonical=True)
        if offsets_desc.shape != (self.expert_cnt,) or offsets_desc.stride != (1,) or offsets_desc.dtype is not self.offsets_desc.dtype:
            raise ValueError(f"offsets_tensor must be a contiguous rank-1 {self.offsets_desc.dtype} tensor with one entry per expert")
        if offsets_desc.device != self.a_desc.device:
            raise ValueError(f"offsets_tensor device mismatch: expected {self.a_desc.device}, got {offsets_desc.device}")
        if self.weight_mode == MoEWeightMode.DENSE:
            if wgrad_tensor is None or wgrad_ptrs is not None:
                raise ValueError("Dense execution requires wgrad_tensor and forbids wgrad_ptrs")
            self._validate_live_output(wgrad_tensor)
            return
        if wgrad_tensor is not None:
            self._validate_live_output(wgrad_tensor)
        if wgrad_ptrs is None:
            if wgrad_tensor is None:
                raise ValueError("Discrete execution requires wgrad_tensor or wgrad_ptrs")
            return
        _validate_pointer_tensor(wgrad_ptrs, "wgrad_ptrs", self.expert_cnt)
        if get_device(wgrad_ptrs) != self.a_desc.device:
            raise ValueError(f"wgrad_ptrs must be on {self.a_desc.device}, got {get_device(wgrad_ptrs)}")

    def _validate_streaming_signal(self, streaming_signal, tokens_sum: int) -> None:
        """``streaming_signal`` goes with ``streaming_signal_rows``: a contiguous int32 vector with an entry per
        ``streaming_signal_rows`` token rows, on the operands' device."""
        if (streaming_signal is None) != (self.streaming_signal_rows == 0):
            raise ValueError("streaming_signal is required with streaming_signal_rows > 0 and forbidden without it")
        if streaming_signal is None:
            return
        desc = self._make_tensor_desc(streaming_signal, name="streaming_signal", canonical=True)
        entries = -(-tokens_sum // self.streaming_signal_rows)
        if desc.ndim != 1 or desc.dtype is not cutlass.Int32 or desc.stride != (1,) or desc.shape[0] < entries:
            raise ValueError(f"streaming_signal must be a contiguous rank-1 int32 tensor with at least {entries} entries, got {desc.shape} {desc.dtype}")
        if desc.device != self.a_desc.device:
            raise ValueError(f"streaming_signal device mismatch: expected {self.a_desc.device}, got {desc.device}")
        self._validate_data_alignment(streaming_signal, "streaming_signal", 4)

    def execute(
        self,
        a_tensor: torch.Tensor,
        b_tensor: torch.Tensor,
        sfa_tensor: Optional[torch.Tensor],
        sfb_tensor: Optional[torch.Tensor],
        offsets_tensor: torch.Tensor,
        wgrad_tensor: Optional[torch.Tensor] = None,
        wgrad_ptrs: Optional[torch.Tensor] = None,
        global_scale_a: Optional[torch.Tensor] = None,
        global_scale_b: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        _workspace=None,
        streaming_signal: Optional[torch.Tensor] = None,
        scheduler_counter_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        if current_stream is None:
            # torch inputs stay ordered with the caller's current torch stream;
            # other frameworks (e.g. JAX) default to the CUDA legacy default stream.
            current_stream = default_stream(detect_framework(a_tensor))
        if self._compiled_kernel is None:
            raise RuntimeError("Kernel not compiled; call compile() first")
        forbidden = (
            ("sfa_tensor", sfa_tensor),
            ("sfb_tensor", sfb_tensor),
            ("global_scale_a", global_scale_a),
            ("global_scale_b", global_scale_b),
        )
        for name, value in forbidden:
            if value is not None:
                raise ValueError(f"BF16 forbids scale control {name}")
        operands = (a_tensor, b_tensor, offsets_tensor, wgrad_tensor, wgrad_ptrs)
        validate_once(self._validated_signatures, self.validate_live_operands, operands)
        self._validate_streaming_signal(streaming_signal, get_shape(a_tensor)[1])
        self._value_error_if(
            (scheduler_counter_tensor is None) != (self.scheduler_counter_desc is None),
            "scheduler_counter_tensor presence must match sample_scheduler_counter at construction",
        )
        validate_scheduler_counter(scheduler_counter_tensor, a_tensor)

        # Per call: data pointers change even when the metadata does not.
        debug_validate_offsets(
            offsets_tensor, expert_cnt=self.expert_cnt, limit=get_shape(a_tensor)[1], mode="wgrad", stream=current_stream, name="offsets_tensor"
        )
        self._validate_data_alignment(a_tensor, "a_tensor")
        self._validate_data_alignment(b_tensor, "b_tensor")
        self._validate_data_alignment(offsets_tensor, "offsets_tensor", 4)
        if wgrad_tensor is not None:
            self._validate_data_alignment(wgrad_tensor, "wgrad_tensor")
        if self.weight_mode == MoEWeightMode.DENSE:
            output = wgrad_tensor
        else:
            generated_wgrad_ptrs = wgrad_ptrs is None
            if wgrad_ptrs is None:
                wgrad_ptrs = self._generate_wgrad_ptrs(wgrad_tensor, current_stream)
            self._validate_pointer_array_alignment(wgrad_ptrs)
            if not generated_wgrad_ptrs:
                debug_validate_pointer_values(wgrad_ptrs, "wgrad_ptrs", stream=current_stream)
            self._record_pointer_stream(wgrad_ptrs, current_stream)
            output = wgrad_ptrs
        scratch = None
        if _workspace is not None and self._scratch_nbytes:
            nbytes = self._scratch_nbytes
            view = Workspace(_workspace, nbytes, type(self).__name__, device=self.a_desc.device.index).take(nbytes, "uint8")
            scratch = (
                _workspace if is_torch_tensor(_workspace) and get_shape(_workspace) == (nbytes,) else from_dlpack(view, assumed_align=128, enable_tvm_ffi=True)
            )
        if is_torch_tensor(a_tensor) and get_shape(a_tensor)[1] == 0:
            # The kernel takes a K-major operand's token stride as a multiple of 256; restride torch's (1, 1) to the
            # zero-token compact stride. The views hold no elements.
            if self.a_major == "k":
                a_tensor = a_tensor.as_strided(get_shape(a_tensor), (0, 1))
            if self.b_major == "k":
                b_tensor = b_tensor.as_strided(get_shape(b_tensor), (1, 0))
        self._compiled_kernel(a_tensor, b_tensor, output, offsets_tensor, current_stream, scratch, streaming_signal, scheduler_counter_tensor)
