# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified FE API for grouped GEMM wgrad: ``cudnn.ops.grouped_gemm_wgrad_backward`` (SM90 BF16 and SM100+) and the
SM100+ class / wrapper ``GroupedGemmWgradSm100`` / ``grouped_gemm_wgrad_wrapper_sm100``."""

from __future__ import annotations

from typing import Any, Literal, Optional, Tuple, overload
import os

from cuda.bindings import driver as cuda

import cutlass

from cudnn._torch_stream import device_context
from cudnn.api_base import APIBase, TupleDict, get_device_type
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import cpp_launched
from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import _validate_pointer_tensor
from cudnn.tensor_adapter import (
    canonicalize_unit_dim_strides,
    cuda_is_available,
    detect_framework,
    framework_dtype,
    get_compute_capability,
    get_device,
    get_shape,
    get_strides,
    has_tcgen05,
    has_wgmma,
)

from ..backend_utils import (
    LAUNCHER_ENV,
    GroupedGemmBackend,
    _torch_stream_context,
    backend_cache_key,
    select_grouped_gemm_backend,
    wrapper_operand_meta,
    execute_with_wrapper_workspace,
)
from ..moe_utils import MoEWeightMode, WGradInputOrder, WgradSfTensormapConstructor


def _block_scaled_dtype_pairs():
    return {
        (dtype, dtype)
        for dtype in (
            cutlass.Float4E2M1FN,
            cutlass.Uint8,
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
        )
    }


_cache_of_GroupedGemmWgradSm100Objects = {}


def get_grouped_gemm_wgrad_workspace_size_sm100(
    num_experts: int,
    *,
    output_mode: str = "dense",
    input_order: WGradInputOrder | str = WGradInputOrder.Tensor2D,
    atomic_counter_claim: bool = False,
) -> int:
    """Return required runtime workspace bytes: the TMA descriptors, plus the tile counter with ``atomic_counter_claim``."""
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    try:
        weight_mode = MoEWeightMode(output_mode)
    except ValueError as exc:
        raise ValueError(f"unsupported output_mode {output_mode!r}") from exc
    try:
        normalized_input_order = WGradInputOrder(input_order)
    except ValueError as exc:
        raise ValueError(f"unsupported input_order {input_order!r}") from exc
    return max(
        WgradSfTensormapConstructor.get_workspace_size(
            normalized_input_order,
            weight_mode,
            num_experts,
        )
        + (4 if atomic_counter_claim else 0),
        1,
    )


from ._bf16_api import GroupedGemmWgradBf16API
from ..unfused.moe_grouped_gemm_sm90 import schedule_override
from .moe_blockscaled_grouped_gemm_wgrad import check_pdl_mode
from ._blockscaled_api import (
    GroupedGemmWgradBlockScaledAPI,
    _get_rubin_kernel,
    _is_supported_rubin_quantization,
    dense_output_token_class,
)

_BLOCK_SCALED_JAX_ERROR = (
    "the block-scaled wgrad class API is torch-only; for JAX MXFP8 pass sfa_tensor/sfb_tensor to "
    "grouped_gemm_wgrad_wrapper_sm100 or grouped_gemm_wgrad_jax_sm100"
)


class GroupedGemmWgradSm100(APIBase):
    """Stable public facade that selects the WGrad backend during support checking.

    ``pdl_mode`` and ``sample_scheduler_counter`` (with ``scheduler_counter_tensor`` in ``execute``) run one wgrad as
    several launches that share a caller-owned claim counter, on both backends. See
    ``GroupedGemmWgradBlockScaledAPI`` for their contract, in short: a non-default ``pdl_mode`` requires ``use_pdl`` and
    excludes ``launch_pdl_dependents_at_entry``, and with ``pdl_mode="trigger_then_wait_at_exit"`` the caller guarantees
    that no input of this GEMM is written by the grid right before it on the stream.
    """

    _ARCH = "sm100"

    # BF16 implementation
    @overload
    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_b: torch.Tensor,
        sample_sfa: None,
        sample_sfb: None,
        sample_offsets: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...

    # Block-scaled implementation
    @overload
    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_b: torch.Tensor,
        sample_sfa: torch.Tensor,
        sample_sfb: torch.Tensor,
        sample_offsets: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...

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
        input_order: WGradInputOrder | str = WGradInputOrder.Tensor2D,
        atomic_counter_claim: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        pdl_mode: str = "wait_at_start",
        sample_scheduler_counter: Optional[torch.Tensor] = None,
        streaming_signal_rows: int = 0,
        producer_is_pdl_primary: bool = False,
    ) -> None:
        super().__init__()
        check_pdl_mode(pdl_mode, use_pdl, launch_pdl_dependents_at_entry)
        if sample_scheduler_counter is not None and not atomic_counter_claim:
            raise ValueError("sample_scheduler_counter requires atomic_counter_claim")
        self._pending_init_kwargs = dict(locals())
        self._pending_init_kwargs.pop("self")
        self._pending_init_kwargs.pop("__class__", None)
        if acc_dtype is None:
            self._pending_init_kwargs["acc_dtype"] = cutlass.Float32
        self._implementation = None

    def check_support(self) -> bool:
        if self._implementation is None:
            kwargs = self._pending_init_kwargs
            backend = select_grouped_gemm_backend(
                operation="grouped_gemm_wgrad_sm100",
                a_dtype=kwargs["sample_a"].dtype,
                b_dtype=kwargs["sample_b"].dtype,
                scale_controls=(
                    ("sample_sfa", kwargs["sample_sfa"]),
                    ("sample_sfb", kwargs["sample_sfb"]),
                    ("sample_global_scale_a", kwargs["sample_global_scale_a"]),
                    ("sample_global_scale_b", kwargs["sample_global_scale_b"]),
                    ("sf_vec_size", kwargs["sf_vec_size"] if kwargs["sf_vec_size"] != 16 else None),
                    ("sf_fp8_dtype_override", kwargs["sf_fp8_dtype_override"]),
                ),
                block_scaled_dtype_pairs=_block_scaled_dtype_pairs(),
            )
            self.backend = backend
            if backend is GroupedGemmBackend.BF16:
                self._implementation = GroupedGemmWgradBf16API(arch=self._ARCH, **kwargs)
            elif self._ARCH == "sm90":
                raise NotImplementedError("The SM90 grouped GEMM wgrad supports BF16 operands only (no scale factors)")
            else:
                if detect_framework(kwargs["sample_a"]) == "jax":
                    raise ValueError(_BLOCK_SCALED_JAX_ERROR)
                bf16_only = ("streaming_signal_rows", "producer_is_pdl_primary")
                for name in bf16_only:
                    if kwargs[name]:
                        raise ValueError(f"{name} requires the BF16 WGrad backend")
                self._implementation = GroupedGemmWgradBlockScaledAPI(**{k: v for k, v in kwargs.items() if k not in bf16_only})
            self._kernel = self._implementation._kernel
            self.weight_mode = self._implementation.weight_mode
        supported = self._implementation.check_support()
        self._is_supported = self._implementation._is_supported
        if supported:
            self._pending_init_kwargs = None
        return supported

    def compile(self) -> None:
        if self._implementation is None:
            self.check_support()
        if self._is_supported:
            self._implementation._is_supported = True
        self._implementation.compile()
        self._is_supported = self._implementation._is_supported
        self._compiled_kernel = self._implementation._compiled_kernel

    # BF16 implementation
    @overload
    def execute(
        self,
        a_tensor: torch.Tensor,
        b_tensor: torch.Tensor,
        sfa_tensor: None,
        sfb_tensor: None,
        offsets_tensor: torch.Tensor,
        wgrad_tensor: Optional[torch.Tensor] = None,
        wgrad_ptrs: Optional[torch.Tensor] = None,
        *,
        global_scale_a: None = None,
        global_scale_b: None = None,
        current_stream: Optional[cuda.CUstream] = None,
        descriptor_workspace: None = None,
        scheduler_counter_tensor: Optional[torch.Tensor] = None,
        streaming_signal: Optional[torch.Tensor] = None,
    ) -> None: ...

    # Block-scaled implementation
    @overload
    def execute(
        self,
        a_tensor: torch.Tensor,
        b_tensor: torch.Tensor,
        sfa_tensor: torch.Tensor,
        sfb_tensor: torch.Tensor,
        offsets_tensor: torch.Tensor,
        wgrad_tensor: Optional[torch.Tensor] = None,
        wgrad_ptrs: Optional[torch.Tensor] = None,
        *,
        global_scale_a: Optional[torch.Tensor] = None,
        global_scale_b: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        descriptor_workspace: Optional[torch.Tensor] = None,
        scheduler_counter_tensor: Optional[torch.Tensor] = None,
    ) -> None: ...

    def execute(
        self,
        a_tensor: torch.Tensor,
        b_tensor: torch.Tensor,
        sfa_tensor: torch.Tensor,
        sfb_tensor: torch.Tensor,
        offsets_tensor: torch.Tensor,
        wgrad_tensor: Optional[torch.Tensor] = None,
        wgrad_ptrs: Optional[torch.Tensor] = None,
        global_scale_a: Optional[torch.Tensor] = None,
        global_scale_b: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        *,
        descriptor_workspace: Optional[torch.Tensor] = None,
        scheduler_counter_tensor: Optional[torch.Tensor] = None,
        _workspace=None,
        streaming_signal: Optional[torch.Tensor] = None,
    ) -> None:
        if self._implementation is None:
            raise RuntimeError("Kernel not compiled; call compile() first")
        if descriptor_workspace is not None and not isinstance(
            self._implementation,
            GroupedGemmWgradBlockScaledAPI,
        ):
            raise ValueError("descriptor_workspace requires the block-scaled WGrad backend")
        execute_kwargs = dict(
            a_tensor=a_tensor,
            b_tensor=b_tensor,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            offsets_tensor=offsets_tensor,
            wgrad_tensor=wgrad_tensor,
            wgrad_ptrs=wgrad_ptrs,
            global_scale_a=global_scale_a,
            global_scale_b=global_scale_b,
            current_stream=current_stream,
        )
        if descriptor_workspace is not None:
            execute_kwargs["descriptor_workspace"] = descriptor_workspace
        if _workspace is not None:
            execute_kwargs["_workspace"] = _workspace
        if scheduler_counter_tensor is not None:
            execute_kwargs["scheduler_counter_tensor"] = scheduler_counter_tensor
        if streaming_signal is not None:
            if not isinstance(self._implementation, GroupedGemmWgradBf16API):
                raise ValueError("streaming_signal requires the BF16 WGrad backend")
            execute_kwargs["streaming_signal"] = streaming_signal
        self._implementation.execute(**execute_kwargs)


class _GroupedGemmWgradSm90(GroupedGemmWgradSm100):
    """:class:`GroupedGemmWgradSm100` on SM90 (Hopper): the same arguments and lifecycle, running the SM90 BF16 kernel.

    Private: ``grouped_gemm_wgrad_backward`` is the public entry point on SM90.
    """

    _ARCH = "sm90"


def _wgrad_tensor_signature(tensor: Optional[torch.Tensor], *, dynamic_dims: tuple[int, ...] = (), exact_stride: bool):
    if tensor is None:
        return None
    tensor_shape = get_shape(tensor)
    tensor_stride = canonicalize_unit_dim_strides(tensor_shape, get_strides(tensor))
    dynamic = {dim % len(tensor_shape) for dim in dynamic_dims}
    shape = tuple(None if index in dynamic else int(value) for index, value in enumerate(tensor_shape))
    stride = tuple(int(value) for value in tensor_stride)
    layout = stride if exact_stride else tuple(index for index, _ in sorted(enumerate(stride), key=lambda item: (item[1], tensor_shape[item[0]])))
    return (shape, layout, _convert_to_cutlass_data_type(tensor.dtype), get_device(tensor))


def wgrad_allocate_output(framework, wgrad_shape, wgrad_dtype, accumulate_on_output, a_tensor, current_stream):
    if framework == "torch":
        import torch

        allocator = torch.zeros if accumulate_on_output else torch.empty
        with _torch_stream_context(current_stream, a_tensor.device):
            return allocator(wgrad_shape, dtype=framework_dtype(wgrad_dtype, "torch"), device=a_tensor.device)
    import jax
    import jax.numpy as jnp

    # C-contiguous expert/M/N-order output; the kernel writes into this buffer
    # on the launch stream, so materialize it before its pointer is taken.
    allocator = jnp.zeros if accumulate_on_output else jnp.empty
    return jax.block_until_ready(allocator(wgrad_shape, dtype=framework_dtype(wgrad_dtype, "jax"), device=a_tensor.device))


# Operand-metadata key -> (op, framework, output shape, output dtype); see wrapper_operand_meta.
_wgrad_wrapper_memo: dict = {}


def _grouped_gemm_wgrad_wrapper(
    op_class: type,
    a_tensor: torch.Tensor,
    b_tensor: torch.Tensor,
    sfa_tensor: torch.Tensor,
    sfb_tensor: torch.Tensor,
    offsets_tensor: torch.Tensor,
    output_mode: str = "dense",
    wgrad_tensor: Optional[torch.Tensor] = None,
    wgrad_ptrs: Optional[torch.Tensor] = None,
    global_scale_a: Optional[torch.Tensor] = None,
    global_scale_b: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    wgrad_dtype: Optional[torch.dtype] = None,
    mma_tiler_mn: Optional[Tuple[int, int]] = None,
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    accumulate_on_output: bool = False,
    input_order: WGradInputOrder | str = WGradInputOrder.Tensor2D,
    current_stream: Optional[cuda.CUstream] = None,
    *,
    descriptor_workspace: Optional[torch.Tensor] = None,
    atomic_counter_claim: bool = False,
    scheduler_counter_tensor: Optional[torch.Tensor] = None,
    streaming_signal: Optional[torch.Tensor] = None,
    streaming_signal_rows: int = 0,
) -> TupleDict:
    """Compile and execute grouped GEMM wgrad through the selected backend API.

    ``scheduler_counter_tensor`` (torch, with ``atomic_counter_claim``): a caller-owned contiguous 1-D CUDA
    int32 claim counter (one element for BF16) in place of the per-call one. No launch resets it; the caller zeroes it on the stream before the
    first of the calls that share it, and those calls split one tile list.
    """
    if op_class._ARCH == "sm90" and sfa_tensor is not None:
        raise NotImplementedError("The SM90 grouped GEMM wgrad supports BF16 operands only (no scale factors)")
    if sfa_tensor is not None and detect_framework(a_tensor) == "jax":
        from .jax_api import grouped_gemm_wgrad_jax_sm100

        for name, rejected in (
            ("output_mode", output_mode != "dense"),
            ("wgrad_tensor", wgrad_tensor is not None),
            ("wgrad_ptrs", wgrad_ptrs is not None),
            ("sf_vec_size", sf_vec_size not in (16, 32)),
            ("sf_fp8_dtype_override", sf_fp8_dtype_override is not None),
            ("current_stream", current_stream is not None),
            ("descriptor_workspace", descriptor_workspace is not None),
            ("atomic_counter_claim", atomic_counter_claim is not False),
            ("scheduler_counter_tensor", scheduler_counter_tensor is not None),
            ("streaming_signal", streaming_signal is not None or streaming_signal_rows != 0),
        ):
            if rejected:
                raise ValueError(f"{name} is unsupported for the JAX MXFP8 path")
        return grouped_gemm_wgrad_jax_sm100(
            a_tensor,
            b_tensor,
            offsets_tensor,
            wgrad_dtype=wgrad_dtype if wgrad_dtype is not None else cutlass.BFloat16,
            acc_dtype=acc_dtype if acc_dtype is not None else cutlass.Float32,
            mma_tiler_mn=mma_tiler_mn or (256, 256),
            cluster_shape_mn=cluster_shape_mn,
            accumulate_on_output=accumulate_on_output,
            input_order=input_order,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            global_scale_a=global_scale_a,
            global_scale_b=global_scale_b,
            sf_vec_size=sf_vec_size,
        )
    memo_key = (
        op_class,
        type(a_tensor),
        wrapper_operand_meta(a_tensor),
        wrapper_operand_meta(b_tensor),
        wrapper_operand_meta(sfa_tensor),
        wrapper_operand_meta(sfb_tensor),
        wrapper_operand_meta(offsets_tensor),
        output_mode,
        wrapper_operand_meta(wgrad_tensor),
        wrapper_operand_meta(wgrad_ptrs),
        descriptor_workspace is not None,
        wrapper_operand_meta(global_scale_a),
        wrapper_operand_meta(global_scale_b),
        acc_dtype,
        wgrad_dtype,
        None if mma_tiler_mn is None else tuple(mma_tiler_mn),
        None if cluster_shape_mn is None else tuple(cluster_shape_mn),
        sf_vec_size,
        sf_fp8_dtype_override,
        accumulate_on_output,
        input_order,
        os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"),
        atomic_counter_claim,
        wrapper_operand_meta(scheduler_counter_tensor),
        streaming_signal is not None,
        streaming_signal_rows,
        schedule_override(),
    )
    memo = _wgrad_wrapper_memo.get(memo_key)
    if memo is not None:
        op, framework, wgrad_shape, memo_wgrad_dtype = memo
        if wgrad_tensor is None and wgrad_ptrs is None:
            wgrad_tensor = wgrad_allocate_output(framework, wgrad_shape, memo_wgrad_dtype, accumulate_on_output, a_tensor, current_stream)
        execute_with_wrapper_workspace(
            op,
            framework,
            a_tensor=a_tensor,
            b_tensor=b_tensor,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            offsets_tensor=offsets_tensor,
            wgrad_tensor=wgrad_tensor,
            wgrad_ptrs=wgrad_ptrs,
            descriptor_workspace=descriptor_workspace,
            global_scale_a=global_scale_a,
            global_scale_b=global_scale_b,
            current_stream=current_stream,
            scheduler_counter_tensor=scheduler_counter_tensor,
            streaming_signal=streaming_signal,
        )
        return TupleDict(wgrad_tensor=wgrad_tensor)

    framework = detect_framework(a_tensor)
    if framework not in ("torch", "jax"):
        raise ValueError(f"Unsupported tensor framework '{framework}' for grouped_gemm_wgrad_wrapper_sm100; pass torch tensors or JAX arrays")

    acc_dtype = _convert_to_cutlass_data_type(acc_dtype) if acc_dtype is not None else cutlass.Float32
    wgrad_dtype = _convert_to_cutlass_data_type(wgrad_dtype) if wgrad_dtype is not None else cutlass.BFloat16
    if output_mode not in ("dense", "discrete"):
        raise ValueError(f'output_mode must be "dense" or "discrete", got {output_mode}')
    if len(get_shape(a_tensor)) != 2 or len(get_shape(b_tensor)) != 2:
        raise ValueError("a_tensor and b_tensor must both be rank-2")
    hidden, tokens_sum = get_shape(a_tensor)
    tokens_b, intermediate = get_shape(b_tensor)
    if tokens_sum != tokens_b:
        raise ValueError(f"a_tensor and b_tensor token dimensions must match, got {tokens_sum} and {tokens_b}")
    if len(get_shape(offsets_tensor)) != 1:
        raise ValueError(f"offsets_tensor must be rank-1, got shape {get_shape(offsets_tensor)}")
    input_order = WGradInputOrder(input_order)
    expert_cnt = get_shape(offsets_tensor)[0]
    if output_mode == "dense" and wgrad_ptrs is not None:
        raise ValueError("dense output_mode forbids wgrad_ptrs")
    if wgrad_ptrs is not None:
        _validate_pointer_tensor(wgrad_ptrs, "wgrad_ptrs", expert_cnt)
    backend = select_grouped_gemm_backend(
        operation="grouped_gemm_wgrad_sm100",
        a_dtype=a_tensor.dtype,
        b_dtype=b_tensor.dtype,
        scale_controls=(
            ("sfa_tensor", sfa_tensor),
            ("sfb_tensor", sfb_tensor),
            ("global_scale_a", global_scale_a),
            ("global_scale_b", global_scale_b),
            ("sf_vec_size", sf_vec_size if sf_vec_size != 16 else None),
            ("sf_fp8_dtype_override", sf_fp8_dtype_override),
        ),
        block_scaled_dtype_pairs=_block_scaled_dtype_pairs(),
    )
    if framework == "jax" and backend is GroupedGemmBackend.BLOCK_SCALED:
        raise ValueError(_BLOCK_SCALED_JAX_ERROR)
    if descriptor_workspace is not None and (backend is not GroupedGemmBackend.BLOCK_SCALED or framework != "torch"):
        raise ValueError("descriptor_workspace is supported only for torch block-scaled WGrad")
    if scheduler_counter_tensor is not None and framework != "torch":
        raise ValueError("scheduler_counter_tensor is supported only for torch WGrad")
    wgrad_shape = (expert_cnt, hidden, intermediate)
    if wgrad_tensor is None and wgrad_ptrs is None:
        wgrad_tensor = wgrad_allocate_output(framework, wgrad_shape, wgrad_dtype, accumulate_on_output, a_tensor, current_stream)
    cache_key = backend_cache_key(
        backend,
        op_class._ARCH,
        get_device_type(),
        output_mode,
        _wgrad_tensor_signature(a_tensor, dynamic_dims=(1,), exact_stride=False),
        _wgrad_tensor_signature(b_tensor, dynamic_dims=(0,), exact_stride=False),
        _wgrad_tensor_signature(sfa_tensor, dynamic_dims=(-1,), exact_stride=False),
        _wgrad_tensor_signature(sfb_tensor, dynamic_dims=(-1,), exact_stride=False),
        _wgrad_tensor_signature(offsets_tensor, exact_stride=True),
        _wgrad_tensor_signature(wgrad_tensor, exact_stride=True),
        _wgrad_tensor_signature(wgrad_ptrs, exact_stride=True),
        _wgrad_tensor_signature(global_scale_a, exact_stride=True),
        _wgrad_tensor_signature(global_scale_b, exact_stride=True),
        acc_dtype,
        wgrad_dtype,
        None if mma_tiler_mn is None else tuple(mma_tiler_mn),
        tuple(cluster_shape_mn) if cluster_shape_mn is not None else None,
        sf_vec_size,
        sf_fp8_dtype_override,
        accumulate_on_output,
        input_order,
        int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0")),
        atomic_counter_claim,
        _wgrad_tensor_signature(scheduler_counter_tensor, exact_stride=True),
        # The token count is dynamic in the compiled kernel, but the block-scaled dense kernel choice depends on the
        # mean tokens per expert (see GroupedGemmWgradBlockScaledAPI._select_kernel), so short and long experts
        # get separate entries.
        backend is GroupedGemmBackend.BLOCK_SCALED
        and output_mode == "dense"
        and dense_output_token_class(tokens_sum, expert_cnt, get_device_type() == "rubin"),
        streaming_signal_rows,
        # The SM90 schedule is a function of the shapes and tile above plus the forced one.
        schedule_override(),
    )
    op = _cache_of_GroupedGemmWgradSm100Objects.get(cache_key)
    if op is None:

        def _sample_wgrad_expert():
            if wgrad_tensor is not None:
                return wgrad_tensor[0]
            if framework == "torch":
                import torch

                return torch.empty((hidden, intermediate), dtype=framework_dtype(wgrad_dtype, "torch"), device=a_tensor.device)
            import jax
            import jax.numpy as jnp

            return jax.block_until_ready(jnp.empty((hidden, intermediate), dtype=framework_dtype(wgrad_dtype, "jax"), device=a_tensor.device))

        common = dict(
            sample_a=a_tensor,
            sample_b=b_tensor,
            sample_sfa=sfa_tensor,
            sample_sfb=sfb_tensor,
            sample_offsets=offsets_tensor,
            sample_global_scale_a=global_scale_a,
            sample_global_scale_b=global_scale_b,
            acc_dtype=acc_dtype,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            sf_vec_size=sf_vec_size,
            sf_fp8_dtype_override=sf_fp8_dtype_override,
            accumulate_on_output=accumulate_on_output,
            input_order=input_order,
            atomic_counter_claim=atomic_counter_claim,
            sample_scheduler_counter=scheduler_counter_tensor,
            streaming_signal_rows=streaming_signal_rows,
        )
        if output_mode == "dense":
            common["sample_wgrad"] = wgrad_tensor
        else:
            common.update(
                sample_wgrad_expert=_sample_wgrad_expert(),
                num_experts=expert_cnt,
                wgrad_shape=(hidden, intermediate),
                wgrad_dtype=wgrad_dtype,
            )
        op = op_class(**common)
        if not op.check_support():
            raise RuntimeError("Unsupported configuration")
        op.compile()
        _cache_of_GroupedGemmWgradSm100Objects[cache_key] = op
    _wgrad_wrapper_memo[memo_key] = (op, framework, wgrad_shape, wgrad_dtype)
    execute_with_wrapper_workspace(
        op,
        framework,
        a_tensor=a_tensor,
        b_tensor=b_tensor,
        sfa_tensor=sfa_tensor,
        sfb_tensor=sfb_tensor,
        offsets_tensor=offsets_tensor,
        wgrad_tensor=wgrad_tensor,
        wgrad_ptrs=wgrad_ptrs,
        descriptor_workspace=descriptor_workspace,
        global_scale_a=global_scale_a,
        global_scale_b=global_scale_b,
        current_stream=current_stream,
        scheduler_counter_tensor=scheduler_counter_tensor,
        streaming_signal=streaming_signal,
    )
    return TupleDict(wgrad_tensor=wgrad_tensor)


@cpp_launched(env=LAUNCHER_ENV, stream="current_stream")
def grouped_gemm_wgrad_wrapper_sm100(
    a_tensor: torch.Tensor,
    b_tensor: torch.Tensor,
    sfa_tensor: torch.Tensor,
    sfb_tensor: torch.Tensor,
    offsets_tensor: torch.Tensor,
    output_mode: str = "dense",
    wgrad_tensor: Optional[torch.Tensor] = None,
    wgrad_ptrs: Optional[torch.Tensor] = None,
    global_scale_a: Optional[torch.Tensor] = None,
    global_scale_b: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    wgrad_dtype: Optional[torch.dtype] = None,
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    accumulate_on_output: bool = False,
    input_order: WGradInputOrder | str = WGradInputOrder.Tensor2D,
    current_stream: Optional[cuda.CUstream] = None,
    *,
    descriptor_workspace: Optional[torch.Tensor] = None,
    atomic_counter_claim: bool = False,
    scheduler_counter_tensor: Optional[torch.Tensor] = None,
    streaming_signal: Optional[torch.Tensor] = None,
    streaming_signal_rows: int = 0,
) -> TupleDict:
    """Compile and execute grouped GEMM wgrad through the selected backend API.

    ``scheduler_counter_tensor`` (torch, with ``atomic_counter_claim``): a caller-owned contiguous 1-D CUDA
    int32 claim counter (one element for BF16) in place of the per-call one. No launch resets it; the caller zeroes it on the stream before the
    first of the calls that share it, and those calls split one tile list.
    """
    return _grouped_gemm_wgrad_wrapper(GroupedGemmWgradSm100, **locals())


grouped_gemm_wgrad_wrapper_sm100.supports_canonical_layouts = True
grouped_gemm_wgrad_wrapper_sm100.supports_bf16_canonical_layouts = True


def _backward_capability(a_tensor) -> Tuple[int, int]:
    """(major, minor) of the operands' GPU (the current GPU for traced or multi-device JAX arrays)."""
    if not cuda_is_available():
        raise RuntimeError("CUDA is not available")
    framework = detect_framework(a_tensor)
    device = get_device(a_tensor) if framework == "torch" else None
    device_index = device.index if device is not None and device.type == "cuda" else None
    if framework == "jax":
        import jax

        # A traced operand has no placement under jax.jit; check the current GPU for it.
        devices = () if isinstance(a_tensor, jax.core.Tracer) else a_tensor.devices()
        if len(devices) == 1 and next(iter(devices)).platform == "gpu":
            device_index = next(iter(devices)).local_hardware_id
    return get_compute_capability(device_index)


def grouped_gemm_wgrad_backward(
    a_tensor: torch.Tensor,
    b_tensor: torch.Tensor,
    sfa_tensor: torch.Tensor,
    sfb_tensor: torch.Tensor,
    offsets_tensor: torch.Tensor,
    output_mode: str = "dense",
    wgrad_tensor: Optional[torch.Tensor] = None,
    wgrad_ptrs: Optional[torch.Tensor] = None,
    global_scale_a: Optional[torch.Tensor] = None,
    global_scale_b: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    wgrad_dtype: Optional[torch.dtype] = None,
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    accumulate_on_output: bool = False,
    input_order: WGradInputOrder | str = WGradInputOrder.Tensor2D,
    current_stream: Optional[cuda.CUstream] = None,
    *,
    descriptor_workspace: Optional[torch.Tensor] = None,
    atomic_counter_claim: bool = False,
    scheduler_counter_tensor: Optional[torch.Tensor] = None,
    streaming_signal: Optional[torch.Tensor] = None,
    streaming_signal_rows: int = 0,
) -> TupleDict:
    """Grouped GEMM wgrad backward: the public entry, selected by the operands' GPU.

    Takes the arguments of :func:`grouped_gemm_wgrad_wrapper_sm100` and returns the same ``TupleDict``. SM100-family
    GPUs with tcgen05 run :func:`grouped_gemm_wgrad_wrapper_sm100`. SM90 GPUs run the Hopper (WGMMA) BF16 wgrad kernel
    on CUDA torch tensors; it claims output tiles from its own atomic counter (``atomic_counter_claim`` is accepted
    either way), ``mma_tiler_mn=(256, 256)``, the default and an SM100 tile, selects the SM90 default tile, and
    arguments the SM90 kernel does not implement raise ``ValueError`` naming the parameter. Other GPUs, and JAX arrays
    on SM90, raise ``RuntimeError``. A torch call runs on the GPU that holds ``a_tensor`` and restores the caller's
    current device. See docs/operations/gemm_fusions/grouped_gemm_wgrad.md.
    """
    args = dict(locals())
    major, minor = _backward_capability(a_tensor)
    if detect_framework(a_tensor) != "torch":
        if not has_tcgen05(major):
            raise RuntimeError(f"grouped_gemm_wgrad_backward requires SM100+ with tcgen05 (not cc 12.x), found SM{major * 10 + minor}")
        return grouped_gemm_wgrad_wrapper_sm100(**args)
    # Support checks, compile, the default stream and the launch follow the operands' GPU; the caller's device is
    # restored.
    with device_context(a_tensor.device):
        if has_tcgen05(major):
            return grouped_gemm_wgrad_wrapper_sm100(**args)
        if has_wgmma(major):
            _check_sm90_arguments(**args)
            if tuple(args["mma_tiler_mn"] or ()) == (256, 256):
                args["mma_tiler_mn"] = None
            return _grouped_gemm_wgrad_wrapper(_GroupedGemmWgradSm90, **args)
    raise RuntimeError(f"grouped_gemm_wgrad_backward requires SM100+ with tcgen05 (not cc 12.x) or SM90 (WGMMA), found SM{major * 10 + minor}")


def _check_sm90_arguments(
    *,
    a_tensor,
    sfa_tensor,
    sfb_tensor,
    global_scale_a,
    global_scale_b,
    sf_vec_size,
    sf_fp8_dtype_override,
    output_mode,
    wgrad_ptrs,
    accumulate_on_output,
    input_order,
    mma_tiler_mn,
    descriptor_workspace,
    scheduler_counter_tensor,
    streaming_signal,
    streaming_signal_rows,
    **_,
) -> None:
    """Reject, by parameter name, what the SM90 wgrad kernel does not implement."""
    if not a_tensor.is_cuda:
        raise ValueError(f"grouped_gemm_wgrad_backward takes CUDA tensors; a_tensor is on {a_tensor.device}")
    for name, value in (
        ("sfa_tensor", sfa_tensor),
        ("sfb_tensor", sfb_tensor),
        ("global_scale_a", global_scale_a),
        ("global_scale_b", global_scale_b),
        ("sf_fp8_dtype_override", sf_fp8_dtype_override),
    ):
        if value is not None:
            raise ValueError(f"{name} is not supported on SM90, which runs the BF16 wgrad only (no block-scaled inputs)")
    if sf_vec_size != 16:
        raise ValueError(f"sf_vec_size={sf_vec_size!r} is not supported on SM90, which runs the BF16 wgrad only (no block-scaled inputs)")
    if output_mode != "dense":
        raise ValueError(f"output_mode={output_mode!r} is not supported on SM90; pass a dense wgrad_tensor")
    if wgrad_ptrs is not None:
        raise ValueError("wgrad_ptrs (discrete output) is not supported on SM90; pass a dense wgrad_tensor")
    if accumulate_on_output:
        raise ValueError("accumulate_on_output=True is not supported on SM90")
    if WGradInputOrder(input_order) != WGradInputOrder.Tensor2D:
        raise ValueError(f"input_order={input_order!r} is not supported on SM90, which takes the tensor2d order only")
    if mma_tiler_mn is not None and tuple(mma_tiler_mn) != (256, 256) and mma_tiler_mn[0] not in (64, 128):
        raise ValueError(f"mma_tiler_mn={tuple(mma_tiler_mn)} is not supported on SM90; tile M must be 64 or 128 (no 2-CTA or wide tiles)")
    if descriptor_workspace is not None:
        raise ValueError("descriptor_workspace is not supported on SM90 (block-scaled WGrad only)")
    if scheduler_counter_tensor is not None:
        raise ValueError("scheduler_counter_tensor is not supported on SM90, whose kernel resets its own tile counter per call")
    if streaming_signal is not None:
        raise ValueError("streaming_signal is not supported on SM90, whose wgrad kernel has no readiness wait")
    if streaming_signal_rows != 0:
        raise ValueError(f"streaming_signal_rows={streaming_signal_rows!r} is not supported on SM90, whose wgrad kernel has no readiness wait")


grouped_gemm_wgrad_backward.supports_canonical_layouts = True
grouped_gemm_wgrad_backward.supports_bf16_canonical_layouts = True
