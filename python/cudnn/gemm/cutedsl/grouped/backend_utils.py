# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import math
import os
from contextlib import contextmanager, nullcontext
from enum import Enum
from typing import Iterator, Optional, Sequence, Tuple

from cuda.bindings import driver as cuda

from cudnn._torch_stream import device_context
from cudnn.api_base import ceil_div
from cudnn.frost import buffers
from cudnn.tensor_adapter import default_stream, get_data_ptr, get_device, get_shape, get_strides, is_jax_array, is_torch_tensor


class GroupedGemmBackend(str, Enum):
    BF16 = "bf16"
    BLOCK_SCALED = "block_scaled"


# Offset / pointer-table VALUES are a device-data contract: the kernels read them on
# device, and checking them on the host needs a D2H read that blocks the launch stream
# and is illegal under CUDA-graph capture (python/cudnn/AGENTS.md Rule 3, recipe R6).
# This switch restores the blocking checks for debugging. Read once at import; never
# on by default; never memoized.
DEBUG_VALIDATE_DEVICE_VALUES_ENV = "CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES"
DEBUG_VALIDATE_DEVICE_VALUES = os.getenv(DEBUG_VALIDATE_DEVICE_VALUES_ENV, "0") == "1"
# Read by the wrappers on every call, so part of every C++ launcher key (cudnn.cpp_launcher.cpp_launched(env=...)).
LAUNCHER_ENV = ("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL")


def _check_not_capturing(stream, what: str) -> None:
    """The debug validation's refusal under stream capture: the shared status query and typed refusal of
    ``cudnn.frost.capture`` (one spelling for every FROST host path), with THIS module's remedy -- the env var
    that turned the blocking host read on is the thing to unset.  Kept under its own name here so the two
    call sites below (and the test that stubs them) keep reading it off this module."""
    from cudnn.frost.capture import check_not_capturing

    check_not_capturing(
        stream,
        what,
        remedy=f"{DEBUG_VALIDATE_DEVICE_VALUES_ENV}=1 reads device values back to the host and cannot run under CUDA graph capture; unset it for captured graphs",
    )


def _host_int_values(tensor) -> Tuple[int, ...]:
    """Blocking D2H read of a small integer tensor (debug path only)."""
    if is_torch_tensor(tensor):
        return tuple(int(v) for v in tensor.detach().cpu().flatten().tolist())
    import numpy as np

    return tuple(int(v) for v in np.asarray(tensor).flatten().tolist())


def _host_pointer_values(ptrs) -> Tuple[int, ...]:
    """Pointer-table entries as ints, decoding the packed little-endian uint8 JAX form."""
    import cutlass

    from cudnn.datatypes import _convert_to_cutlass_data_type

    if not is_torch_tensor(ptrs) and _convert_to_cutlass_data_type(ptrs.dtype) is cutlass.Uint8:
        import numpy as np

        return tuple(int(v) for v in np.asarray(ptrs).view(np.int64))
    return _host_int_values(ptrs)


def check_offsets_sequence(values: Sequence[int], *, expert_cnt: int, limit: int, mode: str, alignment: int = 256, name: str = "padded_offsets") -> None:
    """Host rules on offset values; pure Python, no device access.

    ``mode="padded"`` (unfused / GLU / dGLU): one cumulative end per expert, non-decreasing,
    every end ``alignment``-aligned, last in ``(0, limit]``. ``mode="wgrad"``: one cumulative
    end per expert, non-decreasing, every group size ``alignment``-aligned, last ``== limit``.
    """
    if mode not in ("padded", "wgrad"):
        raise ValueError(f"unknown offsets mode {mode!r}")
    if len(values) != expert_cnt:
        raise ValueError(f"{name} length mismatch: expected {expert_cnt}, got {len(values)}")
    previous = 0
    for index, value in enumerate(values):
        if value < previous:
            raise ValueError(f"{name} must be a non-decreasing cumulative sum; index {index} is {value} after {previous}")
        if mode == "padded" and value % alignment != 0:
            raise ValueError(f"{name}[{index}] must be {alignment}-aligned, got {value}")
        if mode == "wgrad" and (value - previous) % alignment != 0:
            raise ValueError(f"{name} group {index} must be {alignment}-aligned, got {value - previous}")
        previous = value
    last = values[-1] if values else None
    if mode == "padded" and (last is None or last <= 0 or last > limit):
        raise ValueError(f"{name} last value must be in [1, {limit}], got {last}")
    if mode == "wgrad" and last != limit:
        raise ValueError(f"{name} last value must equal total tokens {limit}, got {last}")


def debug_validate_offsets(offsets, *, expert_cnt: int, limit: int, mode: str, stream, alignment: int = 256, name: str = "padded_offsets") -> None:
    """No-op unless ``CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1``; then a blocking
    host check of the offset values that refuses to run under stream capture (R6)."""
    if not DEBUG_VALIDATE_DEVICE_VALUES:
        return
    _check_not_capturing(stream, f"validating {name} values")
    if is_torch_tensor(offsets):
        with _torch_stream_context(stream, offsets.device):
            values = _host_int_values(offsets)
    else:
        values = _host_int_values(offsets)
    check_offsets_sequence(values, expert_cnt=expert_cnt, limit=limit, mode=mode, alignment=alignment, name=name)


def debug_validate_pointer_values(ptrs, name: str, *, stream) -> None:
    """No-op unless ``CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1``; then a blocking
    host check that every table entry is non-null and 16-byte aligned (R6 under capture)."""
    if not DEBUG_VALIDATE_DEVICE_VALUES:
        return
    _check_not_capturing(stream, f"validating {name} entries")
    if is_torch_tensor(ptrs):
        with _torch_stream_context(stream, ptrs.device):
            values = _host_pointer_values(ptrs)
    else:
        values = _host_pointer_values(ptrs)
    if any(value == 0 or value % 16 != 0 for value in values):
        raise ValueError(f"{name} entries must be non-null and 16-byte aligned")


def kernel_stream(stream):
    """``stream`` for a kernel launch: an int handle as a ``CUstream``. The C++ launcher binds a ``CUstream`` kernel argument
    to each call's stream but records a plain int as a constant (it cannot tell a stream handle from an int argument)."""
    return cuda.CUstream(stream) if isinstance(stream, int) else stream


@contextmanager
def _torch_stream_context(current_stream: Optional[cuda.CUstream], device: torch.device) -> Iterator[None]:
    """Run PyTorch work on the CUDA stream used for the kernel launch.

    torch-only: callers must guard this context so non-torch (e.g. JAX) code paths
    never enter it -- it imports torch and interprets ``device`` as a torch device.
    """
    from cudnn._torch_stream import stream_context

    with stream_context(current_stream, device):
        yield


def allocate_wrapper_workspace(framework: str, nbytes: int, device, current_stream: Optional[cuda.CUstream]):
    """Caller-layer allocation of an APIBase's ``scratch_workspace_bytes()`` (recipe R2).

    The ``*_wrapper_sm100`` functions allocate here, on the launch stream (R1), and pass
    ``workspace=``; an APIBase never allocates one. Returns None when ``nbytes`` is 0.
    """
    if nbytes <= 0:
        return None
    if framework == "torch":
        import torch

        with _torch_stream_context(current_stream, device):
            return torch.empty(nbytes, dtype=torch.uint8, device=device)
    import jax
    import jax.numpy as jnp

    return jax.block_until_ready(jnp.empty((nbytes,), dtype=jnp.uint8, device=device))


def wrapper_workspace(framework: str, nbytes: int, device, current_stream: Optional[cuda.CUstream]):
    """Wrapper-owned scratch whose release follows the consumer on its launch stream.

    JAX allocation readiness does not cover a foreign CUDA consumer. Use a driver
    stream-ordered allocation for that caller layer, paired with a free after launch,
    so overlapping calls have independent lifetimes without plan-owned storage.
    The APIBase execute path still only receives and carves the supplied buffer.
    """
    if framework == "torch" or nbytes <= 0:
        return nullcontext(allocate_wrapper_workspace(framework, nbytes, device, current_stream))
    return _jax_wrapper_workspace(nbytes, device, current_stream)


@contextmanager
def _jax_wrapper_workspace(nbytes: int, device, current_stream: cuda.CUstream):
    from cudnn._device import _ck, ensure_current_context
    from cudnn.frost.buffers import DeviceView

    device_id = int(device.local_hardware_id)
    ensure_current_context(current_stream, device_id)
    ptr = _ck(*cuda.cuMemAllocAsync(nbytes, current_stream))
    try:
        yield DeviceView(int(ptr), (nbytes,), "uint8", device_id)
    finally:
        # Free is enqueued even when validation/launch raises; no host wait or GC
        # finalizer, and no mutable "latest workspace" on the cached plan.
        _ck(*cuda.cuMemFreeAsync(ptr, current_stream))


def validate_workspace_aliases(workspace_ptr, workspace_bytes, **operands):
    """Check the carved byte range, allowing disjoint views of one allocation.

    Pointer-table contents are not read: callers own the non-aliasing and lifetime
    contract for pointed-to allocations, just as they own pointer validity.
    """
    workspace_end = workspace_ptr + workspace_bytes
    for name, tensor in operands.items():
        if tensor is None:
            continue
        if is_torch_tensor(tensor):
            nbytes = tensor.nbytes
            if not nbytes:
                continue
            begin = tensor.data_ptr()
            if tensor.is_contiguous():
                if workspace_ptr < begin + nbytes and begin < workspace_end:
                    raise ValueError(f"workspace must not overlap {name}")
                continue
            itemsize, shape, strides = tensor.element_size(), tensor.shape, tensor.stride()
        elif is_jax_array(tensor):
            # JAX does not accept DLPack's stream=-1 sentinel. Read the same
            # host metadata used by the tensor adapter; never export/sync here.
            if not tensor.size:
                continue
            begin, itemsize = get_data_ptr(tensor), tensor.dtype.itemsize
            shape, strides = tensor.shape, get_strides(tensor)
        else:
            begin, shape, strides, dtype, _ = buffers.probe(tensor)
            if 0 in shape:
                continue
            itemsize = buffers.DTYPE_ITEMSIZE[dtype]
        if strides is None:
            end = begin + math.prod(shape) * itemsize
        else:
            offsets = [(extent - 1) * stride * itemsize for extent, stride in zip(shape, strides)]
            end = begin + sum(max(offset, 0) for offset in offsets) + itemsize
            begin += sum(min(offset, 0) for offset in offsets)
        if workspace_ptr < end and begin < workspace_end:
            raise ValueError(f"workspace must not overlap {name}")


def execute_with_wrapper_workspace(op, framework: str, **kwargs) -> None:
    """``op.execute(**kwargs)`` with the plan's kernel scratch allocated per call on the launch stream.

    The cached plan's own workspace would be shared by overlapping same-signature calls; the
    BF16 implementations take this buffer as their private ``_workspace``. Plans without
    ``_scratch_nbytes`` (or with 0) allocate nothing and get ``_workspace=None``.
    """
    nbytes = getattr(op._implementation, "_scratch_nbytes", 0)
    current_stream = kwargs.get("current_stream")
    launch_stream = current_stream if current_stream is not None or framework == "torch" else default_stream(framework)
    with wrapper_workspace(framework, nbytes, kwargs["a_tensor"].device, launch_stream) as workspace:
        op.execute(_workspace=workspace, **kwargs)


def wrapper_operand_meta(tensor):
    """Everything a wrapper's derivation reads off an operand, and nothing else.

    Deliberately not the object's identity: CPython recycles a freed tensor's address,
    so an id-keyed memo answers for tensors it never saw. Data pointers are excluded --
    they vary per call and nothing derived depends on them; execute() re-checks them.
    """
    if is_torch_tensor(tensor):
        return (tensor.shape, tensor.stride(), tensor.dtype, tensor.device)
    if tensor is None or not hasattr(tensor, "shape"):
        return tensor
    device = get_device(tensor)
    return (get_shape(tensor), get_strides(tensor), tensor.dtype, device.type, device.index)


def operand_device_index(tensor) -> Optional[int]:
    """CUDA ordinal of a torch operand; None for anything else (JAX arrays, None), which keeps the current device."""
    if is_torch_tensor(tensor) and tensor.is_cuda:
        return tensor.device.index
    return None


def operand_device_scope(index: Optional[int]):
    """Make GPU ``index`` current for the block and restore the caller's device after; a no-op for None."""
    return nullcontext() if index is None else device_context(index)


def on_operand_device(method):
    """An API method that runs with its operands' GPU (``self._device_index``, see ``operand_device_index``) current:
    the architecture it reads (Rubin twin or SM100 kernel), its support checks, its compile and its default stream are
    that GPU's, not the caller's current one, whose device is restored on return."""

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with operand_device_scope(getattr(self, "_device_index", None)):
            return method(self, *args, **kwargs)

    return run


def wrapper_on_operand_device(wrapper):
    """A wrapper that runs with its torch ``a_tensor``'s GPU current (see ``on_operand_device``)."""

    @functools.wraps(wrapper)
    def run(*args, **kwargs):
        with operand_device_scope(operand_device_index(args[0] if args else kwargs.get("a_tensor"))):
            return wrapper(*args, **kwargs)

    return run


def row_major_layout(rows, cols, canonical):
    if canonical:
        return (rows, cols), (cols, 1)
    return (rows, cols, 1), (cols, 1, rows * cols)


def block_scaled_sfd_tensors(valid_m, n_out, sf_dtype, sf_vec_size, device, canonical=False):
    """MMA-interleaved (sfd_row, sfd_col) output scale-factor buffers for a (valid_m, n_out) result."""
    import torch

    mma_permute_order = (3, 4, 1, 5, 2, 0)
    mma_shape_row = (1, ceil_div(valid_m, 128), ceil_div(ceil_div(n_out, sf_vec_size), 4), 32, 4, 4)
    mma_shape_col = (1, ceil_div(n_out, 128), ceil_div(ceil_div(valid_m, sf_vec_size), 4), 32, 4, 4)
    sfd_row_tensor = torch.empty(mma_shape_row, dtype=sf_dtype, device=device)
    sfd_col_tensor = torch.empty(mma_shape_col, dtype=sf_dtype, device=device)
    if not canonical:
        sfd_row_tensor = sfd_row_tensor.permute(mma_permute_order)
        sfd_col_tensor = sfd_col_tensor.permute(mma_permute_order)
    return sfd_row_tensor, sfd_col_tensor


def select_grouped_gemm_backend(
    *,
    operation,
    a_dtype,
    b_dtype,
    scale_controls,
    block_scaled_dtype_pairs,
):
    # Compare in canonical (cutlass) dtype space so torch/jax/numpy/str dtypes all
    # resolve; dtypes with no cutlass mapping fall through to the unsupported-pair error.
    import cutlass

    from cudnn.datatypes import _convert_to_cutlass_data_type_or_none

    a_dtype_canonical = _convert_to_cutlass_data_type_or_none(a_dtype)
    b_dtype_canonical = _convert_to_cutlass_data_type_or_none(b_dtype)
    bf16_operands = (a_dtype_canonical is cutlass.BFloat16, b_dtype_canonical is cutlass.BFloat16)
    if any(bf16_operands):
        if not all(bf16_operands):
            raise ValueError(f"{operation}: mixed dtype families: a_dtype={a_dtype}, " f"b_dtype={b_dtype}")
        forbidden = [name for name, value in scale_controls if value is not None]
        if forbidden:
            raise ValueError(f"{operation}: BF16 forbids scale control {forbidden[0]}")
        return GroupedGemmBackend.BF16
    canonical_pairs = {
        (_convert_to_cutlass_data_type_or_none(pair_a), _convert_to_cutlass_data_type_or_none(pair_b)) for pair_a, pair_b in block_scaled_dtype_pairs
    }
    if (a_dtype_canonical, b_dtype_canonical) in canonical_pairs:
        return GroupedGemmBackend.BLOCK_SCALED
    raise ValueError(f"{operation}: unsupported dtype pair a_dtype={a_dtype}, " f"b_dtype={b_dtype}")


def backend_cache_key(backend, *components):
    return (backend.value, *components)


def rubin_single_group_offsets_kwarg(is_rubin_kernel, use_single_group_runtime_offsets):
    """Return the ``use_single_group_runtime_offsets`` kwarg for a kernel constructor.

    All grouped GEMM kernels accepting this helper implement
    ``use_single_group_runtime_offsets``. Keep the helper so the call sites share a
    single constructor-argument policy.
    """
    return {"use_single_group_runtime_offsets": use_single_group_runtime_offsets}


STREAMING_OPTION_NAMES = (
    "streaming_signal_capacity",
    "streaming_output_notify",
    "device_layout",
    "use_pdl",
    "launch_pdl_dependents_at_entry",
    "compact_sfa_sf_warp",
    "producer_is_pdl_primary",
)


def streaming_kernel_options(**options) -> dict:
    """The streaming options that are set, as kernel keyword arguments: unset ones (None, False) are not passed, so
    with the defaults the kernel and its generated code are those of a call without the options."""
    unknown = set(options) - set(STREAMING_OPTION_NAMES)
    assert not unknown, f"unknown streaming options {sorted(unknown)}"
    return {name: value for name, value in options.items() if value is not None and value is not False}


def streaming_needs_static_shapes(options: dict) -> bool:
    """The options that check N or K at build time (the signal capacity's tile count, the N_CHUNK capacity, the compact
    SFA row loads) compile without dynamic M/N/K/L shapes."""
    return any(options.get(name) for name in ("streaming_signal_capacity", "streaming_output_notify", "compact_sfa_sf_warp"))


def reject_streaming_options(options: dict, where: str) -> None:
    """``NotImplementedError`` when any streaming option is set on a path that does not take them (``where``)."""
    if options:
        raise NotImplementedError(f"{', '.join(sorted(options))}: the streaming options are not supported {where}")


#: The streaming options each SM107 (Rubin) twin takes through its wrapper: the input signal on the block-scaled GLU and
#: dGLU, N_CHUNK output notify on the quant GEMM (the kernels check the rest: compact SFA rows are MXFP8 or NVFP4 on the
#: GLU, MXFP8 on the dGLU; dense weights; the cluster shape).
RUBIN_STREAMING_OPTION_NAMES = {
    "glu": ("streaming_signal_capacity", "device_layout", "use_pdl", "launch_pdl_dependents_at_entry", "compact_sfa_sf_warp", "producer_is_pdl_primary"),
    "dglu": ("streaming_signal_capacity", "use_pdl", "launch_pdl_dependents_at_entry", "compact_sfa_sf_warp", "producer_is_pdl_primary"),
    "quant": ("streaming_output_notify", "use_pdl", "launch_pdl_dependents_at_entry"),
}


def reject_rubin_streaming_options(options: dict, kind: str) -> None:
    """``NotImplementedError`` naming each streaming option set in ``options`` that the SM107 (Rubin) twin of ``kind``
    ("glu", "dglu" or "quant") does not take."""
    reject_streaming_options({name: value for name, value in options.items() if name not in RUBIN_STREAMING_OPTION_NAMES[kind]}, "on Rubin (SM107)")
