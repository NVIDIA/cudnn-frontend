# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-facing causal-convolution decode update implementation."""

from typing import Optional

import torch
from torch import Tensor


def _normalize_activation(activation: Optional[str]) -> str:
    if activation is None or activation == "identity":
        return "identity"
    if activation in ("silu", "swish"):
        return "silu"
    raise ValueError("activation must be None, 'identity', 'silu', or 'swish', " f"got {activation!r}")


def _validate_x_stride(x: Tensor) -> None:
    """Validate the native 16-bit ``[N, D]`` row-strided input contract.

    Compact rows retain the legacy behavior for every channel count.  Padded
    rows require an eight-element-aligned leading dimension so every row
    begins at a 16-byte boundary.
    """

    n_channels = x.shape[1]
    row_stride, channel_stride = x.stride()
    if channel_stride != 1:
        raise ValueError(f"x must have row-major strides (ld, 1), got {tuple(x.stride())}")
    if row_stride < n_channels:
        raise ValueError(f"x row stride ld must be at least D={n_channels}, got ld={row_stride}")
    if row_stride > n_channels and row_stride % 8 != 0:
        raise ValueError("padded x rows must start at 16-byte-aligned addresses " f"(ld % 8 == 0), got D={n_channels}, ld={row_stride}")


def _is_supported_state_stride(n_slots: int, n_channels: int, state_len: int, stride: tuple) -> bool:
    """Admit compact or L=3 channel-last slots at any non-overlapping slot stride.

    The L=4 kernel moves each channel's state with one 8-byte vector access,
    so its slot stride must keep every slot 8-byte aligned.
    """

    slot_stride, channel_stride, token_stride = stride
    if (channel_stride, token_stride) == (state_len, 1):
        pass
    elif state_len == 3 and (channel_stride, token_stride) == (1, n_channels):
        pass
    else:
        return False
    if n_slots == 1:
        return True
    if slot_stride < n_channels * state_len:
        return False
    return state_len != 4 or slot_stride % 4 == 0


def _has_supported_conv_state_layout(conv_state: Tensor) -> bool:
    """Recognize the slot layouts consumed by the native family.

    Each slot is compact ``[D, L]``, or for ``L=3`` the zero-copy ``[3, D]``
    transpose that full-sequence prefill returns.  The slot stride may exceed
    ``D * L`` so a slot can live inside a larger paged cache block.
    """

    if conv_state.is_contiguous():
        return True
    if conv_state.ndim != 3:
        return False
    n_slots, n_channels, state_len = conv_state.shape
    return _is_supported_state_stride(n_slots, n_channels, state_len, tuple(conv_state.stride()))


def _validate_semantic_contract(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    cache_seqlens: Optional[Tensor],
    conv_state_indices: Optional[Tensor],
    null_slot_index: Optional[int] = None,
) -> None:
    if x.ndim != 2:
        raise ValueError(f"x must have shape [N, D], got {tuple(x.shape)}")
    if conv_state.ndim != 3:
        raise ValueError(f"conv_state must have shape [S, D, L], got {tuple(conv_state.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must have shape [D, W], got {tuple(weight.shape)}")

    n_rows, n_channels = x.shape
    n_slots = conv_state.shape[0]
    if n_rows <= 0:
        raise ValueError(f"x row count N must be positive, got N={n_rows}")
    if n_channels <= 0:
        raise ValueError(f"x channel count D must be positive, got D={n_channels}")
    if n_slots <= 0:
        raise ValueError(f"conv_state slot count S must be positive, got S={n_slots}")
    width = weight.shape[1]
    state_len = conv_state.shape[2]
    if width < 1:
        raise ValueError(f"weight width W must be positive, got W={width}")
    if weight.shape[0] != n_channels:
        raise ValueError(f"weight must have shape [D, W] with D={n_channels}, got {tuple(weight.shape)}")
    if conv_state.shape[1] != n_channels:
        raise ValueError(f"conv_state must have shape [S, D, L] with D={n_channels}, got {tuple(conv_state.shape)}")
    if state_len < width - 1:
        raise ValueError(f"conv_state length L must satisfy L >= W - 1, got L={state_len}, W={width}")
    if bias is not None and tuple(bias.shape) != (n_channels,):
        raise ValueError(f"bias must have shape {(n_channels,)}, got {tuple(bias.shape)}")
    if conv_state_indices is None:
        if n_slots < n_rows:
            raise ValueError(f"conv_state needs at least N slots when conv_state_indices is omitted, got S={n_slots}, N={n_rows}")
    elif tuple(conv_state_indices.shape) != (n_rows,):
        raise ValueError(f"conv_state_indices must have shape {(n_rows,)}, got {tuple(conv_state_indices.shape)}")
    if cache_seqlens is not None and tuple(cache_seqlens.shape) != (n_rows,):
        raise ValueError(f"cache_seqlens must have shape {(n_rows,)}, got {tuple(cache_seqlens.shape)}")
    if null_slot_index is not None:
        if isinstance(null_slot_index, bool) or not isinstance(null_slot_index, int):
            raise TypeError(f"null_slot_index must be an int or None, got {type(null_slot_index).__name__}")
        if conv_state_indices is None:
            raise ValueError("null_slot_index requires conv_state_indices")
        if not -1 <= null_slot_index < n_slots:
            raise ValueError(f"null_slot_index must be -1 or in [0, S={n_slots}), got {null_slot_index}")

    dtype = x.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x must have dtype torch.float16 or torch.bfloat16, got {dtype}")
    tensors = (("x", x), ("conv_state", conv_state), ("weight", weight), ("bias", bias))
    for name, tensor in tensors:
        if tensor is None:
            continue
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
        if name == "x":
            _validate_x_stride(tensor)
        elif name == "conv_state":
            if not _has_supported_conv_state_layout(tensor):
                raise ValueError(
                    "conv_state slots must be compact [D, L], or for L=3 a [3, D]-backed "
                    "transpose, with slot stride P >= D * L (P % 4 == 0 for L=4); "
                    f"got shape {tuple(tensor.shape)}, strides {tuple(tensor.stride())}"
                )
        elif not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on {x.device}, got {tensor.device}")
    for name, tensor in (
        ("cache_seqlens", cache_seqlens),
        ("conv_state_indices", conv_state_indices),
    ):
        if tensor is None:
            continue
        if tensor.dtype != torch.int32:
            raise TypeError(f"{name} must have dtype torch.int32, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on {x.device}, got {tensor.device}")


def _require_native_subset(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    cache_seqlens: Optional[Tensor],
) -> None:
    """Decline semantic configurations the current native kernel cannot run."""

    width = weight.shape[1]
    state_len = conv_state.shape[2]
    if width != 4 or state_len not in (3, 4) or cache_seqlens is not None:
        circular = "present" if cache_seqlens is not None else "omitted"
        raise NotImplementedError(
            "the current native causal_conv1d_update kernel supports only one-token "
            "x[N, D], weight[D, 4], conv_state[S, D, L] with L in {3, 4}, "
            "and cache_seqlens=None; "
            f"got x{tuple(x.shape)}, weight{tuple(weight.shape)}, "
            f"conv_state{tuple(conv_state.shape)}, cache_seqlens={circular}"
        )


def _validated_native_update(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    activation: str,
    cache_seqlens: Optional[Tensor],
    conv_state_indices: Optional[Tensor],
    null_slot_index: Optional[int] = None,
) -> Tensor:
    """Validate the semantic contract and enter the prepared native route."""

    _validate_semantic_contract(x, conv_state, weight, bias, cache_seqlens, conv_state_indices, null_slot_index)
    _require_native_subset(x, conv_state, weight, cache_seqlens)

    from cudnn.frost.buffers import cutedsl_requirement_error

    # The kernel module imports cutlass.experimental (DSL >= 4.7); decline by
    # version here instead of surfacing a ModuleNotFoundError from inside it.
    too_old = cutedsl_requirement_error("causal_conv1d_update")
    if too_old is not None:
        raise NotImplementedError(too_old)

    from cudnn.causal_conv1d_update_sm100 import _causal_conv1d_update

    return _causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias,
        activation,
        conv_state_indices=conv_state_indices,
        null_slot_index=null_slot_index,
    )


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and compiler.is_compiling():
        return True
    dynamo = getattr(torch, "_dynamo", None)
    return bool(dynamo is not None and dynamo.is_compiling())


def _can_use_eager_native_fast_path(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    cache_seqlens: Optional[Tensor],
    conv_state_indices: Optional[Tensor],
) -> bool:
    """Keep dispatch-aware tensors on the custom op while avoiding it in plain eager mode."""

    if _is_compiling() or not x.is_cuda or cache_seqlens is not None:
        return False
    dispatch_stack_length = getattr(torch._C, "_len_torch_dispatch_stack", None)
    torch_function_mode_enabled = getattr(torch._C, "_is_torch_function_mode_enabled", None)
    if dispatch_stack_length is None or dispatch_stack_length() != 0:
        return False
    if torch_function_mode_enabled is None or torch_function_mode_enabled():
        return False
    if type(x) is not torch.Tensor or type(conv_state) is not torch.Tensor:
        return False
    if type(weight) is not torch.Tensor:
        return False
    if bias is not None and type(bias) is not torch.Tensor:
        return False
    return conv_state_indices is None or type(conv_state_indices) is torch.Tensor


@torch.library.custom_op(
    "cudnn::_causal_conv1d_update",
    mutates_args=("conv_state",),
    device_types="cuda",
)
def _causal_conv1d_update_primitive(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    activation: str,
    cache_seqlens: Optional[Tensor],
    conv_state_indices: Optional[Tensor],
    null_slot_index: Optional[int] = None,
) -> Tensor:
    activation = _normalize_activation(activation)
    return _validated_native_update(
        x,
        conv_state,
        weight,
        bias,
        activation,
        cache_seqlens,
        conv_state_indices,
        null_slot_index,
    )


@torch.library.register_fake("cudnn::_causal_conv1d_update")
def _causal_conv1d_update_fake(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    activation: str,
    cache_seqlens: Optional[Tensor],
    conv_state_indices: Optional[Tensor],
    null_slot_index: Optional[int] = None,
) -> Tensor:
    _normalize_activation(activation)
    _validate_semantic_contract(x, conv_state, weight, bias, cache_seqlens, conv_state_indices, null_slot_index)
    _require_native_subset(x, conv_state, weight, cache_seqlens)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def causal_conv1d_update(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    activation: Optional[str] = None,
    *,
    cache_seqlens: Optional[Tensor] = None,
    conv_state_indices: Optional[Tensor] = None,
    null_slot_index: Optional[int] = None,
) -> Tensor:
    r"""Advance a mutable causal-convolution state for one decode step.

    ``conv_state`` is mutated in place. The returned Tensor is newly allocated
    and has the same shape and dtype as ``x``. ``activation=None`` and
    ``"identity"`` select the identity epilogue; ``"silu"`` and ``"swish"``
    select the same compile-time SiLU specialization.

    Args:
        x: CUDA FP16 or BF16 tensor with shape ``[N, D]`` and strides ``(ld, 1)``.
            Compact ``ld == D`` is supported for every ``D``. Padded
            ``ld > D`` must be divisible by eight so each row starts at a
            16-byte-aligned address.
        conv_state: CUDA tensor with shape ``[S, D, L]`` and the same dtype as ``x``, where
            ``L >= W - 1``. Each slot is compact ``[D, L]``; for ``L=3``, the
            channel-last view returned by :func:`cudnn.ops.causal_conv1d` is
            also accepted directly. The slot stride may exceed ``D * L``, so a
            view into a larger paged cache block is accepted (for ``L=4`` the
            slot stride must be a multiple of four elements).
        weight: Contiguous CUDA tensor with shape ``[D, W]`` and the same dtype as ``x``.
        bias: Optional contiguous CUDA tensor with shape ``[D]`` and the same dtype as ``x``.
        activation: ``None``, ``"identity"``, ``"silu"``, or ``"swish"``.
        cache_seqlens: Reserved compatibility keyword. The current
            implementation accepts only ``None``.
        conv_state_indices: Optional contiguous CUDA int32 tensor with shape
            ``[N]`` selecting state slots. ``-1`` marks a padding row: its
            output is zero and no state is read or written. Other slots must
            be unique and in ``[0, S)``; a violation traps the launch.
        null_slot_index: Optional slot in ``[0, S)`` that ``conv_state_indices``
            uses as a padding marker in addition to ``-1`` (vLLM's
            ``null_block_id``). Rows that name it behave like ``-1`` rows and
            may repeat. Requires ``conv_state_indices``.

    Returns:
        A contiguous CUDA Tensor with shape ``[N, D]`` and the same dtype as ``x``.
    """

    for name, tensor in (("x", x), ("conv_state", conv_state), ("weight", weight)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"bias must be a torch.Tensor or None, got {type(bias).__name__}")
    if cache_seqlens is not None and not isinstance(cache_seqlens, torch.Tensor):
        raise TypeError(f"cache_seqlens must be a torch.Tensor or None, got {type(cache_seqlens).__name__}")
    if conv_state_indices is not None and not isinstance(conv_state_indices, torch.Tensor):
        raise TypeError("conv_state_indices must be a torch.Tensor or None, " f"got {type(conv_state_indices).__name__}")
    if not x.is_cuda and x.device.type != "meta":
        raise ValueError(f"x must be a CUDA tensor, got {x.device}")

    normalized_activation = _normalize_activation(activation)
    grad_tensors = (x, conv_state, weight, bias)
    if torch.is_grad_enabled() and any(tensor is not None and tensor.requires_grad for tensor in grad_tensors):
        raise RuntimeError("causal_conv1d_update is inference-only; call it under torch.no_grad()")

    if _can_use_eager_native_fast_path(x, conv_state, weight, bias, cache_seqlens, conv_state_indices):
        return _validated_native_update(
            x,
            conv_state,
            weight,
            bias,
            normalized_activation,
            cache_seqlens,
            conv_state_indices,
            null_slot_index,
        )

    return torch.ops.cudnn._causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias,
        normalized_activation,
        cache_seqlens,
        conv_state_indices,
        null_slot_index,
    )


__all__ = ["causal_conv1d_update"]
