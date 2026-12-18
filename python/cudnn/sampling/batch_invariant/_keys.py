# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/sampling.py (get_seed_and_offset, _to_tensor_scalar_tuple,
# _validate_and_convert_seed_offset), flashinfer/utils.py (get_default_generators) and the reservation sizes of
# flashinfer/batch_invariant/sampling/draw_api.py and draw_support_api.py (e9d1911de3dc).

"""The ``(seed, offset)`` keys of the batch-invariant draws.

* :func:`get_seed_and_offset` reserves a four-aligned range of ``increment`` offsets from a ``torch.Generator`` (the
  device's default CUDA generator when none is given) and returns the generator's seed (as a signed 64-bit value) and the
  range's first offset, leaving the generator at the next unused offset. A draw of one output row called without both
  ``seed`` and ``offset`` is keyed by this pair; with more rows such a call is refused before the generator advances.
* :func:`_validate_and_convert_seed_offset` checks a ``(seed, offset)`` pair: both tensors or both scalars; a tensor on
  the call's device, int64 or uint64, 1-D, with one value or one value per output row; a scalar an int in
  ``[-2^63, 2^64)`` (an int64 value, or a uint64 value by its bits).
* The reservation sizes: :func:`draw_increment` per call of the plain draws and :data:`INCREMENT_PER_ROW` per output row
  of the truncated draws -- the sizes FlashInfer's samplers reserve, so a generator advances alike under either library.

Only ``(seed, offset)`` and the draw index enter the stream (:mod:`.stream`), so a reserved pair passed back explicitly
draws the same tokens. Light imports only: torch is imported on first call.
"""

from __future__ import annotations

import functools
import numbers
from threading import Lock
from typing import TYPE_CHECKING, Optional, Tuple, Union

if TYPE_CHECKING:
    import torch

#: The truncated draws' reservation per output row (the ``increment`` of :func:`get_seed_and_offset`): 32 for the
#: filters FlashInfer serves with rejection samplers (top-k, top-p, top-k + top-p), one for min-p.
INCREMENT_PER_ROW = {"top_k": 32, "top_p": 32, "min_p": 1, "top_k_top_p": 32}

_rng_state_lock = Lock()


def draw_increment(M: int, N: int, from_logits: bool) -> int:
    """The plain draws' reservation per call (the ``increment`` of :func:`get_seed_and_offset`): ``M`` for ``M`` rows of
    probabilities, ``M * N`` for ``M`` rows of ``N`` logits."""
    return M * N if from_logits else M


@functools.cache
def get_default_generators(device: torch.device):
    import torch

    torch.cuda.init()
    return torch.cuda.default_generators[device.index]


def get_seed_and_offset(
    increment: int,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
) -> Tuple[int, int]:
    """Reserve a four-aligned RNG range and return its seed and starting offset.

    Reservations through this helper are serialized across host threads. The
    lock does not coordinate with PyTorch RNG operations or other mutations of
    the same generator; callers must serialize such mixed use, including when
    using the default generator.
    """
    import torch

    if generator is None:
        generator = get_default_generators(device)
    # Serialize the reservations: the generator accessors alone do not
    # make the read-modify-write atomic. A shared lock avoids retaining
    # caller-owned generators in a per-generator lock cache.
    with _rng_state_lock:
        # Scalar access avoids allocating and unpacking CPU state tensors, but
        # PyTorch disallows get_offset/set_offset during CUDA graph capture.
        if not torch.cuda.is_current_stream_capturing():
            offset = generator.get_offset()
            next_offset = offset + (increment + 3) // 4 * 4
            # Keep the state-tensor path's signed-offset/overflow behavior at
            # the int64 boundaries, including leaving state intact on overflow.
            if offset < 1 << 63 and 0 <= next_offset < 1 << 63:
                seed = generator.initial_seed()
                # Match the state tensor's signed int64 representation.
                if seed >= 1 << 63:
                    seed -= 1 << 64
                generator.set_offset(next_offset)
                return seed, offset
        state = generator.get_state()
        seed, offset = map(int, state.view(torch.int64))
        # Reserve this call's range, leaving the generator at the next unused offset.
        next_offset = offset + (increment + 3) // 4 * 4
        generator.set_state(torch.tensor([seed, next_offset], dtype=torch.int64, device=torch.device("cpu")).view(torch.uint8))
    return seed, offset


def _to_tensor_scalar_tuple(x):
    import torch

    if isinstance(x, torch.Tensor):
        return (x, 0)
    else:
        return (None, x)


def _validate_and_convert_seed_offset(
    seed: Union[int, torch.Tensor],
    offset: Union[int, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> Tuple[Optional[torch.Tensor], int, Optional[torch.Tensor], int]:
    """Validate and convert seed/offset to tensor/scalar tuples for sampling kernels.

    Parameters
    ----------
    seed : Union[int, torch.Tensor]
        Seed value or tensor.
    offset : Union[int, torch.Tensor]
        Offset value or tensor.
    device : torch.device
        Expected device for tensor inputs.
    batch_size : int
        Expected batch size for tensor length validation.

    Returns
    -------
    Tuple[Optional[torch.Tensor], int, Optional[torch.Tensor], int]
        (maybe_seed_arr, seed_val, maybe_offset_arr, offset_val)

    Raises
    ------
    ValueError
        If seed and offset are not both tensors or both scalars, if a scalar is
        not an int in [-2^63, 2^64), or if tensor properties (device, dtype,
        ndim, size) are invalid.
    """
    import torch

    # Validate tensor/scalar consistency
    if isinstance(seed, torch.Tensor) != isinstance(offset, torch.Tensor):
        raise ValueError("seed and offset must both be tensors or both be scalars")
    # A scalar key is an int of the key's 64 bits: int() would take "5", 5.9 or True, and a wider int would wrap
    for name, v in (("seed", seed), ("offset", offset)):
        if isinstance(v, torch.Tensor) or (type(v) is int and -(1 << 63) <= v < 1 << 64):  # the common forms, at once
            continue
        if isinstance(v, bool) or not isinstance(v, numbers.Integral) or not -(1 << 63) <= int(v) < 1 << 64:
            raise ValueError(f"{name} must be an int in [-2^63, 2^64) (an int64, or a uint64 by its bits) or a tensor; got {v!r}")

    # Convert to tensor/scalar tuple
    maybe_seed_arr, seed_val = _to_tensor_scalar_tuple(seed)
    maybe_offset_arr, offset_val = _to_tensor_scalar_tuple(offset)

    # Validate tensor properties
    if maybe_seed_arr is not None:
        if maybe_seed_arr.device != device:
            raise ValueError(f"seed tensor must be on {device}")
        if maybe_seed_arr.dtype not in [torch.int64, torch.uint64]:
            raise ValueError("seed tensor must be int64/uint64")
        if maybe_seed_arr.ndim != 1:
            raise ValueError("seed tensor must be 1D")
        if maybe_seed_arr.size(0) not in [1, batch_size]:
            raise ValueError(f"seed tensor length must be 1 or {batch_size}")
    if maybe_offset_arr is not None:
        if maybe_offset_arr.device != device:
            raise ValueError(f"offset tensor must be on {device}")
        if maybe_offset_arr.dtype not in [torch.int64, torch.uint64]:
            raise ValueError("offset tensor must be int64/uint64")
        if maybe_offset_arr.ndim != 1:
            raise ValueError("offset tensor must be 1D")
        if maybe_offset_arr.size(0) not in [1, batch_size]:
            raise ValueError(f"offset tensor length must be 1 or {batch_size}")

    return maybe_seed_arr, seed_val, maybe_offset_arr, offset_val
