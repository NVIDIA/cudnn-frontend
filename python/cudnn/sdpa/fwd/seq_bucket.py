# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sequence-length bucketing for the dense ``cudnn::sdpa_fwd`` / ``sdpa_bwd`` torch ops.

A cuDNN plan is specialised to its exact ``(S_q, S_kv)``, so a workload whose lengths change every step rebuilds
a plan per length. Once a shape class has been seen with more than ``_CHURN_THRESHOLD`` distinct length pairs, the
ops round both lengths up a geometric ladder (``_STEPS_PER_OCTAVE`` rungs per doubling), run the bucket's plan on
zero-padded operands and hand back the unpadded rows. A length pair that keeps recurring (more than
``_RECURRENCE`` calls) is promoted back to its own exact plan, so a workload that revisits a modest set of lengths
does not pay the padding on every step.

Exactness:
- Top-left causal (no right window) with ``S_q <= S_kv``: a real row never reads a padded key, and padded rows carry zero ``dO`` / ``O``
  / ``LSE`` in the backward, so forward and backward are bit-for-bit the exact-shape math on the real rows.
- Any other forward (non-causal, bottom-right, right window, ``S_q > S_kv``): the padded forward passes per-batch ``seq_len_q`` /
  ``seq_len_kv`` of the real lengths. The dense backward has no length operands, so it keeps its exact shape.
- Only dense BHSD with ``S_q`` and ``S_kv`` >= ``_MIN_BUCKETED`` and equal K / V lengths. THD, paged, decode shapes,
  ``bias`` / ``kv_mask`` operands, ``batch_invariant`` forwards and ``is_deterministic`` / sink backwards always run
  the exact shape: the decision depends on call history, so it must not touch calls that promise reproducibility.

``CUDNN_FRONTEND_SDPA_SEQ_BUCKET=0`` disables the whole mechanism (read at each call).
"""

import os
import threading
from typing import Dict, Optional, Tuple

import torch

SEQ_BUCKET_ENV = "CUDNN_FRONTEND_SDPA_SEQ_BUCKET"
_STEPS_PER_OCTAVE = 8
_MIN_STEP = 64
_MIN_BUCKETED = 64
_CHURN_THRESHOLD = 4
_RECURRENCE = 2
_MAX_CLASSES = 256
_MAX_LENGTHS = 4096

_seen: Dict[tuple, Dict[Tuple[int, int], int]] = {}
_seen_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get(SEQ_BUCKET_ENV, "1") != "0"


def bucket(s: int) -> int:
    """Smallest rung of the geometric ladder that holds ``s`` (rungs are multiples of ``2**floor(log2 s) / 8``)."""
    step = max(_MIN_STEP, 1 << max(s.bit_length() - 1 - (_STEPS_PER_OCTAVE.bit_length() - 1), 0))
    return -(-s // step) * step


def is_exact(is_causal: bool, causal_bottom_right: bool, window_right: int, s_q: int, s_kv: int) -> bool:
    """True when padding the tail changes no real row (no length operands needed).

    Top-left causal only, and only while no real row can see a padded key: that needs ``S_q <= S_kv`` (row ``i`` reads
    keys ``0..i``, all real).
    """
    return is_causal and not causal_bottom_right and window_right <= 0 and s_q <= s_kv


def churning(class_key: tuple, lengths: Tuple[int, int]) -> bool:
    """Record ``lengths`` under ``class_key``; True when this call should run at the bucket.

    That is: the class has outgrown ``_CHURN_THRESHOLD`` length pairs and this pair has not yet recurred
    more than ``_RECURRENCE`` times.
    """
    with _seen_lock:
        seen = _seen.get(class_key)
        if seen is None:
            if len(_seen) >= _MAX_CLASSES:
                _seen.pop(next(iter(_seen)), None)
            seen = _seen.setdefault(class_key, {})
        count = seen[lengths] = seen.get(lengths, 0) + 1
        if len(seen) > _MAX_LENGTHS:
            seen.pop(next(iter(seen)), None)
        return len(seen) > _CHURN_THRESHOLD and count <= _RECURRENCE


def _like_strides(shape, like: torch.Tensor):
    stride, acc = [0] * len(shape), 1
    for dim in sorted(range(len(shape)), key=lambda d: like.stride()[d]):
        stride[dim] = acc
        acc *= shape[dim]
    return tuple(stride)


def pad_seq(t: torch.Tensor, s_to: int) -> torch.Tensor:
    """Zero-pad dim 2 of a BHSD tensor to ``s_to``, keeping ``t``'s dim permutation (so the plan sees the same layout)."""
    s = t.shape[2]
    if s == s_to:
        return t
    shape = list(t.shape)
    shape[2] = s_to
    stride = _like_strides(shape, t) if 0 not in t.stride() else None
    out = torch.empty_strided(shape, stride, dtype=t.dtype, device=t.device) if stride else torch.empty(shape, dtype=t.dtype, device=t.device)
    out[:, :, :s].copy_(t)
    out[:, :, s:].zero_()
    return out


def unpad_seq(padded: torch.Tensor, s: int, like: torch.Tensor, shape=None) -> torch.Tensor:
    """Copy the first ``s`` rows of ``padded`` into a fresh tensor laid out like ``like`` (the op's fake-kernel contract)."""
    shape = tuple(shape) if shape is not None else tuple(padded.shape[:2]) + (s,) + tuple(padded.shape[3:])
    stride = _like_strides(shape, like) if 0 not in like.stride() else None
    out = (
        torch.empty_strided(shape, stride, dtype=padded.dtype, device=padded.device) if stride else torch.empty(shape, dtype=padded.dtype, device=padded.device)
    )
    out.copy_(padded[:, :, :s])
    return out


def eligible(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, args: dict, absent: tuple, false: tuple) -> bool:
    """Dense BHSD call that bucketing may touch: every ``absent`` operand is None, every ``false`` flag is off,
    and K / V agree on the length (padding both to one rung would hide a mismatch the exact path rejects)."""
    return (
        enabled()
        and q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and k.shape[2] == v.shape[2]
        and all(args[n] is None for n in absent)
        and not any(args[n] for n in false)
    )


def length_operands(batch: int, s_q: int, s_kv: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.full((batch,), s_q, dtype=torch.int32, device=device),
        torch.full((batch,), s_kv, dtype=torch.int32, device=device),
    )


def plan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, flags: tuple, kind: str) -> Optional[Tuple[int, int]]:
    """Bucket ``(S_q, S_kv)`` for a dense call, or None to run at the exact shape."""
    s_q, s_kv = q.shape[2], k.shape[2]
    if min(s_q, s_kv) < _MIN_BUCKETED:
        return None
    class_key = (kind, q.dtype, q.device, tuple(q.shape[:2]), tuple(k.shape[1:2]), tuple(v.shape[1:2]), q.shape[3], v.shape[3]) + tuple(flags)
    if not churning(class_key, (s_q, s_kv)):
        return None
    b_q, b_kv = bucket(s_q), bucket(s_kv)
    return None if (b_q, b_kv) == (s_q, s_kv) else (b_q, b_kv)
