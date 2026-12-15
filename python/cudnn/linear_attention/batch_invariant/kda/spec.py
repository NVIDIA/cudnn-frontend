# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/kda/spec.py (2cc98cb7b).

"""Specification of the batch-invariant KDA class ``kda.bf16.c16``.

The class's term is the SM100 / SM103 / SM107 chunked KDA prefill (BT = 16
CuTe-DSL ``engine`` route, fused Q / K L2-norm with ``eps = 1e-6``, in-kernel
bounded sigmoid gate ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``,
in-kernel beta sigmoid, FP32 boundary state): a sequence's output rows and its
state at every multiple of 16 tokens are functions of the sequence's own inputs
and its initial state alone.

Decode computes row ``p`` of that prefill from the boundary state at
``16 * (p // 16)`` and the cached open-chunk intermediates since that boundary
(:mod:`.step_kernel`), so decode row ``p`` matches prefill row ``p`` bit for bit
regardless of batch composition or slot index. Multi-token speculative verify
(:mod:`.settle_kernel`) records what a span of up to 16 tokens overwrites and
settles accepted prefixes back to the exact state that single decode steps leave.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import List, Tuple

CLASS = "kda.bf16.c16"
#: The kernel's chunk size: boundary states commit at multiples of 16 tokens.
CHUNK = 16
HEAD_DIM = 128
#: The class pins the persistent single-CTA-per-(sequence, head) engine route.
ROUTE = "engine"
#: Supported GPU compute capabilities: SM100, SM103, and SM107.
KDA_ARCHS = ((10, 0), (10, 3), (10, 7))
#: Source files that define the numerical term, relative to ``python/cudnn``.
TERM_SOURCES = (
    "linear_attention/batch_invariant/kda/prefill_bt16.py",
    "linear_attention/batch_invariant/kda/step_kernel.py",
    "linear_attention/batch_invariant/kda/cute_ext.py",
    "linear_attention/batch_invariant/kda/ptx.py",
    "quantize/batch_invariant/fp_interface/cute.py",
)
#: Leading FP32 elements per (slot, head) compared by the decode step to detect caller state replacement.
STAMP = 8
#: ``log2(e)`` matching the prefill kernel's gate scale ``lower_bound * log2(e)``.
GATE_LOG2_E = 1.4426950408889634
#: BF16 elements held by one stage of the prefill kernel's 2D TMA beta transport.
BETA_STAGE_ELEMS = 256


def heads_supported(heads: int) -> bool:
    """Return whether the pinned prefill route carries ``heads`` heads.

    Multiples of 8 use 8-head TMA boxes; other head counts use pair-packed rows
    that must fit one 256-BF16 stage (1 to 10, and 12).
    """
    if heads < 1:
        return False
    if heads % 8 == 0:
        return True
    return heads * (CHUNK + 8 // (heads & -heads)) <= BETA_STAGE_ELEMS


def boundary(p: int) -> int:
    """Chunk boundary at or before token position ``p``."""
    return CHUNK * (p // CHUNK)


def history_len(p: int) -> int:
    """Number of cached open-chunk rows preceding position ``p``."""
    return p % CHUNK


def commits(count: int) -> bool:
    """Whether appending one row to a slot holding ``count`` open rows commits the next boundary state."""
    return count + 1 == CHUNK


def next_count(count: int) -> int:
    """Open-row count after appending one row to ``count`` open rows."""
    return (count + 1) % CHUNK


def prefill_split(length: int) -> Tuple[int, int]:
    """Split a prefill of ``length`` tokens into ``(boundary, tail)``."""
    return boundary(length), history_len(length)


def append_split(count: int, n: int) -> Tuple[int, int, int]:
    """Split ``n`` appended tokens starting from ``count`` open rows into ``(head, whole, tail)``."""
    head = min(n, (CHUNK - count) % CHUNK)
    whole = boundary(n - head)
    return head, whole, n - head - whole


def verify_split(count: int, n: int) -> Tuple[int, int]:
    """Return ``(count_after, saved)`` for a verify of ``n`` rows starting from ``count`` open rows."""
    over = count + n - CHUNK
    return (count + n) % CHUNK, (-1 if over < 0 else min(over, count))


def accepted_count(count: int, kept: int) -> int:
    """Open-row count of a slot that held ``count`` before a verify and keeps ``kept`` rows."""
    return (count + kept) % CHUNK


def accepted_commits(count: int, kept: int) -> int:
    """Number of chunk boundaries crossed by ``kept`` accepted rows starting from ``count`` open rows."""
    return (count + kept) // CHUNK


def _cudnn_dir() -> Path:
    return Path(__file__).resolve().parents[3]


def source_digest() -> str:
    """SHA-256 digest of the kernel sources that define the numerical term."""
    root = _cudnn_dir()
    h = hashlib.sha256()
    for rel in TERM_SOURCES:
        h.update(rel.encode())
        h.update((root / rel).read_bytes())
    return h.hexdigest()


def _dsl_version() -> str:
    from importlib import metadata

    try:
        return metadata.version("nvidia-cutlass-dsl")
    except metadata.PackageNotFoundError:
        return "none"


@functools.lru_cache(maxsize=None)
def spec_fingerprint() -> str:
    """Identifier of the ``kda.bf16.c16`` term including source digest and CuTe-DSL version."""
    parts = [
        f"class={CLASS}",
        f"chunk={CHUNK}",
        f"head_dim={HEAD_DIM}",
        f"route={ROUTE}",
        "io=bf16",
        "state=f32",
        "gate=lower_bound*sigmoid(exp(A_log)*(g+dt_bias))",
        "norm=qk_l2",
        "beta=sigmoid",
        f"cute_dsl={_dsl_version()}",
        f"sources={source_digest()}",
    ]
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return f"kda-bf16-c16-engine-{digest}"


def verify_cases(pairs: List[Tuple[int, int]]) -> List[Tuple[int, int, int, int]]:
    """Return ``(count, n, count_after, saved + 1)`` tuples pinned by the Lean cases."""
    return [(c, n, verify_split(c, n)[0], verify_split(c, n)[1] + 1) for c, n in pairs]


def replay_cases(positions: List[int]) -> List[Tuple[int, int, int, bool]]:
    """Return ``(position, boundary, history_len, commits)`` tuples pinned by the Lean cases."""
    return [(p, boundary(p), history_len(p), commits(history_len(p))) for p in positions]
