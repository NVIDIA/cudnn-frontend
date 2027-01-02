# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python policy constants and workspace formulas for IndexerBackward.

Kept free of CuTe DSL / framework imports so declaration and preflight checks
(Rule 7) can run before any kernel module is imported.
"""

from __future__ import annotations

from numbers import Integral

SUPPORTED_DK_PLANES = (96, 128, 148)
DEFAULT_DK_PLANES = SUPPORTED_DK_PLANES[0]
# Backward-compatible aliases for downstream tests and internal callers that
# inspect the default policy.
NUM_DK_PRODUCER_CTAS = DEFAULT_DK_PLANES
NUM_DK_PLANES = DEFAULT_DK_PLANES
# SM100, SM103 and SM107 (Rubin); SM107 also needs a DSL with the sm_107a target,
# which IndexerBackward.check_support verifies (Rule 7).
INDEXER_BACKWARD_SM100_CAPABILITIES = ((10, 0), (10, 3), (10, 7))

_WS_ALIGN_BYTES = 128
_FP32_ITEMSIZE = 4


def _ws_align(nbytes: int) -> int:
    return -(-int(nbytes) // _WS_ALIGN_BYTES) * _WS_ALIGN_BYTES


def validate_deterministic_dk_planes(num_planes: int) -> int:
    """Validate and normalize the deterministic producer-plane specialization."""
    if isinstance(num_planes, bool) or not isinstance(num_planes, Integral) or num_planes not in SUPPORTED_DK_PLANES:
        raise ValueError(f"deterministic_dk_planes must be one of {SUPPORTED_DK_PLANES}, got {num_planes!r}")
    return int(num_planes)


def validate_deterministic_dk_plane_policy(deterministic: bool, num_planes: int) -> int:
    """Reject an unsupported or inactive non-default plane specialization."""
    num_planes = validate_deterministic_dk_planes(num_planes)
    if not deterministic and num_planes != DEFAULT_DK_PLANES:
        raise ValueError("deterministic_dk_planes is only configurable when deterministic=True")
    return num_planes


def deterministic_dk_producer_ctas(total_rows: int, num_planes: int = DEFAULT_DK_PLANES) -> int:
    """Choose a fixed-owner grid in which every launched CTA has a row."""
    num_planes = validate_deterministic_dk_planes(num_planes)
    if isinstance(total_rows, bool) or not isinstance(total_rows, Integral) or total_rows < 1:
        raise ValueError(f"deterministic IndexerBackward requires at least one query row, got {total_rows!r}")
    return min(num_planes, int(total_rows))


def deterministic_dk_planes_bytes(batch: int, seqlen_k: int, head_dim: int, num_planes: int = DEFAULT_DK_PLANES) -> int:
    """Return the byte count of the producer-private FP32 dK planes."""
    return validate_deterministic_dk_planes(num_planes) * batch * seqlen_k * head_dim * _FP32_ITEMSIZE


def deterministic_dk_workspace_bytes(batch: int, seqlen_k: int, head_dim: int, num_planes: int = DEFAULT_DK_PLANES) -> int:
    """Return the exact aligned scratch size for the FP32 planes."""
    return _ws_align(deterministic_dk_planes_bytes(batch, seqlen_k, head_dim, num_planes))
