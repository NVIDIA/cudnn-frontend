# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant paged decode, paged prefill and ragged prefill attention (the class ``attention.bf16`` and its low-bit KV
classes). Light imports only: the engine and the CuTeDSL kernels load on the first plan, after the device and DSL gates.

Package map: ``api`` (the public plan and forward functions), ``delegate`` (the planner state behind a plan), ``engine``
(work-unit planning and launch), ``plan`` (the host planner), ``spec`` (the class's declared arithmetic), ``blocks`` (the
row body), ``swaps`` (the decode body), ``fixup`` (the split-KV fold), ``lse`` (the LSE member), ``scales`` (per-tensor
scales) and ``support`` (gates, typed error, compilation).
"""

from .api import (
    DEFAULT_GRAPH_WORKSPACE_BYTES,
    BatchInvariantAttentionPlan,
    decode_paged_forward,
    decode_paged_plan,
    prefill_paged_forward,
    prefill_paged_plan,
    prefill_ragged_forward,
    prefill_ragged_plan,
)
from .support import BatchInvariantUnsupportedError

__all__ = [
    "BatchInvariantAttentionPlan",
    "BatchInvariantUnsupportedError",
    "DEFAULT_GRAPH_WORKSPACE_BYTES",
    "decode_paged_plan",
    "decode_paged_forward",
    "prefill_paged_plan",
    "prefill_paged_forward",
    "prefill_ragged_plan",
    "prefill_ragged_forward",
]
