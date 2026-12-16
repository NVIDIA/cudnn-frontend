# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compile-time plan of the combine push: row layout, chain shape and the push's SMEM layout, computed in Python
before ``cute.compile`` from the span of shared memory the host gives the push:

    [ mbarriers | destination slots | route table | ring: chains x stages x row_bytes ]

Each chain is one thread running g2s -> s2g one row at a time, so throughput scales with the chain count. The
``PushRingPlan`` constants were measured on GR100 EP4 (warps, ``CHUNK_ROWS`` and ring depth checked at T 1024-8192):

* warps per CTA (``default_push_warps``): 16 fill NVLink (8 / 16 / 32 warps: 756 / 855 / no gain GB/s); rows under
  3 KB (``SMALL_ROW_BYTES``) get 32, since the ~1 us per-row cost leaves 16 short (NVFP4 Kimi K3 816 -> 979 GB/s).
* ``CHUNK_ROWS``: rows claimed per atomic; a bigger chunk leaves a longer tail. 80 cases (10 shapes x T 1024-8192 x
  2 routings), 2 / 3 / 4 interleaved: 2 is worst 1.8% from the per-case best, 3 3.4%, 4 5.8%; 8 lost up to 17%.
* ``RING_STAGES_MAX``: a serial chain gains nothing past 2 slots; 1..5 slots -> 946 / 965 / 953 / 938 / 922 GB/s.
* ``WARP_CHAIN_BYTES``: auto chains per warp (a host with few warps and a large span: the overlap kernel) = the most
  whose rows together stay within it. Overlap stage, T 2048-8192: qwen3_next MXFP8 (2112 B) best at 4
  chains, bf16 (4096 B) and V4 Flash MXFP8 (4224 B) at 1-2; this rule is within 1% of the best everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from ....helpers.utils import round_up
from ....quant_def import CombineFormat

@dataclass(frozen=True)
class PushRingPlan:
    """Byte layout of the push inside its span (offsets relative to the 128 B aligned span start), and the measured
    constants of the plan (module docstring)."""

    SPAN_ALIGN = 128            # bulk-copy alignment of the span start and of the ring
    CHUNK_ROWS = 2
    RING_STAGES_MAX = 2
    WARP_CHAIN_BYTES = 8704     # bytes one warp's chains may hold in flight (auto chains_per_warp)
    SMALL_ROW_BYTES = 3072      # rows below this get twice the warps (default_push_warps)
    GOLDEN_Q16 = 40503          # round(0.6180339887 * 2**16): the visit stride starts at golden-ratio x row count

    chains_per_warp: int
    chains: int
    stages: int
    row_bytes: int
    experts: int
    mbar_off: int     # chains x stages mbarriers (8 B)
    dst_off: int      # chains x stages destination addresses (8 B)
    tbl_off: int      # route table (Int32, route_table_words(experts))
    ring_off: int     # chains x stages row slots, 128 B aligned
    total: int

    @property
    def header(self) -> int:
        return self.ring_off


def row_layout(hidden: int, combine_format) -> Tuple[int, int, int]:
    """``(data_bytes, scale_bytes, row_bytes)`` of one row: the data plane, the scale block right behind it (none for
    bf16), padded to 16 B."""
    fmt = combine_format if isinstance(combine_format, CombineFormat) else CombineFormat.parse(str(combine_format))
    hidden = int(hidden)
    data_bytes = -(-hidden * int(fmt.act_dtype.width) // 8)
    scale_bytes = 0
    if fmt.is_quantized:
        if hidden % fmt.scale_block:
            raise ValueError(f"hidden {hidden} is not a multiple of the {fmt.name} scale block {fmt.scale_block}")
        scale_bytes = (hidden // fmt.scale_block) * int(fmt.scale_dtype.width) // 8
    return data_bytes, scale_bytes, round_up(data_bytes + scale_bytes, 16)


def default_push_warps(row_bytes: int) -> int:
    """Warps (= chains, one per warp) of a standalone push CTA for a row size (module docstring)."""
    return 32 if int(row_bytes) < PushRingPlan.SMALL_ROW_BYTES else 16


def route_table_words(experts: int) -> int:
    """Int32 words of the route table: valid-row prefix [E + 1], padded-row prefix [E + 1], visit stride."""
    return 2 * (int(experts) + 1) + 1


def push_ring_layout(*, chains: int, stages: int, row_bytes: int, experts: int,
                     chains_per_warp: int = 1) -> PushRingPlan:
    slots = int(chains) * int(stages)
    tbl_off = 16 * slots
    ring_off = round_up(tbl_off + 4 * route_table_words(experts), PushRingPlan.SPAN_ALIGN)
    return PushRingPlan(chains_per_warp=int(chains_per_warp), chains=int(chains), stages=int(stages),
                        row_bytes=int(row_bytes), experts=int(experts), mbar_off=0, dst_off=8 * slots,
                        tbl_off=tbl_off, ring_off=ring_off, total=ring_off + slots * int(row_bytes))


def plan_push_ring(*, warps: int, row_bytes: int, span_bytes: int, experts: int, chains_per_warp: int = 0,
                   stages: int = 0, stages_max: int = PushRingPlan.RING_STAGES_MAX) -> PushRingPlan:
    """``warps`` warps, each driving ``chains_per_warp`` chains (one thread each) of ``stages`` slots of one row.

    ``chains_per_warp`` 0 = auto: the most chains whose rows fit ``WARP_CHAIN_BYTES`` and whose rings still get
    ``stages_max`` slots, else 1. ``stages`` 0 = auto: the deepest ring <= ``stages_max`` that fits. Explicit values
    must fit."""
    if row_bytes <= 0 or row_bytes % 16:
        raise ValueError(f"combine push: rows must be a positive multiple of 16 B, got {row_bytes}")
    if int(warps) < 2:
        raise ValueError("combine push: needs >= 2 warps (warp 0 builds the route table, warp 1 waits for the "
                         "landing-free releases)")
    if int(experts) <= 0:
        raise ValueError(f"combine push: experts must be positive, got {experts}")
    if not 0 <= int(chains_per_warp) <= 32:
        raise ValueError(f"combine push: chains_per_warp must be in [0, 32] (0 = auto), got {chains_per_warp}")

    def layout(cpw: int, st: int) -> PushRingPlan:
        return push_ring_layout(chains=int(warps) * cpw, stages=st, row_bytes=row_bytes, experts=experts,
                                chains_per_warp=cpw)

    cpw = int(chains_per_warp)
    if cpw == 0:
        cap = max(1, min(32, PushRingPlan.WARP_CHAIN_BYTES // int(row_bytes)))
        cpw = next((c for c in range(cap, 0, -1) if layout(c, int(stages_max)).total <= span_bytes), 1)
    if int(stages) > 0:
        plan = layout(cpw, int(stages))
        if plan.total > span_bytes:
            raise ValueError(f"combine push: {warps} warps x {cpw} chains x {stages} slots of {row_bytes} B rows need "
                             f"{plan.total} B, the span is {span_bytes} B")
        return plan
    for st in range(int(stages_max), 0, -1):
        plan = layout(cpw, st)
        if plan.total <= span_bytes:
            return plan
    raise ValueError(f"combine push: {warps} warps x {cpw} chains x {row_bytes} B rows do not fit the "
                     f"{span_bytes} B span")


__all__ = [
    "PushRingPlan", "default_push_warps", "plan_push_ring", "push_ring_layout", "route_table_words", "row_layout",
]
