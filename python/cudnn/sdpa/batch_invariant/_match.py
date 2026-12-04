# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which ``pygraph.sdpa`` graphs the batch-invariant attention class serves, and how its kernels see their ports.

:func:`match` reads the SDPA graph analyzer's facts (every spelling of a mask, a window or a length already resolved)
and the ports' declared strides, and returns a :class:`ClassGraph` or raises ``NotImplementedError`` naming what the
class does not serve. Under the ``BATCH_INVARIANT`` note a decline is final: nothing falls back.

The class: bf16 Q, K, V and O, head dim 64 / 128 / 256 (``d_qk == d_v``), GQA groups of 1 to 128, bottom-right causal
(optionally with a left window) or non-causal, optional per-request lengths, attention sinks and Stats (base e, or base 2
under ``stats_use_log2``), and a positive float ``attn_scale``. Every such graph runs the class's bits: a row's output and
Stats are those of FlashInfer's batch-invariant wrappers on the same request.

Ports. Every port is a token axis with its own strides and its own per-request origin (``device_plan``): a dense port
``(B, H, S, D)`` of strides ``(bs, hs, ts, 1)`` starts request ``b`` at token ``b * bs / ts`` of the axis (its extent
``(B - 1) * bs / ts + S`` keeps every coordinate inside the tensor), a ragged port at ``offsets[b] * multiplier / ts``
(int32 or int64 offsets). Q, O and Stats keep independent origins; K and V are a paged pool (one or two page tables of
one geometry), ragged THD (one offsets tensor for both) or dense, with one shared set of strides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from cudnn import data_type
from cudnn.datatypes import _library_type

from .spec import MASK_CAUSAL, MASK_NON_CAUSAL, TILE_KEYS, scale_log2

NAME = "sdpa_fwd_sm100_bi_class"
#: The compute capabilities the class is stated and tested for.
ARCHS = ((10, 0), (10, 3), (10, 7))
HEAD_DIMS = (64, 128, 256)
MAX_GROUP = 128
PAGE_SIZES = tuple(1 << i for i in range(8))
#: Stats in base e and base 2 (the kernels' ``lse_mode``).
LSE_MODE_LN, LSE_MODE_LOG2 = 2, 1


@dataclass(frozen=True)
class PortOrigin:
    """A port's per-request first token on its token axis: ``offsets[b] * scale // div`` for a ragged port (``offsets``
    the graph tensor), ``b * batch_tokens`` for a dense one."""

    offsets: Any = None
    scale: int = 1
    div: int = 0
    batch_tokens: int = 0

    @property
    def wide(self) -> bool:
        return self.offsets is not None and self.offsets.get_data_type() == data_type.INT64


@dataclass(frozen=True)
class PortAxis:
    """A port as a token axis: head stride, token stride, extent in tokens and per-request origin."""

    head_stride: int
    tok_stride: int
    extent: int
    origin: PortOrigin


@dataclass(frozen=True)
class ClassGraph:
    """A graph the class serves: its ports, extents and class parameters."""

    q: Any
    k: Any
    v: Any
    o: Any
    stats: Any
    sink: Any
    seq_q: Any
    seq_kv: Any
    k_table: Any
    v_table: Any
    D: int
    Hq: int
    Hkv: int
    B: int
    S_q: int
    S_kv: int
    max_rows: int
    max_q_per_request: int
    max_kv: int
    q_axis: PortAxis
    o_axis: PortAxis
    lse_axis: Optional[PortAxis]
    kv_axis: PortAxis
    v_axis: PortAxis
    paged: bool
    page: int
    kv_page_stride: int
    num_pages: int
    mask_mode: str
    window_left: int
    c: float
    lse_mode: int
    sm_count: int

    @property
    def off64(self) -> tuple:
        """Per port (``device_plan.PORTS``: Q, O, Stats, K, V) whether its ragged offsets are int64."""
        lse = self.lse_axis.origin.wide if self.lse_axis is not None else False
        return (self.q_axis.origin.wide, self.o_axis.origin.wide, lse, self.kv_axis.origin.wide, self.v_axis.origin.wide)


def _decline(reason: str):
    raise NotImplementedError(f"{NAME}: {reason}")


def _strides(t):
    return tuple(int(s) for s in t.get_stride())


def _dims(t):
    return tuple(int(d) for d in t.get_dim())


def _axis(t, port: str, packed_bound: Optional[int], heads: int) -> PortAxis:
    """``t`` (dims ``(B, heads, S, w)``) as a token axis with its origin; ``packed_bound`` bounds a ragged port's tokens."""
    dims, strides = _dims(t), _strides(t)
    B, _, S, _ = dims
    bs, hs, ts = strides[0], strides[1], strides[2]
    offsets = t.ragged_offset
    if offsets is not None:
        if offsets.get_data_type() not in (data_type.INT32, data_type.INT64):
            _decline(f"the {port} ragged offsets must be int32 or int64")
        multiplier = int(t.get_ragged_offset_multiplier())
        if ts <= 0:
            _decline(f"{port}: a ragged port needs a positive token stride")
        scale, div = (multiplier // ts, 1) if multiplier % ts == 0 else (multiplier, ts)
        return PortAxis(hs, ts, int(packed_bound or B * S), PortOrigin(offsets, scale, div, 0))
    if B == 1:
        return PortAxis(hs, ts if S > 1 else max(ts, 1), max(1, S), PortOrigin(None, 1, 0, 0))
    if ts <= 0 or bs % ts or bs // ts < S:
        _decline(f"{port} strides {strides}: the batch stride must be a multiple of the token stride covering S")
    k = bs // ts
    return PortAxis(hs, ts, (B - 1) * k + S, PortOrigin(None, 1, 0, k))


def match(graph) -> ClassGraph:
    """The :class:`ClassGraph` of ``graph``, or ``NotImplementedError`` naming what the class does not serve."""
    import struct

    from cudnn.graph_types import NodeType
    from cudnn.sdpa.graph_analyzer import analyze

    nodes = list(graph.nodes)
    if len(nodes) != 1 or nodes[0].node_type != NodeType.SDPA:
        _decline("serves one SDPA forward node")
    facts = graph._facts_for(analyze)
    facts = getattr(facts, "sdpa", facts)
    if getattr(facts, "invalid", None):
        _decline(facts.invalid)
    if facts.is_backward:
        _decline("backward graphs do not take the BATCH_INVARIANT note")
    unsupported = {
        "a bias": facts.has_bias,
        "dropout": facts.has_dropout,
        "score_mod": facts.has_score_mod,
        "an ALiBi mask": facts.has_alibi,
        "a block mask": facts.has_block_mask,
        "a kv_mask": getattr(facts, "has_kv_mask", False),
        "score_max / score_sum_exp outputs": facts.has_score_max or facts.has_score_sum_exp,
        "an RNG dump": facts.has_rng_dump,
        "unfuse_fma": facts.has_unfuse_fma,
        "cumulative sequence lengths (cu_seq_len_*)": facts.has_cu_seq_len,
        "a tensor attn_scale": facts.dynamic_scale,
        "FP8 / MXFP8 operands": facts.is_fp8 or facts.is_mxfp8,
        "a right band": facts.right_band_widening,
        "query lengths without a padding mask": facts.seq_q_trim,
        "mixed dense and ragged Q / K / V": facts.mixed_qkv_ragged,
    }
    for what, present in unsupported.items():
        if present:
            _decline(f"{what} is not part of the class")
    q, k, v, o, stats = facts.q_t, facts.k_t, facts.v_t, facts.o_t, facts.stats_t
    for name, t in (("q", q), ("k", k), ("v", v), ("O", o)):
        if t is None or t.is_virtual or t.get_data_type() != data_type.BFLOAT16:
            _decline(f"{name} must be a non-virtual bf16 tensor (the class is bf16)")
    node = nodes[0]
    if node.compute_data_type is not None and _library_type(node.compute_data_type) != data_type.FLOAT:
        _decline("the class computes in fp32")
    D, Hq, Hkv, B = int(facts.d_qk), int(facts.h_q), int(facts.h_kv), int(facts.b)
    if D not in HEAD_DIMS or int(facts.d_v) != D:
        _decline(f"head dims ({facts.d_qk}, {facts.d_v}): the class serves d_qk == d_v in {HEAD_DIMS}")
    if Hkv <= 0 or Hq % Hkv or not 1 <= Hq // Hkv <= MAX_GROUP:
        _decline(f"heads {Hq} / {Hkv}: the GQA group must be an integer in 1..{MAX_GROUP}")

    # ---- the mask: bottom-right causal (with an optional left window) or none
    window_left = -1
    if facts.causal:
        if not facts.bottom_right:
            _decline("a top-left causal mask: the class's causal mask is bottom-right aligned")
        mask_mode = MASK_CAUSAL
        if facts.window_left is not None:
            window_left = int(facts.window_left)
    else:
        if facts.window_left is not None:
            _decline("a left window without the causal mask")
        mask_mode = MASK_NON_CAUSAL

    # ---- the scale: c = fp32(fp32(attn_scale) * log2 e), formed once
    if facts.scale is None:
        _decline("an explicit positive float attn_scale is required")
    scale = float(facts.scale)
    if not scale > 0.0:
        _decline(f"attn_scale {scale}: the class takes a positive scale")
    c = scale_log2(struct.unpack("f", struct.pack("f", scale))[0])

    # ---- lengths
    seq_q = facts.seq_q_t if facts.padded else None
    seq_kv = facts.seq_kv_t if facts.padded else None
    for name, t in (("seq_len_q", seq_q), ("seq_len_kv", seq_kv)):
        if t is not None and (_dims(t)[0] != B or any(d != 1 for d in _dims(t)[1:])):
            _decline(f"{name} must be (B, 1, 1, 1)")
    if facts.thd and (seq_q is None or seq_kv is None):
        _decline("THD graphs need seq_len_q and seq_len_kv")

    # ---- Q, O, Stats: token axes with independent origins
    for name, t in (("Q", q), ("O", o)):
        s = _strides(t)
        if s[3] != 1 or any(x % 8 for x in s[:3]):
            _decline(f"{name} needs a unit head-dim stride and 16-byte aligned strides")
    S_q = _dims(q)[2]
    packed_q = int(facts.max_total_seq_len_q) if facts.max_total_seq_len_q else None
    q_axis = _axis(q, "Q", packed_q, Hq)
    o_axis = _axis(o, "O", packed_q, Hq)
    ragged_q = q.ragged_offset is not None
    max_rows = int(packed_q or B * S_q) if ragged_q else B * S_q
    lse_axis = None
    lse_mode = 0
    if facts.wants_stats and stats is not None:
        if stats.get_data_type() != data_type.FLOAT:
            _decline("Stats must be fp32")
        lse_axis = _axis(stats, "Stats", packed_q, Hq)
        lse_mode = LSE_MODE_LOG2 if facts.has_stats_log2 else LSE_MODE_LN

    # ---- sinks
    sink = facts.sink_t if facts.has_sink else None
    if sink is not None and (sink.get_data_type() != data_type.FLOAT or _dims(sink) != (1, Hq, 1, 1) or _strides(sink)[1] != 1):
        _decline("sink_token must be a contiguous fp32 (1, Hq, 1, 1) tensor")

    # ---- K and V
    k_dims, k_str = _dims(k), _strides(k)
    if _dims(v) != k_dims or _strides(v) != k_str:
        _decline("K and V must share their dims and strides")
    if k_str[3] != 1 or any(x % 8 for x in k_str[:3]):
        _decline("K and V need a unit head-dim stride and 16-byte aligned strides")
    k_table = v_table = None
    if facts.has_paged_kv:
        kt, vt = facts.paged_k_table_t, facts.paged_v_table_t
        if kt is None or vt is None:
            _decline("paged K / V need both page tables")
        t_dims, t_str = _dims(kt), _strides(kt)
        if _dims(vt) != t_dims or _strides(vt) != t_str:
            _decline("the K and V page tables must share their dims and strides")
        for t in (kt, vt):
            if t.get_data_type() != data_type.INT32:
                _decline("the page tables must be int32")
        if t_dims[0] != B or t_dims[1] != 1 or t_dims[3] != 1 or (t_dims[2] > 1 and t_str[2] != 1):
            _decline("the page tables must be (B, 1, pages, 1) with contiguous rows")
        page = int(k_dims[2])
        if page not in PAGE_SIZES:
            _decline(f"page size {page}: the class serves {PAGE_SIZES}")
        k_table, v_table = kt, vt
        S_kv = int(t_dims[2]) * page
        max_kv = int(node.params.get("paged_attention_max_seq_len_kv") or S_kv)
        # a page table's row b is request b's origin on the flat table
        kv_axis = PortAxis(k_str[1], k_str[2], page, PortOrigin(None, 1, 0, t_str[0] if B > 1 else int(t_dims[2])))
        v_axis = kv_axis
        paged, kv_page_stride, num_pages = True, k_str[0], k_dims[0]
    else:
        page = TILE_KEYS
        S_kv = k_dims[2]
        max_kv = S_kv
        packed_kv = int(facts.max_total_seq_len_kv) if facts.max_total_seq_len_kv else None
        kv_axis = _axis(k, "K", packed_kv, Hkv)
        v_axis = _axis(v, "V", packed_kv, Hkv)  # V's own origin (its own offsets tensor, or K's)
        paged, kv_page_stride, num_pages = False, 0, 1
    if max(max_rows, q_axis.extent, o_axis.extent, kv_axis.extent, max_kv) >= 2**31:
        _decline("extents beyond the kernels' signed 32-bit index range")
    return ClassGraph(
        q=q,
        k=k,
        v=v,
        o=o,
        stats=stats if lse_mode else None,
        sink=sink,
        seq_q=seq_q,
        seq_kv=seq_kv,
        k_table=k_table,
        v_table=v_table,
        D=D,
        Hq=Hq,
        Hkv=Hkv,
        B=B,
        S_q=S_q,
        S_kv=S_kv,
        max_rows=max_rows,
        max_q_per_request=S_q,
        max_kv=max_kv,
        q_axis=q_axis,
        o_axis=o_axis,
        lse_axis=lse_axis,
        kv_axis=kv_axis,
        v_axis=v_axis,
        paged=paged,
        page=page,
        kv_page_stride=kv_page_stride,
        num_pages=num_pages,
        mask_mode=mask_mode,
        window_left=window_left,
        c=c,
        lse_mode=lse_mode,
        sm_count=int(facts.device_sm_count or 0),
    )
