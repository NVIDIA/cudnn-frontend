# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Dense per-tensor FP8 dK / dV for D_QK in {128, 192} with D_V = 128: the key-owner half of the two-kernel backward."""

from typing import NamedTuple, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import arith
from cutlass.experimental import primitives as nvvm
from cutlass.experimental.cuda import tensor_map as tmap

from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.handles import GmemTileTma, MmaDesc, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts
from cudnn.frost.tile_dsl.pointwise import (
    abs_max_tree,
    amax_to_ue8m0_rp,
    exp2_emul_pair,
    ffma2,
    fmax_f32,
    fmul2,
    fp32_to_fp16,
    opaque_f32_zero,
    opaque_i32_zero,
)
from cudnn.frost.tile_dsl.scheduler import Sched, read_clc_payload
from cudnn.frost.tile_dsl.tma import st_shared_v4, tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait, tma_tensormap_acquire

from cudnn.sdpa.bwd.kernels.sm100.fp8_pair.config_dkdv import make_config
from cudnn.sdpa.bwd.kernels.sm100.fp8_pair.helpers import fold_split_fp8_host
from cudnn.sdpa.bwd.kernels.sm100._d128_thd_chain import MAP_DK_THD, MAP_DO_THD, MAP_DV_THD, MAP_K_THD, MAP_Q_THD, MAP_V_THD, _map_ptr
from cudnn.sdpa.bwd.kernels.sm100._d128_thd_chain import delta_row, seq_extents, stats_row
from cudnn.sdpa.bwd.kernels.sm100._fp8_common import (
    FP8,
    HALF_DTYPES,
    LOG2E,
    _bpe,
    _fold_amax,
    _operand,
    _pack_fp8,
    _scalar,
    _scale_pairs,
    _sf_copy,
    _sf_map,
    _sf_ptr,
    _sf_tile,
    _store_chunks,
    _tensor_map,
    _tmem_load,
    _view,
)

_PARAMS = globals().get("FROST_TEMPLATE_PARAMS", (192, 128))
MX = bool(_PARAMS[3]) if len(_PARAMS) > 3 else False
WINDOW = int(_PARAMS[4]) if len(_PARAMS) > 4 else 0
K_HW = int(_PARAMS[5]) if len(_PARAMS) > 5 else 32
L2_MIB = int(_PARAMS[6]) if len(_PARAMS) > 6 else 50
PDL = bool(int(_PARAMS[7])) if len(_PARAMS) > 7 else False
CFG, BAR_LAYOUT = make_config(int(_PARAMS[0]), int(_PARAMS[1]), MX, k_hw=K_HW)
TS = bool(CFG.T_SHARED)
P_SMEM = bool(CFG.P_SMEM)
EXP2_FMA_SPLIT = bool(_PARAMS[2]) if len(_PARAMS) > 2 else False
SPLIT_DP = bool(K_HW == 64 and not MX and CFG.N == 128 and CFG.DV == 128 and CFG.V_SWZ == 128 and CFG.TMEM_COLS == 512)
TMEM_ALLOC_COLS = 576 if SPLIT_DP else CFG.TMEM_COLS
TMEM_DP_H0 = 512


def _emulated(pair: int) -> bool:
    return EXP2_FMA_SPLIT and pair % 8 >= 6


class Bars(NamedTuple):
    k_empty: MBarrier
    k_full: MBarrier
    v_full: MBarrier
    do_empty: MBarrier
    do_full: MBarrier
    q_empty: MBarrier
    q_full: MBarrier
    qt_empty: MBarrier
    qt_full: MBarrier
    q_used: MBarrier
    do_used: MBarrier
    dot_full: MBarrier
    s_done: MBarrier
    dp_done: MBarrier
    dvk_done: MBarrier
    s_free: MBarrier
    dp_empty: MBarrier
    p_full: MBarrier
    p_empty: MBarrier
    ds_full: MBarrier
    ds_empty: MBarrier
    dv_full: MBarrier
    dk_full: MBarrier
    dvk_empty: MBarrier
    sched_full: MBarrier
    sched_empty: MBarrier
    stats_full: MBarrier


def _bars(slab):
    kinds = {"mma": Producer.MMA_COMMIT, "tma": Producer.TMA_LOAD, "thread": Producer.THREAD}
    return Bars(
        *(
            MBarrier(_view(slab, off, cutlass.Int64, slots), stages=slots, init_count=count, producer=kinds[kind], try_wait=True)
            for _, off, slots, count, kind in BAR_LAYOUT
        )
    )


def _box(dtype):
    return CFG.SWIZZLE_BYTES // _bpe(dtype)


class Thd(NamedTuple):
    """Packed-THD launch state (``None`` on dense launches): the seven sequence-local map arrays written by
    ``setup_thd_d128_kernel``, its ``4B+4`` metadata, the INT64 ``[9, B]`` port origins and the Stats origin row."""

    maps: cute.Tensor
    meta: cute.Tensor
    origins: cute.Tensor
    stats_origin: int


@cute.jit
def _seq(thd, batch):
    return seq_extents(thd.meta, thd.origins.shape[1], batch)


@cute.jit
def _src(desc, thd, batch, slot: cutlass.Constexpr[int], d, row, head):
    """The TMA source of a tile: the grid-constant map at ``batch`` (dense) or sequence ``batch``'s clipped map (THD)."""
    if cutlass.const_expr(thd is None):
        return GmemTileTma(desc)(d, row, head, batch)
    return tma_slice_runtime_desc(_map_ptr(thd.maps, batch, thd.origins.shape[1], slot), d, row, head, 0)


def _mma_desc(m, n, k, *, atranspose=False, btranspose=False, mx=MX, k_hw=None):
    k_hw = CFG.K_HW if k_hw is None else k_hw
    if mx:
        return MmaDesc(
            M=m,
            N=n,
            K=k,
            bpe_a=CFG.BPE,
            bpe_b=CFG.BPE,
            tile_k_hw=k_hw,
            atranspose=atranspose,
            btranspose=btranspose,
            cta_group=1,
            idesc=nvvm.Tcgen05MxInstrDesc.build(
                a_dtype=FP8, b_dtype=FP8, m_dim=m, n_dim=n, k_dim=int(k_hw == 64), a_major=int(atranspose), b_major=int(btranspose)
            ),
            kind=nvvm.MMABlockScaleKind.MXF8F6F4,
            is_block_scale=True,
            sf_blocks_per_step=k_hw // 32,
            scale_vec_size=nvvm.Tcgen05MMAScaleVecSize.BLOCK32,
        )
    return MmaDesc(
        M=m,
        N=n,
        K=k,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=k_hw,
        atranspose=atranspose,
        btranspose=btranspose,
        cta_group=1,
        idesc=nvvm.Tcgen05InstrDesc.build(
            c_dtype=cutlass.Float32, a_dtype=FP8, b_dtype=FP8, m_dim=m, n_dim=n, k_dim=int(k_hw == 64), a_major=int(atranspose), b_major=int(btranspose)
        ),
        kind=nvvm.Tcgen05MMAKind.F8F6F4,
    )


@cute.jit
def _wait(bar, phase):
    bar.wait(phase)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def _wait_tcgen(bar, phase):
    _wait(bar, phase)
    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)


@cute.jit
def _commit(bar):
    if nvvm.elect_sync():
        bar.arrive(cta_group=1)


@cute.jit
def _credit(bar):
    if nvvm.elect_sync():
        bar.arrive()


@cute.jit
def _tmem_store(address, values):
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(address, cutlass.Int32), values)


@cute.jit
def _decode_flat(tile, nheads, nk, swizzle: cutlass.Constexpr[int], batch_heads: cutlass.Constexpr[int]):
    group = tile // (swizzle * nk)
    inner = tile % (swizzle * nk)
    full = group < batch_heads // swizzle
    divisor = cutlass.Int32(arith.select(full.ir_value(), cutlass.Int32(swizzle).ir_value(), cutlass.Int32(max(batch_heads % swizzle, 1)).ir_value()))
    block = inner // divisor
    residual = inner % divisor
    hb = group * swizzle + residual
    return block, hb % nheads, hb // nheads


@cute.jit
def _next_tile(sched, bars, state, nheads, nk, causal: cutlass.Constexpr[bool], swizzle: cutlass.Constexpr[int], batch_heads: cutlass.Constexpr[int], thd=None):
    _wait(bars.sched_full[state.idx], state.phase)
    x, yz, valid = read_clc_payload(sched, state.idx * 8, warp_broadcast=True)
    if cutlass.const_expr(causal and thd is None):
        block, head, batch = _decode_flat(x, nheads, nk, swizzle, batch_heads)
    else:
        block = x
        head = yz & 0xFFFF
        batch = (yz >> 16) & 0xFFFF
    return block, head, batch, valid, advance(state, CFG.SCHED_STAGES)


@cute.jit
def _unit_heads(unit, ratio: cutlass.Constexpr[int], split: cutlass.Constexpr[int]):
    """(KV head, first query head) of scheduler head unit ``unit = KV head * split + part``; part owns ``ratio // split``
    consecutive query heads of its KV head."""
    kv = unit // split
    return kv, kv * ratio + (unit % split) * (ratio // split)


@cute.jit
def _bounds(block, sq, causal: cutlass.Constexpr[bool]):
    lo = cutlass.Int32(0)
    if cutlass.const_expr(causal):
        lo = block * (CFG.M // CFG.N)
    hi = (sq + CFG.N - 1) // CFG.N
    if cutlass.const_expr(WINDOW > 0):
        hi = cute.math.min(hi, (block * CFG.M + CFG.M + WINDOW - 1 + CFG.N - 1) // CFG.N)
    return lo, hi


@cute.jit
def _unit_bounds(block, sq, skv, causal: cutlass.Constexpr[bool], thd):
    """``_bounds``; a THD key block past its sequence's keys has no work (and stores nothing)."""
    lo, hi = _bounds(block, sq, causal)
    if cutlass.const_expr(thd is not None):
        if block * CFG.M >= skv:
            lo = cutlass.Int32(0)
            hi = cutlass.Int32(0)
    return lo, hi


@cute.jit
def _stat_load(lse, delta, row, group, qbase, sq, batch, head, thd=None, q_start=0):
    val = cutlass.Float32(0.0)
    if row < CFG.N:
        idx = qbase + row
        clamped = cutlass.Int32(arith.select((idx < sq).ir_value(), idx.ir_value(), (sq - 1).ir_value()))
        if group == 0:
            if cutlass.const_expr(thd is None):
                val = cutlass.Float32(lse[batch, head, clamped])
            else:
                val = stats_row(lse, thd.origins, thd.stats_origin, batch, q_start, head, clamped)
        else:
            if cutlass.const_expr(thd is None):
                val = cutlass.Float32(delta[batch, head, clamped])
            else:
                val = delta_row(delta, head, q_start, clamped)
    return val


@cute.jit
def _stat_publish(slab, bars, row, group, slot, qbase, sq, delta_scale, lse_shift, val):
    if row < CFG.N:
        if group == 0:
            valid = qbase + row < sq
            stat = -cutlass.Float32(LOG2E) * val + lse_shift
            if val == cutlass.Float32(float("-inf")):
                stat = lse_shift
            stat = cutlass.Float32(arith.select(valid.ir_value(), stat.ir_value(), cutlass.Float32(float("-inf")).ir_value()))
            _view(slab, CFG.STATS + slot * 512, cutlass.Float32, CFG.N).subview(row).store(stat)
        else:
            _view(slab, CFG.DELTA + slot * 512, cutlass.Float32, CFG.N).subview(row).store(-delta_scale * val)
    bars.stats_full[slot].arrive()


@cute.jit
def _masked_scores(
    scores, row, group, block, qtile, skv, causal_mask: cutlass.Constexpr[bool], key_mask: cutlass.Constexpr[bool], window_mask: cutlass.Constexpr[bool] = False
):
    neg_inf = cutlass.Float32(float("-inf"))
    kr = block * CFG.M + row
    key_valid = kr < skv
    out = []
    for i in cutlass.range_constexpr(64):
        v = scores[i]
        qc = qtile * CFG.N + group * 64 + i
        if cutlass.const_expr(causal_mask):
            v = cutlass.Float32(arith.select((kr <= qc).ir_value(), v.ir_value(), neg_inf.ir_value()))
        if cutlass.const_expr(window_mask):
            v = cutlass.Float32(arith.select((kr + (WINDOW - 1) >= qc).ir_value(), v.ir_value(), neg_inf.ir_value()))
        if cutlass.const_expr(key_mask):
            v = cutlass.Float32(arith.select(key_valid.ir_value(), v.ir_value(), neg_inf.ir_value()))
        out.append(v)
    return cutlass.Vector.from_elements(tuple(out), cutlass.Float32)


@cute.jit
def _p_values(
    slab,
    scores,
    row,
    group,
    block,
    qtile,
    skv,
    slot,
    s_scale,
    causal_mask: cutlass.Constexpr[bool],
    key_mask: cutlass.Constexpr[bool],
    window_mask: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(causal_mask or key_mask or window_mask):
        scores = _masked_scores(scores, row, group, block, qtile, skv, causal_mask, key_mask, window_mask)
    p = []
    scaled = s_scale * cutlass.Float32(LOG2E)
    for half in cutlass.range_constexpr(2):
        stats = [
            _view(slab, CFG.STATS + slot * 512, cutlass.Float32, CFG.N).subview(group * 64 + (half * 8 + c) * 4).load(vector_size=4, alignment=16)
            for c in range(8)
        ]
        exponents = []
        for c in cutlass.range_constexpr(8):
            for pair in cutlass.range_constexpr(2):
                i = half * 32 + c * 4 + pair * 2
                e0, e1 = ffma2(scaled, scaled, scores[i], scores[i + 1], stats[c][pair * 2], stats[c][pair * 2 + 1])
                exponents.extend((e0, e1))
        for pair in cutlass.range_constexpr(16):
            if cutlass.const_expr(_emulated(pair)):
                p.extend(exp2_emul_pair(exponents[2 * pair], exponents[2 * pair + 1]))
            else:
                p.append(cute.math.exp2(exponents[2 * pair], fastmath=True))
                p.append(cute.math.exp2(exponents[2 * pair + 1], fastmath=True))
    return cutlass.Vector.from_elements(tuple(p), cutlass.Float32), _pack_fp8(p)


@cute.jit
def _ds_values(slab, dp, group, slot, p, dp_scale, amax, fold: cutlass.Constexpr[bool]):
    ds = []
    for chunk in cutlass.range_constexpr(16):
        stat = _view(slab, CFG.DELTA + slot * 512, cutlass.Float32, CFG.N).subview(group * 64 + chunk * 4).load(vector_size=4, alignment=16)
        for pair in cutlass.range_constexpr(2):
            i = chunk * 4 + pair * 2
            d0, d1 = ffma2(dp_scale, dp_scale, dp[i], dp[i + 1], stat[pair * 2], stat[pair * 2 + 1])
            d0, d1 = fmul2(d0, d1, p[i], p[i + 1])
            ds.extend((d0, d1))
    if cutlass.const_expr(fold):
        amax = fmax_f32(amax, abs_max_tree(ds))
    if cutlass.const_expr(MX):
        e0, inv0 = amax_to_ue8m0_rp(abs_max_tree(ds[:32]))
        e1, inv1 = amax_to_ue8m0_rp(abs_max_tree(ds[32:]))
        scaled = _scale_pairs(ds[:32], inv0) + _scale_pairs(ds[32:], inv1)
        return amax, _pack_fp8(scaled), cutlass.Int32(e0) | (cutlass.Int32(e1) << 8)
    return amax, _pack_fp8(ds), cutlass.Int32(0)


@cute.jit
def _softmax_tile(
    slab,
    bars,
    tmem_base,
    lse,
    delta,
    row,
    group,
    block,
    head,
    batch,
    sq,
    skv,
    hi,
    qtile,
    s_scale,
    dp_scale,
    delta_scale,
    lse_shift,
    phase,
    ring_idx,
    ring_phase,
    stats,
    amax,
    fold: cutlass.Constexpr[bool],
    causal_mask: cutlass.Constexpr[bool],
    key_mask: cutlass.Constexpr[bool],
    window_mask: cutlass.Constexpr[bool] = False,
    thd=None,
    q_start=0,
):
    stat_next = _stat_load(lse, delta, row, group, (qtile + 1) * CFG.N, sq, batch, head, thd, q_start)
    _wait_tcgen(bars.s_done, phase)
    address = tmem_base + CFG.TMEM_S + group * 64
    a = _tmem_load(address, 32)
    b = _tmem_load(address + 32, 32)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
    bars.s_free.arrive()
    scores = cutlass.Vector.from_elements(tuple(a[i] for i in range(32)) + tuple(b[i] for i in range(32)), cutlass.Float32)
    _wait(bars.stats_full[stats.idx], stats.phase)
    p, p_words = _p_values(slab, scores, row, group, block, qtile, skv, stats.idx, s_scale, causal_mask, key_mask, window_mask)
    if cutlass.const_expr(P_SMEM):
        _wait(bars.p_empty[ring_idx], ring_phase ^ 1)
        _store_chunks(slab, CFG.P + ring_idx * CFG.RING_BYTES, row, p_words, group * 4, 4)
        nvvm.fence_proxy("async.shared", space="cta")
        bars.p_full[ring_idx].arrive()
    else:
        _wait_tcgen(bars.p_empty[ring_idx], ring_phase ^ 1)
        _tmem_store(tmem_base + CFG.TMEM_P + ring_idx * CFG.P_COLS + group * (CFG.P_COLS // 2), p_words)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
        bars.p_full[ring_idx].arrive()
    _wait_tcgen(bars.dp_done, phase)
    if cutlass.const_expr(SPLIT_DP):
        address = tmem_base + CFG.TMEM_DP + group * 64 + (cutlass.Int32(1) - group) * cutlass.Int32(TMEM_DP_H0 - CFG.TMEM_DP)
    a = _tmem_load(address, 32)
    b = _tmem_load(address + 32, 32)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
    bars.dp_empty.arrive()
    dp = cutlass.Vector.from_elements(tuple(a[i] for i in range(32)) + tuple(b[i] for i in range(32)), cutlass.Float32)
    amax, ds_words, ds_sf = _ds_values(slab, dp, group, stats.idx, p, dp_scale, amax, fold)
    _wait(bars.ds_empty[ring_idx], ring_phase ^ 1)
    _store_chunks(slab, CFG.DS + ring_idx * CFG.RING_BYTES, row, ds_words, group * 4, 4)
    if cutlass.const_expr(MX):
        _view(slab, CFG.SF_DS + ring_idx * 512 + (row % 32) * 16 + (row // 32) * 4 + group * 2, cutlass.Uint16, 1, alignment=2).subview(0).store(
            cutlass.Uint16(ds_sf)
        )
    nvvm.fence_proxy("async.shared", space="cta")
    bars.ds_full[ring_idx].arrive()
    stats = advance(stats, 2)
    if qtile + 1 < hi:
        _stat_publish(slab, bars, row, group, stats.idx, (qtile + 1) * CFG.N, sq, delta_scale, lse_shift, stat_next)
    next_idx = ring_idx + 1
    wrap = next_idx == CFG.P_STAGES
    ring_idx = cutlass.Int32(arith.select(wrap.ir_value(), cutlass.Int32(0).ir_value(), next_idx.ir_value()))
    ring_phase = cutlass.Int32(arith.select(wrap.ir_value(), (ring_phase ^ 1).ir_value(), ring_phase.ir_value()))
    return phase ^ 1, ring_idx, ring_phase, stats, amax


@cute.jit
def _softmax_tiles(
    slab,
    bars,
    tmem_base,
    lse,
    delta,
    row,
    group,
    block,
    head,
    batch,
    sq,
    skv,
    lo,
    hi,
    s_scale,
    dp_scale,
    delta_scale,
    lse_shift,
    phase,
    ring_idx,
    ring_phase,
    stats,
    amax,
    fold: cutlass.Constexpr[bool],
    causal: cutlass.Constexpr[bool],
    key_mask: cutlass.Constexpr[bool],
    thd=None,
    q_start=0,
):
    diag_end = lo
    if cutlass.const_expr(causal):
        diag_end = cute.math.min(lo + CFG.M // CFG.N, hi)
        for qtile in cutlass.range(lo, diag_end, 1, unroll=1):
            phase, ring_idx, ring_phase, stats, amax = _softmax_tile(
                slab,
                bars,
                tmem_base,
                lse,
                delta,
                row,
                group,
                block,
                head,
                batch,
                sq,
                skv,
                hi,
                qtile,
                s_scale,
                dp_scale,
                delta_scale,
                lse_shift,
                phase,
                ring_idx,
                ring_phase,
                stats,
                amax,
                fold,
                True,
                key_mask,
                WINDOW > 0,
                thd=thd,
                q_start=q_start,
            )
    edge_start = hi
    if cutlass.const_expr(WINDOW > 0):
        edge_start = cute.math.max(diag_end, cute.math.min(hi, (block * CFG.M + WINDOW + CFG.N) // CFG.N - 1))
    for qtile in cutlass.range(diag_end, edge_start, 1, unroll=1):
        phase, ring_idx, ring_phase, stats, amax = _softmax_tile(
            slab,
            bars,
            tmem_base,
            lse,
            delta,
            row,
            group,
            block,
            head,
            batch,
            sq,
            skv,
            hi,
            qtile,
            s_scale,
            dp_scale,
            delta_scale,
            lse_shift,
            phase,
            ring_idx,
            ring_phase,
            stats,
            amax,
            fold,
            False,
            key_mask,
            thd=thd,
            q_start=q_start,
        )
    if cutlass.const_expr(WINDOW > 0):
        for qtile in cutlass.range(edge_start, hi, 1, unroll=1):
            phase, ring_idx, ring_phase, stats, amax = _softmax_tile(
                slab,
                bars,
                tmem_base,
                lse,
                delta,
                row,
                group,
                block,
                head,
                batch,
                sq,
                skv,
                hi,
                qtile,
                s_scale,
                dp_scale,
                delta_scale,
                lse_shift,
                phase,
                ring_idx,
                ring_phase,
                stats,
                amax,
                fold,
                False,
                key_mask,
                True,
                thd=thd,
                q_start=q_start,
            )
    return phase, ring_idx, ring_phase, stats, amax


@cute.jit
def _softmax_loop(
    slab,
    bars,
    sched,
    tmem_base,
    lse,
    delta,
    descale_q,
    descale_k,
    descale_v,
    descale_s,
    descale_do,
    scale_s_t,
    scale_dp_t,
    amax_dp: Optional[cute.Tensor],
    block,
    head,
    batch,
    sq,
    skv,
    nk,
    nheads,
    batch_heads: cutlass.Constexpr[int],
    swizzle: cutlass.Constexpr[int],
    scale,
    causal: cutlass.Constexpr[bool],
    ratio: cutlass.Constexpr[int] = 1,
    thd=None,
    split: cutlass.Constexpr[int] = 1,
):
    nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
    tid = cute.arch.thread_idx()[0]
    row = tid % CFG.M
    group = tid // CFG.M
    if cutlass.const_expr(MX):
        s_scale = scale
        lse_shift = cutlass.Float32(8.0)
        delta_scale = scale * cutlass.Float32(1.0 / 256.0)
        dp_scale = delta_scale
    else:
        s_scale = scale * _scalar(descale_q) * _scalar(descale_k)
        scale_s = _scalar(scale_s_t)
        scale_dp = _scalar(scale_dp_t)
        lse_shift = cute.math.log2(scale_s)
        delta_scale = scale * _scalar(descale_s) * scale_dp
        dp_scale = delta_scale * _scalar(descale_v) * _scalar(descale_do)
    fold = cutlass.const_expr(amax_dp is not None)
    amax = opaque_f32_zero()
    phase = cutlass.Int32(0)
    ring_idx = cutlass.Int32(0)
    ring_phase = cutlass.Int32(0)
    stats = PipelineState.start()
    sched_state = PipelineState.start()
    valid = cutlass.Int32(1)
    while valid != 0:
        if cutlass.const_expr(not causal):
            _credit(bars.sched_empty[sched_state.idx])
        if cutlass.const_expr(thd is None):
            q_start, seq_q, seq_k = 0, sq, skv
        else:
            q_start, seq_q, seq_k = _seq(thd, batch)
        lo, hi = _unit_bounds(block, seq_q, seq_k, causal, thd)
        _, hq0 = _unit_heads(head, ratio, split)
        for r in cutlass.range(0, ratio // split, 1, unroll=1):
            hq = hq0 + r
            if lo < hi:
                _stat_publish(
                    slab,
                    bars,
                    row,
                    group,
                    stats.idx,
                    lo * CFG.N,
                    seq_q,
                    delta_scale,
                    lse_shift,
                    _stat_load(lse, delta, row, group, lo * CFG.N, seq_q, batch, hq, thd, q_start),
                )
            if (block + 1) * CFG.M > seq_k:
                phase, ring_idx, ring_phase, stats, amax = _softmax_tiles(
                    slab,
                    bars,
                    tmem_base,
                    lse,
                    delta,
                    row,
                    group,
                    block,
                    hq,
                    batch,
                    seq_q,
                    seq_k,
                    lo,
                    hi,
                    s_scale,
                    dp_scale,
                    delta_scale,
                    lse_shift,
                    phase,
                    ring_idx,
                    ring_phase,
                    stats,
                    amax,
                    fold,
                    causal,
                    True,
                    thd=thd,
                    q_start=q_start,
                )
            else:
                phase, ring_idx, ring_phase, stats, amax = _softmax_tiles(
                    slab,
                    bars,
                    tmem_base,
                    lse,
                    delta,
                    row,
                    group,
                    block,
                    hq,
                    batch,
                    seq_q,
                    seq_k,
                    lo,
                    hi,
                    s_scale,
                    dp_scale,
                    delta_scale,
                    lse_shift,
                    phase,
                    ring_idx,
                    ring_phase,
                    stats,
                    amax,
                    fold,
                    causal,
                    False,
                    thd=thd,
                    q_start=q_start,
                )
        if cutlass.const_expr(causal):
            _credit(bars.sched_empty[sched_state.idx])
        block, head, batch, valid, sched_state = _next_tile(sched, bars, sched_state, nheads, nk, causal, swizzle, batch_heads, thd)
    if cutlass.const_expr(fold):
        _fold_amax(amax * (cutlass.Float32(1.0) / scale_dp), amax_dp)


@cute.jit
def _native_epilogue(
    slab, tmem_base, bars, row, live, grad_dtype: cutlass.Constexpr, dk: cutlass.Constexpr[bool], factor, out_scale, amax, fold: cutlass.Constexpr[bool]
):
    plane = CFG.TMEM_DK if cutlass.const_expr(dk) else CFG.TMEM_DV
    cols = CFG.DQK if cutlass.const_expr(dk) else CFG.DV
    fp8_out = cutlass.const_expr(grad_dtype == FP8)
    base = CFG.OUT + (CFG.M * CFG.DV * _bpe(grad_dtype) if cutlass.const_expr(dk) else 0)
    for half in cutlass.range_constexpr(cols // 64):
        vals = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(64)), cutlass.Float32)
        if live:
            vals = _tmem_load(tmem_base + plane + half * 64, 64)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        scaled = _scale_pairs([vals[i] for i in range(64)], factor)
        if cutlass.const_expr(fold):
            amax = fmax_f32(amax, abs_max_tree(scaled))
        if cutlass.const_expr(fp8_out):
            words = _pack_fp8(_scale_pairs(scaled, out_scale))
            if cutlass.const_expr((CFG.QK_SWZ if dk else CFG.V_SWZ) == CFG.NARROW_SWIZZLE_BYTES):
                _store_chunks(slab, base + half * CFG.M * CFG.NARROW_SWIZZLE_BYTES, row, words, 0, 4, CFG.NARROW_SWIZZLE_BYTES)
            else:
                _store_chunks(slab, base + (half // 2) * CFG.M * CFG.SWIZZLE_BYTES, row, words, (half % 2) * 4, 4)
        else:
            words = cutlass.Vector.from_elements(tuple(fp32_to_fp16(scaled[2 * i], scaled[2 * i + 1], dtype=grad_dtype) for i in range(32)), cutlass.Int32)
            _store_chunks(slab, base + half * CFG.M * CFG.SWIZZLE_BYTES, row, words, 0, 8)
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
    if cutlass.const_expr(dk):
        bars.dk_full.arrive()
    else:
        bars.dv_full.arrive()
    return amax


@cute.jit
def _partial_epilogue(slab, tmem_base, bars, row, live, dk: cutlass.Constexpr[bool]):
    """Stage this head split's unscaled fp32 dV or dK rows for the partial store: 32-column 128-byte swizzle boxes, dV at
    OUT and dK after it. The fold applies the descales, the amax and the output cast."""
    plane = CFG.TMEM_DK if cutlass.const_expr(dk) else CFG.TMEM_DV
    cols = CFG.DQK if cutlass.const_expr(dk) else CFG.DV
    base = CFG.OUT + (CFG.M * CFG.DV * 4 if cutlass.const_expr(dk) else 0)
    for half in cutlass.range_constexpr(cols // 64):
        vals = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(64)), cutlass.Float32)
        if live:
            vals = _tmem_load(tmem_base + plane + half * 64, 64)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        for box in cutlass.range_constexpr(2):
            offset = base + (half * 2 + box) * CFG.M * CFG.SWIZZLE_BYTES
            for chunk in cutlass.range_constexpr(8):
                at = offset + row * CFG.SWIZZLE_BYTES + ((row % 8) ^ chunk) * 16
                st_shared_v4(_view(slab, at, cutlass.Float32, 4).data_ptr(), tuple(vals[box * 32 + chunk * 4 + i] for i in range(4)), cutlass.Float32)
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
    if cutlass.const_expr(dk):
        bars.dk_full.arrive()
    else:
        bars.dv_full.arrive()


@cute.jit
def _epilogue_loop(
    slab,
    bars,
    sched,
    tmem_base,
    descale_q,
    descale_s,
    descale_do,
    descale_dp,
    scale_dk_t,
    scale_dv_t,
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    block,
    head,
    batch,
    sq,
    nk,
    nheads,
    batch_heads: cutlass.Constexpr[int],
    swizzle: cutlass.Constexpr[int],
    causal: cutlass.Constexpr[bool],
    grad_dtype: cutlass.Constexpr,
    thd=None,
    split: cutlass.Constexpr[int] = 1,
):
    nvvm.setmaxregister(CFG.EPILOGUE_REGS, nvvm.SetMaxRegisterAction.DECREASE)
    tid = cute.arch.thread_idx()[0]
    row = tid % CFG.M
    if cutlass.const_expr(MX):
        dk_factor = opaque_f32_zero() + cutlass.Float32(1.0)
        dv_factor = opaque_f32_zero() + cutlass.Float32(1.0 / 256.0)
    else:
        dk_factor = _scalar(descale_dp) * _scalar(descale_q)
        dv_factor = _scalar(descale_s) * _scalar(descale_do)
    dk_out = cutlass.Float32(1.0)
    dv_out = cutlass.Float32(1.0)
    if cutlass.const_expr(grad_dtype == FP8):
        dk_out = _scalar(scale_dk_t)
        dv_out = _scalar(scale_dv_t)
    fold_k = cutlass.const_expr(amax_dk is not None)
    fold_v = cutlass.const_expr(amax_dv is not None)
    amax_k = opaque_f32_zero()
    amax_v = opaque_f32_zero()
    done_phase = cutlass.Int32(0)
    out_empty = PipelineState.start(phase=1)
    sched_state = PipelineState.start()
    valid = cutlass.Int32(1)
    while valid != 0:
        _credit(bars.sched_empty[sched_state.idx])
        if cutlass.const_expr(thd is None):
            lo, hi = _bounds(block, sq, causal)
        else:
            q_start, seq_q, seq_k = _seq(thd, batch)
            lo, hi = _unit_bounds(block, seq_q, seq_k, causal, thd)
        _wait_tcgen(bars.dvk_done, done_phase)
        done_phase = done_phase ^ 1
        _wait(bars.dvk_empty, out_empty.phase)
        out_empty = advance(out_empty, 1)
        if cutlass.const_expr(split > 1):
            _partial_epilogue(slab, tmem_base, bars, row, lo < hi, False)
            _partial_epilogue(slab, tmem_base, bars, row, lo < hi, True)
        else:
            amax_v = _native_epilogue(slab, tmem_base, bars, row, lo < hi, grad_dtype, False, dv_factor, dv_out, amax_v, fold_v)
            amax_k = _native_epilogue(slab, tmem_base, bars, row, lo < hi, grad_dtype, True, dk_factor, dk_out, amax_k, fold_k)
        block, head, batch, valid, sched_state = _next_tile(sched, bars, sched_state, nheads, nk, causal, swizzle, batch_heads, thd)
    if cutlass.const_expr(fold_v and split == 1):
        _fold_amax(amax_v, amax_dv)
    if cutlass.const_expr(fold_k and split == 1):
        _fold_amax(amax_k, amax_dk)


@cute.jit
def _service_regs():
    nvvm.setmaxregister(CFG.SERVICE_REGS, nvvm.SetMaxRegisterAction.DECREASE)


@cute.jit
def _ring(slab, base, idx, transpose: cutlass.Constexpr[bool]):
    return _operand(slab, base + idx * CFG.RING_BYTES, FP8, CFG.M, CFG.N, transpose=transpose).desc()


@cute.jit
def _q_scales(slab, tmem_base, idx):
    _sf_copy(tmem_base, CFG.TMEM_SF_Q + idx * CFG.SF_COLS_QK, _sf_tile(slab, CFG.SF_Q + idx * CFG.SF_QK_BYTES, CFG.SF_QK_BYTES).desc(), CFG.SF_COLS_QK // 4)


@cute.jit
def _qt_scales(slab, tmem_base, idx):
    _sf_copy(tmem_base, CFG.TMEM_SF_QT + idx * CFG.SF_COLS_QK, _sf_tile(slab, CFG.SF_QT + idx * CFG.SF_QT_BYTES, CFG.SF_QT_BYTES).desc(), CFG.SF_COLS_QK // 4)


@cute.jit
def _do_scales(slab, tmem_base, idx):
    _sf_copy(tmem_base, CFG.TMEM_SF_DO + idx * CFG.SF_COLS_V, _sf_tile(slab, CFG.SF_DO + idx * CFG.SF_V_BYTES, CFG.SF_V_BYTES).desc(), 1)
    if cutlass.const_expr(not TS):
        _sf_copy(tmem_base, CFG.TMEM_SF_DOT + idx * CFG.SF_COLS_V, _sf_tile(slab, CFG.SF_DOT + idx * CFG.SF_V_BYTES, CFG.SF_V_BYTES).desc(), 1)


@cute.jit
def _dot_scales(slab, tmem_base, idx):
    _sf_copy(tmem_base, CFG.TMEM_SF_DOT + idx * CFG.SF_COLS_V, _sf_tile(slab, CFG.SF_DOT + idx * CFG.SF_V_BYTES, CFG.SF_V_BYTES).desc(), 1)


@cute.jit
def _load_sf_t(slab, offset, desc, tile, plane, bar):
    for g in cutlass.range_constexpr(CFG.SF_COLS_QK // 4):
        tma_load_tile(_sf_tile(slab, offset + g * 512, 512), GmemTileTma(desc)(0, 0, tile, plane, g), bar)


@cute.jit
def _load_t(slab, bars, qt_desc, dot_desc, sf_qt_desc, sf_dot_desc, q_idx, q_phase, do_idx, do_phase, qtile, plane, hq, batch):
    _wait(bars.q_used[q_idx], q_phase ^ 1)
    bars.qt_full[q_idx].arrive(n_bytes=CFG.QT_TX, pred=nvvm.elect_sync())
    tma_load_tile(
        _operand(slab, CFG.Q + q_idx * CFG.Q_STAGE_BYTES, FP8, CFG.N, CFG.DQK, swz=CFG.QK_SWZ),
        GmemTileTma(qt_desc)(0, qtile * CFG.N, hq, batch),
        bars.qt_full[q_idx].smem_ptr,
    )
    _load_sf_t(slab, CFG.SF_QT + q_idx * CFG.SF_QT_BYTES, sf_qt_desc, qtile, plane, bars.qt_full[q_idx].smem_ptr)
    _wait(bars.do_used[do_idx], do_phase ^ 1)
    bars.dot_full[do_idx].arrive(n_bytes=CFG.DOT_TX, pred=nvvm.elect_sync())
    tma_load_tile(
        _operand(slab, CFG.DO + do_idx * CFG.DO_STAGE_BYTES, FP8, CFG.N, CFG.DV, swz=CFG.V_SWZ),
        GmemTileTma(dot_desc)(0, qtile * CFG.N, hq, batch),
        bars.dot_full[do_idx].smem_ptr,
    )
    tma_load_tile(
        _sf_tile(slab, CFG.SF_DOT + do_idx * CFG.SF_V_BYTES, CFG.SF_V_BYTES), GmemTileTma(sf_dot_desc)(0, 0, qtile, plane, 0), bars.dot_full[do_idx].smem_ptr
    )


@cute.jit
def _grad_products(slab, bars, tmem_base, do_state, q_state, qt_state, ring, dvdesc, dkdesc, dv, dk, accumulate, which: cutlass.Constexpr[int] = 0):
    if cutlass.const_expr(which != 2):
        _wait_tcgen(bars.p_full[ring.idx], ring.phase)
        if cutlass.const_expr(TS):
            _wait_tcgen(bars.dot_full[do_state.idx], do_state.phase)
            _dot_scales(slab, tmem_base, do_state.idx)
        dot = _operand(
            slab, CFG.DO + do_state.idx * CFG.DO_STAGE_BYTES + (CFG.DO_BYTES if (MX and not TS) else 0), FP8, CFG.N, CFG.DV, transpose=True, swz=CFG.V_SWZ
        ).desc()
        sf_p = _sf_ptr(tmem_base, CFG.TMEM_SF_P) if MX else None
        sf_dot = _sf_ptr(tmem_base, CFG.TMEM_SF_DOT + do_state.idx * CFG.SF_COLS_V) if MX else None
        if cutlass.const_expr(P_SMEM):
            mma_ss(dvdesc, _ring(slab, CFG.P, ring.idx, False), dot, dv, tmem_sf_a=sf_p, tmem_sf_b=sf_dot, accumulate=accumulate)
        else:
            mma_ts(
                dvdesc,
                nvvm.make_tmem_ptr(tmem_base + CFG.TMEM_P + ring.idx * CFG.P_COLS, cutlass.Int8),
                dot,
                dv,
                tmem_sf_a=sf_p,
                tmem_sf_b=sf_dot,
                accumulate=accumulate,
            )
        _commit(bars.do_empty[do_state.idx])
        _commit(bars.p_empty[ring.idx])
    if cutlass.const_expr(which != 1):
        _wait_tcgen(bars.ds_full[ring.idx], ring.phase)
        if cutlass.const_expr(TS):
            _wait_tcgen(bars.qt_full[q_state.idx], q_state.phase)
            _qt_scales(slab, tmem_base, q_state.idx)
            _sf_copy(tmem_base, CFG.TMEM_SF_DS + ring.idx * CFG.SF_COLS_V, _sf_tile(slab, CFG.SF_DS + ring.idx * 512, 512).desc(), 1)
            qt = _operand(slab, CFG.Q + q_state.idx * CFG.Q_STAGE_BYTES, FP8, CFG.N, CFG.DQK, transpose=True, swz=CFG.QK_SWZ).desc()
        elif cutlass.const_expr(MX):
            _wait_tcgen(bars.qt_full[qt_state.idx], qt_state.phase)
            _qt_scales(slab, tmem_base, qt_state.idx)
            _sf_copy(tmem_base, CFG.TMEM_SF_DS + ring.idx * CFG.SF_COLS_V, _sf_tile(slab, CFG.SF_DS + ring.idx * 512, 512).desc(), 1)
            qt = _operand(slab, CFG.QT + qt_state.idx * CFG.Q_BYTES, FP8, CFG.N, CFG.DQK, transpose=True, swz=CFG.QK_SWZ).desc()
        else:
            qt = _operand(slab, CFG.Q + q_state.idx * CFG.Q_STAGE_BYTES, FP8, CFG.N, CFG.DQK, transpose=True, swz=CFG.QK_SWZ).desc()
        sf_ds = _sf_ptr(tmem_base, CFG.TMEM_SF_DS + ring.idx * CFG.SF_COLS_V) if MX else None
        sf_qt = _sf_ptr(tmem_base, CFG.TMEM_SF_QT + (q_state.idx if TS else qt_state.idx) * CFG.SF_COLS_QK) if MX else None
        mma_ss(dkdesc, _ring(slab, CFG.DS, ring.idx, False), qt, dk, tmem_sf_a=sf_ds, tmem_sf_b=sf_qt, accumulate=accumulate)
        if cutlass.const_expr(MX and not TS):
            _commit(bars.qt_empty[qt_state.idx])
        else:
            _commit(bars.q_empty[q_state.idx])
        _commit(bars.ds_empty[ring.idx])


@cute.jit
def _mma_loop(
    slab,
    bars,
    sched,
    tmem_base,
    block,
    head,
    batch,
    sq,
    nk,
    nheads,
    batch_heads: cutlass.Constexpr[int],
    swizzle: cutlass.Constexpr[int],
    causal: cutlass.Constexpr[bool],
    ratio: cutlass.Constexpr[int] = 1,
    thd=None,
    split: cutlass.Constexpr[int] = 1,
):
    score = _mma_desc(CFG.M, CFG.N, CFG.DQK)
    dpdesc = _mma_desc(CFG.M, CFG.N, CFG.DV)
    dvdesc = _mma_desc(CFG.M, CFG.DV, CFG.N, btranspose=True)
    dkdesc = _mma_desc(CFG.M, CFG.DQK, CFG.N, btranspose=True)
    kd = _operand(slab, CFG.K, FP8, CFG.M, CFG.DQK, swz=CFG.QK_SWZ).desc()
    vd = _operand(slab, CFG.V, FP8, CFG.M, CFG.DV, swz=CFG.V_SWZ).desc()
    s = nvvm.make_tmem_ptr(tmem_base + CFG.TMEM_S, cutlass.Float32)
    dp = nvvm.make_tmem_ptr(tmem_base + CFG.TMEM_DP, cutlass.Float32)
    dpdesc_h = _mma_desc(CFG.M, 64, CFG.DV) if SPLIT_DP else None
    dp_h0 = nvvm.make_tmem_ptr(tmem_base + TMEM_DP_H0, cutlass.Float32)
    dp_h1 = nvvm.make_tmem_ptr(tmem_base + CFG.TMEM_DP + 64, cutlass.Float32)
    dv = nvvm.make_tmem_ptr(tmem_base + CFG.TMEM_DV, cutlass.Float32)
    dk = nvvm.make_tmem_ptr(tmem_base + CFG.TMEM_DK, cutlass.Float32)
    sf_k = _sf_ptr(tmem_base, CFG.TMEM_SF_K) if MX else None
    sf_v = _sf_ptr(tmem_base, CFG.TMEM_SF_V) if MX else None
    if cutlass.const_expr(MX):
        lane = cute.arch.thread_idx()[0] % 32
        one = opaque_i32_zero() + cutlass.Int32(0x7F7F7F7F)
        st_shared_v4(_view(slab, CFG.SF_P + lane * 16, cutlass.Int32, 4).data_ptr(), (one, one, one, one), cutlass.Int32)
        nvvm.fence_proxy("async.shared", space="cta")
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
        _sf_copy(tmem_base, CFG.TMEM_SF_P, _sf_tile(slab, CFG.SF_P, 512).desc(), 1)
    q_state = PipelineState.start()
    qt_state = PipelineState.start()
    do_state = PipelineState.start()
    kv_state = PipelineState.start()
    ring = PipelineState.start()
    sfree_state = PipelineState.start()
    dpempty_state = PipelineState.start()
    sched_state = PipelineState.start()
    valid = cutlass.Int32(1)
    while valid != 0:
        _credit(bars.sched_empty[sched_state.idx])
        if cutlass.const_expr(thd is None):
            lo, hi = _bounds(block, sq, causal)
        else:
            q_start, seq_q, seq_k = _seq(thd, batch)
            lo, hi = _unit_bounds(block, seq_q, seq_k, causal, thd)
        if lo < hi:
            _wait_tcgen(bars.k_full, kv_state.phase)
            if cutlass.const_expr(MX):
                _sf_copy(tmem_base, CFG.TMEM_SF_K, _sf_tile(slab, CFG.SF_K, CFG.SF_QK_BYTES).desc(), CFG.SF_COLS_QK // 4)
            _wait_tcgen(bars.q_full[q_state.idx], q_state.phase)
            if cutlass.const_expr(MX):
                _q_scales(slab, tmem_base, q_state.idx)
            qd = _operand(slab, CFG.Q + q_state.idx * CFG.Q_STAGE_BYTES, FP8, CFG.N, CFG.DQK, swz=CFG.QK_SWZ).desc()
            mma_ss(score, kd, qd, s, tmem_sf_a=sf_k, tmem_sf_b=_sf_ptr(tmem_base, CFG.TMEM_SF_Q + q_state.idx * CFG.SF_COLS_QK) if MX else None)
            _commit(bars.s_done)
            if cutlass.const_expr(TS):
                _commit(bars.q_used[q_state.idx])
            elif cutlass.const_expr(MX):
                _commit(bars.q_empty[q_state.idx])
            _wait_tcgen(bars.v_full, kv_state.phase)
            if cutlass.const_expr(MX):
                _sf_copy(tmem_base, CFG.TMEM_SF_V, _sf_tile(slab, CFG.SF_V, CFG.SF_V_BYTES).desc(), 1)
            kv_state = advance(kv_state, 1)
        else:
            _wait_tcgen(bars.k_full, kv_state.phase)
            _wait_tcgen(bars.v_full, kv_state.phase)
            kv_state = advance(kv_state, 1)
        total = (ratio // split) * (hi - lo)
        t = cutlass.Int32(0)
        prev_q = q_state
        prev_qt = qt_state
        prev_do = do_state
        prev_ring = ring
        for _ in cutlass.range(0, ratio // split, 1, unroll=1):
            for qtile in cutlass.range(lo, hi, 1, unroll=1):
                q_next = advance(q_state, CFG.Q_STAGES)
                _wait_tcgen(bars.do_full[do_state.idx], do_state.phase)
                if cutlass.const_expr(MX):
                    _do_scales(slab, tmem_base, do_state.idx)
                dod = _operand(slab, CFG.DO + do_state.idx * CFG.DO_STAGE_BYTES, FP8, CFG.N, CFG.DV, swz=CFG.V_SWZ).desc()
                if cutlass.const_expr(SPLIT_DP):
                    mma_ss(dpdesc_h, vd, dod, dp_h0)
                    if t > 0:
                        _grad_products(slab, bars, tmem_base, prev_do, prev_q, prev_qt, prev_ring, dvdesc, dkdesc, dv, dk, t > 1, 1)
                    _wait_tcgen(bars.s_free, sfree_state.phase)
                    sfree_state = advance(sfree_state, 1)
                    dod_h1 = _operand(slab, CFG.DO + do_state.idx * CFG.DO_STAGE_BYTES + 64 * CFG.V_SWZ, FP8, 64, CFG.DV, swz=CFG.V_SWZ).desc()
                    mma_ss(dpdesc_h, vd, dod_h1, dp_h1)
                    _commit(bars.dp_done)
                    if cutlass.const_expr(TS):
                        _commit(bars.do_used[do_state.idx])
                    if t > 0:
                        _grad_products(slab, bars, tmem_base, prev_do, prev_q, prev_qt, prev_ring, dvdesc, dkdesc, dv, dk, t > 1, 2)
                else:
                    _wait_tcgen(bars.s_free, sfree_state.phase)
                    sfree_state = advance(sfree_state, 1)
                    mma_ss(dpdesc, vd, dod, dp, tmem_sf_a=sf_v, tmem_sf_b=_sf_ptr(tmem_base, CFG.TMEM_SF_DO + do_state.idx * CFG.SF_COLS_V) if MX else None)
                    _commit(bars.dp_done)
                    if cutlass.const_expr(TS):
                        _commit(bars.do_used[do_state.idx])
                    if t > 0:
                        _grad_products(slab, bars, tmem_base, prev_do, prev_q, prev_qt, prev_ring, dvdesc, dkdesc, dv, dk, t > 1)
                _wait_tcgen(bars.dp_empty, dpempty_state.phase)
                dpempty_state = advance(dpempty_state, 1)
                if t + 1 < total:
                    _wait_tcgen(bars.q_full[q_next.idx], q_next.phase)
                    if cutlass.const_expr(MX):
                        _q_scales(slab, tmem_base, q_next.idx)
                    qd_next = _operand(slab, CFG.Q + q_next.idx * CFG.Q_STAGE_BYTES, FP8, CFG.N, CFG.DQK, swz=CFG.QK_SWZ).desc()
                    mma_ss(score, kd, qd_next, s, tmem_sf_a=sf_k, tmem_sf_b=_sf_ptr(tmem_base, CFG.TMEM_SF_Q + q_next.idx * CFG.SF_COLS_QK) if MX else None)
                    _commit(bars.s_done)
                    if cutlass.const_expr(TS):
                        _commit(bars.q_used[q_next.idx])
                    elif cutlass.const_expr(MX):
                        _commit(bars.q_empty[q_next.idx])
                prev_q = q_state
                prev_qt = qt_state
                prev_do = do_state
                prev_ring = ring
                q_state = q_next
                if cutlass.const_expr(MX and not TS):
                    qt_state = advance(qt_state, CFG.QT_STAGES)
                do_state = advance(do_state, CFG.DO_STAGES)
                ring = advance(ring, CFG.P_STAGES)
                t = t + 1
        if lo < hi:
            _grad_products(slab, bars, tmem_base, prev_do, prev_q, prev_qt, prev_ring, dvdesc, dkdesc, dv, dk, total > 1)
        _commit(bars.dvk_done)
        block, head, batch, valid, sched_state = _next_tile(sched, bars, sched_state, nheads, nk, causal, swizzle, batch_heads, thd)


@cute.jit
def _load_loop(
    slab,
    bars,
    sched,
    q_desc,
    k_desc,
    v_desc,
    do_desc,
    qt_desc,
    dot_desc,
    sf_q_desc,
    sf_qt_desc,
    sf_k_desc,
    sf_v_desc,
    sf_do_desc,
    sf_dot_desc,
    block,
    head,
    batch,
    sq,
    nk,
    nheads,
    batch_heads: cutlass.Constexpr[int],
    swizzle: cutlass.Constexpr[int],
    causal: cutlass.Constexpr[bool],
    ratio: cutlass.Constexpr[int] = 1,
    thd=None,
    split: cutlass.Constexpr[int] = 1,
):
    q_state = PipelineState.start(phase=1)
    qt_state = PipelineState.start(phase=1)
    do_state = PipelineState.start(phase=1)
    kv_state = PipelineState.start(phase=1)
    sched_state = PipelineState.start()
    pending = cutlass.Int32(0)
    pq_idx, pq_phase, pd_idx, pd_phase = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
    pqtile, phq, pplane = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
    valid = cutlass.Int32(1)
    while valid != 0:
        _credit(bars.sched_empty[sched_state.idx])
        if cutlass.const_expr(thd is None):
            lo, hi = _bounds(block, sq, causal)
        else:
            q_start, seq_q, seq_k = _seq(thd, batch)
            lo, hi = _unit_bounds(block, seq_q, seq_k, causal, thd)
        kv, hq0 = _unit_heads(head, ratio, split)
        _wait(bars.k_empty, kv_state.phase)
        kv_state = advance(kv_state, 1)
        if lo < hi:
            if cutlass.const_expr(thd is not None):
                n_batch = thd.origins.shape[1]
                for slot in cutlass.range_constexpr(4):
                    tma_tensormap_acquire(_map_ptr(thd.maps, batch, n_batch, (MAP_Q_THD, MAP_K_THD, MAP_V_THD, MAP_DO_THD)[slot]))
            bars.k_full.arrive(n_bytes=CFG.K_TX, pred=nvvm.elect_sync())
            tma_load_tile(
                _operand(slab, CFG.K, FP8, CFG.M, CFG.DQK, swz=CFG.QK_SWZ),
                _src(k_desc, thd, batch, MAP_K_THD, 0, block * CFG.M, kv),
                bars.k_full.smem_ptr,
                acquire=thd is None,
            )
            if cutlass.const_expr(MX):
                tma_load_tile(_sf_tile(slab, CFG.SF_K, CFG.SF_QK_BYTES), GmemTileTma(sf_k_desc)(0, 0, block, kv, batch), bars.k_full.smem_ptr)
            bars.v_full.arrive(n_bytes=CFG.V_TX, pred=nvvm.elect_sync())
            tma_load_tile(
                _operand(slab, CFG.V, FP8, CFG.M, CFG.DV, swz=CFG.V_SWZ),
                _src(v_desc, thd, batch, MAP_V_THD, 0, block * CFG.M, kv),
                bars.v_full.smem_ptr,
                acquire=thd is None,
            )
            if cutlass.const_expr(MX):
                tma_load_tile(_sf_tile(slab, CFG.SF_V, CFG.SF_V_BYTES), GmemTileTma(sf_v_desc)(0, 0, block, kv, batch), bars.v_full.smem_ptr)
        else:
            bars.k_full.arrive(n_bytes=0, pred=nvvm.elect_sync())
            bars.v_full.arrive(n_bytes=0, pred=nvvm.elect_sync())
        for r in cutlass.range(0, ratio // split, 1, unroll=1):
            hq = hq0 + r
            for qtile in cutlass.range(lo, hi, 1, unroll=1):
                _wait(bars.q_empty[q_state.idx], q_state.phase)
                bars.q_full[q_state.idx].arrive(n_bytes=CFG.Q_TX, pred=nvvm.elect_sync())
                q_base = CFG.Q + q_state.idx * CFG.Q_STAGE_BYTES
                tma_load_tile(
                    _operand(slab, q_base, FP8, CFG.N, CFG.DQK, swz=CFG.QK_SWZ),
                    _src(q_desc, thd, batch, MAP_Q_THD, 0, qtile * CFG.N, hq),
                    bars.q_full[q_state.idx].smem_ptr,
                    acquire=thd is None,
                )
                if cutlass.const_expr(MX):
                    tma_load_tile(
                        _sf_tile(slab, CFG.SF_Q + q_state.idx * CFG.SF_QK_BYTES, CFG.SF_QK_BYTES),
                        GmemTileTma(sf_q_desc)(0, 0, qtile, hq, batch),
                        bars.q_full[q_state.idx].smem_ptr,
                    )
                _wait(bars.do_empty[do_state.idx], do_state.phase)
                bars.do_full[do_state.idx].arrive(n_bytes=CFG.DO_TX, pred=nvvm.elect_sync())
                do_base = CFG.DO + do_state.idx * CFG.DO_STAGE_BYTES
                tma_load_tile(
                    _operand(slab, do_base, FP8, CFG.N, CFG.DV, swz=CFG.V_SWZ),
                    _src(do_desc, thd, batch, MAP_DO_THD, 0, qtile * CFG.N, hq),
                    bars.do_full[do_state.idx].smem_ptr,
                    acquire=thd is None,
                )
                if cutlass.const_expr(MX):
                    tma_load_tile(
                        _sf_tile(slab, CFG.SF_DO + do_state.idx * CFG.SF_V_BYTES, CFG.SF_V_BYTES),
                        GmemTileTma(sf_do_desc)(0, 0, qtile, hq, batch),
                        bars.do_full[do_state.idx].smem_ptr,
                    )
                if cutlass.const_expr(TS):
                    if pending != 0:
                        _load_t(slab, bars, qt_desc, dot_desc, sf_qt_desc, sf_dot_desc, pq_idx, pq_phase, pd_idx, pd_phase, pqtile, pplane, phq, batch)
                    pending = cutlass.Int32(1)
                    pq_idx, pq_phase, pd_idx, pd_phase = q_state.idx, q_state.phase, do_state.idx, do_state.phase
                    pqtile, phq = qtile, hq
                    pplane = batch * (nheads * (ratio // split)) + hq
                elif cutlass.const_expr(MX):
                    tma_load_tile(
                        _operand(slab, do_base + CFG.DO_BYTES, FP8, CFG.N, CFG.DV, swz=CFG.V_SWZ),
                        GmemTileTma(dot_desc)(0, qtile * CFG.N, hq, batch),
                        bars.do_full[do_state.idx].smem_ptr,
                    )
                    tma_load_tile(
                        _sf_tile(slab, CFG.SF_DOT + do_state.idx * CFG.SF_V_BYTES, CFG.SF_V_BYTES),
                        GmemTileTma(sf_dot_desc)(0, 0, qtile, batch * (nheads * (ratio // split)) + hq, 0),
                        bars.do_full[do_state.idx].smem_ptr,
                    )
                    _wait(bars.qt_empty[qt_state.idx], qt_state.phase)
                    bars.qt_full[qt_state.idx].arrive(n_bytes=CFG.QT_TX, pred=nvvm.elect_sync())
                    tma_load_tile(
                        _operand(slab, CFG.QT + qt_state.idx * CFG.Q_BYTES, FP8, CFG.N, CFG.DQK, swz=CFG.QK_SWZ),
                        GmemTileTma(qt_desc)(0, qtile * CFG.N, hq, batch),
                        bars.qt_full[qt_state.idx].smem_ptr,
                    )
                    _load_sf_t(
                        slab,
                        CFG.SF_QT + qt_state.idx * CFG.SF_QT_BYTES,
                        sf_qt_desc,
                        qtile,
                        batch * (nheads * (ratio // split)) + hq,
                        bars.qt_full[qt_state.idx].smem_ptr,
                    )
                    qt_state = advance(qt_state, CFG.QT_STAGES)
                q_state = advance(q_state, CFG.Q_STAGES)
                do_state = advance(do_state, CFG.DO_STAGES)
        if cutlass.const_expr(TS):
            if pending != 0:
                _load_t(slab, bars, qt_desc, dot_desc, sf_qt_desc, sf_dot_desc, pq_idx, pq_phase, pd_idx, pd_phase, pqtile, pplane, phq, batch)
            pending = cutlass.Int32(0)
        block, head, batch, valid, sched_state = _next_tile(sched, bars, sched_state, nheads, nk, causal, swizzle, batch_heads, thd)


@cute.jit
def _store_loop(
    slab,
    bars,
    sched,
    dk_desc,
    dv_desc,
    block,
    head,
    batch,
    sq,
    nk,
    nheads,
    batch_heads: cutlass.Constexpr[int],
    swizzle: cutlass.Constexpr[int],
    causal: cutlass.Constexpr[bool],
    grad_dtype: cutlass.Constexpr,
    thd=None,
    split: cutlass.Constexpr[int] = 1,
):
    dk_swz = CFG.QK_SWZ if cutlass.const_expr(grad_dtype == FP8) else CFG.SWIZZLE_BYTES
    dv_swz = CFG.V_SWZ if cutlass.const_expr(grad_dtype == FP8) else CFG.SWIZZLE_BYTES
    out_state = PipelineState.start()
    sched_state = PipelineState.start()
    valid = cutlass.Int32(1)
    while valid != 0:
        _credit(bars.sched_empty[sched_state.idx])
        _wait(bars.dv_full, out_state.phase)
        if cutlass.const_expr(split > 1):
            # fp32 partial planes: plane = batch * split + part, rows over the 128-rounded S_kv
            plane = batch * split + head % split
            tma_store_tile(_operand(slab, CFG.OUT, cutlass.Float32, CFG.M, CFG.DV), GmemTileTma(dv_desc)(0, block * CFG.M, head // split, plane))
        elif cutlass.const_expr(thd is None):
            tma_store_tile(_operand(slab, CFG.OUT, grad_dtype, CFG.M, CFG.DV, swz=dv_swz), GmemTileTma(dv_desc)(0, block * CFG.M, head, batch))
        else:
            # A key block past its sequence stores nothing: an empty sequence's map has extent 1, not 0.
            q_start, seq_q, seq_k = _seq(thd, batch)
            if block * CFG.M < seq_k:
                tma_store_tile(_operand(slab, CFG.OUT, grad_dtype, CFG.M, CFG.DV, swz=dv_swz), _src(dv_desc, thd, batch, MAP_DV_THD, 0, block * CFG.M, head))
        _wait(bars.dk_full, out_state.phase)
        if cutlass.const_expr(split > 1):
            plane = batch * split + head % split
            tma_store_tile(
                _operand(slab, CFG.OUT + CFG.M * CFG.DV * 4, cutlass.Float32, CFG.M, CFG.DQK), GmemTileTma(dk_desc)(0, block * CFG.M, head // split, plane)
            )
        elif cutlass.const_expr(thd is None):
            tma_store_tile(
                _operand(slab, CFG.OUT + CFG.M * CFG.DV * _bpe(grad_dtype), grad_dtype, CFG.M, CFG.DQK, swz=dk_swz),
                GmemTileTma(dk_desc)(0, block * CFG.M, head, batch),
            )
        else:
            q_start, seq_q, seq_k = _seq(thd, batch)
            if block * CFG.M < seq_k:
                tma_store_tile(
                    _operand(slab, CFG.OUT + CFG.M * CFG.DV * _bpe(grad_dtype), grad_dtype, CFG.M, CFG.DQK, swz=dk_swz),
                    _src(dk_desc, thd, batch, MAP_DK_THD, 0, block * CFG.M, head),
                )
        out_state = advance(out_state, 1)
        tma_store_commit()
        tma_store_wait(0)
        bars.dvk_empty.arrive()
        bars.k_empty.arrive()
        block, head, batch, valid, sched_state = _next_tile(sched, bars, sched_state, nheads, nk, causal, swizzle, batch_heads, thd)


@cute.jit
def _scheduler_loop(bars, sched):
    state = PipelineState.start()
    valid = cutlass.Int32(1)
    while valid != 0:
        _wait(bars.sched_empty[state.idx], state.phase)
        if nvvm.elect_sync():
            bars.sched_full[state.idx].arrive(n_bytes=16)
            nvvm.clusterlaunchcontrol_try_cancel(sched.tile_id_smem.subview(state.idx * 8), bars.sched_full[state.idx].smem_ptr, multicast=1)
        nvvm.fence_proxy("async.shared", space="cta")
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
        _wait(bars.sched_full[state.idx], state.phase)
        _, _, valid = read_clc_payload(sched, state.idx * 8, warp_broadcast=True)
        state = advance(state, CFG.SCHED_STAGES)


@cute.kernel
def bprop_d192_dkdv_fp8_kernel(
    q_desc: cutlass.GridConstant[tmap.TensorMap],
    k_desc: cutlass.GridConstant[tmap.TensorMap],
    v_desc: cutlass.GridConstant[tmap.TensorMap],
    do_desc: cutlass.GridConstant[tmap.TensorMap],
    dk_desc: cutlass.GridConstant[tmap.TensorMap],
    dv_desc: cutlass.GridConstant[tmap.TensorMap],
    qt_desc: cutlass.GridConstant[tmap.TensorMap],
    dot_desc: cutlass.GridConstant[tmap.TensorMap],
    sf_q_desc: cutlass.GridConstant[tmap.TensorMap],
    sf_qt_desc: cutlass.GridConstant[tmap.TensorMap],
    sf_k_desc: cutlass.GridConstant[tmap.TensorMap],
    sf_v_desc: cutlass.GridConstant[tmap.TensorMap],
    sf_do_desc: cutlass.GridConstant[tmap.TensorMap],
    sf_dot_desc: cutlass.GridConstant[tmap.TensorMap],
    lse: cute.Tensor,
    delta: cute.Tensor,
    descale_q: Optional[cute.Tensor],
    descale_k: Optional[cute.Tensor],
    descale_v: Optional[cute.Tensor],
    descale_s: Optional[cute.Tensor],
    scale_s: Optional[cute.Tensor],
    descale_do: Optional[cute.Tensor],
    descale_dp: Optional[cute.Tensor],
    scale_dk: Optional[cute.Tensor],
    scale_dv: Optional[cute.Tensor],
    scale_dp: Optional[cute.Tensor],
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    sq: cutlass.Int32,
    skv: cutlass.Int32,
    nheads: cutlass.Int32,
    batch_heads: cutlass.Constexpr[int],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    swizzle: cutlass.Constexpr[int],
    grad_dtype: cutlass.Constexpr,
    ratio: cutlass.Constexpr[int] = 1,
    thd_maps: Optional[cute.Tensor] = None,
    thd_meta: Optional[cute.Tensor] = None,
    thd_origins: Optional[cute.Tensor] = None,
    stats_origin: cutlass.Constexpr[int] = -1,
    split: cutlass.Constexpr[int] = 1,
):
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    x, y, z = cute.arch.block_idx()
    nk = (skv + CFG.M - 1) // CFG.M
    # Packed THD (thd_meta bound): a 3D (key block, KV head, sequence) grid; sq / skv carry the envelopes.
    thd = None if cutlass.const_expr(thd_meta is None) else Thd(thd_maps, thd_meta, thd_origins, stats_origin)
    if cutlass.const_expr(causal and thd is None):
        block, head, batch = _decode_flat(x, nheads, nk, swizzle, batch_heads)
    else:
        block, head, batch = x, y, z
    slab = cutlass.Array(cutlass.Uint8, CFG.SMEM_BYTES, alignment=1024, space=cutlass.AddressSpace.smem)
    bars = _bars(slab)
    tmem_slot = _view(slab, CFG.TMEM_HANDLE, cutlass.Int32, 1, alignment=4)
    sched_words = _view(slab, CFG.SCHED_PAYLOAD, cutlass.Int32, 16, alignment=16)
    sched = Sched(bars.sched_full.base_ptr, bars.sched_empty.base_ptr, sched_words, x, y, z)
    if warp == 0:
        if cutlass.const_expr(SPLIT_DP):
            nvvm.tcgen05_alloc(tmem_slot, cutlass.Int32(TMEM_ALLOC_COLS), is_exclusive=True, group=nvvm.CTAGroup.CTA_1)
        else:
            nvvm.tcgen05_alloc(tmem_slot, cutlass.Int32(TMEM_ALLOC_COLS), group=nvvm.CTAGroup.CTA_1)
        nvvm.tcgen05_relinquish_alloc_permit(group=nvvm.CTAGroup.CTA_1)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
        if nvvm.elect_sync():
            for i in cutlass.range_constexpr(len(bars)):
                for stage in cutlass.range_constexpr(bars[i].stages):
                    bars[i][stage].init()
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    tmem_base = tmem_slot.load()
    # All four service warps must execute the same warpgroup-aligned
    # register release before diverging into their individual roles.
    if warp >= 12:
        _service_regs()
    if warp < 8:
        _softmax_loop(
            slab,
            bars,
            sched,
            tmem_base,
            lse,
            delta,
            descale_q,
            descale_k,
            descale_v,
            descale_s,
            descale_do,
            scale_s,
            scale_dp,
            amax_dp,
            block,
            head,
            batch,
            sq,
            skv,
            nk,
            nheads,
            batch_heads,
            swizzle,
            scale,
            causal,
            ratio,
            thd,
            split,
        )
    elif warp < 12:
        _epilogue_loop(
            slab,
            bars,
            sched,
            tmem_base,
            descale_q,
            descale_s,
            descale_do,
            descale_dp,
            scale_dk,
            scale_dv,
            amax_dk,
            amax_dv,
            block,
            head,
            batch,
            sq,
            nk,
            nheads,
            batch_heads,
            swizzle,
            causal,
            grad_dtype,
            thd,
            split,
        )
    elif warp == 12:
        _mma_loop(slab, bars, sched, tmem_base, block, head, batch, sq, nk, nheads, batch_heads, swizzle, causal, ratio, thd, split)
    elif warp == 13:
        _load_loop(
            slab,
            bars,
            sched,
            q_desc,
            k_desc,
            v_desc,
            do_desc,
            qt_desc,
            dot_desc,
            sf_q_desc,
            sf_qt_desc,
            sf_k_desc,
            sf_v_desc,
            sf_do_desc,
            sf_dot_desc,
            block,
            head,
            batch,
            sq,
            nk,
            nheads,
            batch_heads,
            swizzle,
            causal,
            ratio,
            thd,
            split,
        )
    elif warp == 14:
        _store_loop(slab, bars, sched, dk_desc, dv_desc, block, head, batch, sq, nk, nheads, batch_heads, swizzle, causal, grad_dtype, thd, split)
    else:
        _scheduler_loop(bars, sched)
    nvvm.barrier_cta_sync()
    if warp == 0:
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
        nvvm.tcgen05_dealloc(nvvm.make_tmem_ptr(tmem_slot.load(), cutlass.Int8), cutlass.Int32(TMEM_ALLOC_COLS), group=nvvm.CTAGroup.CTA_1)


bprop_d192_dkdv_fp8_kernel.set_name_prefix("cudnn")


@cute.jit
def host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    descale_q: Optional[cute.Tensor],
    descale_k: Optional[cute.Tensor],
    descale_v: Optional[cute.Tensor],
    descale_s: Optional[cute.Tensor],
    scale_s: Optional[cute.Tensor],
    descale_do: Optional[cute.Tensor],
    descale_dp: Optional[cute.Tensor],
    scale_dk: Optional[cute.Tensor],
    scale_dv: Optional[cute.Tensor],
    scale_dp: Optional[cute.Tensor],
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
    ratio: cutlass.Constexpr[int] = 1,
    qt: Optional[cute.Tensor] = None,
    dot: Optional[cute.Tensor] = None,
    sf_q: Optional[cute.Tensor] = None,
    sf_qt: Optional[cute.Tensor] = None,
    sf_k: Optional[cute.Tensor] = None,
    sf_v: Optional[cute.Tensor] = None,
    sf_do: Optional[cute.Tensor] = None,
    sf_dot: Optional[cute.Tensor] = None,
    split: cutlass.Constexpr[int] = 1,
    dk_part: Optional[cute.Tensor] = None,
    dv_part: Optional[cute.Tensor] = None,
):
    """``split`` > 1 gives each (key block, KV head) ``split`` CTAs, each walking ``ratio // split`` of the group's query heads
    into fp32 partial planes ``[batch * split, rows, H_kv, D]`` (``dk_part`` / ``dv_part``); a fold sums them in plane
    order, so the bytes do not depend on the schedule."""
    if cutlass.const_expr(q.element_type != FP8 or k.element_type != FP8 or v.element_type != FP8 or do.element_type != FP8):
        raise ValueError("dense d192 fp8 dK / dV requires E4M3 Q/K/V/dO")
    grad_dtype = dk.element_type
    if cutlass.const_expr(grad_dtype not in (FP8,) + HALF_DTYPES or dv.element_type != grad_dtype):
        raise ValueError("dense d192 fp8 dK / dV requires E4M3, BF16 or FP16 dK/dV of one dtype")
    if cutlass.const_expr(
        q.shape[3] != CFG.DQK
        or k.shape[3] != CFG.DQK
        or v.shape[3] != CFG.DV
        or do.shape[3] != CFG.DV
        or dk.shape[3] != CFG.DQK
        or dv.shape[3] != CFG.DV
        or q.shape[2] != k.shape[2] * ratio
        or dk.shape[2] != k.shape[2]
    ):
        raise ValueError("dense fp8 dK / dV requires the configured D_QK / D_V with H_q = ratio * H_kv and per-KV-head dK/dV")
    if cutlass.const_expr(q.shape[1] <= 0 or k.shape[1] <= 0):
        raise ValueError("dense d192 fp8 dK / dV requires positive Sq/Skv")
    if cutlass.const_expr(split > 1):
        if cutlass.const_expr(MX or ratio % split != 0 or dk_part is None or dv_part is None):
            raise ValueError("the dK / dV head split runs per-tensor FP8 with split dividing the group ratio and fp32 partial planes")
        if cutlass.const_expr(CFG.OUT + CFG.M * (CFG.DQK + CFG.DV) * 4 > CFG.STATS):
            raise ValueError("the dK / dV head split stages fp32 tiles that do not fit this head dimension's output region")
        if cutlass.const_expr(
            dk_part.element_type != cutlass.Float32
            or tuple(dk_part.shape) != (q.shape[0] * split, (k.shape[1] + CFG.M - 1) // CFG.M * CFG.M, k.shape[2], CFG.DQK)
            or tuple(dv_part.shape) != (q.shape[0] * split, (k.shape[1] + CFG.M - 1) // CFG.M * CFG.M, k.shape[2], CFG.DV)
        ):
            raise ValueError("the dK / dV head split needs fp32 partial planes [batch * split, 128-rounded S_kv, H_kv, D]")
    units = k.shape[2] * split
    nk = (k.shape[1] + CFG.M - 1) // CFG.M
    heads_per_l2 = (L2_MIB * 1024 * 1024) // (q.shape[1] * (CFG.DQK + CFG.DV) * CFG.BPE)
    swizzle = 1 << (heads_per_l2.bit_length() - 1) if heads_per_l2 > 0 else 1
    grid = (nk * units * q.shape[0], 1, 1) if causal else (nk, units, q.shape[0])
    q_map = _tensor_map(q, CFG.N, CFG.QK_BOX, CFG.QK_SWZ)
    do_map = _tensor_map(do, CFG.N, CFG.V_BOX, CFG.V_SWZ)
    if cutlass.const_expr(MX):
        qt_map = _tensor_map(qt, CFG.N, CFG.QK_BOX, CFG.QK_SWZ)
        dot_map = _tensor_map(dot, CFG.N, CFG.V_BOX, CFG.V_SWZ)
        sf_maps = (_sf_map(sf_q), _sf_map(sf_qt), _sf_map(sf_k), _sf_map(sf_v), _sf_map(sf_do), _sf_map(sf_dot))
    else:
        qt_map = q_map
        dot_map = do_map
        sf_maps = (q_map,) * 6
    if cutlass.const_expr(split > 1):
        dk_map = _tensor_map(dk_part, CFG.M, _box(cutlass.Float32))
        dv_map = _tensor_map(dv_part, CFG.M, _box(cutlass.Float32))
    elif cutlass.const_expr(grad_dtype == FP8):
        dk_map = _tensor_map(dk, CFG.M, CFG.QK_BOX, CFG.QK_SWZ)
        dv_map = _tensor_map(dv, CFG.M, CFG.V_BOX, CFG.V_SWZ)
    else:
        dk_map = _tensor_map(dk, CFG.M, _box(grad_dtype))
        dv_map = _tensor_map(dv, CFG.M, _box(grad_dtype))
    bprop_d192_dkdv_fp8_kernel(
        q_map,
        _tensor_map(k, CFG.M, CFG.QK_BOX, CFG.QK_SWZ),
        _tensor_map(v, CFG.M, CFG.V_BOX, CFG.V_SWZ),
        do_map,
        dk_map,
        dv_map,
        qt_map,
        dot_map,
        sf_maps[0],
        sf_maps[1],
        sf_maps[2],
        sf_maps[3],
        sf_maps[4],
        sf_maps[5],
        lse,
        delta,
        descale_q,
        descale_k,
        descale_v,
        descale_s,
        scale_s,
        descale_do,
        descale_dp,
        scale_dk,
        scale_dv,
        scale_dp,
        amax_dk,
        amax_dv,
        amax_dp,
        q.shape[1],
        k.shape[1],
        units,
        q.shape[0] * units,
        scale,
        causal,
        swizzle,
        grad_dtype,
        ratio,
        None,
        None,
        None,
        -1,
        split,
    ).launch(grid=grid, block=(CFG.THREADS, 1, 1), stream=stream, min_blocks_per_mp=1)
    if cutlass.const_expr(split > 1):
        fp8_out = cutlass.const_expr(grad_dtype == FP8)
        fold_split_fp8_host(dv_part, dv, descale_s, descale_do, scale_dv if fp8_out else None, amax_dv, split, stream)
        fold_split_fp8_host(dk_part, dk, descale_dp, descale_q, scale_dk if fp8_out else None, amax_dk, split, stream)


@cute.jit
def thd_templates(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, do: cute.Tensor, dq: cute.Tensor, dk: cute.Tensor, dv: cute.Tensor):
    """The seven packed ``[1, T, H, D]`` template maps ``setup_thd_d128_kernel`` clips per sequence, with the boxes both pair kernels
    load / store (``M == N``, so the dK/dV and dQ kernels share each map)."""
    grad_dtype = dk.element_type
    if cutlass.const_expr(CFG.M != CFG.N or MX):
        raise ValueError("the packed THD pair runs per-tensor FP8 at M == N")
    return (
        _tensor_map(q, CFG.N, CFG.QK_BOX, CFG.QK_SWZ),
        _tensor_map(k, CFG.M, CFG.QK_BOX, CFG.QK_SWZ),
        _tensor_map(v, CFG.M, CFG.V_BOX, CFG.V_SWZ),
        _tensor_map(do, CFG.N, CFG.V_BOX, CFG.V_SWZ),
        (
            _tensor_map(dq, CFG.M, CFG.QK_BOX, CFG.QK_SWZ)
            if cutlass.const_expr(grad_dtype == FP8)
            else _tensor_map(dq, CFG.M, CFG.SWIZZLE_BYTES // _bpe(grad_dtype))
        ),
        _tensor_map(dk, CFG.M, CFG.QK_BOX, CFG.QK_SWZ) if cutlass.const_expr(grad_dtype == FP8) else _tensor_map(dk, CFG.M, _box(grad_dtype)),
        _tensor_map(dv, CFG.M, _box(grad_dtype)),
    )


@cute.jit
def host_thd(
    templates,
    lse: cute.Tensor,
    delta: cute.Tensor,
    maps: cute.Tensor,
    meta: cute.Tensor,
    origins: cute.Tensor,
    descale_q: Optional[cute.Tensor],
    descale_k: Optional[cute.Tensor],
    descale_v: Optional[cute.Tensor],
    descale_s: Optional[cute.Tensor],
    scale_s: Optional[cute.Tensor],
    descale_do: Optional[cute.Tensor],
    descale_dp: Optional[cute.Tensor],
    scale_dk: Optional[cute.Tensor],
    scale_dv: Optional[cute.Tensor],
    scale_dp: Optional[cute.Tensor],
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    max_sq: cutlass.Int32,
    max_skv: cutlass.Int32,
    heads_kv: cutlass.Constexpr[int],
    stats_origin: cutlass.Constexpr[int],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    grad_dtype: cutlass.Constexpr,
    stream: cuda.CUstream,
    ratio: cutlass.Constexpr[int] = 1,
):
    """Packed THD dK / dV: one CTA per (key block of the KV envelope, KV head, sequence); every load and store goes through the
    sequence's clipped map, so a tail tile zero-fills and a block past its sequence stores nothing."""
    n_batch = origins.shape[1]
    nk = cute.math.max((max_skv + CFG.M - 1) // CFG.M, cutlass.Int32(1))
    q_map, k_map, v_map, do_map, _, dk_map, dv_map = templates
    bprop_d192_dkdv_fp8_kernel(
        q_map,
        k_map,
        v_map,
        do_map,
        dk_map,
        dv_map,
        q_map,
        do_map,
        q_map,
        q_map,
        q_map,
        q_map,
        q_map,
        q_map,
        lse,
        delta,
        descale_q,
        descale_k,
        descale_v,
        descale_s,
        scale_s,
        descale_do,
        descale_dp,
        scale_dk,
        scale_dv,
        scale_dp,
        amax_dk,
        amax_dv,
        amax_dp,
        max_sq,
        max_skv,
        heads_kv,
        n_batch * heads_kv,
        scale,
        causal,
        1,
        grad_dtype,
        ratio,
        maps,
        meta,
        origins,
        stats_origin,
    ).launch(grid=(nk, heads_kv, n_batch), block=(CFG.THREADS, 1, 1), stream=stream, min_blocks_per_mp=1)
