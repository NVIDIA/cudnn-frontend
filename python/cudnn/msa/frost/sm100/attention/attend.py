# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MSA attention pipeline of one (8-token group, KV head) tile: TMA staging, tcgen05 QK and PV MMAs in 64-key
halves, masked online softmax and output rescaling, and the epilogue.
"""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Boolean, Float32, Int32, Int64
from cutlass.experimental import cuda as cuda_exp
from cutlass.experimental import primitives as prims

from .common import (
    _BOX,
    _BOX_ELEMS,
    _GROUP,
    _K_READY,
    _LN_2,
    _O_READY,
    _P_READY,
    _Q_READY,
    _S_READY,
    _TILE,
    _TOKENS,
    _V_READY,
    _descriptor,
    _max3,
    _pack_bf16,
    _wait,
    softmax_live_rows,
)
from .schedule import read_union_record

_CHUNK = 64


_CHUNK_BOX = _CHUNK * _BOX


_O_PIECE = 32


_O_PACK = 8


@cute.jit
def _rescale_output(row_band, col, factor):
    for chunk in cutlass.range_constexpr(_TILE // _O_PIECE):
        tile = prims.TmemAddr.from_row_col(row_band, col + chunk * _O_PIECE).as_ptr(Float32)
        values = prims.tcgen05_ld("32x32b", tile, num=_O_PIECE)
        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
        scaled = cutlass.Array(Float32, _O_PIECE)
        for index in cutlass.range_constexpr(_O_PIECE):
            scaled[index] = values[index] * factor
        prims.tcgen05_st("32x32b", tile, scaled.load(vector_size=_O_PIECE))


@cute.jit
def _drain(row_band, col, output, lse, token, head, tid, end, origin, mass, produced, q_heads: cutlass.Constexpr):
    query = token + tid // _GROUP
    row = Int64(query) * q_heads + head * _GROUP + tid % _GROUP
    valid = mass > Float32(0.0)
    inv = Float32(cutlass.select_(valid, cute.arch.rcp_approx(mass), Float32(0.0)))
    if query < end:
        natural = (origin + cute.math.log2(mass, fastmath=True)) * Float32(_LN_2)
        (lse + row).store(Float32(cutlass.select_(valid, natural, Float32(float("-inf")))))
    for chunk in cutlass.range_constexpr(_TILE // _O_PIECE):
        values = cutlass.Array(Float32, _O_PIECE)
        if produced:
            tmem = prims.TmemAddr.from_row_col(row_band, col + chunk * _O_PIECE).as_ptr(Float32)
            raw = prims.tcgen05_ld("32x32b", tmem, num=_O_PIECE)
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            for index in cutlass.range_constexpr(_O_PIECE):
                values[index] = raw[index]
        else:
            for index in cutlass.range_constexpr(_O_PIECE):
                values[index] = Float32(0.0)
        if query < end:
            dst = output.raw_ptr() + row * _TILE + chunk * _O_PIECE
            for index in cutlass.range_constexpr(_O_PIECE // _O_PACK):
                vec = cutlass.Array(BFloat16, _O_PACK)
                for item in cutlass.range_constexpr(_O_PACK):
                    elem = values[index * _O_PACK + item] * inv
                    vec[item] = BFloat16(cutlass.select_(valid, elem, Float32(0.0)))
                (dst + index * _O_PACK).store(vec.load(vector_size=_O_PACK), alignment=16)
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)


@cute.jit
def _stage_q(tile, mapping, barrier, token, head):
    if prims.elect_sync():
        prims.mbarrier_arrive_expect_tx(barrier, 4 * _BOX_ELEMS)
        prims.cp_async_bulk_tensor_shared_cta_global(
            tile,
            mapping,
            (0, head * _GROUP, token, 0),
            barrier,
        )


@cute.jit
def _q_map(ptr, total_q, q_heads: cutlass.Constexpr):
    return cuda_exp.create_tensor_map_tiled(
        global_address=ptr.toint(),
        dtype=BFloat16,
        global_dims=[_BOX, q_heads, total_q, 2],
        global_strides=[16, q_heads * 16, 8],
        box_dims=[_BOX, _GROUP, _TOKENS, 2],
        interleave=cuda_exp.TensorMapInterleave.none,
        swizzle=cuda_exp.TensorMapSwizzle.s128b,
        oob_fill=cuda_exp.TensorMapFloatOOBFill.none,
    )


@cute.jit
def _stage_half(tile, mapping, barrier, address, head):
    if prims.elect_sync():
        prims.mbarrier_arrive_expect_tx(barrier, 4 * _CHUNK_BOX)
        prims.cp_async_bulk_tensor_shared_cta_global(tile, mapping, (0, address, head * 2), barrier)


@cute.jit
def _issue_qk64(score, query, key, instruction, done):
    if prims.elect_sync():
        for depth in cutlass.range_constexpr(8):
            subdim = (depth % 4) * 32
            query_offset = (depth // 4) * _BOX_ELEMS * 2 + subdim
            key_offset = (depth // 4) * _CHUNK_BOX * 2 + subdim
            prims.tcgen05_mma(
                prims.Tcgen05MMAKind.F16,
                prims.CTAGroup.CTA_1,
                score,
                query.advance_start_address(query_offset),
                key.advance_start_address(key_offset),
                instruction,
                depth != 0,
            )
        prims.tcgen05_commit(done, group=prims.CTAGroup.CTA_1)


@cute.jit
def _issue_pv64(out, prob_base, value, instruction, done, accumulated):
    if prims.elect_sync():
        for depth in cutlass.range_constexpr(4):
            prob = prims.TmemAddr.from_row_col(prob_base.row_id, prob_base.col_id + depth * 8).as_ptr(BFloat16)
            prims.tcgen05_mma(
                prims.Tcgen05MMAKind.F16,
                prims.CTAGroup.CTA_1,
                out,
                prob,
                value.advance_start_address(depth * 16 * _BOX * 2),
                instruction,
                accumulated | (depth != 0),
            )
        prims.tcgen05_commit(done, group=prims.CTAGroup.CTA_1)


@cute.jit
def _mask_value_tail(value, tid, valid):
    if tid < _CHUNK and tid >= valid:
        zeros = cutlass.Vector.from_elements((0.0,) * 8, dtype=BFloat16)
        for part in cutlass.range_constexpr(2):
            for item in cutlass.range_constexpr(_BOX // 8):
                value.subview(part * _CHUNK_BOX + tid * _BOX + item * 8).store(zeros, alignment=16)


@cute.jit
def _copy_wave(
    sq,
    sk,
    sv,
    q_map,
    k_map,
    v_map,
    schedule,
    steps,
    q_ready,
    k_ready,
    v_ready,
    s_ready,
    o_ready,
    token,
    key_base,
    head,
):
    for block in cutlass.range(cute.ceil_div(steps, 2)):
        block_id, _ = read_union_record(schedule, block)
        start = key_base + block_id * _TILE
        prev_phase = (block & 1) ^ 1
        # K becomes reusable at QK completion, before either half's PV completes.
        for half in cutlass.range_constexpr(2):
            if (2 * block + half > 0) & (2 * block + half < steps):
                address = start + half * _CHUNK
                if block > 0:
                    _wait(s_ready.subview(half), prev_phase)
                _stage_half(sk.subview(half * 2 * _CHUNK_BOX), k_map, k_ready.subview(half), address, head)
        for half in cutlass.range_constexpr(2):
            if (2 * block + half > 0) & (2 * block + half < steps):
                address = start + half * _CHUNK
                if block > 0:
                    _wait(o_ready.subview(half), prev_phase)
                _stage_half(sv.subview(half * 2 * _CHUNK_BOX), v_map, v_ready.subview(half), address, head)


@cute.jit
def _mma_wave(base, sq, sk, sv, steps, q_ready, k_ready, v_ready, s_ready, p_ready, o_ready):
    query = _descriptor(sq, 128)
    key_first = _descriptor(sk, 128)
    key_second = _descriptor(sk.subview(2 * _CHUNK_BOX), 128)
    value_first = _descriptor(sv, 2 * _CHUNK_BOX)
    value_second = _descriptor(sv.subview(2 * _CHUNK_BOX), 2 * _CHUNK_BOX)
    first = base
    second = prims.TmemAddr.from_row_col(base.row_id, base.col_id + _CHUNK)
    output = prims.TmemAddr.from_row_col(base.row_id, base.col_id + _TILE).as_ptr(Float32)
    qk = prims.Tcgen05InstrDesc.build(
        a_dtype=BFloat16,
        b_dtype=BFloat16,
        c_dtype=Float32,
        m_dim=_TILE,
        n_dim=_CHUNK,
        a_major=0,
        b_major=0,
    )
    pv = prims.Tcgen05InstrDesc.build(
        a_dtype=BFloat16,
        b_dtype=BFloat16,
        c_dtype=Float32,
        m_dim=_TILE,
        n_dim=_TILE,
        a_major=0,
        b_major=1,
    )
    _wait(q_ready, 0)
    _wait(k_ready, 0)
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
    _issue_qk64(first.as_ptr(Float32), query, key_first, qk, s_ready)
    for block in cutlass.range(cute.ceil_div(steps, 2)):
        phase = block & 1
        have_second = 2 * block + 1 < steps
        if have_second:
            if block > 0:
                _wait(o_ready.subview(1), phase ^ 1)
            _wait(k_ready.subview(1), phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            _issue_qk64(second.as_ptr(Float32), query, key_second, qk, s_ready.subview(1))
        _wait(p_ready, phase)
        _wait(v_ready, phase)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        _issue_pv64(output, first, value_first, pv, o_ready, block != 0)
        if (block + 1) * 2 < steps:
            _wait(o_ready, phase)
            _wait(k_ready, phase ^ 1)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            _issue_qk64(first.as_ptr(Float32), query, key_first, qk, s_ready)
        if have_second:
            _wait(p_ready.subview(1), phase)
            _wait(v_ready.subview(1), phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            _issue_pv64(output, second, value_second, pv, o_ready.subview(1), Boolean(True))
    _wait(o_ready.subview((steps - 1) & 1), ((steps - 1) >> 1) & 1)


@cute.jit
def _drain_shared(row_band, column, stage, lse, token, head, tid, origin, mass, produced, q_heads: cutlass.Constexpr):
    query = token + tid // _GROUP
    out_row = Int64(query) * q_heads + head * _GROUP + (tid % _GROUP)
    valid = mass > Float32(0.0)
    inverse = Float32(cutlass.select_(valid, cute.arch.rcp_approx(mass), Float32(0.0)))
    output_mask = Int32(cutlass.select_(valid, Int32(-1), Int32(0)))
    natural = (origin + cute.math.log2(mass, fastmath=True)) * Float32(_LN_2)
    (lse + out_row).store(Float32(cutlass.select_(valid, natural, Float32(float("-inf")))))
    for piece in cutlass.range_constexpr(_TILE // _O_PIECE):
        values = cutlass.Array(Float32, _O_PIECE)
        if produced:
            address = prims.TmemAddr.from_row_col(row_band, column + piece * _O_PIECE).as_ptr(Float32)
            loaded = prims.tcgen05_ld("32x32b", address, num=_O_PIECE)
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            for item in cutlass.range_constexpr(_O_PIECE):
                values[item] = loaded[item]
        else:
            for item in cutlass.range_constexpr(_O_PIECE):
                values[item] = Float32(0.0)
        for group in cutlass.range_constexpr(_O_PIECE // _O_PACK):
            vec = cutlass.Array(Int32, _O_PACK // 2)
            for item in cutlass.range_constexpr(_O_PACK // 2):
                index = group * _O_PACK + item * 2
                first, second = cute.arch.mul_packed_f32x2(
                    (values[index], values[index + 1]),
                    (inverse, inverse),
                )
                vec[item] = _pack_bf16(first, second) & output_mask
            col = piece * _O_PIECE + group * _O_PACK
            physical = (col // _BOX) * _BOX_ELEMS + tid * _BOX + (((col % _BOX) // _O_PACK) ^ (tid & 7)) * _O_PACK
            destination = cutlass.Pointer(stage.data_ptr(physical), dtype=Int32, space=cutlass.AddressSpace.smem)
            destination.store(vec.load(vector_size=_O_PACK // 2), alignment=16)
    prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)


@cute.jit
def _softmax_allkeys(score, selected, scale, origin, mass):
    packed = cutlass.Array(Int32, _CHUNK // 2)
    factor = Float32(1.0)
    if cute.arch.vote_any_sync(selected):
        raw = prims.tcgen05_ld("32x32b", score, num=_CHUNK)
        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
        if selected:
            peaks = cutlass.Array(Float32, 4)
            for part in cutlass.range_constexpr(4):
                peaks[part] = Float32(float("-inf"))
            for group in cutlass.range_constexpr(_CHUNK // 8):
                for part in cutlass.range_constexpr(4):
                    item = group * 8 + part
                    peaks[part] = _max3(peaks[part], raw[item], raw[item + 4])
            peak = cute.arch.fmax(cute.arch.fmax(peaks[0], peaks[1]), cute.arch.fmax(peaks[2], peaks[3])) * scale
            if peak > origin + Float32(8.0):
                factor = cute.math.exp2(origin - peak, fastmath=True)
                origin = peak
            safe_origin = Float32(cutlass.select_(origin > Float32(float("-inf")), origin, Float32(0.0)))
            shift = -safe_origin
            sum_first, sum_second, sum_third, sum_fourth = (Float32(0.0),) * 4
            for pack in cutlass.range_constexpr(_CHUNK // 4):
                item = pack * 4
                first, second = cute.arch.fma_packed_f32x2((raw[item], raw[item + 1]), (scale, scale), (shift, shift))
                third, fourth = cute.arch.fma_packed_f32x2((raw[item + 2], raw[item + 3]), (scale, scale), (shift, shift))
                first, second = cute.math.exp2(first, fastmath=True), cute.math.exp2(second, fastmath=True)
                third, fourth = cute.math.exp2(third, fastmath=True), cute.math.exp2(fourth, fastmath=True)
                packed[pack * 2], packed[pack * 2 + 1] = _pack_bf16(first, second), _pack_bf16(third, fourth)
                sum_first, sum_second = cute.arch.add_packed_f32x2((sum_first, sum_second), (first, second))
                sum_third, sum_fourth = cute.arch.add_packed_f32x2((sum_third, sum_fourth), (third, fourth))
            mass = mass * factor + ((sum_first + sum_second) + (sum_third + sum_fourth))
        else:
            for item in cutlass.range_constexpr(_CHUNK // 2):
                packed[item] = Int32(0)
    else:
        for item in cutlass.range_constexpr(_CHUNK // 2):
            packed[item] = Int32(0)
    prims.tcgen05_st("32x32b", score, packed.load(vector_size=_CHUNK // 2))
    return origin, mass, factor


@cute.jit
def _peak_four(value):
    value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, 1))
    return cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, 2))


@cute.jit
def _sum_four(value):
    value = value + cute.arch.shuffle_sync_bfly(value, 1)
    return value + cute.arch.shuffle_sync_bfly(value, 2)


@cute.jit
def _softmax_single_token(row_band, score_column, row_offset, scale, first_origin, second_origin, first_mass, second_mass):
    active = prims.TmemAddr.from_row_col(row_band + row_offset, score_column).as_ptr(Float32)
    inactive = prims.TmemAddr.from_row_col(row_band + (row_offset ^ 16), score_column).as_ptr(Float32)
    raw = prims.tcgen05_ld("16x256b", active, num=8)
    zeros = cutlass.Vector.from_elements((0,) * 16, dtype=Int32)
    prims.tcgen05_st("16x128b", inactive, zeros)
    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
    first_peak = Float32(float("-inf"))
    second_peak = Float32(float("-inf"))
    for pack in cutlass.range_constexpr(8):
        index = pack * 4
        first_peak = _max3(first_peak, raw[index], raw[index + 1])
        second_peak = _max3(second_peak, raw[index + 2], raw[index + 3])
    first_peak = _peak_four(first_peak) * scale
    second_peak = _peak_four(second_peak) * scale
    first_factor, second_factor = Float32(1.0), Float32(1.0)
    if first_peak > first_origin + Float32(8.0):
        first_factor = cute.math.exp2(first_origin - first_peak, fastmath=True)
        first_origin = first_peak
    if second_peak > second_origin + Float32(8.0):
        second_factor = cute.math.exp2(second_origin - second_peak, fastmath=True)
        second_origin = second_peak
    first_shift = -Float32(cutlass.select_(first_origin > Float32(float("-inf")), first_origin, Float32(0.0)))
    second_shift = -Float32(cutlass.select_(second_origin > Float32(float("-inf")), second_origin, Float32(0.0)))
    first_low, first_high = Float32(0.0), Float32(0.0)
    second_low, second_high = Float32(0.0), Float32(0.0)
    packed = cutlass.Array(Int32, 16)
    for pack in cutlass.range_constexpr(8):
        index = pack * 4
        first, second = cute.arch.fma_packed_f32x2(
            (raw[index], raw[index + 1]),
            (scale, scale),
            (first_shift, first_shift),
        )
        third, fourth = cute.arch.fma_packed_f32x2(
            (raw[index + 2], raw[index + 3]),
            (scale, scale),
            (second_shift, second_shift),
        )
        first, second = cute.math.exp2(first, fastmath=True), cute.math.exp2(second, fastmath=True)
        third, fourth = cute.math.exp2(third, fastmath=True), cute.math.exp2(fourth, fastmath=True)
        packed[pack * 2], packed[pack * 2 + 1] = _pack_bf16(first, second), _pack_bf16(third, fourth)
        first_low, first_high = cute.arch.add_packed_f32x2((first_low, first_high), (first, second))
        second_low, second_high = cute.arch.add_packed_f32x2((second_low, second_high), (third, fourth))
    prims.tcgen05_st("16x128b", active, packed.load(vector_size=16))
    first_mass = first_mass * first_factor + _sum_four(first_low + first_high)
    second_mass = second_mass * second_factor + _sum_four(second_low + second_high)
    return first_origin, second_origin, first_mass, second_mass, first_factor, second_factor


@cute.jit
def _rescale_single_token(row_band, out_column, row_offset, first_factor, second_factor):
    for piece in cutlass.range_constexpr(_TILE // _O_PIECE):
        out = prims.TmemAddr.from_row_col(row_band + row_offset, out_column + piece * _O_PIECE).as_ptr(Float32)
        values = prims.tcgen05_ld("16x256b", out, num=_O_PIECE // 8)
        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
        scaled = cutlass.Array(Float32, _O_PIECE // 2)
        for pair in cutlass.range_constexpr(_O_PIECE // 4):
            index = pair * 2
            factor = first_factor if pair % 2 == 0 else second_factor
            scaled[index], scaled[index + 1] = cute.arch.mul_packed_f32x2(
                (values[index], values[index + 1]),
                (factor, factor),
            )
        prims.tcgen05_st("16x256b", out, scaled.load(vector_size=_O_PIECE // 2))


@cute.jit
def _consume_token_half(
    score_column,
    out_column,
    row_band,
    row_offset,
    s_slot,
    p_slot,
    prev_out,
    phase,
    prev_phase,
    need_prev,
    scale,
    first_origin,
    second_origin,
    first_mass,
    second_mass,
):
    _wait(s_slot, phase)
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
    first_origin, second_origin, first_mass, second_mass, first_factor, second_factor = _softmax_single_token(
        row_band,
        score_column,
        row_offset,
        scale,
        first_origin,
        second_origin,
        first_mass,
        second_mass,
    )
    changed = (first_factor != Float32(1.0)) | (second_factor != Float32(1.0))
    if cute.arch.vote_any_sync(need_prev & changed):
        _wait(prev_out, prev_phase)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        _rescale_single_token(row_band, out_column, row_offset, first_factor, second_factor)
    prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    cute.arch.sync_warp()
    if prims.elect_sync():
        prims.mbarrier_arrive(p_slot)
    return first_origin, second_origin, first_mass, second_mass


@cute.jit
def _consume_token_pair(score_column, out_column, row_band, s_ready, p_ready, o_ready, phase, pair_mask, lane, need_prev, scale, origin, mass):
    row_offset = Int32(cutlass.select_(pair_mask == 1, 0, 16))
    source = row_offset + (lane >> 2)
    first_origin = cute.arch.shuffle_sync(origin, source)
    second_origin = cute.arch.shuffle_sync(origin, source + 8)
    first_mass = cute.arch.shuffle_sync(mass, source)
    second_mass = cute.arch.shuffle_sync(mass, source + 8)
    first_origin, second_origin, first_mass, second_mass = _consume_token_half(
        score_column,
        out_column,
        row_band,
        row_offset,
        s_ready,
        p_ready,
        o_ready.subview(1),
        phase,
        phase ^ 1,
        need_prev,
        scale,
        first_origin,
        second_origin,
        first_mass,
        second_mass,
    )
    first_origin, second_origin, first_mass, second_mass = _consume_token_half(
        score_column + _CHUNK,
        out_column,
        row_band,
        row_offset,
        s_ready.subview(1),
        p_ready.subview(1),
        o_ready,
        phase,
        phase,
        Boolean(True),
        scale,
        first_origin,
        second_origin,
        first_mass,
        second_mass,
    )
    head_source = ((lane & 7) << 2) | ((lane >> 3) & 1)
    new_origin = cute.arch.shuffle_sync(Float32(cutlass.select_((lane & 1) != 0, second_origin, first_origin)), head_source)
    new_mass = cute.arch.shuffle_sync(Float32(cutlass.select_((lane & 1) != 0, second_mass, first_mass)), head_source)
    selected = (lane & 16) == row_offset
    return Float32(cutlass.select_(selected, new_origin, origin)), Float32(cutlass.select_(selected, new_mass, mass))


@cute.jit
def _weights_in_current_frame(score, scale, origin):
    raw = prims.tcgen05_ld("32x32b", score, num=_CHUNK)
    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
    packed = cutlass.Array(Int32, _CHUNK // 2)
    shift = -origin
    sum_first, sum_second, sum_third, sum_fourth = (Float32(0.0),) * 4
    for pack in cutlass.range_constexpr(_CHUNK // 4):
        item = pack * 4
        first, second = cute.arch.fma_packed_f32x2((raw[item], raw[item + 1]), (scale, scale), (shift, shift))
        third, fourth = cute.arch.fma_packed_f32x2((raw[item + 2], raw[item + 3]), (scale, scale), (shift, shift))
        first, second = cute.math.exp2(first, fastmath=True), cute.math.exp2(second, fastmath=True)
        third, fourth = cute.math.exp2(third, fastmath=True), cute.math.exp2(fourth, fastmath=True)
        packed[pack * 2], packed[pack * 2 + 1] = _pack_bf16(first, second), _pack_bf16(third, fourth)
        sum_first, sum_second = cute.arch.add_packed_f32x2((sum_first, sum_second), (first, second))
        sum_third, sum_fourth = cute.arch.add_packed_f32x2((sum_third, sum_fourth), (third, fourth))
    return packed, (sum_first + sum_second) + (sum_third + sum_fourth)


@cute.jit
def _consume_allkeys(score_column, out_column, row_band, s_slot, p_slot, prev_out, phase, prev_phase, pair_mask, need_prev, scale, origin, mass):
    _wait(s_slot, phase)
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
    score = prims.TmemAddr.from_row_col(row_band, score_column).as_ptr(Float32)
    stable = Boolean(False)
    if pair_mask == 3:
        finite_origin = (origin > Float32(float("-inf"))) & (origin < Float32(float("inf")))
        if cute.arch.vote_all_sync(finite_origin):
            packed, tile_mass = _weights_in_current_frame(score, scale, origin)
            stable = cute.arch.vote_all_sync(tile_mass <= Float32(64.0))
            if stable:
                mass += tile_mass
                prims.tcgen05_st("32x32b", score, packed.load(vector_size=_CHUNK // 2))
    if not stable:
        origin, mass, factor = _softmax_allkeys(score, pair_mask == 3, scale, origin, mass)
        if cute.arch.vote_ballot_sync(need_prev & (factor != Float32(1.0))) != 0:
            _wait(prev_out, prev_phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            _rescale_output(row_band, out_column, factor)
    prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    cute.arch.sync_warp()
    if prims.elect_sync():
        prims.mbarrier_arrive(p_slot)
    return origin, mass


@cute.jit
def _consume_half(score, out_column, row_band, values, s_slot, p_slot, v_slot, prev_out, phase, prev_phase, latest, visible, need_prev, scale, origin, mass):
    _wait(s_slot, phase)
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
    origin, mass, factor = softmax_live_rows(score, visible, scale, origin, mass, _CHUNK)
    if cute.arch.vote_ballot_sync(need_prev & (factor != Float32(1.0))) != 0:
        _wait(prev_out, prev_phase)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        _rescale_output(row_band, out_column, factor)
    prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
    if latest < _CHUNK:
        tid, _, _ = cute.arch.thread_idx()
        _wait(v_slot, phase)
        _mask_value_tail(values, tid, latest)
        prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    cute.arch.sync_warp()
    if prims.elect_sync():
        prims.mbarrier_arrive(p_slot)
    return origin, mass


@cute.jit
def attend8(
    base,
    sq,
    sk,
    sv,
    bars,
    schedule,
    steps,
    q_map,
    k_map,
    v_map,
    output,
    lse,
    token,
    end,
    position,
    key_base,
    head,
    tid,
    warp,
    scale,
    q_heads: cutlass.Constexpr,
):
    q_ready = bars.subview(_Q_READY)
    k_ready = bars.subview(_K_READY)
    v_ready = bars.subview(_V_READY)
    s_ready = bars.subview(_S_READY)
    p_ready = bars.subview(_P_READY)
    o_ready = bars.subview(_O_READY)

    if (warp == 5) & (steps > 0):
        _copy_wave(sq, sk, sv, q_map, k_map, v_map, schedule, steps, q_ready, k_ready, v_ready, s_ready, o_ready, token, key_base, head)
    elif (warp == 4) & (steps > 0):
        _mma_wave(base, sq, sk, sv, steps, q_ready, k_ready, v_ready, s_ready, p_ready, o_ready)
    elif warp < 4:
        row_band = base.row_id + warp * 32
        maximum = Float32(float("-inf"))
        mass = Float32(0.0)
        local_token = tid // _GROUP
        key_limit = position + (end - token)
        first = prims.TmemAddr.from_row_col(row_band, base.col_id).as_ptr(Float32)
        second = prims.TmemAddr.from_row_col(row_band, base.col_id + _CHUNK).as_ptr(Float32)
        o_col = base.col_id + _TILE
        my_bit = Int32(1) << local_token
        row_pos = position + local_token + 1
        blocks = cute.ceil_div(steps, 2)
        full_blocks = Int32(0)
        if scale > Float32(0.0):
            full_blocks = blocks
            bound = cutlass.max(Int32(0), (position + 1) // _TILE)
            for suffix in cutlass.range_constexpr(2):
                if full_blocks > 0:
                    candidate, _ = read_union_record(schedule, full_blocks - 1)
                    if candidate >= bound:
                        full_blocks -= 1
            full_blocks = cutlass.min(full_blocks, steps // 2)
        for block in cutlass.range(full_blocks):
            phase = block & 1
            _, members = read_union_record(schedule, block)
            pair_mask = (members >> (warp * 2)) & 3
            lane = tid & 31
            if (pair_mask == 1) | (pair_mask == 2):
                maximum, mass = _consume_token_pair(
                    base.col_id,
                    o_col,
                    row_band,
                    s_ready,
                    p_ready,
                    o_ready,
                    phase,
                    pair_mask,
                    lane,
                    block != 0,
                    scale,
                    maximum,
                    mass,
                )
            else:
                maximum, mass = _consume_allkeys(
                    base.col_id,
                    o_col,
                    row_band,
                    s_ready,
                    p_ready,
                    o_ready.subview(1),
                    phase,
                    phase ^ 1,
                    pair_mask,
                    block != 0,
                    scale,
                    maximum,
                    mass,
                )
                maximum, mass = _consume_allkeys(
                    base.col_id + _CHUNK,
                    o_col,
                    row_band,
                    s_ready.subview(1),
                    p_ready.subview(1),
                    o_ready,
                    phase,
                    phase,
                    pair_mask,
                    Boolean(True),
                    scale,
                    maximum,
                    mass,
                )
        for block in cutlass.range(full_blocks, blocks):
            phase = block & 1
            block_id, members = read_union_record(schedule, block)
            block_start = block_id * _TILE
            visible = Int32(cutlass.select_((members & my_bit) != 0, row_pos - block_start, 0))
            last = key_limit - block_start
            maximum, mass = _consume_half(
                first,
                o_col,
                row_band,
                sv,
                s_ready,
                p_ready,
                v_ready,
                o_ready.subview(1),
                phase,
                phase ^ 1,
                last,
                visible,
                block != 0,
                scale,
                maximum,
                mass,
            )
            if 2 * block + 1 < steps:
                maximum, mass = _consume_half(
                    second,
                    o_col,
                    row_band,
                    sv.subview(2 * _CHUNK_BOX),
                    s_ready.subview(1),
                    p_ready.subview(1),
                    v_ready.subview(1),
                    o_ready,
                    phase,
                    phase,
                    last - _CHUNK,
                    visible - _CHUNK,
                    Boolean(True),
                    scale,
                    maximum,
                    mass,
                )
        if steps > 0:
            _wait(o_ready.subview((steps - 1) & 1), ((steps - 1) >> 1) & 1)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        if token + _TOKENS <= end:
            _drain_shared(row_band, base.col_id + _TILE, sq, lse, token, head, tid, maximum, mass, steps > 0, q_heads)
        else:
            _drain(row_band, base.col_id + _TILE, output, lse, token, head, tid, end, maximum, mass, steps > 0, q_heads)


@cute.jit
def _packed_half_map(ptr, total_k, kv_heads: cutlass.Constexpr):
    return cuda_exp.create_tensor_map_tiled(
        global_address=ptr.toint(),
        dtype=BFloat16,
        global_dims=[_BOX, total_k, 2 * kv_heads],
        global_strides=[16 * kv_heads, 8],
        box_dims=[_BOX, _CHUNK, 2],
        interleave=cuda_exp.TensorMapInterleave.none,
        swizzle=cuda_exp.TensorMapSwizzle.s128b,
        oob_fill=cuda_exp.TensorMapFloatOOBFill.none,
    )
