# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The token loop of a GDP window call (``num_accepted_tokens``) on ``open_chunk`` slots: the one-token step of
``gdp_step_f16.py``, run over each sequence's window from the position the call names.

A window call of few tokens takes this route (the engine decides from the call's shape); a longer one replays the open
block (``gdp_open_chunk_f16.py``).  Two launches:

* ``verdict`` checks each sequence's position and count against its slot's header and window words (the rule of
  ``gdp_open_chunk_f16.sequence_facts``) and leaves one word per sequence.  It runs in front because the thread
  blocks of the loop rewrite those words.
* the loop is the step kernel's, per (sequence, head): a head whose step rows stand at the position, or further on in
  the same 64-row chunk, goes on from them (a token never reads the rows behind it); one that stands in a later chunk
  rebuilds its rows from the pool row and the slot's tables first, as the fill does.  It then steps the window's tokens, stores their
  rows in the slot and writes the header and the window words.  A sequence the call brings no token keeps its slot.
  Over rows of the long size a token that closes a 64-token block past the first piece folds it into the head's long
  region, as the one-token step does; a draft that stays droppable closes none, so a rewind finds that region as the
  slot's last block boundary left it.  The fold refills the shared-memory tiles behind the CTA barrier that follows the
  token's step, and the step stores its results in front of that barrier (Rule 11).

The step kernel's file is not changed by this one: a call without counts compiles what it compiled before.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cutlass.cute.runtime import from_dlpack

from cudnn import cpp_launcher
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids

from .gdp_step_f16 import (  # noqa: F401
    BF16,
    BLOCK_TOKENS,
    CTAS_PER_SM,
    F32,
    I32,
    I64,
    INVALID_POSITION,
    KEY_DIM,
    LONG_BYTES,
    RCP_LN2,
    SCAN_LOADS,
    SCAN_SEQS,
    STEPS,
    STEP_BETA,
    STEP_BYTES,
    STEP_CLAIM,
    STEP_LOG,
    STEP_POSITION,
    THREADS,
    USE_PDL,
    VALUE_DIM,
    add_rn,
    close_block,
    exchange,
    fill_chunk,
    fp32_to_fp16,
    ldg_b64,
    ldg_v,
    lg2,
    mul_rn,
    opaque_f32_zero,
    pick,
    refuse_rows,
    restart,
    scan32,
    slot_tables,
    st_global,
    stg_b64,
    stg_u16,
    stg_v,
    token_log,
    token_major,
    token_step,
    word_halves,
)

VERDICT_THREADS = 256
window_cache = {}


@cute.kernel
def frost_gdp_window_verdict(
    heads: cutlass.Constexpr[int],
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mAccepted: cute.Tensor,
    mGood: cute.Tensor,
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
    word: cutlass.Int64,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tables = slot_tables(heads, heads, heads)
    b = I32(cute.arch.block_idx()[0]) * I32(VERDICT_THREADS) + I32(cute.arch.thread_idx()[0])
    if b < I32(mPos.shape[0]):
        slot = I64(mIdx[b])
        slot_ok = (slot >= I64(0)) and (slot < I64(n_pool))
        a_row = mHeader.iterator.toint() + (slot if slot_ok else I64(0)) * row_bytes
        held = ldg_b64(a_row)
        held_format = ldg_b64(a_row + I64(8))
        window = ldg_b64(a_row + I64(tables.window))
        stamp = ldg_b64(a_row + I64(tables.window + 8))
        position = I64(mPos[b])
        accepted = I64(mAccepted[b])
        boundary = held - (held & I64(BLOCK_TOKENS - 1))
        led = (window >= I64(0)) and (position - accepted == window) and (stamp == held)
        kept = (accepted >= I64(1)) and (led or ((position == held) and (accepted == I64(1))))
        inside = (held >= I64(0)) and (position <= held) and (position >= boundary)
        good = slot_ok and ((position == I64(0)) or (kept and inside and (held_format == word)))
        mGood[b] = I32(1) if good else I32(0)


frost_gdp_window_verdict.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.kernel
def frost_gdp_window_step(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    long_rows: cutlass.Constexpr[bool],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mGood: cute.Tensor,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mPool: cute.Tensor,
    mO: cute.Tensor,
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
    word: cutlass.Int64,
    max_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    nan: cutlass.Float32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = I32(cute.arch.thread_idx()[0])
    bidx = I32(cute.arch.block_idx()[0])
    b = bidx // heads
    head = bidx - b * heads
    tables = slot_tables(heads, heads, heads, long_rows)
    sK = cutlass.Array(BF16, 64 * KEY_DIM, space=cutlass.AddressSpace.smem, alignment=16)
    sT = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sY = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sU = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sM = cutlass.Array(BF16, 8 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sTb = cutlass.Array(BF16, 8 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sBo = cutlass.Array(BF16, 8 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sScal = cutlass.Array(F32, 8, space=cutlass.AddressSpace.smem, alignment=16)
    zero = opaque_f32_zero()

    slot = I64(mIdx[b])
    # a call of up to SCAN_SEQS sequences: the call's slots are read here, in front of the first use of this one
    n_seqs = I32(mIdx.shape[0])
    lane = tidx % 32
    few = n_seqs <= SCAN_LOADS
    others, named = [], []
    for u in cutlass.range_constexpr(SCAN_LOADS):
        others.append(I32(u) if few else lane + I32(32 * u))
        named.append(I64(mIdx[cutlass.min(others[u], n_seqs - I32(1))]))
    slot_ok = (slot >= I64(0)) and (slot < I64(n_pool))
    twice = I32(0)
    for u in cutlass.range_constexpr(SCAN_LOADS):
        twice = I32(1) if (named[u] == slot) and (others[u] != b) and (others[u] < n_seqs) else twice
    # a thread reads every slot of up to SCAN_LOADS sequences itself; above that a warp shares them out and votes
    if n_seqs > SCAN_LOADS:
        twice = pick(scan32(twice, lane), 31) if n_seqs <= SCAN_SEQS else I32(0)
    row = slot if slot_ok else I64(0)
    a_row = mHeader.iterator.toint() + row * row_bytes
    a_step = a_row + I64(tables.step) + I64(head) * I64(STEP_BYTES)
    a_slot_k = a_row + I64(tables.k)
    a_slot_v = a_row + I64(tables.v)
    a_pool = mPool.iterator.toint() + (row * I64(mPool.stride[0]) + I64(head) * I64(mPool.stride[1])) * I64(4)
    pool_row_bytes = I64(mPool.stride[2]) * I64(4)
    slot_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // I64(mSlotBeta.element_type.width // 8))
    slot_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // I64(mSlotG.element_type.width // 8))
    rcp_ln2 = zero + F32(RCP_LN2)
    floor = zero + F32(1e-10)

    total = I32(mO.shape[0])
    position = I64(mPos[b])
    first_row = I64(mCu[b])
    end_row = I64(mCu[b + I32(1)])
    in_call = (first_row >= I64(0)) and (end_row >= first_row) and (end_row <= I64(total))
    first = first_row.to(I32) if in_call else I32(0)
    length = (end_row - first_row).to(I32) if in_call else I32(0)
    region = ldg_b64(a_step + I64(STEP_POSITION))
    in_range = in_call and (position >= I64(0)) and (position + I64(length) <= I64(max_tokens))
    matches = I32(mGood[b]) != I32(0)  # the verdict launch read the header in front of every write of this one
    good = slot_ok and in_range and matches and (twice == I32(0))
    count = length if good else I32(0)
    start = I32(position & I64(BLOCK_TOKENS - 1))
    # the head's rows serve the position as they are when they stand at it, or further on in the same 64-row chunk
    # (the rows behind a token are not read); else they are rebuilt from the slot's rows, as the fill does
    rows_held = start * I32(STEPS)
    ahead = (region > position) and ((region >> I64(6)) == (position >> I64(6)))
    usable = (region == position) or (ahead and ((I32(region & I64(BLOCK_TOKENS - 1)) * I32(STEPS)) // I32(64) == rows_held // I32(64)))
    # one thread's reading for the whole block: another block of a slot named twice may store the count meanwhile
    sUsable = cutlass.Array(I32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    if tidx == 0:
        sUsable[0] = I32(1) if usable else I32(0)
    nvvm.barrier_cta_sync()
    usable = sUsable[0] != I32(0)
    moves = good and ((length > I32(0)) or (position == I64(0)))
    if moves:
        if position == I64(0):
            restart(tidx, a_pool, pool_row_bytes, a_step)
            nvvm.barrier_cta_sync()
        else:
            if not usable:
                restart(tidx, a_pool, pool_row_bytes, a_step)
                if tidx < start:
                    st_global(a_step + I64(STEP_LOG + tidx * 4), token_log(log_gate, (slot_g + I64(tidx * heads + head)).load().to(F32), zero), F32)
                for u in cutlass.range_constexpr(2):
                    if tidx + 128 * u < rows_held:
                        st_global(a_step + I64(STEP_BETA + (tidx + 128 * u) * 4), (slot_beta + I64((tidx + 128 * u) * heads + head)).load().to(F32), F32)
                nvvm.barrier_cta_sync()
                c0 = I32(0)
                while c0 * I32(64) < rows_held:
                    fill_chunk(
                        log_gate, heads, tidx, head, c0, rows_held, a_slot_k, a_slot_v, slot_g, slot_beta, a_step, a_pool, pool_row_bytes, sK, sT, sY, sU
                    )
                    nvvm.barrier_cta_sync()
                    c0 = c0 + I32(1)
    else:
        if in_call and (length > I32(0)) and (tidx < 64):
            a_refused = mO.iterator.toint() + (I64(first) * I64(mO.stride[0]) + I64(head) * I64(mO.stride[1])) * I64(2)
            bits = fp32_to_fp16(nan, nan, dtype=BF16)
            for refused in cutlass.range(length, unroll=1):
                stg_u16(a_refused + I64(refused) * I64(mO.stride[0]) * I64(2) + I64(tidx * 2), bits)

    done = I32(0)
    while done < count:
        t = (start + done) & I32(BLOCK_TOKENS - 1)
        block_row = t * 3
        token = first + done
        a_k = [
            mK.iterator.toint() + (I64(token) * I64(mK.stride[0]) + I64(n) * I64(mK.stride[1]) + I64(head) * I64(mK.stride[2])) * I64(2) for n in range(STEPS)
        ]
        a_v = [
            mV.iterator.toint() + (I64(token) * I64(mV.stride[0]) + I64(n) * I64(mV.stride[1]) + I64(head) * I64(mV.stride[2])) * I64(2) for n in range(STEPS)
        ]
        a_q = mQ.iterator.toint() + (I64(token) * I64(mQ.stride[0]) + I64(head) * I64(mQ.stride[1])) * I64(2)
        a_o = mO.iterator.toint() + (I64(token) * I64(mO.stride[0]) + I64(head) * I64(mO.stride[1])) * I64(2)
        gate = mG[token, head].to(F32)
        betas = [mBeta[token, n, head].to(F32) for n in range(STEPS)]
        # the token's rows into the slot's tables
        if tidx < 48:
            nk = tidx // 16
            src_k = a_k[0] if nk == 0 else (a_k[1] if nk == 1 else a_k[2])
            piece_k = ldg_v(4, src_k + I64((tidx % 16) * 16))
            stg_v(a_slot_k + I64(((block_row + nk) * heads + head) * (KEY_DIM * 2) + (tidx % 16) * 16), piece_k)
        if (tidx >= 48) and (tidx < 72):
            nv = (tidx - 48) // 8
            src_v = a_v[0] if nv == 0 else (a_v[1] if nv == 1 else a_v[2])
            piece_v = ldg_v(4, src_v + I64(((tidx - 48) % 8) * 16))
            stg_v(a_slot_v + I64(((block_row + nv) * heads + head) * (VALUE_DIM * 2) + ((tidx - 48) % 8) * 16), piece_v)
        if (tidx >= 72) and (tidx < 75):
            nb = tidx - 72
            (slot_beta + I64((block_row + nb) * heads + head)).store(mBeta[token, nb, head])
        if tidx == 75:
            (slot_g + I64(t * heads + head)).store(mG[token, head])
        if cutlass.const_expr(log_gate):
            lg_new = mul_rn(gate, rcp_ln2)
        else:
            lg_new = lg2(add_rn(gate, floor))
        if tidx == 76:
            st_global(a_step + I64(STEP_LOG) + I64(t * 4), lg_new, F32)
        if (tidx >= 77) and (tidx < 80):
            na = tidx - 77
            st_global(a_step + I64(STEP_BETA) + I64((block_row + na) * 4), betas[0] if na == 0 else (betas[1] if na == 1 else betas[2]), F32)
        token_step(
            log_gate, heads, tidx, head, t, a_k, a_v, a_q, a_o, lg_new, betas, a_slot_k, a_step, a_pool, pool_row_bytes, scale,
            sK, sT, sY, sU, sM, sTb, sBo, sScal,
        )  # fmt: skip
        nvvm.barrier_cta_sync()
        if cutlass.const_expr(long_rows):
            if t == I32(BLOCK_TOKENS - 1):
                # the tile of u_bf takes -M
                close_block(
                    log_gate, heads, tidx, head, I32(position) + done + I32(1), a_slot_k, a_slot_v, slot_g, slot_beta, a_step, a_pool, pool_row_bytes,
                    a_row + I64(tables.long) + I64(head) * I64(LONG_BYTES), sK, sT, sY, sU,
                )  # fmt: skip
        done = done + I32(1)

    if slot_ok and (tidx == 0):
        after = (position + I64(length)) if good else I64(INVALID_POSITION)
        # a sequence the call brings no token keeps its slot (at position 0 it restarts)
        if moves or (not good):
            stg_b64(a_step + I64(STEP_POSITION), after)
            if head == 0:
                stg_b64(a_row, after)
                stg_b64(a_row + I64(8), word)
                if good:
                    stg_b64(a_row + I64(tables.window), position)
                    stg_b64(a_row + I64(tables.window + 8), after)
        # a larger call: behind its stores the block leaves its sequence's number, and the later of two on one slot finds the other's
        if n_seqs > SCAN_SEQS:
            claimed = exchange(a_step + I64(STEP_CLAIM), I64(b))
            seen = (claimed >= I64(0)) and (claimed < I64(mIdx.shape[0]))
            other = I32(claimed) if seen else b
            if (other != b) and (I64(mIdx[other]) == slot):
                refuse_rows(mO, mCu, b, head, nan)
                refuse_rows(mO, mCu, other, head, nan)
                stg_b64(a_step + I64(STEP_POSITION), I64(INVALID_POSITION))
                if head == 0:
                    stg_b64(a_row, I64(INVALID_POSITION))


frost_gdp_window_step.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def window_host(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    long_rows: cutlass.Constexpr[bool],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mAccepted: cute.Tensor,
    mGood: cute.Tensor,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mPool: cute.Tensor,
    mO: cute.Tensor,
    row_units: cutlass.Int32,
    n_pool: cutlass.Int32,
    word_lo: cutlass.Int32,
    word_hi: cutlass.Int32,
    max_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    nan: cutlass.Float32,
    verdict_ctas: cutlass.Int32,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    row_bytes = cutlass.Int64(row_units) * cutlass.Int64(16)
    word = cutlass.Int64(word_hi) * cutlass.Int64(1 << 32) + cutlass.Int64(word_lo)
    frost_gdp_window_verdict(heads, mPos, mIdx, mHeader, mAccepted, mGood, row_bytes, n_pool, word).launch(
        grid=(verdict_ctas, 1, 1), block=(VERDICT_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL
    )
    rows_k, rows_v, rows_beta = token_major(mK, STEPS, 3), token_major(mV, STEPS, 3), token_major(mBeta, STEPS, 2)
    frost_gdp_window_step(
        log_gate, heads, long_rows, mPos, mCu, mIdx, mHeader, mGood, mQ, rows_k, rows_v, mG, rows_beta, mSlotBeta, mSlotG, mPool, mO,
        row_bytes, n_pool, word, max_tokens, scale, nan,
    ).launch(grid=(num_ctas, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=USE_PDL, min_blocks_per_mp=CTAS_PER_SM)  # fmt: skip


WINDOW_BUFFERS = ("positions", "cu_seqlens", "state_indices", "header", "accepted", "good", "q", "k", "v", "gate", "beta", "slot_beta", "slot_g", "pool", "o")
ALIGNED = ("header", "q", "k", "v", "slot_beta", "slot_g", "pool", "o")


def build_window_step(buffers, *, log_gate, heads, device, stream, long_rows=False):
    """Compile (cached per gate domain, head count, row size, dtypes, ranks and device) the verdict and loop launches of
    a window call over ``buffers`` (``WINDOW_BUFFERS``).  ``long_rows``: the loop over rows of the long size, which
    folds the blocks it closes past the first piece."""
    sized = ("long_rows",) if long_rows else ()  # rows of the default size add nothing to the key
    disk_key = (bool(log_gate), int(heads), *sized, tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) for name in WINDOW_BUFFERS))
    key = (*disk_key, int(device))
    if key not in window_cache:
        placed = [
            from_dlpack(buffers[name], assumed_align=16 if name in ALIGNED else int(buffers[name].element_size())).mark_layout_dynamic()
            for name in WINDOW_BUFFERS
        ]
        window_cache[key] = compile_cached(
            window_host,
            bool(log_gate),
            int(heads),
            bool(long_rows),
            *placed,
            *([cutlass.Int32(0)] * 5),
            cutlass.Float32(0.0),
            cutlass.Float32(0.0),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_gdp_window_step_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
    return window_cache[key]


def run_window_step(compiled, buffers, *, row_bytes, n_pool, word, max_tokens, scale, num_ctas, stream) -> None:
    cpp_launcher.launch(
        compiled,
        *(buffers[name] for name in WINDOW_BUFFERS),
        int(row_bytes) // 16,
        int(n_pool),
        *word_halves(int(word)),
        int(max_tokens),
        float(scale),
        float("nan"),
        -(-int(buffers["positions"].shape[0]) // VERDICT_THREADS),
        int(num_ctas),
        cuda.CUstream(int(stream)),
    )
