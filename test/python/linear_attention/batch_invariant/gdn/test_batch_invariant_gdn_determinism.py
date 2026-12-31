# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/gdn/test_batch_invariant_gdn.py and test_batch_invariant_gdn_stateless.py (2cc98cb7b792).

"""L0 determinism, batch-invariance, cross-placement equivalence, FP64 reference, FlashInfer bitwise parity,
CUDA-Graph capture, warm-stress, and golden tests for ``cudnn.ops.gated_delta_net_forward``.

Forward-only operator (class ``gdn.bf16.c64``); backward is not supported by this API (``train_states`` exports the
64-token chunk boundary states consumed by ``cudnn.linear_attention.ops.gated_delta_net`` backward).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import cudnn
from cudnn._tupledict import TupleDict
from cudnn.linear_attention.batch_invariant.gdn import (
    pool as gdn_pool,
    spec,
    training_state_rows,
    training_state_slots,
)
from determinism_utils import assert_bitwise, assert_golden, assert_replays

from .conftest import fp64_gdn_reference, make_gdn_inputs

pytestmark = pytest.mark.L0

D = spec.HEAD_DIM
CHUNK = spec.CHUNK
HEADS = [(16, 32), (16, 48), (4, 8)]


def _cut(x, a: int, b: int):
    return tuple(t[a:b].contiguous() for t in x)


def _i32(values, device):
    return torch.tensor(values, dtype=torch.int32, device=device)


def _offsets(lens):
    offs = [0]
    for n in lens:
        offs.append(offs[-1] + int(n))
    return offs


def _pool(HV: int, device, slots: int = 6):
    return torch.zeros(slots, HV, D, D, dtype=torch.float32, device=device)


def _bi(pool, slots, x, *, cu=None, prefix=None, **kwargs):
    dev = x[0].device
    res = cudnn.ops.gated_delta_net_forward(
        *x,
        batch_invariant=True,
        initial_state=pool,
        state_indices=_i32(slots, dev) if slots is not None else None,
        cu_seqlens=None if cu is None else _i32(cu, dev),
        prefix_lens=None if prefix is None else _i32(prefix, dev),
        **kwargs,
    )
    assert isinstance(res, TupleDict)
    return res


def _one_call_prefill(x, s0):
    pool = s0[None].clone()
    res = _bi(pool, [0], x, cu=[0, x[0].shape[0]], output_final_state=True)
    return res["output"], res["final_state"]


def _decode_steps(pool, slot: int, x, a: int, b: int):
    return [_bi(pool, [slot], _cut(x, p, p + 1))["output"] for p in range(a, b)]


@pytest.mark.parametrize("heads", HEADS, ids=lambda h: f"fprop-bf16-h{h[0]}x{h[1]}")
@pytest.mark.parametrize("steep", [False, True], ids=["mild", "steep"])
@pytest.mark.parametrize("L,n0", [(1, 0), (64, 0), (200, 0), (200, 63), (200, 64), (200, 65), (330, 190)])
def test_prefill_then_decode_matches_one_call_prefill(gdn_device, heads, steep, L, n0):
    HQ, HV = heads
    x, s0 = make_gdn_inputs(L, HQ, HV, 7 * L + n0, gdn_device, steep=steep)
    ref_out, ref_state = _one_call_prefill(x, s0)

    pool = _pool(HV, gdn_device)
    pool[3] = s0
    rows = [_bi(pool, [3], _cut(x, 0, max(n0, 1)), prefix=[0])["output"]]
    rows += _decode_steps(pool, 3, x, max(n0, 1), L)
    out = torch.cat(rows)
    assert_bitwise({"output": out}, {"output": ref_out}, f"L={L} n0={n0}")
    if L % CHUNK == 0:
        assert_bitwise({"state": pool[3]}, {"state": ref_state[0]}, "boundary state")
    else:
        b = spec.boundary(L)
        expect = _one_call_prefill(_cut(x, 0, b), s0)[1][0] if b else s0
        assert_bitwise({"state": pool[3]}, {"state": expect}, "partial tail boundary state")


@pytest.mark.parametrize("heads", HEADS, ids=lambda h: f"fprop-bf16-h{h[0]}x{h[1]}")
def test_replay_and_batch_slot_invariance(gdn_device, heads):
    HQ, HV = heads
    lens = [130, 1, 64, 77, 200, 63]
    slots = [5, 0, 9, 2, 7, 4]
    steps = 70
    seqs = [make_gdn_inputs(n + steps, HQ, HV, 1000 + n, gdn_device) for n in lens]
    refs = [_one_call_prefill(x, s0) for x, s0 in seqs]

    cu = _offsets(lens)
    packed = tuple(torch.cat([x[j][:n] for (x, _), n in zip(seqs, lens, strict=True)]) for j in range(5))
    inputs_snapshot = tuple(t.clone() for t in packed)

    def run_fresh_pool():
        p = _pool(HV, gdn_device, 10)
        for s, (_, s0) in zip(slots, seqs, strict=True):
            p[s] = s0
        out = _bi(p, slots, packed, cu=cu, output_final_state=True)
        return {"output": out["output"], "boundary_states": p[slots]}

    replayed = assert_replays(run_fresh_pool, repeats=8)
    # Inputs are never mutated in place.
    for orig, cur in zip(inputs_snapshot, packed, strict=True):
        assert torch.equal(orig.view(torch.uint8), cur.view(torch.uint8))

    pool = _pool(HV, gdn_device, 10)
    for s, (_, s0) in zip(slots, seqs, strict=True):
        pool[s] = s0
    out = _bi(pool, slots, packed, cu=cu)["output"]
    assert_bitwise({"output": out}, {"output": replayed["output"]}, "fresh replay vs pool")
    for i, n in enumerate(lens):
        assert_bitwise({"output": out[cu[i] : cu[i + 1]]}, {"output": refs[i][0][:n]}, f"prefill seq {i}")

    decode_rows = []
    for t in range(steps):
        tok = tuple(torch.cat([x[j][n + t : n + t + 1] for (x, _), n in zip(seqs, lens, strict=True)]) for j in range(5))
        decode_rows.append(_bi(pool, slots, tok, cu=list(range(len(lens) + 1)))["output"])
    decode_rows = torch.stack(decode_rows)
    for i, n in enumerate(lens):
        assert_bitwise({"decode": decode_rows[:, i]}, {"decode": refs[i][0][n : n + steps]}, f"decode seq {i}")
        b = spec.boundary(n + steps)
        x, s0 = seqs[i]
        want_state = _one_call_prefill(_cut(x, 0, b), s0)[1][0]
        assert_bitwise({"state": pool[slots[i]]}, {"state": want_state}, f"boundary state {i}")

    # Reordered, duplicated, and perturbed-neighbor checks on stateless and pool calls.
    stateless_seqs = [seqs[i][0] for i in range(len(lens))]
    stateless_packed = tuple(torch.cat([s[j][:n] for s, n in zip(stateless_seqs, lens, strict=True)]) for j in range(5))
    stateless_full = cudnn.ops.gated_delta_net_forward(*stateless_packed, batch_invariant=True, cu_seqlens=_i32(cu, gdn_device))["output"]
    for order in ([5, 4, 3, 2, 1, 0], [3], [2, 0, 2], [1, 5, 3]):
        sub_lens = [lens[i] for i in order]
        sub_cu = _offsets(sub_lens)
        sub_packed = tuple(torch.cat([stateless_packed[j][cu[i] : cu[i + 1]] for i in order]) for j in range(5))
        sub_out = cudnn.ops.gated_delta_net_forward(*sub_packed, batch_invariant=True, cu_seqlens=_i32(sub_cu, gdn_device))["output"]
        for pos, orig_idx in enumerate(order):
            assert_bitwise(
                {"output": sub_out[sub_cu[pos] : sub_cu[pos + 1]]},
                {"output": stateless_full[cu[orig_idx] : cu[orig_idx + 1]]},
                f"order={order} pos={pos}",
            )

    # Perturb neighbor sequence 0 with NaN; sequences 1..5 remain bitwise identical.
    perturbed = list(t.clone() for t in stateless_packed)
    perturbed[2][: lens[0]] = float("nan")
    pert_out = cudnn.ops.gated_delta_net_forward(*perturbed, batch_invariant=True, cu_seqlens=_i32(cu, gdn_device))["output"]
    assert_bitwise({"tail": pert_out[cu[1] :]}, {"tail": stateless_full[cu[1] :]}, "neighbor NaN isolation")

    # Live pooled batch insertion, removal, and reordering with open tails + 63->64 commit + default slots vs explicit arange.
    # Seq A: 63 tokens (commits on next token), Seq B: 65 tokens (open tail = 1), Seq C: newly inserted 10-token span.
    live_pool = _pool(HV, gdn_device, 6)
    (x_a, s0_a), (x_b, s0_b), (x_c, s0_c) = seqs[5], seqs[0], seqs[3]
    live_pool[4] = s0_a
    live_pool[1] = s0_b
    live_pool[2] = s0_c
    # Initial batch [A(63)@slot 4, B(65)@slot 1]
    init_packed = tuple(torch.cat([x_a[j][:63], x_b[j][:65]]) for j in range(5))
    init_out = _bi(live_pool, [4, 1], init_packed, cu=[0, 63, 128])["output"]
    assert_bitwise({"a": init_out[:63]}, {"a": refs[5][0][:63]}, "live prefill A")
    assert_bitwise({"b": init_out[63:]}, {"b": refs[0][0][:65]}, "live prefill B")
    # Remove B, insert C at batch position 0 (from boundary), move A to batch position 1 (63 -> 65 crossing 64 commit)
    step2_packed = tuple(torch.cat([x_c[j][:2], x_a[j][63:65]]) for j in range(5))
    step2_out = _bi(live_pool, [2, 4], step2_packed, cu=[0, 2, 4], prefix=[0, 63])["output"]
    assert_bitwise({"c": step2_out[:2]}, {"c": refs[3][0][:2]}, "live inserted C")
    assert_bitwise({"a_commit": step2_out[2:]}, {"a_commit": refs[5][0][63:65]}, "live reordered A 63->65")
    want_a64 = _one_call_prefill(_cut(x_a, 0, 64), s0_a)[1][0]
    assert_bitwise({"a_state64": live_pool[4]}, {"a_state64": want_a64}, "live A committed 64 boundary")
    # Bring B back in reverse order [A@4, B@1, C@2] for single-token decode
    dec_packed = tuple(torch.cat([x_a[j][65:66], x_b[j][65:66], x_c[j][2:3]]) for j in range(5))
    dec_out = _bi(live_pool, [4, 1, 2], dec_packed, cu=[0, 1, 2, 3])["output"]
    assert_bitwise({"a_d": dec_out[0:1]}, {"a_d": refs[5][0][65:66]}, "live decode A")
    assert_bitwise({"b_d": dec_out[1:2]}, {"b_d": refs[0][0][65:66]}, "live decode B")
    assert_bitwise({"c_d": dec_out[2:3]}, {"c_d": refs[3][0][2:3]}, "live decode C")

    # Omitted state_indices (default slots 0..N-1) matches explicit arange across whole-chunk prefill and decode
    p_def = _pool(HV, gdn_device, 3)
    p_exp = _pool(HV, gdn_device, 3)
    for idx_s, (_, s0_i) in enumerate(seqs[:2]):
        p_def[idx_s] = s0_i
        p_exp[idx_s] = s0_i
    p_def[2].fill_(3.5)
    p_exp[2].fill_(3.5)
    w_packed = tuple(torch.cat([seqs[0][0][j][:64], seqs[2][0][j][:64]]) for j in range(5))
    o_def = _bi(p_def, None, w_packed, cu=[0, 64, 128])["output"]
    o_exp = _bi(p_exp, [0, 1], w_packed, cu=[0, 64, 128])["output"]
    d_packed = tuple(torch.cat([seqs[0][0][j][64:65], seqs[2][0][j][64:65]]) for j in range(5))
    od_def = _bi(p_def, None, d_packed, cu=[0, 1, 2])["output"]
    od_exp = _bi(p_exp, [0, 1], d_packed, cu=[0, 1, 2])["output"]
    assert_bitwise({"o": o_def, "od": od_def, "p": p_def}, {"o": o_exp, "od": od_exp, "p": p_exp}, "default slots vs arange")


def test_checkpoint_indices_follow_offsets_and_slot_order(gdn_device):
    # Reuse the same token and sequence counts while changing each part of the cached mapping.
    x, _ = make_gdn_inputs(132, 4, 8, 53, gdn_device)
    for split, slots in ((65, [0, 1]), (65, [1, 0]), (63, [1, 0]), (65, [0, 1])):
        offsets = [0, split, 130]
        pool = _pool(8, gdn_device, slots=2)
        rows = _bi(pool, slots, _cut(x, 0, 130), cu=offsets, cu_seqlens_cpu=offsets)["output"]
        step = _bi(pool, slots, _cut(x, 130, 132), cu=[0, 1, 2])["output"]
        for i, slot in enumerate(slots):
            a, b = offsets[i : i + 2]
            single = _pool(8, gdn_device, slots=1)
            ref = _bi(single, [0], _cut(x, a, b))["output"]
            nxt = _bi(single, [0], _cut(x, 130 + i, 131 + i))["output"]
            assert_bitwise(
                {"rows": rows[a:b], "step": step[i], "state": pool[slot]},
                {"rows": ref, "step": nxt[0], "state": single[0]},
                f"split={split}, slots={slots}, sequence={i}",
            )


@pytest.mark.parametrize("heads", HEADS[:2], ids=lambda h: f"fprop-bf16-h{h[0]}x{h[1]}")
@pytest.mark.parametrize("pieces", [[64, 128, 9], [192, 64], [37, 100, 64, 70], [5, 3, 9, 300]])
def test_prefill_in_pieces_and_multi_token_spans(gdn_device, heads, pieces):
    HQ, HV = heads
    L = sum(pieces)
    x, s0 = make_gdn_inputs(L + 3, HQ, HV, L + len(pieces), gdn_device)
    ref_out, _ = _one_call_prefill(x, s0)
    aligned = all(n % CHUNK == 0 for n in pieces[:-1])
    pool = _pool(HV, gdn_device)
    pool[2] = s0
    rows, pos = [], 0
    for n in pieces:
        prefix = None if aligned and n > 1 else [pos]
        rows.append(_bi(pool, [2], _cut(x, pos, pos + n), prefix=prefix)["output"])
        pos += n
    rows += _decode_steps(pool, 2, x, L, L + 3)
    assert_bitwise({"output": torch.cat(rows)}, {"output": ref_out}, f"pieces={pieces}")


@pytest.mark.parametrize("T", [2, 8, 16, 32, 63], ids=lambda t: f"fprop-bf16-span{t}")
def test_span_and_single_step_placements_agree(gdn_device, T):
    HQ, HV = 16, 32
    starts = [0, 64 - T // 2, 31]
    seqs = [make_gdn_inputs(s + 2 * T, HQ, HV, 17 * T + s, gdn_device) for s in starts]
    refs = [_one_call_prefill(x, s0)[0] for x, s0 in seqs]
    results = []
    for use_span in (True, False):
        pool = _pool(HV, gdn_device, 4)
        for i, (s, (x, s0)) in enumerate(zip(starts, seqs, strict=True)):
            pool[i] = s0
            if s:
                _bi(pool, [i], _cut(x, 0, s))
        outs = []
        for step_idx in range(2):
            pos = [s + step_idx * T for s in starts]
            packed = tuple(torch.cat([x[j][p : p + T] for (x, _), p in zip(seqs, pos, strict=True)]) for j in range(5))
            if use_span:
                o = _bi(pool, [0, 1, 2], packed, cu=[0, T, 2 * T, 3 * T], prefix=pos)["output"]
            else:
                o = torch.empty_like(packed[2])
                for t in range(T):
                    tok = tuple(arr[t::T].contiguous() for arr in packed)
                    o[t::T] = _bi(pool, [0, 1, 2], tok, cu=[0, 1, 2, 3])["output"]
            outs.append(o)
            for i, p in enumerate(pos):
                assert_bitwise({"slice": o[T * i : T * (i + 1)]}, {"slice": refs[i][p : p + T]}, f"step={step_idx} seq={i}")
        results.append((torch.cat(outs), pool.clone()))
    assert_bitwise({"out": results[0][0], "pool": results[0][1]}, {"out": results[1][0], "pool": results[1][1]}, "span vs step")


def test_crossing_spans_on_large_grid(gdn_device):
    """More CTAs (24 * 48 = 1152) than fit on the GPU at once, crossing the 64-token chunk commit boundary."""
    HQ, HV = 16, 48
    B, start, T = 24, 40, 40
    seqs = [make_gdn_inputs(start + T, HQ, HV, 300 + i, gdn_device) for i in range(B)]
    refs = [_one_call_prefill(x, s0)[0] for x, s0 in seqs]
    pool = _pool(HV, gdn_device, B)
    for i, (_, s0) in enumerate(seqs):
        pool[i] = s0
    slots = list(range(B))

    def cat(a, b):
        return tuple(torch.cat([x[j][a:b] for x, _ in seqs]) for j in range(5))

    out0 = _bi(pool, slots, cat(0, start), cu=[start * i for i in range(B + 1)], prefix=[0] * B)["output"]
    for i in range(B):
        assert_bitwise({"out0": out0[start * i : start * (i + 1)]}, {"out0": refs[i][:start]}, f"seq {i} pre")

    out1 = cudnn.ops.gated_delta_net_forward(
        *cat(start, start + T),
        batch_invariant=True,
        initial_state=pool,
        state_indices=_i32(slots, gdn_device),
        cu_seqlens=_i32([T * i for i in range(B + 1)], gdn_device),
        cu_seqlens_cpu=[T * i for i in range(B + 1)],
        prefix_lens=torch.full((B,), start, dtype=torch.int64, device=gdn_device),
    )["output"]
    for i in range(B):
        assert_bitwise({"out1": out1[T * i : T * (i + 1)]}, {"out1": refs[i][start:]}, f"seq {i} post")
        want_state = _one_call_prefill(_cut(seqs[i][0], 0, CHUNK), seqs[i][1])[1][0]
        assert_bitwise({"state": pool[i]}, {"state": want_state}, f"seq {i} committed boundary")


def test_matches_independent_fp64_reference(gdn_device):
    lens = [130, 64, 7, 70]
    offs = _offsets(lens)
    (q, k, v, g, beta), _ = make_gdn_inputs(offs[-1], 4, 8, 901, gdn_device)
    s0 = (torch.randn(len(lens), 8, D, D, generator=torch.Generator().manual_seed(902)) * 0.08).to(gdn_device)
    pool = s0.clone()
    res = _bi(pool, list(range(len(lens))), (q, k, v, g, beta), cu=offs, output_final_state=True)
    ref_out, ref_state = fp64_gdn_reference((q, k, v, g, beta), lens, s0=s0)
    assert ((res["output"].double() - ref_out).norm() / ref_out.norm()).item() < 1e-2
    assert ((res["final_state"].double() - ref_state).norm() / ref_state.norm()).item() < 1e-2

    # MHA (HQ == HV == 8), non-default scale (0.23), and 4-byte-offset contiguous FP32 g/beta across prefill -> span -> decode
    (qm, km, vm, gm_base, bm_base), s0_mha = make_gdn_inputs(72, 8, 8, 903, gdn_device, steep=True)
    g_pad = torch.empty(72 * 8 + 1, dtype=torch.float32, device=gdn_device)
    b_pad = torch.empty(72 * 8 + 1, dtype=torch.float32, device=gdn_device)
    g_pad[1:] = gm_base.flatten()
    b_pad[1:] = bm_base.flatten()
    gm = g_pad[1:].view(72, 8)
    bm = b_pad[1:].view(72, 8)
    assert gm.data_ptr() % 16 == 4 and bm.data_ptr() % 16 == 4
    custom_scale = 0.23

    mha_full = s0_mha[None].clone()
    out_mha_full = cudnn.ops.gated_delta_net_forward(qm, km, vm, gm, bm, batch_invariant=True, initial_state=mha_full, scale=custom_scale)["output"]
    ref_mha_out, ref_mha_state = fp64_gdn_reference((qm, km, vm, gm, bm), [72], s0=s0_mha[None].clone(), scale=custom_scale)
    assert ((out_mha_full.double() - ref_mha_out).norm() / ref_mha_out.norm()).item() < 1e-2
    assert ((mha_full.double() - ref_mha_state).norm() / ref_mha_state.norm()).item() < 1e-2

    mha_split = s0_mha[None].clone()
    p0 = cudnn.ops.gated_delta_net_forward(
        qm[:60], km[:60], vm[:60], gm[:60], bm[:60], batch_invariant=True, initial_state=mha_split, scale=custom_scale, prefix_lens=_i32([0], gdn_device)
    )["output"]
    # 60..70 crosses the 64-token boundary with 4-byte-offset g and beta
    p1 = cudnn.ops.gated_delta_net_forward(
        qm[60:70],
        km[60:70],
        vm[60:70],
        gm[60:70],
        bm[60:70],
        batch_invariant=True,
        initial_state=mha_split,
        scale=custom_scale,
        prefix_lens=_i32([60], gdn_device),
    )["output"]
    p2 = cudnn.ops.gated_delta_net_forward(
        qm[70:71], km[70:71], vm[70:71], gm[70:71], bm[70:71], batch_invariant=True, initial_state=mha_split, scale=custom_scale
    )["output"]
    p3 = cudnn.ops.gated_delta_net_forward(
        qm[71:72], km[71:72], vm[71:72], gm[71:72], bm[71:72], batch_invariant=True, initial_state=mha_split, scale=custom_scale
    )["output"]
    assert_bitwise(
        {"output": torch.cat([p0, p1, p2, p3]), "state": mha_split},
        {"output": out_mha_full, "state": mha_full},
        "MHA + custom scale + 4-byte-aligned gates",
    )


def test_matches_flashinfer_batch_invariant_bitwise(gdn_device):
    flashinfer = pytest.importorskip("flashinfer")
    from cutlass.base_dsl.version_info import CUDA_VERSION

    if (int(CUDA_VERSION.major), int(CUDA_VERSION.minor)) < (13, 0):
        pytest.skip("upstream flashinfer batch_invariant gdn step kernel exceeds CUDA 12.9 static SMEM limit")
    HQ, HV = 16, 32
    lens = [200, 64, 37, 129, 5]
    cu = _offsets(lens)
    seqs = [make_gdn_inputs(n + 66, HQ, HV, 1200 + i, gdn_device) for i, n in enumerate(lens)]
    slots = [4, 0, 5, 2, 1]

    pool_fi = _pool(HV, gdn_device, 7)
    pool_cu = _pool(HV, gdn_device, 7)
    for s, (_, s0) in zip(slots, seqs, strict=True):
        pool_fi[s] = s0
        pool_cu[s] = s0

    packed = tuple(torch.cat([x[j][:n] for (x, _), n in zip(seqs, lens, strict=True)]) for j in range(5))
    out_fi, _ = flashinfer.chunk_gated_delta_rule(
        *packed,
        initial_state=pool_fi,
        output_final_state=True,
        state_indices=_i32(slots, gdn_device),
        cu_seqlens=_i32(cu, gdn_device),
        use_qk_l2norm_in_kernel=True,
        gate_domain="log",
        batch_invariant=True,
    )
    res_cu = _bi(pool_cu, slots, packed, cu=cu, output_final_state=True)
    assert_bitwise({"output": res_cu["output"], "pool": pool_cu}, {"output": out_fi, "pool": pool_fi}, "prefill parity")

    # Decode 66 steps across boundary
    for t in range(66):
        tok = tuple(torch.cat([x[j][n + t : n + t + 1] for (x, _), n in zip(seqs, lens, strict=True)]) for j in range(5))
        step_fi = flashinfer.chunk_gated_delta_rule(
            *tok,
            initial_state=pool_fi,
            state_indices=_i32(slots, gdn_device),
            cu_seqlens=_i32(list(range(len(lens) + 1)), gdn_device),
            use_qk_l2norm_in_kernel=True,
            gate_domain="log",
            batch_invariant=True,
        )
        step_cu = _bi(pool_cu, slots, tok, cu=list(range(len(lens) + 1)))["output"]
        assert_bitwise({"step": step_cu}, {"step": step_fi}, f"decode step {t}")
    assert_bitwise({"pool": pool_cu}, {"pool": pool_fi}, "post-decode pool parity")

    # Stateless + train_states parity
    ts_fi = torch.zeros(training_state_slots(lens), HV, D, D, device=gdn_device)
    ts_cu = torch.zeros(training_state_slots(lens), HV, D, D, device=gdn_device)
    st_fi = flashinfer.chunk_gated_delta_rule(
        *packed,
        cu_seqlens=_i32(cu, gdn_device),
        use_qk_l2norm_in_kernel=True,
        gate_domain="log",
        batch_invariant=True,
        train_states=ts_fi,
    )
    st_cu = cudnn.ops.gated_delta_net_forward(*packed, batch_invariant=True, cu_seqlens=_i32(cu, gdn_device), train_states=ts_cu)["output"]
    assert_bitwise({"output": st_cu, "train_states": ts_cu}, {"output": st_fi, "train_states": ts_fi}, "stateless + train_states parity")


def test_stateless_and_train_states_series(gdn_device):
    from cudnn.linear_attention.ops.gdn import run_gdn_bwd

    HQ, HV = 4, 8
    lens = [7, 64, 130, 1, 129]
    offs = _offsets(lens)
    x, _ = make_gdn_inputs(offs[-1], HQ, HV, 21, gdn_device)
    states = torch.full((training_state_slots(lens) + 1, HV, D, D), 7.0, device=gdn_device)
    prealloc_out = torch.empty_like(x[2])
    v0 = prealloc_out._version
    out_with = cudnn.ops.gated_delta_net_forward(*x, batch_invariant=True, cu_seqlens=_i32(offs, gdn_device), train_states=states, output=prealloc_out)[
        "output"
    ]
    assert out_with is prealloc_out and prealloc_out._version == v0 + 1
    out_plain = cudnn.ops.gated_delta_net_forward(*x, batch_invariant=True, cu_seqlens=_i32(offs, gdn_device))["output"]
    assert_bitwise({"output": out_with}, {"output": out_plain}, "train_states leaves output unchanged")
    assert bool((states[-1] == 7.0).all())

    rows = training_state_rows(lens)
    for i, seq_rows in enumerate(rows):
        for j, row in enumerate(seq_rows):
            n = CHUNK * j
            pool = _pool(HV, gdn_device, 1)
            if n:
                _bi(pool, [0], _cut(x, offs[i], offs[i] + n), cu=[0, n])
                _, ref_ck = fp64_gdn_reference(_cut(x, offs[i], offs[i] + n), [n])
                assert ((states[row].double() - ref_ck[0]).norm() / max(ref_ck[0].norm().item(), 1.0)).item() < 1e-2
            else:
                assert bool((states[row] == 0.0).all())
            assert_bitwise({"state": states[row]}, {"state": pool[0]}, f"seq={i} chunk={j}")

    # Batch permutation, subset, and duplication invariance of every exported train_states row
    for order in ([4, 3, 2, 1, 0], [2, 0, 4], [2, 4, 2]):
        sub_lens = [lens[i] for i in order]
        sub_offs = _offsets(sub_lens)
        sub_packed = tuple(torch.cat([x[j][offs[i] : offs[i + 1]] for i in order]) for j in range(5))
        sub_states = torch.empty(training_state_slots(sub_lens), HV, D, D, device=gdn_device)
        sub_out = cudnn.ops.gated_delta_net_forward(*sub_packed, batch_invariant=True, cu_seqlens=_i32(sub_offs, gdn_device), train_states=sub_states)["output"]
        sub_rows = training_state_rows(sub_lens)
        for pos, orig_idx in enumerate(order):
            assert_bitwise(
                {"out": sub_out[sub_offs[pos] : sub_offs[pos + 1]]},
                {"out": out_with[offs[orig_idx] : offs[orig_idx + 1]]},
                f"train_states perm out {order} pos={pos}",
            )
            for r_sub, r_orig in zip(sub_rows[pos], rows[orig_idx], strict=True):
                assert_bitwise({"ck": sub_states[r_sub]}, {"ck": states[r_orig]}, f"train_states perm ck {order} pos={pos}")

    # Real cuDNN GDN backward consumer: gradients computed from exported train_states match recomputed backward
    dO = (torch.randn(offs[-1], HV, D, generator=torch.Generator().manual_seed(22)) * 0.1).to(device=gdn_device, dtype=torch.bfloat16)
    cu_dev = _i32(offs, gdn_device)
    grads_ck = run_gdn_bwd(
        dO, *x, cu_dev, D**-0.5, state_checkpoints=states[:-1], checkpoint_every_n_tokens=CHUNK, use_qk_l2norm_in_kernel=True, gate_domain="log"
    )
    grads_recomp = run_gdn_bwd(dO, *x, cu_dev, D**-0.5, use_qk_l2norm_in_kernel=True, gate_domain="log")
    for g_name, got_g, ref_g in zip(("dq", "dk", "dv", "dg", "dbeta"), grads_ck[:5], grads_recomp[:5], strict=True):
        denom = max(ref_g.double().norm().item(), 1.0)
        assert ((got_g.double() - ref_g.double()).norm().item() / denom) < 5e-3, g_name


@pytest.mark.parametrize("mode", ["decode", "span", "decode_defaults_and_span_no_prefix", "span_i64_and_no_offsets"])
def test_cuda_graph_capture_allocates_nothing_and_never_synchronizes(gdn_device, mode):
    HQ, HV = 16, 32
    if mode in ("decode", "span"):
        B = 3
        T = 1 if mode == "decode" else 5
        calls = 70 if mode == "decode" else 16
        seqs = [make_gdn_inputs(T * calls, HQ, HV, 700 + i, gdn_device) for i in range(B)]
        refs = [_one_call_prefill(x, s0)[0] for x, s0 in seqs]

        pool = _pool(HV, gdn_device, B + 1)
        slots = _i32([2, 0, 3], gdn_device)
        for i, (_, s0) in enumerate(seqs):
            pool[int(slots[i])] = s0

        bufs = tuple(torch.empty((B * T, *arr.shape[1:]), dtype=arr.dtype, device=gdn_device) for arr in seqs[0][0])
        out = torch.empty((B * T, HV, D), dtype=torch.bfloat16, device=gdn_device)
        cu = _i32([T * i for i in range(B + 1)], gdn_device)
        prefix = torch.zeros(B, dtype=torch.int32, device=gdn_device) if mode == "span" else None

        def load(step_idx: int):
            for j, buf in enumerate(bufs):
                buf.copy_(torch.cat([x[j][T * step_idx : T * (step_idx + 1)] for x, _ in seqs]))
            if prefix is not None:
                prefix.fill_(T * step_idx)

        def run_step():
            cudnn.ops.gated_delta_net_forward(
                *bufs,
                batch_invariant=True,
                initial_state=pool,
                state_indices=slots,
                cu_seqlens=cu,
                prefix_lens=prefix,
                output=out,
            )

        # Warm call outside capture + verify zero steady-state allocations & no sync under sync-debug error mode
        load(0)
        run_step()
        torch.cuda.synchronize(gdn_device)

        alloc_before = torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"]
        prev_sync = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            run_step()
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync)
        assert torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"] == alloc_before

        # Reset pool and step 0 cleanly, then capture on an explicit non-default stream
        pool.zero_()
        for i, (_, s0) in enumerate(seqs):
            pool[int(slots[i])] = s0
        gdn_pool.get_pool(pool, HQ).cnt.fill_(gdn_pool.STALE)

        load(0)
        run_step()
        for i in range(B):
            assert_bitwise({"out": out[T * i : T * (i + 1)]}, {"out": refs[i][:T]}, f"{mode} warmup seq {i}")
        torch.cuda.synchronize(gdn_device)

        cap_stream = torch.cuda.Stream(device=gdn_device)
        graph = torch.cuda.CUDAGraph()
        try:
            load(1)
            cap_stream.wait_stream(torch.cuda.current_stream(gdn_device))
            with torch.cuda.graph(graph, stream=cap_stream):
                alloc_cap = torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"]
                prev_sync = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    run_step()
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync)
                assert torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"] == alloc_cap
            torch.cuda.current_stream(gdn_device).wait_stream(cap_stream)
            for c in range(1, calls):
                load(c)
                out.fill_(float("nan"))
                graph.replay()
                for i in range(B):
                    assert_bitwise(
                        {"out": out[T * i : T * (i + 1)]},
                        {"out": refs[i][T * c : T * (c + 1)]},
                        f"{mode} replay {c} seq {i}",
                    )
        finally:
            graph.reset()
        return

    if mode == "decode_defaults_and_span_no_prefix":
        # Warm a brand-new pool with a single-token decode (omitting state_indices and cu_seqlens), then verify
        # zero allocations & zero syncs both in eager decode and in a captured 2-token span WITHOUT prefix_lens or state_indices!
        x, s0 = make_gdn_inputs(8, HQ, HV, 750, gdn_device)
        ref = _one_call_prefill(x, s0)[0]
        pool = s0[None].clone()
        tok1 = _cut(x, 0, 1)
        out1 = torch.empty_like(tok1[2])
        cudnn.ops.gated_delta_net_forward(*tok1, batch_invariant=True, initial_state=pool, output=out1)
        torch.cuda.synchronize(gdn_device)

        # Warm decode with omitted state_indices allocates 0 bytes and never syncs
        alloc0 = torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"]
        prev_sync = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            cudnn.ops.gated_delta_net_forward(*tok1, batch_invariant=True, initial_state=pool, output=out1)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync)
        assert torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"] == alloc0

        # Now capture a 2-token span with NO prefix_lens, NO state_indices, NO cu_seqlens on the decode-warmed pool!
        pool.copy_(s0[None])
        tok2 = _cut(x, 0, 2)
        out2 = torch.empty_like(tok2[2])
        torch.cuda.synchronize(gdn_device)
        cap_stream = torch.cuda.Stream(device=gdn_device)
        graph = torch.cuda.CUDAGraph()
        try:
            cap_stream.wait_stream(torch.cuda.current_stream(gdn_device))
            with torch.cuda.graph(graph, stream=cap_stream):
                # Measure inside `torch.cuda.graph(...)`: on PyTorch <= 2.13, `CUDAGraph.capture_begin` itself
                # allocates two internal `CUDAGeneratorState` extragraph tensors (`seed_extragraph`, `offset_extragraph`).
                alloc_cap = torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"]
                prev_sync = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    cudnn.ops.gated_delta_net_forward(*tok2, batch_invariant=True, initial_state=pool, output=out2)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync)
                assert torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"] == alloc_cap
            torch.cuda.current_stream(gdn_device).wait_stream(cap_stream)
            out2.fill_(float("nan"))
            graph.replay()
            assert_bitwise({"out": out2}, {"out": ref[:2]}, "no-prefix default-slot span replay")
        finally:
            graph.reset()
        return

    # mode == "span_i64_and_no_offsets": int64 cu_seqlens + int64 prefix_lens + dynamic slot mutation in replay, zero allocs
    B, T = 2, 4
    seqs = [make_gdn_inputs(8, HQ, HV, 760 + i, gdn_device) for i in range(B)]
    refs = [_one_call_prefill(x, s0)[0] for x, s0 in seqs]
    pool = _pool(HV, gdn_device, 3)
    pool[0] = seqs[0][1]
    pool[2] = seqs[1][1]
    slots = _i32([0, 2], gdn_device)
    cu_i64 = torch.tensor([0, T, 2 * T], dtype=torch.int64, device=gdn_device)
    pre_i64 = torch.zeros(B, dtype=torch.int64, device=gdn_device)
    bufs = tuple(torch.cat([x[j][:T] for x, _ in seqs]).contiguous() for j in range(5))
    out = torch.empty((B * T, HV, D), dtype=torch.bfloat16, device=gdn_device)

    cudnn.ops.gated_delta_net_forward(*bufs, batch_invariant=True, initial_state=pool, state_indices=slots, cu_seqlens=cu_i64, prefix_lens=pre_i64, output=out)
    torch.cuda.synchronize(gdn_device)

    alloc0 = torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"]
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        cudnn.ops.gated_delta_net_forward(
            *bufs, batch_invariant=True, initial_state=pool, state_indices=slots, cu_seqlens=cu_i64, prefix_lens=pre_i64, output=out
        )
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
    assert torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"] == alloc0

    cap_stream = torch.cuda.Stream(device=gdn_device)
    graph = torch.cuda.CUDAGraph()
    try:
        for j, buf in enumerate(bufs):
            buf.copy_(torch.cat([x[j][T : 2 * T] for x, _ in seqs]))
        pre_i64.fill_(T)
        cap_stream.wait_stream(torch.cuda.current_stream(gdn_device))
        with torch.cuda.graph(graph, stream=cap_stream):
            alloc_cap = torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"]
            prev_sync = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                cudnn.ops.gated_delta_net_forward(
                    *bufs, batch_invariant=True, initial_state=pool, state_indices=slots, cu_seqlens=cu_i64, prefix_lens=pre_i64, output=out
                )
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
            assert torch.cuda.memory_stats(gdn_device)["allocation.all.allocated"] == alloc_cap
        torch.cuda.current_stream(gdn_device).wait_stream(cap_stream)
        out.fill_(float("nan"))
        graph.replay()
        assert_bitwise({"s0": out[:T], "s1": out[T:]}, {"s0": refs[0][T : 2 * T], "s1": refs[1][T : 2 * T]}, "int64 span replay")
        # Mutate slots in place to swap sequences [2, 0] and restart from boundary (prefix=0)
        pool[0] = seqs[0][1]
        pool[2] = seqs[1][1]
        slots.copy_(_i32([2, 0], gdn_device))
        pre_i64.zero_()
        for j, buf in enumerate(bufs):
            buf.copy_(torch.cat([seqs[1][0][j][:T], seqs[0][0][j][:T]]))
        out.fill_(float("nan"))
        graph.replay()
        assert_bitwise({"s1": out[:T], "s0": out[T:]}, {"s1": refs[1][:T], "s0": refs[0][:T]}, "int64 span swapped-slot replay")
    finally:
        graph.reset()


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group("warm_stress")
@pytest.mark.parametrize("kernel_kind", ["decode_step", "span_commit", "prefill_bt64"])
def test_warm_stress_stage_handback(gdn_device, kernel_kind):
    import warm_stress
    from cudnn.frost.device import compute_capability, multiprocessor_count, resolve_device
    from cudnn.linear_attention.batch_invariant.gdn.prefill_bt64 import (
        GatedDeltaNetChunkedKernel,
        _compile_prefill,
        _prefill_kernel_variant,
        run_chunked_prefill_bt64,
    )
    from cudnn.linear_attention.batch_invariant.gdn.qk_l2norm import normalize_qk
    from cudnn.linear_attention.batch_invariant.gdn.step_kernel import StepModule

    warm_stress.build_launchers(gdn_device)
    validation = warm_stress.stress_validation(gdn_device)
    scale = D**-0.5

    if kernel_kind in ("decode_step", "span_commit"):
        # Pre-seed open chunk up to row 60, then run either single-token decode (row 63 -> commit) or 5-token span
        # (rows 60..64 -> commit + row 0 of next chunk), checking EVERY written tensor (out + pool + all 9 side buffers)!
        HQ, HV, B = 16, 32, 10  # 320 CTAs (>= 2 blocks/SM on SM100/103)
        pre_len = 63 if kernel_kind == "decode_step" else 60
        T_seq = 1 if kernel_kind == "decode_step" else 5
        total_seq = pre_len + T_seq
        seqs = [make_gdn_inputs(total_seq + 1, HQ, HV, 1101 + i, gdn_device) for i in range(B)]
        s0 = torch.stack([s for _, s in seqs])
        pool = s0.clone()
        side = (
            torch.zeros(B, HV, D, D, dtype=torch.bfloat16, device=gdn_device),
            torch.full((B, HV), 256, dtype=torch.int32, device=gdn_device),
            torch.zeros(B, HV, CHUNK, dtype=torch.float32, device=gdn_device),
            torch.zeros(B, HV, CHUNK, dtype=torch.float32, device=gdn_device),
            torch.zeros(B, CHUNK, HV, D, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(B, HV, CHUNK, CHUNK, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(B, HV, CHUNK, CHUNK, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(B, HV, CHUNK, D, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(B, HV, CHUNK, D, dtype=torch.bfloat16, device=gdn_device),
        )
        side_names = ("state_bf16", "cnt", "ring_l", "ring_b", "kn", "m_rows", "x_rows", "vks_rows", "nv_rows")
        slots = torch.arange(B, dtype=torch.int32, device=gdn_device)
        pre_starts = torch.arange(0, B * pre_len, pre_len, dtype=torch.int32, device=gdn_device)
        pre_ends = pre_starts + pre_len
        pre_zero = torch.zeros(B, dtype=torch.int32, device=gdn_device)
        pre_inputs = tuple(torch.cat([x[j][:pre_len] for x, _ in seqs]).contiguous() for j in range(5))
        pre_out = torch.empty_like(pre_inputs[2])
        StepModule.span(*pre_inputs, slots, pre_starts, pre_ends, pre_zero, pre_out, pool, *side, scale)
        torch.cuda.synchronize(gdn_device)

        seed_pool = pool.clone()
        seed_side = tuple(t.clone() for t in side)

        q, k, v, g, beta = (torch.cat([x[j][pre_len:total_seq] for x, _ in seqs]).contiguous() for j in range(5))
        out = torch.empty_like(v)
        starts = torch.arange(0, B * T_seq, T_seq, dtype=torch.int32, device=gdn_device)
        ends = starts + T_seq
        prefix = torch.full((B,), pre_len, dtype=torch.int32, device=gdn_device)

        # Independent oracle for out + committed FP32 boundary state at token 64 from prefill_bt64
        all_64 = tuple(torch.cat([x[j][:CHUNK] for x, _ in seqs]).contiguous() for j in range(5))
        ref_64_out = torch.empty_like(all_64[2])
        ref_64_state = s0.clone()
        cu_64 = torch.arange(0, (B + 1) * CHUNK, CHUNK, dtype=torch.int32, device=gdn_device)
        run_chunked_prefill_bt64(
            q=all_64[0],
            k=all_64[1],
            v=all_64[2],
            g_log=all_64[3],
            beta=all_64[4],
            output=ref_64_out,
            cu_seqlens=cu_64,
            initial_state=ref_64_state,
            output_state=ref_64_state,
            scale=scale,
            state_indices=slots,
            output_state_indices=slots,
        )
        if total_seq > CHUNK:
            all_tot = tuple(torch.cat([x[j][:total_seq] for x, _ in seqs]).contiguous() for j in range(5))
            ref_tot_out = torch.empty_like(all_tot[2])
            cu_tot = torch.arange(0, (B + 1) * total_seq, total_seq, dtype=torch.int32, device=gdn_device)
            run_chunked_prefill_bt64(
                q=all_tot[0],
                k=all_tot[1],
                v=all_tot[2],
                g_log=all_tot[3],
                beta=all_tot[4],
                output=ref_tot_out,
                cu_seqlens=cu_tot,
                initial_state=s0.clone(),
                output_state=None,
                scale=scale,
                state_indices=slots,
            )
            expect_out = torch.cat([ref_tot_out[i * total_seq + pre_len : (i + 1) * total_seq] for i in range(B)]).contiguous()
        else:
            expect_out = torch.cat([ref_64_out[i * CHUNK + pre_len : (i + 1) * CHUNK] for i in range(B)]).contiguous()
        torch.cuda.synchronize(gdn_device)

        if kernel_kind == "decode_step":
            launch_fn = lambda: StepModule.step(q, k, v, g, beta, slots, out, pool, *side, scale)  # noqa: E731
            refills = 4  # Ss->VKS/NV, Ks->Xs/Ms, Vs/Ss->S32, As->Kb
        else:
            launch_fn = lambda: StepModule.span(q, k, v, g, beta, slots, starts, ends, prefix, out, pool, *side, scale)  # noqa: E731
            refills = T_seq + 1

        # Verify cold launch matches the independent prefill_bt64 oracle on out and committed pool state,
        # and verify subsequent token decode from the resulting side state also matches prefill_bt64!
        launch_fn()
        torch.cuda.synchronize(gdn_device)
        assert_bitwise({"output": out, "pool": pool}, {"output": expect_out, "pool": ref_64_state}, f"{kernel_kind} cold vs prefill_bt64")
        extra_tok = tuple(torch.cat([x[j][total_seq : total_seq + 1] for x, _ in seqs]).contiguous() for j in range(5))
        extra_out = torch.empty_like(extra_tok[2])
        pool_next = pool.clone()
        side_next = tuple(t.clone() for t in side)
        StepModule.step(*extra_tok, slots, extra_out, pool_next, *side_next, scale)
        all_next = tuple(torch.cat([x[j][: total_seq + 1] for x, _ in seqs]).contiguous() for j in range(5))
        ref_next_out = torch.empty_like(all_next[2])
        cu_next = torch.arange(0, (B + 1) * (total_seq + 1), total_seq + 1, dtype=torch.int32, device=gdn_device)
        run_chunked_prefill_bt64(
            q=all_next[0],
            k=all_next[1],
            v=all_next[2],
            g_log=all_next[3],
            beta=all_next[4],
            output=ref_next_out,
            cu_seqlens=cu_next,
            initial_state=s0.clone(),
            output_state=None,
            scale=scale,
            state_indices=slots,
        )
        expect_next = torch.cat([ref_next_out[i * (total_seq + 1) + total_seq : (i + 1) * (total_seq + 1)] for i in range(B)]).contiguous()
        assert_bitwise({"next": extra_out}, {"next": expect_next}, f"{kernel_kind} next-token decode vs prefill_bt64")

        # warm_stress._prepare fills listed `outputs` with 0xC3 after `reset()`. Restoring the pre-seeded open-chunk
        # state before `launch_fn()` gives every launch identical pre-commit state while checking all 11 written buffers.
        def seeded_launch():
            pool.copy_(seed_pool)
            for dst, src in zip(side, seed_side, strict=True):
                dst.copy_(src)
            launch_fn()

        outputs_dict = {"output": out, "pool": pool, **{n: t for n, t in zip(side_names, side, strict=True)}}
        case = warm_stress.StressCase(
            name=f"gdn_bi_{kernel_kind}",
            launch=seeded_launch,
            outputs=outputs_dict,
            thread_blocks=B * HV,
            refills_per_launch=refills,
        )
    else:
        device_index = resolve_device(gdn_device)
        major, minor = compute_capability(device_index)
        variant = _prefill_kernel_variant(major, minor)
        num_sm = multiprocessor_count(device_index)
        HQ, HV, B, T_seq = 16, 32, 5, 640  # 10 chunks -> refills 5-stage gate/beta, 3-stage V, 4-stage K, 2-stage Q
        (q, k, v, g, beta), _ = make_gdn_inputs(B * T_seq, HQ, HV, 1201, gdn_device)
        s0 = (torch.randn(B, HV, D, D, generator=torch.Generator().manual_seed(1202)) * 0.05).to(gdn_device)
        cu = torch.arange(0, (B + 1) * T_seq, T_seq, dtype=torch.int32, device=gdn_device)
        slots = torch.arange(B, dtype=torch.int32, device=gdn_device)
        qn, kn = normalize_qk(q, k)
        gate_lin = torch.exp(g.float())
        ws = torch.empty(GatedDeltaNetChunkedKernel.get_workspace_size(num_sm, B, HQ, HV, True), dtype=torch.int8, device=gdn_device)
        out = torch.empty_like(v)
        out_state = torch.empty_like(s0)
        store_align = 32 if out_state.data_ptr() % 32 == 0 else 16
        load_align = 32 if (s0.data_ptr() % 32 == 0 and variant != "sm107") else 16
        compiled = _compile_prefill(
            device_index=device_index,
            kernel_variant=variant,
            num_sm=num_sm,
            HQ=HQ,
            HV=HV,
            DK=D,
            is_GQA=False,
            use_initial_state=True,
            store_final_state=True,
            enable_checkpoints=False,
            use_state_indices=True,
            cu_seqlens_dtype_str="torch.int32",
            state_indices_dtype_str="torch.int32",
            cu_checkpoints_dtype_str="none",
            output_state_indices_dtype_str="torch.int32",
            checkpoint_state_indices_dtype_str="none",
            prefix_lens_dtype_str="none",
            state_stride_divisibility=D,
            store_align=store_align,
            load_align=load_align,
        )
        compiled(qn, kn, v, gate_lin, beta, out, cu, s0, out_state, slots, None, None, slots, None, None, 0, scale, ws)
        torch.cuda.synchronize(gdn_device)

        # Independent reference from single-step decode across all 640 tokens
        ref_pool = s0.clone()
        ref_rows = []
        for t in range(T_seq):
            tok = tuple(arr[t::T_seq].contiguous() for arr in (q, k, v, g, beta))
            ref_rows.append(_bi(ref_pool, list(range(B)), tok, cu=list(range(B + 1)))["output"])
        ref_out = torch.stack(ref_rows, dim=1).reshape(B * T_seq, HV, D).contiguous()
        torch.cuda.synchronize(gdn_device)

        case = warm_stress.StressCase(
            name="gdn_bi_prefill_bt64",
            launch=lambda: compiled(qn, kn, v, gate_lin, beta, out, cu, s0, out_state, slots, None, None, slots, None, None, 0, scale, ws),
            outputs={"output": out, "final_state": out_state},
            thread_blocks=min(B * HV, num_sm),
            refills_per_launch=5,
            reference={"output": ref_out, "final_state": ref_pool},
        )

    warm_stress.assert_warm_stress(case, validation=validation)


@pytest.mark.parametrize("mode", ["pool_prefill_decode", "stateless_train_states"], ids=["fprop-bf16-pool", "fprop-bf16-stateless"])
def test_golden(gdn_device, mode):
    # Dyadic inputs keep the golden independent of any RNG float stream.
    gen = torch.Generator().manual_seed(20261213)
    HQ, HV, L = 4, 8, 133
    q = (torch.randint(-16, 17, (L, HQ, D), generator=gen).float() / 8.0).to(device=gdn_device, dtype=torch.bfloat16)
    k = (torch.randint(-16, 17, (L, HQ, D), generator=gen).float() / 8.0).to(device=gdn_device, dtype=torch.bfloat16)
    v = (torch.randint(-16, 17, (L, HV, D), generator=gen).float() / 8.0).to(device=gdn_device, dtype=torch.bfloat16)
    g = (torch.randint(-32, 0, (L, HV), generator=gen).float() / 64.0).to(device=gdn_device, dtype=torch.float32)
    beta = (torch.randint(1, 16, (L, HV), generator=gen).float() / 16.0).to(device=gdn_device, dtype=torch.float32)

    if mode == "pool_prefill_decode":
        s0 = (torch.randint(-8, 9, (1, HV, D, D), generator=gen).float() / 64.0).to(device=gdn_device, dtype=torch.float32)

        def run():
            p = s0.clone()
            r0 = _bi(p, [0], (q[:100], k[:100], v[:100], g[:100], beta[:100]))["output"]
            r1 = _bi(p, [0], (q[100:130], k[100:130], v[100:130], g[100:130], beta[100:130]), prefix=[100])["output"]
            steps = _decode_steps(p, 0, (q, k, v, g, beta), 130, L)
            return {"output": torch.cat([r0, r1, *steps]), "final_state": p}

        outputs = assert_replays(run, repeats=4)
        ref_out, ref_state = fp64_gdn_reference((q, k, v, g, beta), [L], s0=s0)
        assert ((outputs["output"].double() - ref_out).norm() / ref_out.norm()).item() < 1e-2
        assert ((outputs["final_state"].double() - ref_state).norm() / ref_state.norm()).item() < 1e-2
        inputs = {"q": q, "k": k, "v": v, "g": g, "beta": beta, "s0": s0}
    else:
        cu = _i32([0, 65, L], gdn_device)

        def run():
            ts = torch.zeros(training_state_slots([65, L - 65]), HV, D, D, device=gdn_device, dtype=torch.float32)
            res = cudnn.ops.gated_delta_net_forward(q, k, v, g, beta, batch_invariant=True, cu_seqlens=cu, train_states=ts)
            return {"output": res["output"], "train_states": ts}

        outputs = assert_replays(run, repeats=4)
        lens_g = [65, L - 65]
        offs_g = _offsets(lens_g)
        ref_out, _ = fp64_gdn_reference((q, k, v, g, beta), lens_g)
        assert ((outputs["output"].double() - ref_out).norm() / ref_out.norm()).item() < 1e-2
        for seq_i, seq_rows in enumerate(training_state_rows(lens_g)):
            for chunk_j, row_idx in enumerate(seq_rows):
                n_tok = CHUNK * chunk_j
                if n_tok == 0:
                    assert bool((outputs["train_states"][row_idx] == 0.0).all())
                else:
                    _, ref_ck = fp64_gdn_reference(_cut((q, k, v, g, beta), offs_g[seq_i], offs_g[seq_i] + n_tok), [n_tok])
                    assert ((outputs["train_states"][row_idx].double() - ref_ck[0]).norm() / max(ref_ck[0].norm().item(), 1.0)).item() < 1e-2
        inputs = {"q": q, "k": k, "v": v, "g": g, "beta": beta, "cu": cu}

    assert_golden(
        f"bi_gdn_bf16_c64_{mode}",
        inputs,
        outputs,
        baseline_dir=Path(__file__).with_name("goldens"),
    )
