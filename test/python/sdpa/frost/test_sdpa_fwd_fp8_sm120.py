# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the FROST SM120 DSL per-tensor FP8 SDPA-forward engine.

Drives ``graph.sdpa_fp8`` (FP8 E4M3 Q/K/V + scalar per-tensor descales) routed to
the ``sdpa_fwd_prefill_sm120_fp8`` engine, and validates O against an fp32-dequant
reference. ``Amax_O`` is produced in-kernel (bitcast-int32 atomicMax over the
pre-cast fp32 values) and checked; there is no Amax_S output (graphs that
declare one are declined and route to the native backend).

SM120 envelope (see engines._sm120_fp8_spec): E4M3/E5M2 in, FP16/BF16/FP8
out (fp8 O via a direct quantizing store, Scale_O applied pre-cast), head
TILES any multiple of 32 up to 256 with the QK^T and P@V sides independent
(both dims in (256, 512] ride the d512 flavor, ``sm120/prefill_d512_fp8.py``),
actual head dims any multiple of 16 up to the tile via TMA zero-padding
(graphs reach the whole range: the python-native validate defers the C++
sdpa_fp8 node's d <= 128 gate when this engine is a candidate), causal /
bottom-right / SWA / right-band / KV-padding masks, per-batch seq_len_q trim,
ragged S_kv without a padding mask (skv_tile=0), dense_flex layouts, THD
(ragged) with token- or head-major Stats, and attention sinks
(sink-extended denominator, no sink column in P).

Requires: SM120/SM121 (Blackwell GeForce), cutlass-dsl. Skips otherwise.
"""

import math
from dataclasses import replace
from typing import NamedTuple

import pytest
import torch

from test_utils import torch_fork_set_rng

from cudnn.sdpa.fwd.engines import engine_name
from frost_test_utils import make_dense_stats, requires_blackwell_geforce, requires_dsl, select_engine as _select_engine, offers_engine, sm120_owner

pytestmark = [requires_blackwell_geforce, requires_dsl]

_E4M3_MAX = 448.0
_E5M2_MAX = 57344.0
_FP8_MAX = {torch.float8_e4m3fn: _E4M3_MAX, torch.float8_e5m2: _E5M2_MAX}


class _RunResult(NamedTuple):
    output: torch.Tensor
    reference: torch.Tensor
    amax: float
    reference_amax: float
    stats: torch.Tensor
    reference_stats: torch.Tensor


# Block-scaled O (sdpa_fp8 + sf_o): "nvfp4" = FP4_E2M1 O + E4M3 scale per 16 d,
# "mxfp8" = FP8_E4M3 O + UE8M0 scale per 32 d (see test_sdpa_fwd_fp8_sm100.py).
_BLOCK_SCALED_O = {"nvfp4": 16, "mxfp8": 32}


class _BlockScaledRunResult(NamedTuple):
    output: torch.Tensor  # dequantized O (B, H, S, d), fp32, in Scale_O units
    reference: torch.Tensor  # fp32 reference O * Scale_O
    amax: float
    reference_amax: float
    sf_pad_ok: bool
    scale_o: float


def _quant(x, dtype=torch.float8_e4m3fn):
    fmax = _FP8_MAX[dtype]
    dq = (x.abs().amax().clamp_min(1e-8) / fmax).item()
    return (x / dq).clamp(-fmax, fmax).to(dtype), dq


def _ref(qd, kd, vd, *, scale, is_causal=False, bottom_right=False, swa_window=None, right_bound=0, seq_lens_kv=None, seq_lens_q=None, sinks=None):
    b, h_q, s_q, _ = qd.shape
    _, h_kv, s_kv, _ = vd.shape
    dev = qd.device
    g = h_q // h_kv
    k_e = kd.repeat_interleave(g, dim=1)
    v_e = vd.repeat_interleave(g, dim=1)
    scores = torch.matmul(qd, k_e.transpose(-1, -2)) * scale
    i = torch.arange(s_q, device=dev).view(1, 1, s_q, 1)
    j = torch.arange(s_kv, device=dev).view(1, 1, 1, s_kv)
    masked = torch.zeros(1, 1, s_q, s_kv, dtype=torch.bool, device=dev)
    if is_causal:
        lim = (i + (s_kv - s_q) if bottom_right else i) + right_bound
        masked = masked | (j > lim)
    if swa_window is not None:
        masked = masked | (j < i - swa_window)
    if seq_lens_kv is not None:
        slk = torch.as_tensor(seq_lens_kv, device=dev, dtype=torch.long).view(b, 1, 1, 1)
        masked = masked | (j >= slk)
    scores = scores.masked_fill(masked, float("-inf"))
    if sinks is not None:
        sink_col = sinks.flatten().float().view(1, h_q, 1, 1).expand(b, h_q, s_q, 1)
        scores = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)[..., :s_kv]
    out = torch.matmul(probs, v_e)
    lse = torch.logsumexp(scores, dim=-1)
    if seq_lens_q is not None:
        # cuDNN dense padded-Q trim: rows at/past seq_len_q[b] write O := 0 /
        # LSE := -inf (softmax of a fully -inf row is NaN in torch; the trim
        # replaces it).
        slq = torch.as_tensor(seq_lens_q, device=dev, dtype=torch.long).view(b, 1, 1, 1)
        row_dead = i >= slq
        out = torch.where(row_dead, torch.zeros((), device=dev), out)
        lse = lse.masked_fill(row_dead.squeeze(-1), float("-inf"))
    # Fully-masked rows are -inf in logsumexp; the kernel writes -inf too.
    return out, lse


def _run(
    B,
    H_q,
    H_kv,
    S_q,
    S_kv,
    *,
    scale,
    sdpa_kwargs,
    seq_lens_kv=None,
    seq_lens_q=None,
    tiles=None,
    pack_gqa=None,
    s_descale_gain=1.0,
    sync_debug=False,
    D=128,
    D_v=None,
    io_dtype=torch.float8_e4m3fn,
    o_dtype=torch.float16,
    so_val=1.0,
    layout="bshd",
    sinks=None,
    stats_layout="contiguous",
    with_stats=True,
    poison_kv_pad=False,
    block_scaled_o=None,
    sf_o_layout="planes",
    negative_descale_q=False,
    qkv=None,
    sched_policy=None,
    split_kv=None,
    capture=None,
    quantized_qkv=None,
):
    import cudnn

    dev = "cuda"
    D_v = D if D_v is None else D_v
    if quantized_qkv is None:
        if qkv is None:
            Qf = torch.randn(B, H_q, S_q, D, device=dev) * 0.5
            Kf = torch.randn(B, H_kv, S_kv, D, device=dev) * 0.5
            Vf = torch.randn(B, H_kv, S_kv, D_v, device=dev) * 0.5
        else:
            Qf, Kf, Vf = qkv
        Q8, dq = _quant(Qf, io_dtype)
        K8, dk = _quant(Kf, io_dtype)
        V8, dv = _quant(Vf, io_dtype)
    else:
        (Q8, dq), (K8, dk), (V8, dv) = quantized_qkv
    if negative_descale_q:
        # Same dequantized Q, with a negative descale_q * descale_k on the device.
        Q8, dq = (-Q8.float()).to(io_dtype), -dq

    def bshd(x8):
        return x8.permute(0, 2, 1, 3).contiguous().transpose(1, 2)

    if layout == "bshd":
        Qb, Kb, Vb = bshd(Q8), bshd(K8), bshd(V8)
        Ob = torch.empty(B, S_q, H_q, D_v, device=dev, dtype=o_dtype).transpose(1, 2)
    elif layout == "bhsd":
        # BHSD-contiguous (torch's natural layout) -- NOT BSHD-physical; the
        # dense_flex relaxation normalizes it via one gather / scatter copy.
        Qb, Kb, Vb = Q8.contiguous(), K8.contiguous(), V8.contiguous()
        Ob = torch.empty(B, H_q, S_q, D_v, device=dev, dtype=o_dtype)
    elif layout == "padded_s":
        # Padded S stride: rows allocated with slack between sequences.
        def pad_s(x8, s):
            buf = torch.zeros(x8.shape[0], x8.shape[1], s + 24, x8.shape[3], device=dev, dtype=x8.dtype)
            buf[:, :, :s, :] = x8
            return buf[:, :, :s, :]

        Qb, Kb, Vb = pad_s(Q8, S_q), pad_s(K8, S_kv), pad_s(V8, S_kv)
        Ob = torch.zeros(B, H_q, S_q + 24, D_v, device=dev, dtype=o_dtype)[:, :, :S_q, :]
    else:
        raise ValueError(f"unknown layout {layout!r}")
    blk = _BLOCK_SCALED_O.get(block_scaled_o, 0)
    if blk == 16 and not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("the packed FP4 dtype (torch.float4_e2m1fn_x2) needs torch >= 2.8")
    if blk == 16:
        # FP4 O: the byte container (two E2M1 per byte) in torch's packed dtype, BSHD-physical.
        assert layout == "bshd", "the block-scaled O tests run the BSHD layout"
        Ob = torch.full((B, S_q, H_q, D_v // 2), 0x7F, device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2).transpose(1, 2)
    if poison_kv_pad:
        # Uninitialized dense padding: fp8 NaN bit patterns in the K/V rows past
        # each batch's KV length. The reference reads the clean K8/V8; the kernel
        # must keep the pad rows out of both S and P @ V.
        assert seq_lens_kv is not None and layout == "bshd"
        Kb, Vb = Kb.clone(), Vb.clone()
        nan8 = torch.tensor(float("nan")).to(io_dtype)
        for b, n in enumerate(seq_lens_kv):
            Kb[b, :, n:, :] = nan8
            Vb[b, :, n:, :] = nan8
    lse = make_dense_stats(B, H_q, S_q, stats_layout) if with_stats else None
    amax_o = torch.zeros(1, 1, 1, 1, device=dev, dtype=torch.float32)

    def sc(val):
        return torch.tensor([[[[val]]]], dtype=torch.float32, device=dev)

    # Scale_S maps P (in (0,1] after the row-max subtraction) onto the io
    # dtype's range; Descale_S undoes it in the epilogue. Non-unit on
    # purpose -- unit values would not exercise the scaling at all.
    s_scale = _FP8_MAX[io_dtype]
    dqt, dkt, dvt, dst, sst, sot = sc(dq), sc(dk), sc(dv), sc(s_descale_gain / s_scale), sc(s_scale), sc(so_val)

    io_cudnn = {torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3, torch.float8_e5m2: cudnn.data_type.FP8_E5M2}[io_dtype]
    g = cudnn.pygraph(io_data_type=io_cudnn, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q = g.tensor_like(Qb)
    k = g.tensor_like(Kb)
    v = g.tensor_like(Vb)

    def _stns():
        return g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT)

    dqn, dkn, dvn, dsn, ssn, son = (_stns() for _ in range(6))
    kw = dict(q=q, k=k, v=v, descale_q=dqn, descale_k=dkn, descale_v=dvn, descale_s=dsn, scale_s=ssn, scale_o=son, attn_scale=scale, generate_stats=with_stats)
    vp = {q: Qb, k: Kb, v: Vb, dqn: dqt, dkn: dkt, dvn: dvt, dsn: dst, ssn: sst, son: sot}
    if seq_lens_q is not None and seq_lens_kv is None:
        seq_lens_kv = [S_kv] * B
    if seq_lens_kv is not None:
        slq = (
            torch.tensor(seq_lens_q, dtype=torch.int32, device=dev).reshape(B, 1, 1, 1)
            if seq_lens_q is not None
            else torch.full((B, 1, 1, 1), S_q, dtype=torch.int32, device=dev)
        )
        slk = torch.tensor(seq_lens_kv, dtype=torch.int32, device=dev).reshape(B, 1, 1, 1)
        sq_h = g.tensor(dim=[B, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
        skv_h = g.tensor(dim=[B, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
        kw.update(use_padding_mask=True, seq_len_q=sq_h, seq_len_kv=skv_h)
        vp[sq_h] = slq
        vp[skv_h] = slk
    if sinks is not None:
        sink_t = g.tensor_like(sinks, name="sink")
        kw["sink_token"] = sink_t
        vp[sink_t] = sinks
    kw.update(sdpa_kwargs)
    sf_o_buf = None
    if blk:
        from sdpa.block_scale_o_ref import round_up

        C = max(4, round_up(D_v // blk, 4))
        if sf_o_layout == "planes":
            R = round_up(S_q, 128)
            sf_o_buf = torch.full((B, H_q, R, C), 0xAA, device=dev, dtype=torch.uint8)
            sf_o_stride = [H_q * R * C, R * C, C, 1]
        else:
            # token-major: one [B*S_q (padded to 128), H_q*C] matrix, declared BSHC;
            # the rows past B*S_q are caller-owned (pre-zeroed here).
            R = S_q
            sf_o_buf = torch.full((round_up(B * S_q, 128), H_q * C), 0xAA, device=dev, dtype=torch.uint8)
            sf_o_buf[B * S_q :] = 0
            sf_o_stride = [R * H_q * C, C, H_q * C, 1]
        sf_dtype = cudnn.data_type.FP8_E4M3 if blk == 16 else cudnn.data_type.FP8_E8M0
        sf_o_t = g.tensor(dim=[B, H_q, R, C], stride=sf_o_stride, data_type=sf_dtype)
        kw["sf_o"] = sf_o_t
    o, stats, _amx_s_unused, amx_o = g.sdpa_fp8(**kw)  # Amax_S: not requested (FROST does not produce it)
    if blk == 16:
        # The FP4 O is declared with its LOGICAL element extent; the binding is the byte container.
        o.set_output(True).set_dim([B, H_q, S_q, D_v]).set_stride([S_q * H_q * D_v, D_v, H_q * D_v, 1]).set_data_type(cudnn.data_type.FP4_E2M1)
    else:
        o_cudnn = {
            torch.float16: cudnn.data_type.HALF,
            torch.bfloat16: cudnn.data_type.BFLOAT16,
            torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
            torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
        }[o_dtype]
        o.set_output(True).set_dim(list(Ob.shape)).set_stride(list(Ob.stride())).set_data_type(o_cudnn)
    if with_stats:
        stats.set_output(True).set_dim([B, H_q, S_q, 1]).set_stride(list(lse.stride())).set_data_type(cudnn.data_type.FLOAT)
    amx_o.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    if quantized_qkv is None:
        chosen = _select_engine(g, sm120_owner(engine_name(arch="sm120", fp8=True), D, D_v), tiles=tiles, pack_gqa=pack_gqa, sched_policy=sched_policy)
    else:
        # Kernel qualification holds the plan fixed independently of ranked offerings.
        from cudnn.engines.manifest import family_for

        g.create_execution_plan(
            family_for(g).offered_ids()[sm120_owner(engine_name(arch="sm120", fp8=True), D, D_v)],
            {cudnn.knob_type.TILE_M: tiles[0], cudnn.knob_type.TILE_N: tiles[1], cudnn.knob_type.PACK_GQA: int(pack_gqa), cudnn.knob_type.SPLIT_KV: split_kv},
        )
        g.select_plan(len(g.plans) - 1)
        chosen = g.plans[g._plan_index]
    if split_kv is not None and (chosen.knobs.split_kv or 1) != split_kv:
        # The ranked plans need not carry this split count: re-plan the engine's own knob set with it.
        g.create_execution_plan(chosen.engine_id, replace(chosen.knobs, split_kv=split_kv, sched_policy=0))
        g.select_plan(len(g.plans) - 1)
    assert split_kv is None or (g.plans[g._plan_index].knobs.split_kv or 1) == split_kv
    g.check_support()
    g.build_plans()
    vp.update({o: Ob, amx_o: amax_o})
    if with_stats:
        vp[stats] = lse
    if blk:
        vp[sf_o_t] = sf_o_buf
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    if sync_debug:
        # Rule 3 pin: execute must not read the scale tensors (or anything
        # else) back to the host.
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode(2)
    try:
        g.execute(vp, ws)
    finally:
        if sync_debug:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)
    torch.cuda.synchronize()

    if capture is not None:
        assert with_stats and not blk
        capture.update(
            run=lambda: g.execute(vp, ws),
            inputs=dict(q=Qb, k=Kb, v=Vb, dq=dqt, dk=dkt, dv=dvt, ds=dst, ss=sst, so=sot),
            outputs=dict(o=Ob, stats=lse, amax=amax_o),
        )

    ref_kw = _ref_kwargs(sdpa_kwargs)
    o_ref, lse_ref = _ref(Q8.float() * dq, K8.float() * dk, V8.float() * dv, scale=scale, seq_lens_kv=seq_lens_kv, seq_lens_q=seq_lens_q, sinks=sinks, **ref_kw)
    if blk:
        # Dequantize O from (bytes, sf_o) in the declared layout; the reference is
        # the fp32 O times Scale_O (what the kernel quantizes).
        from sdpa.block_scale_o_ref import dequant_block_scaled_o

        o_deq, sf_pad_ok = dequant_block_scaled_o(Ob, sf_o_buf, blk, sf_o_layout, B, H_q, S_q, D_v, C)
        return _BlockScaledRunResult(o_deq, o_ref * so_val, amax_o.item(), o_ref.abs().max().item(), sf_pad_ok, so_val)
    # O carries Scale_O; Amax_O is the pre-scale amax (the kernel divides it
    # back out), so both compare against the unscaled reference.
    return _RunResult(
        Ob.float() / so_val, o_ref, amax_o.item(), o_ref.abs().max().item(), lse.squeeze(-1) if with_stats else None, lse_ref if with_stats else None
    )


def _ref_kwargs(sdpa_kwargs):
    out = {}
    if sdpa_kwargs.get("use_causal_mask"):
        out["is_causal"] = True
    if sdpa_kwargs.get("use_causal_mask_bottom_right"):
        out["is_causal"] = True
        out["bottom_right"] = True
    lb = sdpa_kwargs.get("left_bound")
    if lb is not None:
        out["swa_window"] = lb - 1
    rb = sdpa_kwargs.get("right_bound")
    if rb is not None:
        # A band graph is NON-causal in cuDNN's vocabulary; the kernel lowers
        # it as the causal machinery with the diagonal translated right by R.
        out["is_causal"] = True
        out["right_bound"] = rb
    return out


def _check(out, o_ref, amax_o, amax_o_ref, lse=None, lse_ref=None, tol_o=5e-2):
    diff = (out.float() - o_ref).abs().max().item()
    assert diff <= tol_o, f"max|O-ref|={diff:.4f} > {tol_o}"
    assert abs(amax_o - amax_o_ref) <= 0.03, f"amax_o {amax_o:.4f} vs ref {amax_o_ref:.4f}"
    if lse is not None:
        finite = torch.isfinite(lse_ref)
        assert torch.equal(torch.isfinite(lse), finite), "LSE -inf pattern differs from the reference"
        d = (lse[finite] - lse_ref[finite]).abs().max().item() if finite.any() else 0.0
        assert d <= 3e-2, f"max|LSE-ref|={d:.4f} > 0.03"


# --- PackGQA: q_tile/G tokens x G query heads per tile -------
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,h_kv",
    [(8, 4), (8, 2), (8, 1), (16, 1)],
    ids=["g2", "g4", "g8_mqa", "g16_mqa"],
)
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_pack_gqa_ratios(h_q, h_kv):
    """Packed plans across GQA ratios (incl. MQA)."""
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(2, h_q, h_kv, 40, 256, scale=1.0 / math.sqrt(128), sdpa_kwargs=dict(use_causal_mask=True), pack_gqa=True)
    _check(out, o_ref, a_o, a_ref, lse, lse_ref)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [4, 16, 25], ids=["subspan", "exact_span", "tail"])
@torch_fork_set_rng(seed=1)
def test_fp8_sm120_pack_gqa_tiles(s_q):
    """Packed tile-geometry edges at G=8, q_tile=128 (token span 16/tile)."""
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(
        1, 64, 8, s_q, 256, scale=1.0 / math.sqrt(128), sdpa_kwargs=dict(use_causal_mask=True), tiles=(128, 128), pack_gqa=True
    )
    _check(out, o_ref, a_o, a_ref, lse, lse_ref)


@pytest.mark.L0
@pytest.mark.parametrize("o_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16_out", "e4m3_out"])
@pytest.mark.parametrize("mask", ["none_padded", "causal", "causal_br", "swa", "sink_causal"])
@torch_fork_set_rng(seed=2)
def test_fp8_sm120_pack_gqa_features(mask, o_dtype):
    """Packed plans x the fp8 mask/sink envelope x both output-dtype epilogues."""
    kw = dict()
    sinks = None
    seq_lens_kv = None
    if mask == "none_padded":
        seq_lens_kv = [180, 240]
    elif mask == "causal":
        kw = dict(use_causal_mask=True)
    elif mask == "causal_br":
        kw = dict(use_causal_mask_bottom_right=True)
    elif mask == "swa":
        kw = dict(use_causal_mask=True, left_bound=17)
    elif mask == "sink_causal":
        kw = dict(use_causal_mask=True)
        sinks = torch.randn(1, 8, 1, 1, dtype=torch.float32, device="cuda")
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(
        2, 8, 2, 40, 256, scale=1.0 / math.sqrt(128), sdpa_kwargs=kw, seq_lens_kv=seq_lens_kv, sinks=sinks, o_dtype=o_dtype, pack_gqa=True
    )
    tol_o = 5e-2
    if o_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        floor = (o_ref - o_ref.to(o_dtype).float()).abs().max().item()
        tol_o = max(tol_o, 3 * floor)
    _check(out, o_ref, a_o, a_ref, lse, lse_ref, tol_o=tol_o)


@pytest.mark.L1
@torch_fork_set_rng(seed=3)
def test_fp8_sm120_pack_gqa_tile64():
    """Packed at q_tile=64 with a group that divides it (8/2 -> G=4: 16 tokens in all 64 rows, no dead rows)."""
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(
        2, 8, 2, 24, 192, scale=1.0 / math.sqrt(128), sdpa_kwargs=dict(use_causal_mask=True), tiles=(64, 64), pack_gqa=True
    )
    _check(out, o_ref, a_o, a_ref, lse, lse_ref)


# --- PackGQA with tile_q % G != 0: q_tile // G tokens, the rows past them dead
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,D,tiles",
    [
        (24, 128, (128, 128)),  # G=6: 21 tokens in 126 live rows
        (24, 128, (64, 64)),  # G=6: 10 tokens in 60 live rows; the tile at token 60 crosses key 64
        (20, 128, (128, 64)),  # G=5: 25 tokens in 125 live rows; the tile at token 50 crosses key 64
        (28, 256, (128, 64)),  # G=7: 18 tokens in 126 live rows; the tile at token 54 crosses key 64
        (24, 512, (64, 64)),  # G=6 on the D=512 template; the tile at token 60 crosses key 64
    ],
    ids=["g6_128x128", "g6_64x64", "g5_128x64", "g7_d256", "g6_d512"],
)
@torch_fork_set_rng(seed=4)
def test_fp8_sm120_pack_gqa_tile_q_not_divisible(h_q, D, tiles):
    """A group the tile does not divide packs on the general and D=512 templates. Top-left causal over 70
    tokens starts packed tiles off the KV grid, so the diagonal can straddle one more KV tile than the token span."""
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(
        2, h_q, 4, 70, 280, scale=1.0 / math.sqrt(D), D=D, sdpa_kwargs=dict(use_causal_mask=True), tiles=tiles, pack_gqa=True
    )
    _check(out, o_ref, a_o, a_ref, lse, lse_ref)


@pytest.mark.L0
@pytest.mark.parametrize("o_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16_out", "e4m3_out"])
@pytest.mark.parametrize("mask", ["decode", "mtp_causal_br_sink"])
@torch_fork_set_rng(seed=5)
def test_fp8_sm120_pack_gqa_tile_q_not_divisible_features(mask, o_dtype):
    """GQA 6 packed x the heuristics' decode plan (split) and an MTP step with a bottom-right mask and a
    sink, through both output-dtype epilogues."""
    kw, sinks, s_q = {}, None, 1
    if mask == "mtp_causal_br_sink":
        kw, s_q = dict(use_causal_mask_bottom_right=True), 4
        sinks = torch.randn(1, 24, 1, 1, dtype=torch.float32, device="cuda")
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(2, 24, 4, s_q, 4133, scale=1.0 / math.sqrt(128), sdpa_kwargs=kw, sinks=sinks, o_dtype=o_dtype, pack_gqa=True)
    tol_o = 5e-2
    if o_dtype == torch.float8_e4m3fn:
        tol_o = max(tol_o, 3 * (o_ref - o_ref.to(o_dtype).float()).abs().max().item())
    _check(out, o_ref, a_o, a_ref, lse, lse_ref, tol_o=tol_o)


@pytest.mark.L0
@pytest.mark.parametrize("o_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16_out", "e4m3_out"])
@pytest.mark.parametrize("D,tiles", [(256, (128, 64)), (256, (64, 64)), (512, (64, 64))], ids=["d256_128", "d256_64", "d512"])
@pytest.mark.parametrize("s_q", [1, 7, 33], ids=["decode", "mtp", "three_tiles"])
@torch_fork_set_rng(seed=7)
def test_fp8_sm120_pack_gqa_tile_q_not_divisible_split(s_q, D, tiles, o_dtype):
    """GQA 6 packed under split 4 on the D=256 and D=512 templates (bottom-right causal past one token): the
    live rows' partials recombine, and no dead row reaches a partial, the LSE or Amax_O. 33 tokens span two or four
    packed tiles, so a dead row's token is a real one of the next tile."""
    kw = dict(use_causal_mask_bottom_right=True) if s_q > 1 else {}
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(
        2, 24, 4, s_q, 4133, scale=1.0 / math.sqrt(D), D=D, sdpa_kwargs=kw, tiles=tiles, pack_gqa=True, split_kv=4, o_dtype=o_dtype
    )
    tol_o = 5e-2
    if o_dtype == torch.float8_e4m3fn:
        tol_o = max(tol_o, 3 * (o_ref - o_ref.to(o_dtype).float()).abs().max().item())
    _check(out, o_ref, a_o, a_ref, lse, lse_ref, tol_o=tol_o)


@pytest.mark.L0
@pytest.mark.parametrize("D,tiles", [(128, (64, 64)), (128, (128, 128)), (512, (64, 64))], ids=["64x64", "128x128", "d512"])
@torch_fork_set_rng(seed=6)
def test_fp8_sm120_pack_gqa_dead_rows_stay_out_of_amax(D, tiles):
    """A packed tile's dead rows map onto the next tile's first token, a token below S_q, so Amax_O must skip
    them. Key 0 carries a large V row the live queries never weight (their Q and its K oppose in column 0),
    while a dead row's zero Q weights every key alike: its O would exceed every live one."""
    q = torch.randn(1, 24, 40, D, device="cuda") * 0.5
    q[..., 0] = 2.0
    k = torch.randn(1, 4, 256, D, device="cuda") * 0.5
    k[:, :, 0, 0] = -16.0 * math.sqrt(D)
    v = torch.randn(1, 4, 256, D, device="cuda") * 0.5
    v[:, :, 0] = 400.0
    out, o_ref, a_o, a_ref, lse, lse_ref = _run(1, 24, 4, 40, 256, scale=1.0 / math.sqrt(D), D=D, sdpa_kwargs={}, tiles=tiles, pack_gqa=True, qkv=(q, k, v))
    assert a_ref < 0.5, "the live rows must not weight key 0"
    _check(out, o_ref, a_o, a_ref, lse, lse_ref)


@pytest.mark.L0
@pytest.mark.parametrize("o_dtype", [torch.float16, torch.float8_e4m3fn], ids=["f16_out", "e4m3_out"])
@pytest.mark.parametrize("D,tiles,s_q", [(128, (128, 128), 30), (512, (64, 64), 20)], ids=["d128", "d512"])
@torch_fork_set_rng(seed=7)
def test_fp8_sm120_pack_gqa_dead_rows_never_store(D, tiles, s_q, o_dtype):
    """A packed tile's dead rows map onto the next tile's first token. Under LPT every head's last Q tile is
    dispatched before any first one, and 384 of them outlast one wave, so a dead-row store would land after
    the next tile's live store and overwrite it."""
    from cudnn.frost.tile_dsl.constants import SCHED_LPT

    out, o_ref, a_o, a_ref, lse, lse_ref = _run(
        96,
        24,
        4,
        s_q,
        256,
        scale=1.0 / math.sqrt(D),
        D=D,
        sdpa_kwargs=dict(use_causal_mask=True),
        tiles=tiles,
        pack_gqa=True,
        o_dtype=o_dtype,
        sched_policy=SCHED_LPT,
    )
    tol_o = 5e-2
    if o_dtype == torch.float8_e4m3fn:
        tol_o = max(tol_o, 3 * (o_ref - o_ref.to(o_dtype).float()).abs().max().item())
    _check(out, o_ref, a_o, a_ref, lse, lse_ref, tol_o=tol_o)


_MASKS = {
    "none": {},
    "causal": dict(use_causal_mask=True),
    "causal_br": dict(use_causal_mask_bottom_right=True),
    "swa": dict(use_causal_mask=True, left_bound=65),
}


@pytest.mark.L0
@pytest.mark.parametrize("mask", list(_MASKS))
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_masks(mask):
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 8, 8, 256, 256, scale=scale, sdpa_kwargs=_MASKS[mask])
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("h_kv", [1, 2], ids=["mqa", "gqa"])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_grouped_query(h_kv):
    """H_kv=1 is MQA (one shared KV head), H_kv=2 is GQA; both take the
    repeat_interleave path in the kernel's head mapping."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 8, h_kv, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True))
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_bottom_right_rectangular():
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 8, 8, 128, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask_bottom_right=True))
    _check(*res)


@pytest.mark.L1
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_multi_tile_long_seq():
    # 1k x 1k exercises the multi-KV-tile online-softmax rescale path.
    scale = 1.0 / math.sqrt(128)
    res = _run(1, 4, 4, 1024, 1024, scale=scale, sdpa_kwargs=dict(use_causal_mask=True))
    _check(*res)


def _peaked_tail_qkv(S_q, S_kv, D):
    """Anchor keys at both ends of the cache (logit 1 per unit attn_scale) over S_kv - 2 tail keys at logit 0;
    V_anchor = e0, V_tail = e1.

    An anchor sits in the first KV tile the kernel visits in either order, so every tail P is cast after the row
    max reached the anchor. Every value is exact in e4m3, so O[..., 0] / O[..., 1] are the anchor / tail masses.
    """
    Qf = torch.zeros(1, 1, S_q, D, device="cuda")
    Qf[..., 0] = 1.0
    Kf = torch.zeros(1, 1, S_kv, D, device="cuda")
    Vf = torch.zeros(1, 1, S_kv, D, device="cuda")
    Vf[..., 1] = 1.0
    for anchor in (0, S_kv - 1):
        Kf[:, :, anchor, 0] = 1.0
        Vf[:, :, anchor] = 0.0
        Vf[:, :, anchor, 0] = 1.0
    return Qf, Kf, Vf


@pytest.mark.L0
@pytest.mark.parametrize("D", [128, 512], ids=["d128", "d512"])
def test_fp8_sm120_peaked_row_keeps_its_tail(D):
    """A peaked long row keeps the probability mass of keys far below its max.

    attn_scale = 10 puts two anchors 10 nats above 32766 tail keys: each tail P is e^-10 = 4.5e-5 of the row
    max, and together they carry 0.427 of the mass. P is cast to e4m3 with the kernel's P_CAST_LOG2_SCALE bias;
    a bias that flushes 4.5e-5 to zero (2^4 does: 7.3e-4 is under half of e4m3's smallest subnormal) loses
    O[..., 1], while 2^8 lands it on a subnormal within 1%. Unsplit: a split without an anchor would cast its
    tail against its own max of 0 and hide the flush.
    """
    S_q, S_kv = 16, 32768
    res = _run(1, 1, 1, S_q, S_kv, scale=10.0, sdpa_kwargs={}, D=D, split_kv=1, qkv=_peaked_tail_qkv(S_q, S_kv, D))
    tail = 1.0 / (1.0 + 2.0 * math.exp(10.0) / (S_kv - 2))
    assert abs(res.reference[..., 1].mean().item() - tail) < 1e-4, "the reference is the analytic tail mass"
    _check(*res, tol_o=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("D", [128, 512], ids=["d128", "d512"])
@pytest.mark.parametrize("gain", [2.0, 0.5])
def test_fp8_sm120_s_scales_scale_o(D, gain):
    """O and Amax_O scale by scale_s * descale_s, as on the backend engines; a power-of-two product scales O exactly."""
    kw = dict(scale=1.0 / math.sqrt(D), sdpa_kwargs=dict(use_causal_mask=True), D=D)
    torch.manual_seed(2024)
    unit = _run(2, 8, 8, 256, 256, **kw)
    torch.manual_seed(2024)
    wild = _run(2, 8, 8, 256, 256, s_descale_gain=gain, **kw)
    torch.testing.assert_close(wild.output, unit.output * gain, rtol=0, atol=2**-22)
    assert wild.amax == pytest.approx(unit.amax * gain, rel=1e-6)


@pytest.mark.L0
@pytest.mark.parametrize("causal", [False, True])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_padding(causal):
    # KV padding: batch 0 uses all 256 KV cols, batch 1 only 192 (partial tile).
    scale = 1.0 / math.sqrt(128)
    sk = dict(use_causal_mask=True) if causal else {}
    res = _run(2, 8, 8, 256, 256, scale=scale, sdpa_kwargs=sk, seq_lens_kv=[256, 192])
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("mask", ["none", "none_dense", "causal"])
@pytest.mark.parametrize("s", [96, 97, 110], ids=lambda s: f"s{s}")
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_single_kv_tile(mask, s):
    """Single-KV-tile shapes (s_kv <= kv_tile), repeated.

    "none" reaches the shape through the padded route (per-batch KV length);
    "none_dense" through the dense route that skv_tile=0 opened -- both bound
    the KV trip count at compile time, i.e. both are collapse-guard
    populations."""
    scale = 1.0 / math.sqrt(128)
    seq_lens_kv = [s] if mask == "none" else None
    kwargs = {**_MASKS, "none_dense": _MASKS["none"]}[mask]
    for _ in range(3):
        res = _run(1, 4, 4, s, s, scale=scale, sdpa_kwargs=kwargs, seq_lens_kv=seq_lens_kv)
        _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("layout", ["bhsd", "padded_s"])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_dense_flex_layout(layout):
    """Non-BSHD dense layouts (the dense_flex relaxation): BHSD-contiguous
    (torch's natural layout) and padded S strides. The shared adapter
    normalizes to the kernel's compact BSHD via one gather / scatter copy."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 4, 4, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), layout=layout)
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=59)
def test_fp8_sm120_strided_stats():
    """Dense LSE is written directly through a permuted, gapped layout."""

    scale = 1.0 / math.sqrt(128)
    kwargs = dict(B=2, H_q=4, H_kv=2, S_q=128, S_kv=128, scale=scale, sdpa_kwargs=dict(use_causal_mask=True))
    torch.manual_seed(59)
    contiguous = _run(**kwargs)
    torch.manual_seed(59)
    strided = _run(**kwargs, stats_layout="strided")
    _check(*strided)
    torch.testing.assert_close(strided.stats, contiguous.stats, atol=0, rtol=0)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_dense_flex_offered():
    """The dense_flex capability is a DECLARED offer: a BHSD-contiguous (non
    BSHD-physical) graph must be claimed by the row, not merely survive
    engine selection. Guards the ``layouts={"bshd", "dense_flex"}`` entry."""
    import cudnn

    assert _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, layout="bhsd")


_O_TOL = {torch.bfloat16: 5e-2, torch.float8_e4m3fn: 1.5e-1, torch.float8_e5m2: 3.5e-1}


@pytest.mark.L0
@pytest.mark.parametrize("o_dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16])
@pytest.mark.parametrize("mask", ["none", "causal"])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_o_dtype(o_dtype, mask):
    """Non-FP16 O dtypes. fp8 O exercises the direct quantizing store with a
    NON-UNIT Scale_O (applied before the cast; Amax_O stays the pre-scale
    fp32 amax); bf16 rides the staging epilogue. Tolerances widen with the
    output mantissa (e5m2 keeps 2 bits)."""
    scale = 1.0 / math.sqrt(128)
    kwargs = dict(use_causal_mask=True) if mask == "causal" else {}
    res = _run(2, 4, 2, 256, 256, scale=scale, sdpa_kwargs=kwargs, o_dtype=o_dtype, so_val=2.0)
    _check(*res, tol_o=_O_TOL[o_dtype])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_fp8_out_mixed_in():
    """E5M2 in with E4M3 out: the MMA tag follows the input, the quantizing
    store the independent O dtype."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 2, 2, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), io_dtype=torch.float8_e5m2, o_dtype=torch.float8_e4m3fn, so_val=2.0)
    _check(*res, tol_o=_O_TOL[torch.float8_e4m3fn])


@pytest.mark.L1
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_fp8_out_envelope():
    """fp8 O x d_envelope: the 2-byte column-pair stores clip at the actual
    head dim (pairs never straddle it -- dims are multiples of 16)."""
    scale = 1.0 / math.sqrt(80)
    res = _run(2, 4, 2, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), D=80, o_dtype=torch.float8_e4m3fn, so_val=2.0)
    _check(*res, tol_o=_O_TOL[torch.float8_e4m3fn])


@pytest.mark.L1
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_fp8_out_dense_flex():
    """fp8 O x dense_flex: the adapter's O normalization allocates an fp8
    scratch and ``o_view.copy_(o_scratch)`` does a strided fp8 copy-back — a
    torch path with historically uneven fp8 support."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 4, 4, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), layout="bhsd", o_dtype=torch.float8_e4m3fn, so_val=2.0)
    _check(*res, tol_o=_O_TOL[torch.float8_e4m3fn])


@pytest.mark.L1
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_fp8_out_sink():
    """fp8 O x sink: the sink rescales ``row_sum_inv`` before the direct
    quantizing store, so a sink-scaled value must still land inside
    ``cvt.rn.satfinite``'s saturation rather than corrupt the pair pack."""
    scale = 1.0 / math.sqrt(128)
    sinks = torch.randn(1, 4, 1, 1, dtype=torch.float32, device="cuda")
    res = _run(2, 4, 2, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), sinks=sinks, o_dtype=torch.float8_e4m3fn, so_val=2.0)
    _check(*res, tol_o=_O_TOL[torch.float8_e4m3fn])


@pytest.mark.L1
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_fp8_out_seq_q_trim():
    """fp8 O x per-batch Q trim: rows at/past seq_len_q[b] zero-fill through
    the direct-store path."""
    scale = 1.0 / math.sqrt(128)
    res = _run(3, 2, 2, 256, 256, scale=scale, sdpa_kwargs={}, seq_lens_q=[256, 129, 0], o_dtype=torch.float8_e4m3fn, so_val=2.0)
    _check(*res, tol_o=_O_TOL[torch.float8_e4m3fn])


@pytest.mark.L0
@pytest.mark.parametrize("D,D_v", [(48, 48), (80, 80), (112, 112), (112, 80), pytest.param(144, 144, marks=pytest.mark.L1)])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_d_envelope(D, D_v):
    """Actual head dims narrower than the 32-granule head tiles (multiples of
    16): TMA zero-fills the pad K/V columns, the Q load and O store guards
    clip to the actual widths. Causal exercises the masked-tile path too.
    (144, 144) pads into a 160 tile, above the C++ node's d <= 128 gate."""
    scale = 1.0 / math.sqrt(D)
    res = _run(2, 4, 2, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), D=D, D_v=D_v)
    _check(*res)


@pytest.mark.L1
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_d_envelope_offering():
    """Multiples of 16 are served via the envelope; other alignments decline
    (TMA 16-byte global-stride rule at 1 byte/elem)."""
    import cudnn

    assert _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, D=80)
    assert not _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, D=72)


@pytest.mark.L0
@pytest.mark.parametrize("mask", ["none", "causal"])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_sink(mask):
    """Attention sink: per-Q-head logit in the softmax denominator (virtual
    column with no V row). O rescales and the LSE extends by the sink term."""
    scale = 1.0 / math.sqrt(128)
    sinks = torch.randn(1, 4, 1, 1, dtype=torch.float32, device="cuda")
    kwargs = dict(use_causal_mask=True) if mask == "causal" else {}
    res = _run(2, 4, 2, 256, 256, scale=scale, sdpa_kwargs=kwargs, sinks=sinks)
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=20)
def test_fp8_sm120_sink_dead_rows():
    """With a sink, rows with no visible key keep a finite LSE (the sink
    alone) and O := 0; rows past seq_len_q[b] still trim to -inf."""
    scale = 1.0 / math.sqrt(128)
    sinks = torch.randn(1, 4, 1, 1, dtype=torch.float32, device="cuda")
    res = _run(2, 4, 4, 128, 128, scale=scale, sdpa_kwargs={}, seq_lens_q=[96, 128], seq_lens_kv=[0, 64], sinks=sinks)
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_right_band():
    """diagonal band right bound R > 0 (keep j <= diag + R, inclusive): the
    causal machinery with the diagonal TRANSLATED right -- the frontier width
    is R-independent. Cases: plain band; full band (left + right bounds);
    a band across a ragged KV tail; degenerate R >= S_kv (clamps to full
    visibility)."""
    scale = 1.0 / math.sqrt(128)
    for kwargs, s_q, s_kv in (
        (dict(right_bound=32), 256, 256),
        (dict(right_bound=32, left_bound=65), 256, 256),
        (dict(right_bound=48), 256, 300),
        (dict(right_bound=500), 128, 128),
    ):
        res = _run(2, 4, 4, s_q, s_kv, scale=scale, sdpa_kwargs=kwargs)
        _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("causal", [False, True], ids=["none", "causal"])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_seq_q_trim(causal):
    """Dense padded graphs with per-batch Q lengths shorter than S_q: rows at
    or past seq_len_q[b] write O = 0 and LSE = -inf. Batch 2 is ZERO-length --
    the ragged population that crashes the backend's eng11; the frost path
    must handle it exactly."""
    scale = 1.0 / math.sqrt(128)
    kw = dict(use_causal_mask=True) if causal else {}
    res = _run(3, 4, 4, 256, 256, scale=scale, sdpa_kwargs=kw, seq_lens_q=[256, 129, 0], seq_lens_kv=[256, 200, 256])
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("s_q,s_kv", [(256, 130), (255, 321)], ids=lambda v: str(v))
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_dense_kv_tail(s_q, s_kv):
    """Dense no-mask with S_kv not a whole number of KV tiles (skv_tile=0):
    the kernel's first (masked) KV step bounds columns against the
    compile-time seqlen_k regardless of mask flags, so ragged S_kv is served
    natively -- no padding mask, no synthesized lengths. Rectangular S_q
    exercises the Q-row trim alongside the KV tail."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 4, 4, s_q, s_kv, scale=scale, sdpa_kwargs={})
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_single_kv_tile_padded():
    """Padded lengths inside a single KV tile (the other collapse-exposed
    population: min(seq_kv_lens[b], shape) also bounds the trip count, so the
    same collapsed-pipeline layout is emitted here)."""
    scale = 1.0 / math.sqrt(128)
    for _ in range(3):
        res = _run(2, 4, 4, 97, 97, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), seq_lens_kv=[97, 60])
        _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("mask", ["none", "causal"])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_e5m2(mask):
    """E5M2 inputs: the MMA tag and the P-quantization target follow the
    input dtype (P is cast to e5m2, Scale_S maps it onto e5m2's range).
    E5M2's 2-bit mantissa doubles the P-quantization floor, hence the wider
    O tolerance; Amax_O is a fp32 pre-cast value and keeps its own."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 4, 4, 256, 256, scale=scale, sdpa_kwargs=_MASKS[mask], io_dtype=torch.float8_e5m2)
    _check(*res, tol_o=1e-1)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_e5m2_single_kv_tile():
    """The collapse-guard shape on the E5M2 specialization: a different MMA
    tag and P conversion make it a distinct compiled artifact, so it needs
    its own toolchain guard (repeated -- the guarded failure mode was
    nondeterministic)."""
    scale = 1.0 / math.sqrt(128)
    for _ in range(3):
        res = _run(1, 4, 4, 97, 97, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), io_dtype=torch.float8_e5m2)
        _check(*res, tol_o=1e-1)


def _fp8_graph_offers_sm120(io_dtype, o_dtype, D=128, D_v=None, sink=False, layout="bshd"):
    """Build one sdpa_fp8 graph and report whether the sm120 fp8 cell claims it.

    A capability rejection is the point, so nothing is executed; a graph that
    no engine at all serves counts as declined too.
    """
    import cudnn

    dev = "cuda"
    B, H, S = 1, 4, 256
    D_v = D if D_v is None else D_v
    torch_in = torch.float8_e5m2 if io_dtype == cudnn.data_type.FP8_E5M2 else torch.float8_e4m3fn
    if layout == "bhsd":
        # BHSD-contiguous: dense but NOT BSHD-physical.
        X = torch.randn(B, H, S, D, device=dev).to(torch_in)
        Xv = torch.randn(B, H, S, D_v, device=dev).to(torch_in)
    else:
        X = torch.randn(B, S, H, D, device=dev).to(torch_in).transpose(1, 2)
        Xv = torch.randn(B, S, H, D_v, device=dev).to(torch_in).transpose(1, 2)
    g = cudnn.pygraph(io_data_type=io_dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v = g.tensor_like(X), g.tensor_like(X), g.tensor_like(Xv)
    scalars = [g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT) for _ in range(6)]
    kw = dict(
        q=q,
        k=k,
        v=v,
        descale_q=scalars[0],
        descale_k=scalars[1],
        descale_v=scalars[2],
        descale_s=scalars[3],
        scale_s=scalars[4],
        scale_o=scalars[5],
        attn_scale=1.0 / math.sqrt(D),
        generate_stats=True,
    )
    if sink:
        kw["sink_token"] = g.tensor(dim=[1, H, 1, 1], stride=[H, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
    o, stats, _amx_s_unused, amx_o = g.sdpa_fp8(**kw)  # Amax_S: not requested (FROST does not produce it)
    o.set_output(True).set_dim([B, H, S, D_v]).set_stride([S * H * D_v, D_v, H * D_v, 1]).set_data_type(o_dtype)
    stats.set_output(True).set_dim([B, H, S, 1]).set_stride([H * S, S, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    amx_o.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    try:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
    except (cudnn.cudnnGraphNotSupportedError, RuntimeError, ValueError):
        # The op itself may refuse the shape before any engine is consulted;
        # for "this cell must not claim it" that is the same answer.
        return False
    return offers_engine(g, sm120_owner(engine_name(arch="sm120", fp8=True), D, D_v))


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_sink_offered():
    """Sink graphs are served (the sink extends the softmax denominator as a
    virtual column; P carries no sink column)."""
    import cudnn

    assert _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, sink=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_fp8_output_offered():
    """fp8 O is served via the direct quantizing store (Scale_O before the
    cast; Amax_O pre-cast)."""
    import cudnn

    assert _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E4M3)


@pytest.mark.L0
@pytest.mark.parametrize("D", [24, 264, 528])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_off_granule_head_dim_not_offered(D):
    """Declined head dims: 24 and 264 break the envelope alignment (multiples of
    16, the TMA 16-byte global-stride rule at 1 byte/elem); 528 exceeds the
    row's 512 cap."""
    import cudnn

    assert not _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, D=D)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_head_dim_domain_offered():
    """The whole head-tile domain is served from the graph: the d_qk <= 256 x
    d_v <= 256 cross (multiples of 32) plus a multiple-of-16 envelope dim above
    the C++ sdpa_fp8 node's d <= 128 gate, which the python-native validate
    defers when this engine is a candidate."""
    import cudnn

    for D in range(32, 257, 32):
        for D_v in range(32, 257, 32):
            assert _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, D=D, D_v=D_v), f"({D}, {D_v}) not offered"
    assert _fp8_graph_offers_sm120(cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, D=144), "(144, 144) envelope not offered"


@pytest.mark.L0
@pytest.mark.parametrize("D", [32, 64, 96, pytest.param(256, marks=pytest.mark.L1)], ids=lambda d: f"d{d}")
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_head_dims(D):
    """Correctness across the head-dim domain (exact, no padding): multiples
    of 32 up to 256, all reachable from the graph."""
    scale = 1.0 / math.sqrt(D)
    res = _run(2, 4, 4, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), D=D)
    _check(*res)


@pytest.mark.L1
@pytest.mark.parametrize("D", [32, 96], ids=lambda d: f"d{d}")
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_head_dims_no_mask(D):
    scale = 1.0 / math.sqrt(D)
    res = _run(1, 4, 4, 256, 256, scale=scale, sdpa_kwargs={}, D=D)
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize(
    "D,D_v,mask",
    [
        (192, 128, "causal"),
        (192, 128, "causal_br"),
        (192, 128, "swa"),
        (192, 128, "padded"),
        (64, 128, "none"),
        (128, 32, "causal"),
    ],
)
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_mixed_head_dims(D, D_v, mask):
    """The QK^T and P@V sides are independent in the kernel; the 192/128
    shape is the MLA population the f16 cell already serves (the front
    door's only >128 carve-out), so it is crossed with every mask family."""
    scale = 1.0 / math.sqrt(D)
    seq_lens_kv = [256, 192] if mask == "padded" else None
    kw = {} if mask == "padded" else _MASKS[mask]
    res = _run(2, 4, 4, 256, 256, scale=scale, sdpa_kwargs=kw, seq_lens_kv=seq_lens_kv, D=D, D_v=D_v)
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("mask", ["causal_br", "swa", "padded"])
@pytest.mark.parametrize("D", [32, 96], ids=lambda d: f"d{d}")
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_head_dim_mask_cross(D, mask):
    """Non-d128 head dims crossed with the mask families (the base head-dims
    test covers plain causal). Masking and the head-dim envelope are
    independent axes in the kernel; a regression coupling them shows here."""
    scale = 1.0 / math.sqrt(D)
    seq_lens_kv = [256, 192] if mask == "padded" else None
    kw = {} if mask == "padded" else _MASKS[mask]
    res = _run(2, 4, 4, 256, 256, scale=scale, sdpa_kwargs=kw, seq_lens_kv=seq_lens_kv, D=D)
    _check(*res)


def _run_template_tail(D, D_v, *, mask, S=256):
    """Compile and launch the fp8 kernel template directly (production loader
    and adapter ABI) for head dims the graph front door cannot reach.

    The engine row declares the kernel's full domain — multiples of 32 up to
    256, QK^T/P@V sides independent — but the C++ sdpa_fp8 node admits only
    d_qk <= 128 x d_v <= 128 plus (192, 128) today, so the >128 tail is
    protected here at the template level.

    scale_s is 1.0 (P is cast to e4m3 unscaled and the reference does not
    model that cast), so the error floor is the bare P-quantization step
    (~0.055 measured on SM120); 0.15 separates it cleanly from real
    corruption (a dropped 32-column group or swizzle fault lands > 1).
    """
    import os

    from cudnn.frost.compiled_cache import positional_entry
    import cuda.bindings.driver as cuda_driver

    from cudnn.frost.template_loader import load_template
    from cudnn.frost.tile_dsl.constants import DTYPE_E4M3
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.config_sm120 import TemplateParams

    B, H = (2, 2) if mask == "padded" else (1, 2)
    kw = {"dtype_qkv": DTYPE_E4M3}
    swa_window = None
    seq_kv_lens = None
    if mask in ("causal", "swa"):
        kw["window_right"] = 0
    if mask == "swa":
        swa_window = 64  # kernel window_left=W keeps kv in [q-W, q]; same W as _ref's swa_window
        kw["window_left"] = swa_window
    if mask == "padded":
        kw["seq_kv_lens_present"] = True
        seq_kv_lens = [S, S - 73]  # batch 1 ends inside a KV tile at an odd offset
    path = os.path.join(os.path.dirname(os.path.abspath(api_dsl.__file__)), "kernels", "sm120/fp8_general/kernel.py")
    module = load_template(path, TemplateParams(**kw), tag=f"fp8_tail_d{D}_d{D_v}_{mask}")
    fn = module.compile(compute_capability=torch.cuda.get_device_capability(), b=B, qh=H, kh=H, sq=S, skv=S, d_qk=D, d_v=D_v, has_lse=False)

    dev = "cuda"

    def mk(*shape):
        return (torch.randn(*shape, device=dev) * 0.5).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)

    q8, k8, v8 = mk(B, S, H, D), mk(B, S, H, D), mk(B, S, H, D_v)  # compact BSHD, the kernel contract
    o = torch.zeros(B, S, H, D_v, device=dev, dtype=torch.float16)
    seq_q = torch.full((B,), S, dtype=torch.int32, device=dev)
    seq_kv = torch.tensor(seq_kv_lens, dtype=torch.int32, device=dev) if seq_kv_lens else seq_q
    amax_o = torch.zeros(1, dtype=torch.float32, device=dev)
    scale = 1.0 / math.sqrt(D)
    one = torch.ones(1, dtype=torch.float32, device=dev)  # identity device scales
    # Keep the direct template (including unreachable head tails), but bind
    # the shared pointer ABI instead of reviving tensor-fake compilation.
    raw = positional_entry(fn)
    assert raw is not None
    raw(
        q8.data_ptr(),
        k8.data_ptr(),
        v8.data_ptr(),
        o.data_ptr(),
        None,
        0,
        seq_kv.data_ptr(),
        0,
        (B, H, H, S, S, 0),
        tuple(q8.stride()[:3]),
        tuple(k8.stride()[:3]),
        tuple(v8.stride()[:3]),
        tuple(o.stride()[:3]),
        (0, 0, 0),
        0,
        scale * math.log2(math.e),
        seq_q.data_ptr(),
        None,
        None,
        None,
        0,
        one.data_ptr(),
        one.data_ptr(),
        one.data_ptr(),
        one.data_ptr(),
        amax_o.data_ptr(),
        one.data_ptr(),
        one.data_ptr(),
        None,
        None,
        None,
        cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()

    def bhsd(t):
        return t.float().permute(0, 2, 1, 3)

    o_ref, _ = _ref(bhsd(q8), bhsd(k8), bhsd(v8), scale=scale, is_causal=mask in ("causal", "swa"), swa_window=swa_window, seq_lens_kv=seq_kv_lens)
    of = bhsd(o)
    assert not torch.isnan(of).any(), "NaN in O"
    diff = (of - o_ref).abs().max().item()
    assert diff <= 0.15, f"max|O-ref|={diff:.4f} > 0.15 (P-quant floor ~0.055)"


@pytest.mark.L1
@pytest.mark.parametrize(
    "D,D_v,mask",
    [
        (160, 160, "causal"),
        (160, 160, "swa"),
        (160, 160, "none"),
        (256, 256, "causal"),
        (256, 256, "none"),
        (256, 256, "swa"),
        (256, 256, "padded"),
        (256, 128, "causal"),
        (128, 256, "causal"),
        (224, 160, "causal"),
        (240, 240, "causal"),  # zero-padded 240 -> 256 on both sides
        (240, 240, "none"),
    ],
)
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_head_dim_tail_direct(D, D_v, mask):
    """Correctness of the front-door-unreachable >128 head-dim tail (see
    _run_template_tail): uncommon uniform dims (160), the 256 domain max
    crossed with every mask family, 256 on each side alone (the QK^T and
    P@V swizzle/fragment paths size independently), and a mixed >128 pair."""
    _run_template_tail(D, D_v, mask=mask)


@pytest.mark.L0
@pytest.mark.parametrize("tiles", [(64, 64), (64, 128), (128, 64), (128, 128)])
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_every_enumerated_tile(tiles):
    """propose_plans offers the whole tile domain, but a shape only ever runs
    one point of it, so the rest would ship untested. S_q=256 keeps both q_tile
    values meaningful (one full tile at 128, two at 64)."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 8, 8, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), tiles=tiles)
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=7)
def test_fp8_sm120_device_scales_execute_reads_no_device_memory():
    """The graph path binds DEVICE scale tensors and the kernel folds
    dq*dk / ds*dv*so / ss in-kernel; amax_o divides by the device scale_o --
    no .item()/D2H readback anywhere (Rule 3), pinned by sync-debug mode 2
    around the execute. Numerics vs the fp32 reference are unchanged."""
    scale = 1.0 / math.sqrt(128)
    res = _run(2, 8, 8, 256, 256, scale=scale, sdpa_kwargs=dict(use_causal_mask=True), sync_debug=True)
    _check(*res)


_THD_SENTINEL = 2048.0


def _pack_thd(seqs, s_max, dtype, token_pad=0):
    """Pack per-sequence ``(1, H, L_i, D)`` tensors into THD storage.

    Returns ``(dense_view, storage, ragged_offset)``: the ``(B, H, S_max, D)``
    packed-stride view over dense-sized storage whose first ``T*H*D`` elements
    hold the packed tokens, the raw storage, and the ``(B+1, 1, 1, 1)`` int64
    element-unit offsets (``cu_tokens * token_stride``). ``token_pad`` widens the
    token stride past ``H * D`` by that many elements (a padded per-token record).
    """
    b, h, d = len(seqs), seqs[0].shape[1], seqs[0].shape[3]
    cu = [0]
    for s in seqs:
        cu.append(cu[-1] + s.shape[2])
    ts = h * d + token_pad
    storage = torch.zeros(b * s_max * ts, dtype=dtype, device="cuda")
    packed = storage.view(b * s_max, ts)[: max(cu[-1], 1), : h * d].unflatten(1, (h, d))
    for i, s in enumerate(seqs):
        packed[cu[i] : cu[i + 1]].copy_(s[0].permute(1, 0, 2))
    view = storage.as_strided((b, h, s_max, d), (s_max * ts, d, ts, 1))
    ro = (torch.tensor(cu, dtype=torch.int64, device="cuda") * ts).view(b + 1, 1, 1, 1)
    return view, storage, ro


def _pack_thd_record(slot_seqs, s_max, dtype):
    """Pack several per-sequence ``(1, H, L_i, D)`` lists into the slots of ONE ``[T_cap, slots, H, D]`` record.

    ``slot_seqs[i]`` fills slot ``i`` (``None`` leaves a slot untouched). Returns ``(views, storage,
    ragged_offset)``: one declared ``(B, H, S_max, D)`` view per slot with token stride ``slots*H*D``
    (the layout of K/V or Q/O slices of a fused projection), the shared storage, and the ``(B+1, 1, 1, 1)``
    int64 element-unit ragged offsets under that stride.
    """
    slots = len(slot_seqs)
    seqs0 = next(seqs for seqs in slot_seqs if seqs is not None)
    b, h, d = len(seqs0), seqs0[0].shape[1], seqs0[0].shape[3]
    cu = [0]
    for s in seqs0:
        cu.append(cu[-1] + s.shape[2])
    storage = torch.zeros(b * s_max * slots * h * d, dtype=dtype, device="cuda")
    record = storage.view(b * s_max, slots, h, d)
    views = []
    for slot, seqs in enumerate(slot_seqs):
        if seqs is not None:
            for i, s in enumerate(seqs):
                record[cu[i] : cu[i + 1], slot].copy_(s[0].permute(1, 0, 2))
        views.append(storage.as_strided((b, h, s_max, d), (s_max * slots * h * d, d, slots * h * d, 1), slot * h * d))
    ro = (torch.tensor(cu, dtype=torch.int64, device="cuda") * slots * h * d).view(b + 1, 1, 1, 1)
    return views, storage, ro


def _run_thd_fp8(
    *,
    seq_q_lens,
    seq_kv_lens,
    h_q=8,
    h_kv=8,
    D=128,
    is_causal=True,
    bottom_right=False,
    window_size_right=None,
    with_sink=False,
    o_dtype=torch.float16,
    so_val=1.0,
    check_stats=False,
    stats_layout="head_major",
    raw_bind=False,
    poison_pad=False,
    attn_scale=None,
    interleaved=False,
    o_token_pad=0,
    virtual_stats=False,
    page_size=0,
):
    """Run a ragged FP8 graph on the SM120 engine vs per-sequence references.

    Per-tensor FP8 means ONE descale per tensor for the whole packed batch, so
    the quantization scale is taken over every sequence at once.

    ``interleaved`` binds every operand as a slice of a fused ``[T, 2, H, D]``
    record (declared token stride ``2*H*D``): K and V share one record, Q and O
    each sit in one slot of their own, so the kernel must address the declared
    strides natively and leave the unused slots untouched.

    ``page_size`` stores K/V in (pages, H_kv, page_size, D) pools behind shuffled per-sequence page tables instead
    of packed THD storage; every pool row no sequence owns holds FP8 NaN, so a stray page or tail read shows in O.
    """
    import cudnn

    dev = "cuda"
    batch = len(seq_q_lens)
    s_q_max, s_kv_max = max(max(seq_q_lens), 1), max(max(seq_kv_lens), 1)
    scale = 1.0 / math.sqrt(D) if attn_scale is None else float(attn_scale)

    def _quant_seqs(seqs):
        amax = max((s.abs().amax().item() for s in seqs if s.numel()), default=1.0)
        d = max(amax, 1e-8) / _E4M3_MAX
        return [(s / d).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn) for s in seqs], d

    q_f = [torch.randn(1, h_q, max(n, 1), D, device=dev)[:, :, :n] * 0.5 for n in seq_q_lens]
    k_f = [torch.randn(1, h_kv, max(n, 1), D, device=dev)[:, :, :n] * 0.5 for n in seq_kv_lens]
    v_f = [torch.randn(1, h_kv, max(n, 1), D, device=dev)[:, :, :n] * 0.5 for n in seq_kv_lens]
    q_8, dq = _quant_seqs([s.contiguous() for s in q_f])
    k_8, dk = _quant_seqs([s.contiguous() for s in k_f])
    v_8, dv = _quant_seqs([s.contiguous() for s in v_f])

    o_zero = [torch.zeros(1, h_q, max(n, 1), D, dtype=o_dtype, device=dev)[:, :, :n] for n in seq_q_lens]
    assert not (interleaved and raw_bind), "fused-record slices are declared-rank views"
    assert not (o_token_pad and (interleaved or raw_bind)), "a padded O token stride is a declared-rank view of its own"
    if interleaved:
        (k_view, v_view), k_storage, k_ro = _pack_thd_record([k_8, v_8], s_kv_max, torch.float8_e4m3fn)
        v_storage, v_ro = k_storage, k_ro
        (q_view, _), q_storage, q_ro = _pack_thd_record([q_8, None], s_q_max, torch.float8_e4m3fn)
        (_, o_view), o_storage, o_ro = _pack_thd_record([None, o_zero], s_q_max, o_dtype)
    else:
        q_view, q_storage, q_ro = _pack_thd(q_8, s_q_max, torch.float8_e4m3fn)
        k_view, k_storage, k_ro = _pack_thd(k_8, s_kv_max, torch.float8_e4m3fn)
        v_view, v_storage, v_ro = _pack_thd(v_8, s_kv_max, torch.float8_e4m3fn)
        o_view, o_storage, o_ro = _pack_thd(o_zero, s_q_max, o_dtype, token_pad=o_token_pad)
    paged = None
    if page_size:
        assert not (interleaved or raw_bind or poison_pad), "paged K/V pools take the declared-rank path"
        max_pages = -(-s_kv_max // page_size)
        n_pages = batch * max_pages + 1
        # K and V take independent page permutations, so a V load through the K table reads the wrong rows.
        tables = [torch.randperm(n_pages, device=dev)[: batch * max_pages].view(batch, max_pages) for _ in range(2)]
        pools = []
        for seqs, table in zip((k_8, v_8), tables):
            pool = torch.full((n_pages, h_kv, page_size, D), 0x7F, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            for i, s in enumerate(seqs):
                for j in range(-(-s.shape[2] // page_size)):
                    rows = s[0, :, j * page_size : (j + 1) * page_size]
                    pool[table[i, j], :, : rows.shape[1]] = rows
            pools.append(pool)
        k_table, v_table = (t.to(torch.int32).view(batch, 1, max_pages, 1) for t in tables)
        paged = (pools[0], pools[1], k_table, v_table, max_pages * page_size)
    if poison_pad:
        # Model uninitialized capacity: fp8 NaN bit patterns past the packed
        # KV tokens (real binders hand rounded-up allocations). The kernel
        # must keep them out of P @ V — masking S alone is not enough
        # (P = 0 times a NaN V row is still NaN).
        t_kv_total = sum(seq_kv_lens)
        token_elems = (2 if interleaved else 1) * h_kv * D
        for st in {id(k_storage): k_storage, id(v_storage): v_storage}.values():
            st[t_kv_total * token_elems :] = torch.tensor(float("nan")).to(st.dtype)
    # The kernel writes every valid packed O token; everything else must come
    # back untouched. (Clamped into the O dtype's range for fp8 outputs.)
    sentinel = min(_THD_SENTINEL, torch.finfo(o_dtype).max)
    o_storage.fill_(sentinel)

    sq_t = torch.tensor(seq_q_lens, dtype=torch.int32, device=dev).view(batch, 1, 1, 1)
    skv_t = torch.tensor(seq_kv_lens, dtype=torch.int32, device=dev).view(batch, 1, 1, 1)
    amax_o = torch.zeros(1, 1, 1, 1, device=dev, dtype=torch.float32)

    def sc(val):
        return torch.tensor([[[[val]]]], dtype=torch.float32, device=dev)

    s_scale = _E4M3_MAX
    dqt, dkt, dvt, dst, sst, sot = sc(dq), sc(dk), sc(dv), sc(1.0 / s_scale), sc(s_scale), sc(so_val)
    sinks = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device=dev) if with_sink else None

    g = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    if paged:
        k_view, v_view = paged[0], paged[1]
    tq, tk, tv = g.tensor_like(q_view), g.tensor_like(k_view), g.tensor_like(v_view)
    rq, rk, rv, ro = (g.tensor_like(x) for x in (q_ro, k_ro, v_ro, o_ro))
    tq.set_ragged_offset(rq)
    if not paged:
        tk.set_ragged_offset(rk)
        tv.set_ragged_offset(rv)
    sq_h = g.tensor_like(sq_t)
    skv_h = g.tensor_like(skv_t)

    def _stns():
        return g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT)

    dqn, dkn, dvn, dsn, ssn, son = (_stns() for _ in range(6))
    kw = dict(
        q=tq,
        k=tk,
        v=tv,
        descale_q=dqn,
        descale_k=dkn,
        descale_v=dvn,
        descale_s=dsn,
        scale_s=ssn,
        scale_o=son,
        attn_scale=scale,
        generate_stats=check_stats or virtual_stats,
        use_padding_mask=True,
        seq_len_q=sq_h,
        seq_len_kv=skv_h,
    )
    if paged:
        ktab, vtab = g.tensor_like(paged[2]), g.tensor_like(paged[3])
        kw.update(paged_attention_k_table=ktab, paged_attention_v_table=vtab, paged_attention_max_seq_len_kv=paged[4])
    if window_size_right is not None:
        # A band graph is NON-causal in cuDNN's vocabulary (right_bound = R).
        kw["right_bound"] = window_size_right
    elif bottom_right:
        kw["use_causal_mask_bottom_right"] = True
    elif is_causal:
        kw["use_causal_mask"] = True
    sink_t = None
    if sinks is not None:
        sink_t = g.tensor_like(sinks, name="sink")
        kw["sink_token"] = sink_t

    o, stats, _amx_s_unused, amx_o = g.sdpa_fp8(**kw)  # Amax_S: not requested (FROST does not produce it)
    o_cudnn = {
        torch.float16: cudnn.data_type.HALF,
        torch.bfloat16: cudnn.data_type.BFLOAT16,
        torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
        torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
    }[o_dtype]
    o.set_output(True).set_dim(list(o_view.shape)).set_stride(list(o_view.stride())).set_data_type(o_cudnn)
    o.set_ragged_offset(ro)
    amx_o.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)

    if raw_bind:
        # mhas-style runtime binding: RAW rank-3 (T_cap, H, D) buffers rather
        # than the declared-rank BSHD views. The adapter must read/write the
        # packed storage directly (as_strided), never normalize through the
        # dense _to_bshd path -- its semantic-copy scratch write-back
        # scrambles packed bytes for h > 1 (the mhas test16/25/28/32 class).
        q_bind = q_storage.view(-1, h_q, D)
        k_bind = k_storage.view(-1, h_kv, D)
        v_bind = v_storage.view(-1, h_kv, D)
        o_bind = o_storage.view(-1, h_q, D)
    else:
        q_bind, k_bind, v_bind, o_bind = q_view, k_view, v_view, o_view
    vp = {
        tq: q_bind,
        tk: k_bind,
        tv: v_bind,
        rq: q_ro,
        rk: k_ro,
        rv: v_ro,
        ro: o_ro,
        sq_h: sq_t,
        skv_h: skv_t,
        dqn: dqt,
        dkn: dkt,
        dvn: dvt,
        dsn: dst,
        ssn: sst,
        son: sot,
        o: o_bind,
        amx_o: amax_o,
    }
    if sink_t is not None:
        vp[sink_t] = sinks
    if paged:
        for t in (rk, rv):
            del vp[t]
        vp.update({tk: paged[0], tv: paged[1], ktab: paged[2], vtab: paged[3]})
    cu = [0]
    for n in seq_q_lens:
        cu.append(cu[-1] + n)
    t_cap = max(64, -(-sum(seq_q_lens) // 64) * 64)
    stats_storage = None
    if check_stats:
        assert stats is not None
        stats.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        # One flat fp32 buffer covers either ragged Stats layout; the ragged
        # offsets are ELEMENT offsets under the declared strides, so each
        # layout scales cu_q by its own token stride.
        stats_storage = torch.full((h_q * t_cap,), _THD_SENTINEL, dtype=torch.float32, device=dev)
        if stats_layout == "head_major":
            # (H, t_cap): tokens contiguous within a head row (stride_s = 1);
            # element offsets = cu_q.
            stats.set_dim((batch, h_q, s_q_max, 1)).set_stride((h_q * t_cap, t_cap, 1, 1))
            stats_ro_t = torch.tensor(cu, dtype=torch.int64, device=dev).view(batch + 1, 1, 1, 1)
        else:
            # token-major packed (T, H): heads contiguous within a token row
            # (stride_s = h_q); element offsets = cu_q * h_q.
            stats.set_dim((batch, h_q, s_q_max, 1)).set_stride((s_q_max * h_q, 1, h_q, 1))
            stats_ro_t = (torch.tensor(cu, dtype=torch.int64, device=dev) * h_q).view(batch + 1, 1, 1, 1)
        stats_ro = g.tensor_like(stats_ro_t)
        stats.set_ragged_offset(stats_ro)
        vp[stats_ro] = stats_ro_t
        vp[stats] = stats_storage

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(g, sm120_owner(engine_name(arch="sm120", fp8=True), D, D))
    g.check_support()
    g.build_plans()
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()

    if interleaved:
        o_record = o_storage.view(-1, 2, h_q, D)
        packed_o = o_record[: max(cu[-1], 1), 1]
    else:
        o_record = o_storage.view(-1, h_q * D + o_token_pad)
        packed_o = o_record[: max(cu[-1], 1), : h_q * D].unflatten(1, (h_q, D))
    for i, (nq, nkv) in enumerate(zip(seq_q_lens, seq_kv_lens)):
        if nq == 0:
            continue
        o_ref, lse_ref = _ref(
            q_8[i].float() * dq,
            k_8[i].float() * dk,
            v_8[i].float() * dv,
            scale=scale,
            is_causal=is_causal or bottom_right or window_size_right is not None,
            bottom_right=bottom_right,
            right_bound=window_size_right if window_size_right is not None else 0,
            sinks=sinks,
        )
        # O carries Scale_O; compare against the unscaled reference.
        got = packed_o[cu[i] : cu[i + 1]].float() / so_val
        want = o_ref[0].permute(1, 0, 2).float()
        diff = (got - want).abs().max().item()
        tol_o = _O_TOL.get(o_dtype, 5e-2)
        assert diff <= tol_o, f"seq {i}: max|O-ref|={diff:.4f}"
        if check_stats:
            if stats_layout == "head_major":
                got_lse = stats_storage.view(h_q, t_cap)[:, cu[i] : cu[i + 1]]
            else:
                got_lse = stats_storage[: cu[-1] * h_q].view(cu[-1], h_q)[cu[i] : cu[i + 1]].transpose(0, 1)
            # Mirror _check: match the +-inf pattern first (zero-KV rows are
            # -inf on both sides), then compare only the finite entries.
            finite = torch.isfinite(lse_ref[0])
            assert torch.equal(torch.isfinite(got_lse), finite), f"seq {i}: LSE -inf pattern differs from the reference"
            ld = (got_lse[finite] - lse_ref[0][finite]).abs().max().item() if finite.any() else 0.0
            assert ld <= 5e-2, f"seq {i}: max|LSE-ref|={ld:.4f}"

    # Nothing outside the packed token range may be written; under fused-record
    # binding the unused slot next to every O token must stay untouched too.
    if interleaved:
        assert (o_record[:, 0] == sentinel).all(), "O stores landed in the neighbouring record slot"
        assert (o_record[cu[-1] :, 1] == sentinel).all(), "wrote past the packed O tokens"
    else:
        assert (o_record[cu[-1] :] == sentinel).all(), "wrote past the packed O tokens"
        assert (o_record[:, h_q * D :] == sentinel).all(), "O stores landed in the token pad"


@pytest.mark.L0
@torch_fork_set_rng(seed=40)
def test_fp8_sm120_thd():
    """THD self-attention: packed ragged batch vs per-sequence references."""
    _run_thd_fp8(seq_q_lens=[200, 150], seq_kv_lens=[200, 150], is_causal=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=41)
def test_fp8_sm120_thd_paged():
    """THD queries over shuffled FP8 page pools (chunked prefill, GQA, one empty sequence) vs per-sequence references."""
    _run_thd_fp8(seq_q_lens=[70, 0, 33], seq_kv_lens=[300, 45, 161], h_q=8, h_kv=2, bottom_right=True, is_causal=False, page_size=16)


@pytest.mark.L1
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
@pytest.mark.parametrize("mask", ["none", "causal", "bottom_right"])
@torch_fork_set_rng(seed=43)
def test_fp8_sm120_thd_paged_sweep(D, page_size, mask):
    """THD over FP8 page pools across the general tile's head dims, page sizes and masks."""
    _run_thd_fp8(
        seq_q_lens=[129, 1, 64],
        seq_kv_lens=[400, 17, 64],
        h_q=4,
        h_kv=2,
        D=D,
        is_causal=mask == "causal",
        bottom_right=mask == "bottom_right",
        page_size=page_size,
    )


def _paged_thd_fp8_once(seqs, order, *, h_q, h_kv, D, page_size, table_seed):
    """One E4M3-O paged THD launch over ``order`` (indices into ``seqs`` of fixed E4M3 (q, k, v)) with fixed per-tensor scales;
    returns each launched sequence's O and Stats rows and Amax_O. Page placement is shuffled by ``table_seed``."""
    import cudnn

    dev, batch = "cuda", len(order)
    q_lens = [seqs[i][0].shape[0] for i in order]
    kv_lens = [seqs[i][1].shape[0] for i in order]
    total, max_pages = sum(q_lens), max(-(-n // page_size) for n in kv_lens)
    n_pages = batch * max_pages + 3
    gen = torch.Generator(device="cpu").manual_seed(table_seed)
    # Independent K and V page permutations: a V load through the K table reads the wrong rows.
    tables = [torch.randperm(n_pages, generator=gen)[: batch * max_pages].view(batch, max_pages).to(dev) for _ in range(2)]
    pools = [torch.full((n_pages, h_kv, page_size, D), 0x7F, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn) for _ in range(2)]
    q_cap = max(total + 64, batch * max(max(q_lens), 1))  # the declared (B, H, S_max, D) views must fit the storage
    q_flat = torch.full((q_cap, h_q, D), 0x7F, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    o_flat = torch.full((q_cap, h_q, D), 0x7E, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    stats = torch.full((q_cap, h_q), _THD_SENTINEL, dtype=torch.float32, device=dev)
    cu = [0]
    for slot, i in enumerate(order):
        q, k, v = seqs[i]
        q_flat[cu[-1] : cu[-1] + q.shape[0]] = q
        cu.append(cu[-1] + q.shape[0])
        for pool, table, x in zip(pools, tables, (k, v)):
            for j in range(-(-x.shape[0] // page_size)):
                rows = x[j * page_size : (j + 1) * page_size]
                pool[table[slot, j], :, : rows.shape[0]] = rows.transpose(0, 1)
    s_q_max = max(max(q_lens), 1)
    q_view = q_flat.as_strided((batch, h_q, s_q_max, D), (s_q_max * h_q * D, D, h_q * D, 1))
    o_view = o_flat.as_strided((batch, h_q, s_q_max, D), (s_q_max * h_q * D, D, h_q * D, 1))
    cu_t = torch.tensor(cu, dtype=torch.int64, device=dev).view(batch + 1, 1, 1, 1)
    q_ro, stats_ro = cu_t * h_q * D, cu_t * h_q
    sq_t = torch.tensor(q_lens, dtype=torch.int32, device=dev).view(batch, 1, 1, 1)
    skv_t = torch.tensor(kv_lens, dtype=torch.int32, device=dev).view(batch, 1, 1, 1)
    k_table, v_table = (t.to(torch.int32).view(batch, 1, max_pages, 1) for t in tables)
    amax_o = torch.zeros(1, 1, 1, 1, device=dev, dtype=torch.float32)
    scales = [torch.full((1, 1, 1, 1), x, dtype=torch.float32, device=dev) for x in (1 / 16, 1 / 16, 1 / 16, 1 / _E4M3_MAX, _E4M3_MAX, 16.0)]

    g = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq, tk, tv = g.tensor_like(q_view), g.tensor_like(pools[0]), g.tensor_like(pools[1])
    rq, rs = g.tensor_like(q_ro), g.tensor_like(stats_ro)
    tq.set_ragged_offset(rq)
    sq_h, skv_h, ktab, vtab = g.tensor_like(sq_t), g.tensor_like(skv_t), g.tensor_like(k_table), g.tensor_like(v_table)
    sc = [g.tensor_like(x) for x in scales]
    o, st, _, amx = g.sdpa_fp8(
        q=tq,
        k=tk,
        v=tv,
        descale_q=sc[0],
        descale_k=sc[1],
        descale_v=sc[2],
        descale_s=sc[3],
        scale_s=sc[4],
        scale_o=sc[5],
        attn_scale=D**-0.5,
        generate_stats=True,
        use_padding_mask=True,
        seq_len_q=sq_h,
        seq_len_kv=skv_h,
        use_causal_mask_bottom_right=True,
        paged_attention_k_table=ktab,
        paged_attention_v_table=vtab,
        paged_attention_max_seq_len_kv=max_pages * page_size,
    )
    o.set_output(True).set_dim(list(o_view.shape)).set_stride(list(o_view.stride())).set_data_type(cudnn.data_type.FP8_E4M3)
    ro = g.tensor_like(q_ro)
    o.set_ragged_offset(ro)
    st.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim((batch, h_q, s_q_max, 1)).set_stride((s_q_max * h_q, 1, h_q, 1))
    st.set_ragged_offset(rs)
    amx.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(g, sm120_owner(engine_name(arch="sm120", fp8=True), D, D))
    g.check_support()
    g.build_plans()
    vp = {
        tq: q_view,
        tk: pools[0],
        tv: pools[1],
        rq: q_ro,
        ro: q_ro,
        rs: stats_ro,
        sq_h: sq_t,
        skv_h: skv_t,
        ktab: k_table,
        vtab: v_table,
        o: o_view,
        st: stats,
        amx: amax_o,
    }
    vp.update(zip(sc, scales))
    read_only = [q_flat, *pools, k_table, v_table, q_ro, stats_ro, sq_t, skv_t, *scales]
    before = [x.clone() for x in read_only]
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()
    for i, (x, b) in enumerate(zip(read_only, before)):
        assert torch.equal(x.view(torch.uint8), b.view(torch.uint8)), f"bound input {i} mutated"
    assert (o_flat[total:].view(torch.uint8) == 0x7E).all() and (stats[total:] == _THD_SENTINEL).all(), "wrote past the packed tokens"
    rows = [(o_flat[a:b].clone(), stats[a:b].clone()) for a, b in zip(cu, cu[1:])]
    assert not any(r[0].float().isnan().any() or r[1].isnan().any() for r in rows), "NaN in O or Stats"
    return rows, amax_o.clone()


@pytest.mark.L0
@pytest.mark.parametrize("D,page_size", [(64, 16), (128, 64), (256, 32)])
def test_fp8_sm120_thd_paged_determinism(D, page_size):
    """Paged THD per-tensor FP8 (E4M3 O, bottom-right causal, GQA): O, Stats and Amax_O bytes replay over fresh pools, and each
    sequence's O / Stats bytes are unchanged when packed with neighbours, reordered, duplicated, or its pages move."""
    from determinism_utils import assert_bitwise

    h_q, h_kv = 8, 2
    gen = torch.Generator(device="cpu").manual_seed(1212 + D)

    def fp8(*shape):
        return (torch.randn(*shape, generator=gen) * 16).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).cuda()

    shapes = [(97, 1500), (1, 33), (0, 70), (256, 256), (40, 520), (129, 3000)]
    seqs = [(fp8(nq, h_q, D), fp8(nk, h_kv, D), fp8(nk, h_kv, D)) for nq, nk in shapes]
    kw = dict(h_q=h_q, h_kv=h_kv, D=D, page_size=page_size)

    def flat(rows, amax):
        return {"amax": amax, **{f"{n}{i}": r[j] for i, r in enumerate(rows) for j, n in enumerate("os")}}

    full = list(range(len(seqs)))
    base = _paged_thd_fp8_once(seqs, full, table_seed=0, **kw)
    base_rows = base[0]
    for _ in range(3):
        assert_bitwise(flat(*_paged_thd_fp8_once(seqs, full, table_seed=0, **kw)), flat(*base), "replay")
    for order, table_seed in (([0], 0), ([3, 0, 5], 1), ([5, 4, 3, 2, 1, 0], 2), ([0, 0, 2, 0], 3), (full * 4, 4)):
        rows, _ = _paged_thd_fp8_once(seqs, order, table_seed=table_seed, **kw)
        for slot, i in enumerate(order):
            assert_bitwise({"o": rows[slot][0], "s": rows[slot][1]}, {"o": base_rows[i][0], "s": base_rows[i][1]}, f"seq {i} at slot {slot} of {order}")


@pytest.mark.L0
@torch_fork_set_rng(seed=42)
def test_fp8_sm120_thd_virtual_stats():
    """FlashInfer requests Stats on FP8 ViT prefill but exposes only O when return_lse=False."""
    lens = [256] + [0] * 7
    _run_thd_fp8(seq_q_lens=lens, seq_kv_lens=lens, h_q=16, h_kv=16, D=80, is_causal=False, o_dtype=torch.bfloat16, attn_scale=72**-0.5, virtual_stats=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=61)
def test_fp8_sm120_thd_multi_unit_per_cta(monkeypatch):
    """THD with more live units than the machine has CTAs (issue #618).

    The grid is machine-sized, so a CTA pulls units repeatedly off the
    device-bounded counter; every other FP8 THD case here fits one unit per CTA
    and never re-enters the K/V pipeline for a second one -- the regime where an
    unmatched consumer arrival on bar_k/v_consumed desynchronises the next
    unit's producer handshake, and where the K/V mbarrier parity has to continue
    across units instead of restarting.

    FROST_THD_CTAS pins the grid to 4 CTAs so the claim loop runs deep on ANY
    device: these lengths give 160 units, so the default one-CTA-per-SM grid
    would hand every CTA exactly one unit on a big enough part and quietly stop
    covering the reuse path. The SM100 sibling pins its cluster count for the
    same reason."""

    monkeypatch.setenv("FROST_THD_CTAS", "4")
    _run_thd_fp8(
        seq_q_lens=[1024, 768, 512, 256],
        seq_kv_lens=[1024, 768, 512, 256],
        h_q=8,
        h_kv=2,
        is_causal=True,
        check_stats=True,
        stats_layout="token_major",
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=41)
def test_fp8_sm120_thd_cross():
    """THD cross-attention + bottom-right: unequal packed Q and KV totals.

    Q shorter than KV per sequence on purpose -- with bottom-right alignment a
    longer Q leaves its leading rows with no valid column, and the all--inf
    softmax in the reference is NaN while the kernel writes the dead-row O=0.
    Dead rows have their own coverage; this case is about the packing.
    """
    _run_thd_fp8(seq_q_lens=[100, 60], seq_kv_lens=[180, 120], is_causal=True, bottom_right=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_fp8_sm120_thd_raw_buffer_binding():
    """THD with mhas-style RAW rank-3 runtime buffers (not the declared-rank
    BSHD views), h > 1, no mask: regression for the dense _to_bshd_writable
    scratch copy-back scrambling packed O bytes (mhas fp8 ragged
    test16/25/28/32)."""
    _run_thd_fp8(seq_q_lens=[35, 75], seq_kv_lens=[289, 190], h_q=3, h_kv=3, is_causal=False, raw_bind=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=56)
def test_fp8_sm120_thd_dirty_kv_pad():
    """KV storage CAPACITY beyond the packed tokens is uninitialized in real
    binders (rounded-up allocations), and fp8 has NaN bit patterns. The
    S-side column mask survives them (a select), but P @ V would multiply
    P = 0 into a NaN V row and 0 * NaN = NaN poisons every output row; the
    masked step must zero the sV tail rows before the PV MMA."""
    _run_thd_fp8(seq_q_lens=[35, 75], seq_kv_lens=[289, 190], h_q=3, h_kv=3, is_causal=False, poison_pad=True)


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["head_major", "token_major"])
@torch_fork_set_rng(seed=42)
def test_fp8_sm120_thd_stats(stats_layout):
    """THD + generate_stats in BOTH ragged-Stats layouts: head-major
    (H, head_stride) and token-major packed (T, H) -- the kernel specializes
    on either."""
    _run_thd_fp8(seq_q_lens=[200, 150], seq_kv_lens=[200, 150], is_causal=True, check_stats=True, stats_layout=stats_layout)


@pytest.mark.L1
@torch_fork_set_rng(seed=43)
def test_fp8_sm120_thd_gqa():
    """THD + grouped-query: the ragged path and the head mapping compose."""
    _run_thd_fp8(seq_q_lens=[128, 64, 192], seq_kv_lens=[128, 64, 192], h_q=8, h_kv=2, is_causal=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=27)
def test_fp8_sm120_thd_no_mask():
    """THD with NO causal/band mask (padding only), tile-unaligned per-sequence
    KV lengths: the first masked step must trim each sequence's ragged KV tail
    (the mhas fp8 ragged family's shape class)."""
    _run_thd_fp8(seq_q_lens=[35, 75], seq_kv_lens=[289, 190], h_q=3, h_kv=3, is_causal=False)


@pytest.mark.L0
@torch_fork_set_rng(seed=28)
def test_fp8_sm120_thd_fp8_out():
    """THD x fp8 O: the direct quantizing store's thd_varlen branch (packed
    rows, no dense zero-fill) with a NON-UNIT Scale_O applied before the
    cast."""
    _run_thd_fp8(seq_q_lens=[200, 150], seq_kv_lens=[200, 150], is_causal=True, o_dtype=torch.float8_e4m3fn, so_val=2.0)


@pytest.mark.L1
@torch_fork_set_rng(seed=29)
def test_fp8_sm120_thd_d_envelope():
    """THD x head-dim envelope (actual d = 112 < tile 128): the rank-4
    envelope TMA descriptor addresses packed K/V rows via kv_row_base and
    zero-fills the pad columns per sequence (the mhas test16 shape)."""
    _run_thd_fp8(seq_q_lens=[35, 75], seq_kv_lens=[289, 190], h_q=3, h_kv=3, D=112, is_causal=False)


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=25)
def test_fp8_sm120_thd_gqa_sink(stats_layout):
    """THD + GQA + attention sink through the packed epilogue fold, with the
    sink entering the ragged Stats (both declared layouts)."""
    _run_thd_fp8(seq_q_lens=[130, 70], seq_kv_lens=[130, 70], h_q=8, h_kv=2, is_causal=True, with_sink=True, check_stats=True, stats_layout=stats_layout)


@pytest.mark.L1
@torch_fork_set_rng(seed=26)
def test_fp8_sm120_thd_zero_length_sequence():
    """A zero-length sequence contributes no tokens and must not perturb its
    packed neighbors (O and ragged Stats). The last sequence has Q tokens but
    ZERO keys inside a live launch: its rows must come back O := 0 with
    LSE := -inf through the kernel's row_sum <= 0 guard, not stale memory."""
    _run_thd_fp8(seq_q_lens=[128, 0, 64], seq_kv_lens=[100, 0, 0], is_causal=True, check_stats=True, stats_layout="token_major")


@pytest.mark.L0
@torch_fork_set_rng(seed=57)
def test_fp8_sm120_thd_all_kv_zero():
    """EVERY sequence has zero keys: all Q rows are dead and must come back
    O := 0 / LSE := -inf through the kernel's row_sum <= 0 guard. This shape
    also exercises the adapter's all-KV-zero clamp, whose V binding is a
    zero stub carrying the INPUT dtype (Q's storage cannot back V when
    kh*d_v exceeds it, and O's dtype is independent of the input's)."""
    _run_thd_fp8(seq_q_lens=[200, 150], seq_kv_lens=[0, 0], is_causal=False, check_stats=True, stats_layout="token_major")


@pytest.mark.L0
@torch_fork_set_rng(seed=30)
def test_fp8_sm120_thd_right_band():
    """THD + TOP_LEFT right band: per-sequence diagonals each widened by R."""
    _run_thd_fp8(seq_q_lens=[130, 70], seq_kv_lens=[130, 70], is_causal=False, window_size_right=24)


# --- Block-scaled O (sf_o): NVFP4 / MXFP8 output ---------------------------
def _check_block_scaled(res: _BlockScaledRunResult, blk: int):
    """Kernel dequant vs fp32 reference: within the fp8 pipeline tolerance plus
    three times the pure block-quantization floor of the reference itself."""
    from sdpa.block_scale_o_ref import quantize_o_mxfp8, quantize_o_nvfp4

    ref = res.reference
    _, _, ref_q = (quantize_o_nvfp4 if blk == 16 else quantize_o_mxfp8)(ref)
    floor = (ref_q - ref).abs().max().item()
    diff = (res.output - ref).abs().max().item()
    atol = max(5e-2 * res.scale_o, 3.0 * floor)
    assert not torch.isnan(res.output).any(), "NaN in dequantized O"
    assert diff <= atol, f"max|O-ref|={diff:.4f} > {atol:.4f} (quantization floor {floor:.4f})"
    assert res.sf_pad_ok, "sf_o pad rows past S_q must be zero"
    assert abs(res.amax - res.reference_amax) <= 0.03, f"amax_o {res.amax:.4f} vs ref {res.reference_amax:.4f}"


@pytest.mark.L0
@pytest.mark.parametrize("sf_o_layout", ["planes", "token_major"])
@pytest.mark.parametrize("mask", ["none", "causal"])
@pytest.mark.parametrize("mode", list(_BLOCK_SCALED_O))
@torch_fork_set_rng(seed=71)
def test_fp8_sm120_block_scaled_output(mode, mask, sf_o_layout):
    """Block-scaled O epilogue (sf_o) on the SM120 per-tensor FP8 kernel: FP4 O +
    E4M3/16 scales, or E4M3 O + UE8M0/32 scales. S_q = 300 exercises a partially
    valid tail tile (per-plane pad rows must come back zero), B > 1 the plane /
    token-major row bookkeeping, GQA the head -> plane mapping. The FP4 case also
    pins the O dtype domain: an FP4 O must be ADMITTED by check_support, not
    declined into "no engine"."""
    blk = _BLOCK_SCALED_O[mode]
    res = _run(
        2,
        4,
        2,
        300,
        256,
        scale=1.0 / math.sqrt(128),
        sdpa_kwargs=_MASKS[mask],
        o_dtype=torch.float8_e4m3fn,
        so_val=3.0 if mode == "nvfp4" else 1.0,
        block_scaled_o=mode,
        sf_o_layout=sf_o_layout,
    )
    _check_block_scaled(res, blk)


@pytest.mark.L0
@torch_fork_set_rng(seed=73)
def test_fp8_sm120_block_scaled_output_offered():
    """The SM120 FP8 engine row must OFFER the block-scaled graph (FP4 O + E4M3
    sf_o, and E4M3 O + UE8M0 sf_o) -- the row advertises FP4_E2M1 / o_block_scales
    {16, 32}, and the lowering's O dtype domain has to agree with the row."""
    for mode in _BLOCK_SCALED_O:
        res = _run(1, 2, 2, 128, 128, scale=1.0 / math.sqrt(128), sdpa_kwargs={}, o_dtype=torch.float8_e4m3fn, block_scaled_o=mode)
        assert isinstance(res, _BlockScaledRunResult), mode


@pytest.mark.L0
@pytest.mark.parametrize("mode", list(_BLOCK_SCALED_O))
@torch_fork_set_rng(seed=74)
def test_fp8_sm120_block_scaled_output_tile64(mode):
    """64-row Q tile with per-(b,h) SF_O planes: the rows between round_up(S_q, 64)
    and round_up(S_q, 128) belong to no Q tile, so the last tile must zero them
    (S_q = 300: tiles end at 320, the plane atom at 384)."""
    res = _run(
        2,
        4,
        2,
        300,
        256,
        scale=1.0 / math.sqrt(128),
        sdpa_kwargs=dict(use_causal_mask=True),
        tiles=(64, 128),
        o_dtype=torch.float8_e4m3fn,
        so_val=3.0 if mode == "nvfp4" else 1.0,
        block_scaled_o=mode,
        sf_o_layout="planes",
    )
    _check_block_scaled(res, _BLOCK_SCALED_O[mode])


# --- THD declared strides: slices of fused records, and what TMA cannot express ---------------
@pytest.mark.L0
@torch_fork_set_rng(seed=131)
def test_fp8_sm120_thd_fused_record_slices():
    """THD operands bound as slices of fused ``[T, 2, H, D]`` records (declared token
    stride 2*H*D; V at element offset H*D of the K record, Q and O each in one slot
    of their own): the kernels address the declared strides natively, like the f16
    row, and nothing lands in the unused slots."""
    _run_thd_fp8(
        seq_q_lens=[200, 150, 47], seq_kv_lens=[200, 150, 47], is_causal=True, interleaved=True, poison_pad=True, check_stats=True, stats_layout="token_major"
    )


@pytest.mark.L0
@pytest.mark.parametrize("D", [128, 512])
@torch_fork_set_rng(seed=133)
def test_fp8_sm120_thd_padded_output_token_stride(D):
    """A 2-byte THD O whose token stride is a 16-byte but not a 16-element multiple
    (H*D + 8 elements) is admitted at check_support and addressed natively by the
    general and d512 flavors alike; the pad columns stay untouched."""
    _run_thd_fp8(seq_q_lens=[40, 25], seq_kv_lens=[40, 25], h_q=2, h_kv=2, D=D, is_causal=True, o_dtype=torch.bfloat16, o_token_pad=8)


@pytest.mark.L0
def test_fp8_sm120_thd_declines_strides_tma_cannot_express():
    """A THD token stride that is not a 16-byte multiple is declined at check_support
    with the TMA rule rather than adapted; the quantum is dtype-aware, so the same
    8-element padding is expressible at 2 bytes/elem and 16 elements are at 1."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    h, d, s = 4, 128, 64

    def api(dtype, pad):
        token = h * d + pad
        padded = torch.zeros(s * token, dtype=dtype, device="cuda").as_strided((1, h, s, d), (s * token, d, token, 1))
        compact = torch.zeros(1, s, h, d, dtype=dtype, device="cuda").transpose(1, 2)
        kwargs = dict(sample_q=padded, sample_k=compact, sample_v=compact, sample_o=compact, thd=True)
        if dtype == torch.float8_e4m3fn:
            kwargs["pertensor_fp8"] = True
        return SdpaFwdDslSm120(**kwargs)

    with pytest.raises(NotImplementedError, match="not TMA-expressible"):
        api(torch.float8_e4m3fn, 8).check_support()
    assert api(torch.float8_e4m3fn, 16).check_support()
    assert api(torch.bfloat16, 8).check_support()


# --- d512 flavor: both head dims in (256, 512] on 512 x 512 tiles, 64 x 64 CTA ------------------
_D512_SCALE = 1.0 / math.sqrt(512)


@pytest.mark.L0
@pytest.mark.parametrize("o_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16_out", "e4m3_out"])
@pytest.mark.parametrize("mask", [*_MASKS, "right_band"])
@torch_fork_set_rng(seed=80)
def test_fp8_sm120_d512_masks(mask, o_dtype):
    """The d512 flavor across the mask envelope and both output epilogues (multi-tile
    Q and KV, non-unit Scale_O)."""
    kwargs = dict(left_bound=32, right_bound=7) if mask == "right_band" else _MASKS[mask]
    res = _run(1, 8, 2, 130, 193, D=512, scale=_D512_SCALE, sdpa_kwargs=kwargs, o_dtype=o_dtype, so_val=1.5)
    _check(*res, tol_o=_O_TOL[o_dtype])


@pytest.mark.L0
@pytest.mark.parametrize("D,D_v", [(272, 496), (512, 272), (496, 512)], ids=["272x496", "512x272", "496x512"])
@torch_fork_set_rng(seed=81)
def test_fp8_sm120_d512_envelope(D, D_v):
    """Head dims inside (256, 512] ride the 512 x 512 tiles with TMA zero-fill,
    independently on the QK^T and P@V sides."""
    res = _run(1, 4, 4, 65, 193, D=D, D_v=D_v, scale=1.0 / math.sqrt(D), sdpa_kwargs=dict(use_causal_mask=True), o_dtype=torch.bfloat16)
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize(
    "io_dtype,o_dtype",
    [(torch.float8_e5m2, torch.float8_e4m3fn), (torch.float8_e4m3fn, torch.float16), (torch.float8_e4m3fn, torch.float8_e5m2)],
    ids=["e5m2_in", "fp16_out", "e5m2_out"],
)
@torch_fork_set_rng(seed=82)
def test_fp8_sm120_d512_dtypes(io_dtype, o_dtype):
    """E5M2 inputs (MMA tag and P cast follow the input dtype) and the remaining
    output epilogues; tolerances follow the mantissa widths as in the general tests."""
    res = _run(1, 4, 2, 65, 193, D=512, scale=_D512_SCALE, sdpa_kwargs=dict(use_causal_mask=True), io_dtype=io_dtype, o_dtype=o_dtype, so_val=2.0)
    _check(*res, tol_o=max(_O_TOL.get(o_dtype, 5e-2), 1e-1 if io_dtype == torch.float8_e5m2 else 0.0))


@pytest.mark.L0
@torch_fork_set_rng(seed=83)
def test_fp8_sm120_d512_padding_sink():
    """Per-batch Q/KV lengths with zero-length rows and a per-head sink: trimmed
    rows write O := 0, sink rows keep a finite LSE."""
    sinks = torch.randn(1, 8, 1, 1, dtype=torch.float32, device="cuda")
    res = _run(
        3,
        8,
        2,
        65,
        97,
        D=512,
        scale=_D512_SCALE,
        sdpa_kwargs=dict(use_causal_mask=True),
        seq_lens_q=[0, 33, 65],
        seq_lens_kv=[97, 0, 79],
        sinks=sinks,
        o_dtype=torch.bfloat16,
    )
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("D", [128, 512])
@torch_fork_set_rng(seed=85)
def test_fp8_sm120_padded_kv_poisoned_tail(D):
    """Dense per-batch KV padding whose pad rows hold NaN bit patterns: the masked
    columns and the P @ V tail stay clean on the general and d512 flavors alike."""
    res = _run(1, 4, 2, 33, 80, D=D, scale=1.0 / math.sqrt(D), sdpa_kwargs=dict(), seq_lens_kv=[17], poison_kv_pad=True, o_dtype=torch.bfloat16)
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("layout", ["bhsd", "padded_s"])
@torch_fork_set_rng(seed=84)
def test_fp8_sm120_d512_dense_flex_layout(layout):
    """Non-BSHD dense layouts with an fp8 O: the shared normalization and strided
    copy-back around the d512 flavor."""
    res = _run(1, 4, 2, 65, 193, D=512, scale=_D512_SCALE, sdpa_kwargs=dict(use_causal_mask=True), layout=layout, o_dtype=torch.float8_e4m3fn, so_val=2.0)
    _check(*res, tol_o=_O_TOL[torch.float8_e4m3fn])


@pytest.mark.L0
@torch_fork_set_rng(seed=85)
def test_fp8_sm120_d512_pack_gqa():
    """MQA packed as 64 heads x 1 token per 64-row tile, the d512 flavor's one CTA tile."""
    res = _run(1, 64, 1, 65, 193, D=512, scale=_D512_SCALE, sdpa_kwargs=dict(use_causal_mask=True), tiles=(64, 64), pack_gqa=True, o_dtype=torch.bfloat16)
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=86)
def test_fp8_sm120_d512_persistent_units(monkeypatch):
    """Dense d512 CTAs are persistent: with two CTAs each walks several units,
    prefetching the next Q tile into the K/V slab and re-arming the K/V barriers
    between units."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    monkeypatch.setattr(SdpaFwdDslSm120, "_persistent_ctas", lambda self, device: 2)
    res = _run(1, 8, 2, 193, 193, D=512, scale=_D512_SCALE, sdpa_kwargs=dict(use_causal_mask=True), o_dtype=torch.bfloat16)
    _check(*res)


@pytest.mark.L0
@torch_fork_set_rng(seed=87)
def test_fp8_sm120_d512_no_stats():
    """Without a Stats output the LSE store compiles out; O and Amax_O are unchanged."""
    res = _run(1, 8, 2, 65, 193, D=512, scale=_D512_SCALE, sdpa_kwargs=dict(use_causal_mask=True), o_dtype=torch.float8_e4m3fn, with_stats=False)
    _check(*res, tol_o=_O_TOL[torch.float8_e4m3fn])


@pytest.mark.L0
@torch_fork_set_rng(seed=88)
def test_fp8_sm120_d512_negative_scale():
    """A negative attention scale is folded into Q's sign so the raw-score row max
    still bounds P: dense with a sink and envelope head dims, and ragged."""
    sinks = torch.zeros(1, 8, 1, 1, dtype=torch.float32, device="cuda")
    res = _run(1, 8, 1, 65, 193, D=272, D_v=496, scale=-_D512_SCALE, sdpa_kwargs={}, sinks=sinks, o_dtype=torch.bfloat16)
    _check(*res)
    _run_thd_fp8(
        seq_q_lens=[0, 9, 17],
        seq_kv_lens=[7, 0, 65],
        h_q=2,
        h_kv=1,
        D=512,
        is_causal=False,
        with_sink=True,
        o_dtype=torch.bfloat16,
        check_stats=True,
        poison_pad=True,
        attn_scale=-_D512_SCALE,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=89)
def test_fp8_sm120_d512_split_kv():
    """KV split on the d512 flavor: fp32 partials over a bf16 O recombine through the
    shared combine pass, which also owns Amax_O."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    def fp8(*shape):
        return (torch.randn(*shape, device="cuda") * 0.5).to(torch.float8_e4m3fn).transpose(1, 2)

    q, k, v = fp8(1, 9, 8, 512), fp8(1, 193, 1, 512), fp8(1, 193, 1, 512)
    o = torch.empty(1, 9, 8, 512, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    lse = torch.empty(1, 8, 9, dtype=torch.float32, device="cuda")
    amax = torch.zeros(1, dtype=torch.float32, device="cuda")
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    api = SdpaFwdDslSm120(
        sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, pertensor_fp8=True, split_kv=4, sched_policy=0, scale_softmax=_D512_SCALE
    )
    assert api.check_support() and api.flavor == (512, 512)
    api.compile()
    workspace = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")
    api.execute(
        q_tensor=q,
        k_tensor=k,
        v_tensor=v,
        o_tensor=o,
        lse_tensor=lse,
        amax_o=amax,
        descale_q=one,
        descale_k=one,
        descale_v=one,
        scale_o=one,
        workspace=workspace,
    )
    torch.cuda.synchronize()
    o_ref, lse_ref = _ref(q.float(), k.float(), v.float(), scale=_D512_SCALE)
    _check(o.float(), o_ref, amax.item(), o_ref.abs().max().item(), lse, lse_ref)


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["head_major", "token_major"])
@pytest.mark.parametrize("o_dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8_out", "bf16_out"])
@pytest.mark.parametrize("interleaved", [False, True], ids=["packed", "fused_record"])
@torch_fork_set_rng(seed=101)
def test_fp8_sm120_d512_thd(stats_layout, o_dtype, interleaved, monkeypatch):
    """Ragged d512: zero-length and tail sequences, a sink, both Stats layouts, two
    persistent CTAs claiming several units each, packed or fused-record operands."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    monkeypatch.setattr(SdpaFwdDslSm120, "_persistent_ctas", lambda self, device: 2)
    _run_thd_fp8(
        seq_q_lens=[0, 33, 65],
        seq_kv_lens=[7, 0, 97],
        h_q=8,
        h_kv=2,
        D=512,
        o_dtype=o_dtype,
        so_val=1.5,
        with_sink=True,
        check_stats=True,
        stats_layout=stats_layout,
        poison_pad=True,
        interleaved=interleaved,
    )


import test_sdpa_prepared_block_output as _prepared_block_output_checks


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12, reason="architecture-specific block-output CI entry")
class TestPreparedBlockOutput:
    test_rebind_and_replay = staticmethod(_prepared_block_output_checks.test_block_scaled_prepared_rebind_and_replay)
    test_invalid_storage = staticmethod(_prepared_block_output_checks.test_block_scaled_sf_rejects_bad_runtime_facts_after_cache_warmup)
    test_padded_capacity = staticmethod(_prepared_block_output_checks.test_block_scaled_sf_token_major_uses_observed_capacity)
    test_graph_adapter_parity = staticmethod(_prepared_block_output_checks.test_block_scaled_graph_and_adapter_bind_same_frame)
    test_scale_presence = staticmethod(_prepared_block_output_checks.test_block_scaled_mxfp8_scale_presence_matches_compilation)


@requires_blackwell_geforce
@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("batch", [33, 129])
@torch_fork_set_rng(seed=1314)
def test_fp8_sm120_thd_parallel_prefix_batches(batch):
    q = [(0, 17, 63, 65, 129)[i % 5] for i in range(batch)]
    kv = [(31, 0, 65, 127, 257)[i % 5] for i in range(batch)]
    _run_thd_fp8(seq_q_lens=q, seq_kv_lens=kv, h_q=4, h_kv=2, D=128, poison_pad=True, check_stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("mask", ["none", "causal"])
@torch_fork_set_rng(seed=90)
def test_fp8_sm120_negative_scale(mask):
    """The general FP8 kernel folds a negative scale into Q's sign, like the d512 kernel (#1435)."""
    sdpa_kwargs = dict(use_causal_mask=True) if mask == "causal" else {}
    res = _run(2, 8, 2, 130, 200, scale=-0.7 / math.sqrt(128), sdpa_kwargs=sdpa_kwargs, o_dtype=torch.bfloat16)
    _check(*res)


@pytest.mark.L0
@pytest.mark.parametrize("scale_sign", [1, -1], ids=["pos_scale", "neg_scale"])
@pytest.mark.parametrize("D", [128, 512])
@pytest.mark.parametrize("mask", ["none", "causal"])
@torch_fork_set_rng(seed=91)
def test_fp8_sm120_negative_descale_product(scale_sign, D, mask):
    """A negative descale_q * descale_k flips the softmax multiplier's sign on the device, for either plan sign (#1435)."""
    sdpa_kwargs = dict(use_causal_mask=True) if mask == "causal" else {}
    res = _run(1, 2, 1, 17, 65, scale=scale_sign * 0.7 / math.sqrt(D), sdpa_kwargs=sdpa_kwargs, D=D, o_dtype=torch.bfloat16, negative_descale_q=True)
    _check(*res)


class TestFp8GeneralPaged:
    """The FP8 general body over page pools, through the shared paged FP8 harness."""

    from test_sdpa_fwd_paged_sm100 import (
        test_paged_graph_fp8_matches_reference as _reference,
        test_paged_graph_fp8_output_dtypes as _outputs,
        test_paged_graph_fp8_long_kv_heuristic_splits as _long_kv,
        test_paged_graph_fp8_d64_envelope as _d64,
        test_paged_graph_fp8_causal_s_q as _causal,
        test_paged_graph_fp8_sliding_window as _window,
        test_paged_graph_fp8_sink as _sink,
        test_paged_graph_fp8_d256_page_boundaries as _d256_pages,
        test_paged_graph_fp8_d256_persistent_batch_lengths as _d256_persistent,
    )

    test_reference = staticmethod(_reference)
    test_output_dtypes = staticmethod(_outputs)
    test_long_kv_splits = staticmethod(_long_kv)
    test_d64 = staticmethod(_d64)
    test_causal = staticmethod(_causal)
    test_sliding_window = staticmethod(_window)
    test_sink = staticmethod(_sink)
    test_d256_page_boundaries = staticmethod(_d256_pages)
    test_d256_persistent_batch_lengths = staticmethod(_d256_persistent)

    from test_sdpa_fp8_d512_paged_determinism import _PORTABLE_CASES, test_fp8_paged_replay_and_batch_invariance as _determinism

    # The suite's L0 comes from its module mark, which does not travel with the function.
    @pytest.mark.L0
    @pytest.mark.parametrize("d,page,split,hnd,in_key,dtype", _PORTABLE_CASES)
    def test_replay_and_batch_invariance(self, d, page, split, hnd, in_key, dtype):
        type(self)._determinism(d, page, split, hnd, in_key, dtype)
