# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 per-tensor FP8 forward (``sdpa_fwd_sm90_d128_fp8``) through the public graph API.

The graph cases come from the shared prepared-FP8 harness (``test_sdpa_prepared_fp8``) pinned to the SM90 row: E4M3 /
E5M2 Q/K/V with device descales, O in FP8 or a half type, Stats and Amax_O optional. The row serves exact D128 on dense
uniform-length graphs at exact D64, D128 or D256, unmasked or causal from either corner."""

import math

from itertools import product

import pytest
import torch

import cudnn
from frost_test_utils import _SM, requires_dsl, select_engine
import test_sdpa_prepared_fp8 as harness

pytestmark = [
    pytest.mark.skipif(_SM != 90, reason="needs an SM90 Hopper GPU, have " + ("none" if _SM is None else f"sm_{_SM}")),
    requires_dsl,
]

_ROW = "sdpa_fwd_sm90_d128_fp8"
_CAUSAL = {"none": {}, "top_left": {"use_causal_mask": True}, "bottom_right": {"use_causal_mask_bottom_right": True}}


def _reference(bufs, mask, left=None):
    """``left``: a sliding window's length (cuDNN's left bound) on the causal diagonal."""
    hq, hk = bufs["q"].shape[1], bufs["k"].shape[1]
    sq, skv = bufs["q"].shape[2], bufs["k"].shape[2]
    q = bufs["q"].float() * bufs["descale_q"]
    k = bufs["k"].float().repeat_interleave(hq // hk, 1) * bufs["descale_k"]
    v = bufs["v"].float().repeat_interleave(hq // hk, 1) * bufs["descale_v"]
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if mask != "none":
        shift = skv - sq if mask == "bottom_right" else 0
        rows = torch.arange(sq, device="cuda").view(-1, 1)
        cols = torch.arange(skv, device="cuda").view(1, -1)
        scores = scores.masked_fill(cols > rows + shift, float("-inf"))
        if left is not None:
            scores = scores.masked_fill(cols <= rows + shift - left, float("-inf"))
    out = (scores.softmax(-1) @ v) * bufs["descale_s"] * bufs["scale_s"]
    return out * bufs["scale_o"], scores.logsumexp(-1), out.abs().amax()


def _check(bufs, mask, left=None):
    ref, stats, amax = _reference(bufs, mask, left)
    atol = 0.03
    if bufs["o"].dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        atol = max(atol, 3.0 * (ref - ref.to(bufs["o"].dtype).float()).abs().max().item())
    torch.testing.assert_close(bufs["o"].float(), ref, atol=atol, rtol=0.03)
    if "lse" in bufs:
        torch.testing.assert_close(bufs["lse"], stats, atol=0.01, rtol=0.01)
    if "amax_o" in bufs:
        torch.testing.assert_close(bufs["amax_o"][0], amax, atol=0.03, rtol=0.03)


def _run(*, mask="none", **kw):
    g, vp, ws, bufs, tensors = harness._case(arch="sm90", sdpa_kwargs=_CAUSAL[mask], **kw)
    assert g.get_plan_name_at_index(g._plan_index).startswith(_ROW)
    assert g._compiled_plans[g._plan_index]._prepared is not None, "SM90 FP8 binds through the prepared executor"
    g.execute(vp, ws)
    torch.cuda.synchronize()
    return g, vp, ws, bufs, tensors


@pytest.mark.L0
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_sm90_fp8_runtime_scale_matches_constant(d, output_dtype):
    """A pass-by-value attn_scale writes the constant plan's bytes (O, Stats, Amax_O); a runtime value <= 0 is refused at
    execute (the kernel compiles the scale's sign)."""
    outs = []
    for runtime in (False, True):
        g, vp, ws, bufs, tensors = _run(d=d, output_dtype=output_dtype, mask="top_left", runtime_scale=runtime)
        _check(bufs, "top_left")
        outs.append({name: bufs[name].clone() for name in ("o", "lse", "amax_o")})
    for name, static in outs[0].items():
        assert torch.equal(outs[1][name].view(torch.uint8), static.view(torch.uint8)), f"{name} differs from the constant plan"
    for bad in (-(d**-0.5), 0.0):
        vp[tensors["attn_scale"]] = torch.full((1, 1, 1, 1), bad, dtype=torch.float32)
        with pytest.raises(ValueError, match="attn_scale"):
            g.execute(vp, ws)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("mask", ["none", "top_left"])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_sm90_fp8_matches_reference(d, dtype, output_dtype, mask):
    _, _, _, bufs, _ = _run(d=d, dtype=dtype, output_dtype=output_dtype, mask=mask)
    _check(bufs, mask)


@pytest.mark.L1
@pytest.mark.parametrize(
    "b,heads,sq,skv,mask",
    [
        (1, (2, 2), 1000, 1000, "none"),
        (1, (4, 1), 300, 777, "top_left"),
        (2, (8, 2), 192, 640, "bottom_right"),
        (2, (8, 1), 640, 640, "top_left"),
        (1, (2, 2), 4096, 4096, "top_left"),
        (3, (6, 3), 129, 257, "none"),
    ],
)
@pytest.mark.parametrize("stats,amax", [(True, True), (False, False)])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_sm90_fp8_shapes(d, b, heads, sq, skv, mask, stats, amax, output_dtype):
    _, _, _, bufs, _ = _run(d=d, b=b, heads=heads, sq=sq, skv=skv, mask=mask, stats=stats, amax=amax, output_dtype=output_dtype)
    _check(bufs, mask)


@pytest.mark.L0
@pytest.mark.parametrize(
    "d,tile_n,output_dtype",
    [
        (64, 128, torch.bfloat16),
        (64, 256, torch.float8_e4m3fn),
        (128, 128, torch.bfloat16),
        (128, 256, torch.bfloat16),
        (256, 64, torch.bfloat16),
        (256, 64, torch.float8_e4m3fn),
        (256, 128, torch.float8_e4m3fn),
    ],
)
@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_sm90_fp8_kv_tiles(d, tile_n, output_dtype, mask):
    """Every KV tile computes the same function: the knob is performance-only."""
    from dataclasses import replace

    g, vp, ws, bufs, _ = harness._case(arch="sm90", sdpa_kwargs=_CAUSAL[mask], b=1, heads=(4, 2), sq=520, skv=777, d=d, output_dtype=output_dtype)
    chosen = select_engine(g, _ROW)
    g.create_execution_plan(chosen.engine_id, replace(chosen.knobs, tile_n=tile_n))
    g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    assert g.plans[g._plan_index].knobs.tile_n == tile_n
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, mask)


@pytest.mark.L0
def test_sm90_fp8_rebinds_scales_and_buffers():
    g, vp, ws, bufs, tensors = _run()
    for name in ("q", "k", "v", "o", "lse", "amax_o", "descale_q", "descale_k", "descale_v", "scale_o"):
        bufs[name] = bufs[name].clone()
        vp[tensors[name]] = bufs[name]
    for name, value in (("descale_q", 1.9), ("descale_k", 1.7), ("descale_v", 0.3), ("scale_o", 1.8)):
        bufs[name].fill_(value)
    bufs["amax_o"].fill_(1e9)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, "none")


@pytest.mark.L0
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("name,value", [("scale_s", 2.0), ("descale_s", 0.5)])
def test_sm90_fp8_rebinds_probability_scales(name, value, output_dtype):
    """Each S scale multiplies O and the pre-scale_o Amax_O by its value and leaves Stats alone."""
    g, vp, ws, bufs, tensors = _run(output_dtype=output_dtype)
    before = {key: bufs[key].clone() for key in ("lse", "amax_o")}
    bufs[name] = torch.full((1,), value, device="cuda", dtype=torch.float32)
    vp[tensors[name]] = bufs[name]
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, "none")
    torch.testing.assert_close(bufs["amax_o"], before["amax_o"] * value, atol=0.0, rtol=0.02)
    assert torch.equal(bufs["lse"], before["lse"])


@pytest.mark.L0
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_sm90_fp8_is_repeatable(d, output_dtype):
    """Two executes over fresh outputs write the same bytes (forward determinism)."""
    g, vp, ws, bufs, tensors = _run(d=d, output_dtype=output_dtype, mask="top_left")
    first = {name: bufs[name].clone() for name in ("o", "lse", "amax_o")}
    for name in first:
        bufs[name] = torch.full_like(bufs[name], float("nan")) if bufs[name].dtype == torch.float32 else torch.zeros_like(bufs[name])
        vp[tensors[name]] = bufs[name]
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for name, value in first.items():
        assert torch.equal(value.view(torch.uint8), bufs[name].view(torch.uint8)), name


@pytest.mark.L0
@pytest.mark.parametrize("d,mask,output_dtype", [(64, "top_left", torch.float16), (256, "none", torch.bfloat16), (256, "bottom_right", torch.float8_e4m3fn)])
def test_sm90_fp8_batch_invariance(d, mask, output_dtype):
    """A sequence's O and Stats bytes are the same planned alone and placed first, last and twice in a larger batch."""
    shape = dict(heads=(8, 2), sq=520, skv=777, d=d, mask=mask, output_dtype=output_dtype)
    g, vp, ws, alone, _ = _run(b=1, **shape)
    want = {name: alone[name][0].contiguous().clone() for name in ("o", "lse")}
    g, vp, ws, bufs, _ = _run(b=5, **shape)
    for slot in (0, 2, 4):
        for name in ("q", "k", "v"):
            bufs[name][slot].copy_(alone[name][0])
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for slot in (0, 2, 4):
        for name, value in want.items():
            assert torch.equal(value.view(torch.uint8), bufs[name][slot].contiguous().view(torch.uint8)), (name, slot)


@pytest.mark.L0
@pytest.mark.parametrize("d,tile_n,output_dtype", [(64, 256, torch.float8_e4m3fn), (256, 64, torch.bfloat16), (256, 128, torch.float8_e4m3fn)])
def test_sm90_fp8_replays_across_ring_refills(d, tile_n, output_dtype):
    """Enough keys to refill the K/V ring many times over: two executes write the same O, Stats and Amax_O bytes."""
    from dataclasses import replace

    g, vp, ws, bufs, tensors = harness._case(arch="sm90", b=2, heads=(4, 2), sq=384, skv=4096 + 77, d=d, output_dtype=output_dtype)
    chosen = select_engine(g, _ROW)
    g.create_execution_plan(chosen.engine_id, replace(chosen.knobs, tile_n=tile_n))
    g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, "none")
    first = {name: bufs[name].clone() for name in ("o", "lse", "amax_o")}
    for name in first:
        bufs[name] = torch.full_like(bufs[name], float("nan")) if bufs[name].dtype == torch.float32 else torch.zeros_like(bufs[name])
        vp[tensors[name]] = bufs[name]
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for name, value in first.items():
        assert torch.equal(value.view(torch.uint8), bufs[name].view(torch.uint8)), name


@pytest.mark.L0
@pytest.mark.parametrize("d,output_dtype", [(64, torch.bfloat16), (128, torch.bfloat16), (256, torch.bfloat16), (256, torch.float8_e4m3fn)])
def test_sm90_fp8_fallback_plan_builds(d, output_dtype):
    """A FALLBACK-only caller gets the row with a KV tile its head pair and O dtype admit, and the plan builds and computes."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import engines, heuristics

    g, vp, ws, bufs, _ = harness._case(arch="sm90", d=d, output_dtype=output_dtype)
    facts = g._facts_for(ga.analyze)
    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    plans = [p for p in heuristics.recommend("FALLBACK", facts, offered) if p.engine_id == offered[_ROW]]
    assert plans, "FALLBACK offers no SM90 FP8 plan"
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _ROW)
    assert engines.mismatch(spec.capabilities, facts, plans[0].knobs) is None
    g.create_execution_plan(plans[0].engine_id, plans[0].knobs)
    g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, "none")


@pytest.mark.L0
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("mask", ["none", "top_left", "bottom_right"])
def test_sm90_fp8_thd_matches_dense(mask, output_dtype):
    """Packed (THD) Q/K/V/O at D128 write the dense run's O bytes, sequence by sequence."""
    shape = dict(b=3, heads=(4, 2), sq=200, skv=333, mask=mask, output_dtype=output_dtype)
    _, _, _, dense, _ = _run(**shape)
    _, _, _, packed, _ = _run(thd=True, **shape)
    got = packed["o"].view(3, 200, 4, 128).transpose(1, 2)
    assert torch.equal(dense["o"].contiguous().view(torch.uint8), got.contiguous().view(torch.uint8))


@pytest.mark.L0
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("mask", ["none", "top_left", "bottom_right"])
def test_sm90_fp8_lengths_match_reference(mask, output_dtype):
    """Dense Q/K/V with per-sequence lengths at D128: each sequence's live rows match the reference on that sequence alone,
    with NaN in the K/V padding past each length."""
    lens_q, lens_kv = [200, 77, 1], [333, 100, 150]
    g, vp, ws, bufs, _ = harness._case(
        arch="sm90", sdpa_kwargs=_CAUSAL[mask], b=3, heads=(4, 2), sq=200, skv=333, output_dtype=output_dtype, seq_lens=(lens_q, lens_kv)
    )
    assert g.get_plan_name_at_index(g._plan_index).startswith(_ROW)
    for i, skv in enumerate(lens_kv):
        for name in ("k", "v"):
            bufs[name][i, :, skv:].view(torch.uint8).fill_(0x7F)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for i, (sq, skv) in enumerate(zip(lens_q, lens_kv)):
        one = {name: bufs[name][i : i + 1, :, : (sq if name in ("q", "o", "lse") else skv)] for name in ("q", "k", "v", "o", "lse")}
        one.update({name: bufs[name] for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o")})
        ref, stats, _ = _reference(one, mask)
        atol = 0.03
        if output_dtype == torch.float8_e4m3fn:
            atol = max(atol, 3.0 * (ref - ref.to(output_dtype).float()).abs().max().item())
        torch.testing.assert_close(one["o"].float(), ref, atol=atol, rtol=0.03)
        torch.testing.assert_close(one["lse"], stats, atol=0.01, rtol=0.01)


@pytest.mark.L0
@pytest.mark.parametrize("page_size", [8, 64, 128, 512])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("mask", ["none", "top_left", "bottom_right"])
def test_sm90_fp8_paged_matches_reference(page_size, output_dtype, mask):
    """Dense Q over D128 paged K/V scattered through a NaN-filled pool: each sequence's rows match the reference on its
    own gathered K/V, including a ragged last page, and a replay writes the same O / Stats / Amax_O bytes."""
    lens_q, lens_kv = [200, 77, 1], [333, 100, 150]
    g, vp, ws, bufs, _ = harness._case(
        arch="sm90", sdpa_kwargs=_CAUSAL[mask], b=3, heads=(4, 2), sq=200, skv=333, output_dtype=output_dtype, seq_lens=(lens_q, lens_kv), page_size=page_size
    )
    assert g.get_plan_name_at_index(g._plan_index).startswith(_ROW)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    first = {name: bufs[name].clone() for name in ("o", "lse", "amax_o")}
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for name, value in first.items():
        assert torch.equal(value.view(torch.uint8), bufs[name].view(torch.uint8)), f"{name} bytes differ on replay"
    for i, (sq, skv) in enumerate(zip(lens_q, lens_kv)):
        one = {name: bufs[name][i : i + 1, :, : (sq if name in ("q", "o", "lse") else skv)] for name in ("q", "k", "v", "o", "lse")}
        one.update({name: bufs[name] for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o")})
        ref, stats, _ = _reference(one, mask)
        atol = 0.03
        if output_dtype == torch.float8_e4m3fn:
            atol = max(atol, 3.0 * (ref - ref.to(output_dtype).float()).abs().max().item())
        torch.testing.assert_close(one["o"].float(), ref, atol=atol, rtol=0.03)
        torch.testing.assert_close(one["lse"], stats, atol=0.01, rtol=0.01)


@pytest.mark.L0
def test_sm90_fp8_paged_declines_a_page_no_tile_fits():
    """A 192-token page neither divides nor is a multiple of the 128- or 256-key tile, so the row has no plan for it."""
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="fit no KV tile"):
        harness._case(arch="sm90", b=2, heads=(4, 2), sq=128, skv=384, page_size=192)


@pytest.mark.L0
@pytest.mark.parametrize("origins", [False, True])
def test_sm90_fp8_thd_workspace_reserves_metadata_before_scales(origins):
    """The THD setup writes its metadata and tensor maps from byte 0, so the unused-amax / identity-scale words start
    after them and the reported workspace covers both regions (compact maps, and the per-port origin form)."""
    from cudnn.api_base import ws_align
    from cudnn.sdpa.fwd.config_sm90 import thd_meta_words

    api = _adapter(b=3, thd=True, tile_m=128)
    assert api.check_support()
    api._thd_origin_specs = (None,) * 5 if origins else None
    meta = thd_meta_words(3, origins) * 4
    quant = api._prepared_quant_offset()
    assert quant >= ws_align(meta), f"quant words at {quant} overlap {meta} metadata bytes"
    assert api.scratch_workspace_bytes() >= quant + 8


@pytest.mark.L0
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_sm90_fp8_thd_stays_inside_its_workspace(output_dtype):
    """A THD graph run on a workspace of exactly get_workspace_size() bytes leaves the bytes after it untouched and
    writes the dense run's O."""
    shape = dict(b=3, heads=(4, 2), sq=200, skv=333, output_dtype=output_dtype)
    _, _, _, dense, _ = _run(**shape)
    g, vp, _, packed, _ = harness._case(arch="sm90", thd=True, **shape)
    size = g.get_workspace_size()
    arena = torch.full((size + 4096,), 0xA5, dtype=torch.uint8, device="cuda")
    g.execute(vp, arena[:size])
    torch.cuda.synchronize()
    assert torch.all(arena[size:] == 0xA5), f"THD plan wrote past its {size}-byte workspace"
    got = packed["o"].view(3, 200, 4, 128).transpose(1, 2)
    assert torch.equal(dense["o"].contiguous().view(torch.uint8), got.contiguous().view(torch.uint8))


@pytest.mark.L0
def test_sm90_fp8_standalone_paged_reads_both_tables():
    """The standalone adapter forwards distinct K and V page tables: V reads its own pages, not K's."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    torch.manual_seed(0)
    b, h, hk, sq, page, blocks, d = 2, 4, 2, 128, 64, 4, 128
    skv = page * blocks
    pool = b * blocks
    q = (torch.randn(b, sq, h, d, device="cuda") * 0.5).to(torch.float8_e4m3fn).transpose(1, 2)
    k = (torch.randn(pool, hk, page, d, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    v = (torch.randn(pool, hk, page, d, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    perm = torch.randperm(pool, device="cuda").to(torch.int32)
    kt = perm.view(b, 1, blocks, 1).contiguous()
    vt = perm.flip(0).view(b, 1, blocks, 1).contiguous()
    o = torch.empty(b, sq, h, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    api = SdpaFwdDslSm90(q, k, v, o, pertensor_fp8=True, tile_m=128, seq_kv_lens_present=True, paged_page_size=page, paged_max_seq_len_kv=skv)
    assert api.check_support()
    api.compile()
    kl = torch.full((b,), skv, dtype=torch.int32, device="cuda")
    ws = torch.empty(max(1, api.scratch_workspace_bytes()), dtype=torch.uint8, device="cuda")
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    scales = {name: one for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o")}
    api.execute(q, k, v, o, seq_kv_lens=kl, block_table=kt, block_table_v=vt, workspace=ws, **scales)
    torch.cuda.synchronize()

    def gather(pool_t, table):
        return pool_t[table.view(b, blocks).long()].transpose(1, 2).reshape(b, hk, skv, d).float().repeat_interleave(h // hk, 1)

    scores = q.float() @ gather(k, kt).transpose(-1, -2) / math.sqrt(d)
    ref = scores.softmax(-1) @ gather(v, vt)
    torch.testing.assert_close(o.float(), ref, atol=0.03, rtol=0.03)


@pytest.mark.L0
@pytest.mark.parametrize("output_dtype,first", [(torch.bfloat16, True), (torch.float8_e4m3fn, False)])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_sm90_fp8_placement(d, output_dtype, first):
    """A half O has no backend plan on SM90, so the row leads it; an FP8 O stays behind the backend."""
    from cudnn.sdpa.fwd import engines, placement
    from cudnn.sdpa import graph_analyzer as ga

    g, _, _, _, _ = harness._case(arch="sm90", output_dtype=output_dtype, d=d)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _ROW)
    verdict = placement.place(spec, g._facts_for(ga.analyze), None)
    assert verdict == (placement.LEAD if first else placement.TRAIL)


def _adapter(d=128, b=2, **kw):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    h, s = 4, 256
    q, k, v = (torch.empty(b, s, h, d, device="cuda", dtype=torch.float8_e4m3fn).transpose(1, 2) for _ in range(3))
    o = torch.empty(b, s, h, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    return SdpaFwdDslSm90(q, k, v, o, pertensor_fp8=True, **kw)


@pytest.mark.L0
@pytest.mark.parametrize("d,kv_tile", [(64, 256), (128, 256), (256, 64)])
def test_sm90_fp8_adapter_admits(d, kv_tile):
    api = _adapter(d=d)
    assert api.check_support()
    assert api._prepared_fp8 and api.params.kv_tile == kv_tile and not api.params.intra_wg_overlap


@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 128, 256])
def test_sm90_fp8_adapter_compiles_on_the_multi_q_body(d):
    """A plain standalone FP8 plan compiles the multi-Q body at every head dim, never a half-only body."""
    api = _adapter(d=d)
    assert api.check_support()
    api.compile()
    assert api.kernel_template == "prefill_d128_f16", api.kernel_template


@pytest.mark.L0
def test_sm90_fp8_adapter_declines_wide_d256_tile_with_half_o():
    with pytest.raises(NotImplementedError, match="D256"):
        _adapter(d=256, tile_n=128).check_support()


@pytest.mark.L0
@pytest.mark.parametrize(
    "kw",
    [
        dict(d=256, seq_q_lens_present=True, seq_kv_lens_present=True),
        dict(has_sink=True),
        dict(d=192),
        dict(is_causal=True, window_size_left=64),
    ],
)
def test_sm90_fp8_adapter_declines_outside_its_class(kw):
    with pytest.raises(NotImplementedError, match="FP8"):
        _adapter(**kw).check_support()


# The FP8 decode body (sdpa_fwd_sm90_decode_fp8): dense Q of at most 128 rows per KV head, dense or paged K/V, split-KV, a
# sliding window on the causal diagonal.
_DECODE = "sdpa_fwd_sm90_decode_fp8"


def _decode_case(split_kv=1, **kw):
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    knobs = SdpaFwdKnobs(tile_m=64, tile_n=128, cga=1, pack_gqa=True, split_kv=split_kv, sched_policy=0)
    g, vp, ws, bufs, tensors = harness._case(arch="sm90", split_kv=split_kv, record=(family.offered_ids()[_DECODE], knobs.to_public()), **kw)
    assert g.selected_engine.name == _DECODE
    return g, vp, ws, bufs, tensors


def _check_sequences(bufs, mask, lens_q, lens_kv, output_dtype, left=None):
    for i, (sq, skv) in enumerate(zip(lens_q, lens_kv)):
        one = {name: bufs[name][i : i + 1, :, : (sq if name in ("q", "o", "lse") else skv)] for name in ("q", "k", "v", "o", "lse")}
        one.update({name: bufs[name] for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o")})
        ref, stats, _ = _reference(one, mask, left)
        atol = 0.03
        if output_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            atol = max(atol, 3.0 * (ref - ref.to(output_dtype).float()).abs().max().item())
        torch.testing.assert_close(one["o"].float(), ref, atol=atol, rtol=0.03)
        torch.testing.assert_close(one["lse"], stats, atol=0.01, rtol=0.01)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "sq,heads,mask,split_kv",
    [
        (1, (32, 8), "none", 1),
        (4, (16, 16), "bottom_right", 1),
        (1, (8, 1), "none", 4),
        (2, (32, 8), "bottom_right", 3),
        (3, (40, 8), "top_left", 2),
        (8, (20, 2), "bottom_right", 1),
        (8, (32, 2), "top_left", 3),
        (6, (24, 2), "bottom_right", 2),
        (4, (64, 8), "bottom_right", 2),
        (6, (64, 8), "top_left", 1),
        (8, (64, 8), "bottom_right", 3),
    ],
)
def test_sm90_fp8_decode_matches_reference(sq, heads, mask, split_kv, dtype, output_dtype):
    """FP8 Q/K/V on the decode body, unsplit and split, MHA, MQA and groups of 4, 5, 8, 10 and 16, multi-token causal
    (top-left leaves the last split empty), and 72, 80 and 128 rows per KV head in two row chunks (at 72, 40-row chunks split
    a token's heads and leave dead rows in the second): O, Stats and Amax_O match the FP32 reference over a KV length off the
    128-key tile."""
    g, vp, ws, bufs, _ = _decode_case(split_kv=split_kv, b=2, sq=sq, skv=1000, heads=heads, dtype=dtype, output_dtype=output_dtype, sdpa_kwargs=_CAUSAL[mask])
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, mask)


def _window(mask, left):
    return {**_CAUSAL[mask], "left_bound": left}


@pytest.mark.L0
@pytest.mark.parametrize(
    "sq,heads,mask,split_kv,left",
    [
        (1, (32, 8), "bottom_right", 1, 300),
        (1, (8, 1), "bottom_right", 4, 1),
        (4, (16, 4), "bottom_right", 3, 129),
        (3, (40, 8), "top_left", 2, 64),
        (8, (20, 2), "bottom_right", 2, 200),
        (6, (24, 2), "bottom_right", 2, 100),
        (4, (64, 8), "bottom_right", 1, 40),
        (8, (64, 8), "bottom_right", 3, 150),
        (8, (32, 2), "bottom_right", 2, 120),
    ],
)
def test_sm90_fp8_decode_window_matches_reference(sq, heads, mask, split_kv, left):
    """A sliding window on the causal diagonal (bottom-right and top-left; one key, a window off the 128-key tile, two row
    chunks, splits of the window's tiles): O, Stats and Amax_O match the FP32 reference."""
    g, vp, ws, bufs, _ = _decode_case(split_kv=split_kv, b=2, sq=sq, skv=1000, heads=heads, output_dtype=torch.float8_e4m3fn, sdpa_kwargs=_window(mask, left))
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, mask, left)


@pytest.mark.L0
@pytest.mark.parametrize("split_kv", [1, 2])
def test_sm90_fp8_decode_window_ignores_pages_left_of_the_window(split_kv):
    """One query over 256 keys in pages of 16 under a 16-key window sees page 15 alone. NaN in the K and V of pages 0-14
    (a serving stack recycles pages that leave the window), pages 8-14 inside the walked 128-key tile, reaches neither O
    nor Stats."""
    left = 16
    g, vp, ws, bufs, _ = _decode_case(
        split_kv=split_kv, b=1, sq=1, skv=256, heads=(8, 1), page_size=16, output_dtype=torch.bfloat16, sdpa_kwargs=_window("bottom_right", left)
    )
    for name in ("k", "v"):
        table = bufs[name + "_table"].view(1, -1)
        for page in range(15):
            bufs[name + "_pool"].view(torch.uint8)[int(table[0, page])] = 0x7F  # NaN in E4M3 and E5M2
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, "bottom_right", left)


@pytest.mark.L0
def test_sm90_fp8_decode_declines_a_window_without_causal():
    with pytest.raises((cudnn.cudnnGraphNotSupportedError, NotImplementedError), match="causal"):
        _decode_case(b=1, sq=1, skv=256, heads=(8, 1), sdpa_kwargs={"left_bound": 64})


@pytest.mark.L0
@pytest.mark.parametrize("page_size,split_kv,left", [(16, 1, None), (64, 3, None), (256, 2, None), (16, 2, 100), (64, 1, 40)])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_sm90_fp8_decode_paged_matches_reference(page_size, split_kv, left, output_dtype):
    """Paged K/V scattered through a NaN-filled pool under per-sequence Q / KV lengths, with and without a sliding window:
    each sequence's live rows match the reference on its own gathered K/V (a ragged last page and padded query rows
    included), and a replay writes the same O / Stats / Amax_O bytes."""
    lens_q, lens_kv = [4, 1, 3], [333, 100, 150]
    g, vp, ws, bufs, _ = _decode_case(
        split_kv=split_kv,
        b=3,
        heads=(16, 4),
        sq=4,
        skv=333,
        output_dtype=output_dtype,
        seq_lens=(lens_q, lens_kv),
        page_size=page_size,
        sdpa_kwargs=_CAUSAL["bottom_right"] if left is None else _window("bottom_right", left),
    )
    g.execute(vp, ws)
    torch.cuda.synchronize()
    first = {name: bufs[name].clone() for name in ("o", "lse", "amax_o")}
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for name, value in first.items():
        assert torch.equal(value.view(torch.uint8), bufs[name].view(torch.uint8)), f"{name} bytes differ on replay"
    _check_sequences(bufs, "bottom_right", lens_q, lens_kv, output_dtype, left)


@pytest.mark.L0
@pytest.mark.parametrize("sq,heads,skv", [(1, (8, 8), 700), (1, (24, 8), 700), (3, (40, 8), 700), (1, (96, 1), 4096)])
def test_sm90_fp8_decode_default_plans_offer_the_body(sq, heads, skv):
    """The default heuristic plans include the decode body for MHA, for groups that do not divide its 64-row N axis (the
    body packs the whole group) and for a group wider than one 64-row chunk, and the plan they lead with matches the
    reference."""
    g, vp, ws, bufs, _ = harness._case(arch="sm90", b=2, sq=sq, skv=skv, heads=heads, sdpa_kwargs=_CAUSAL["bottom_right"])
    assert any(g.get_plan_name_at_index(i).startswith(_DECODE) for i in range(len(g.plans)))
    g.execute(vp, ws)
    torch.cuda.synchronize()
    _check(bufs, "bottom_right")


def _constant_decode(*, q, k, v, split_kv=1, output_dtype=torch.bfloat16, skv=128, sq=1, **scales):
    """A one-head decode graph at attn_scale 1 whose Q / K / V are the given constants (E5M2) and whose device scales
    are 1 unless given; returns the executed buffers."""
    g, vp, ws, bufs, _ = _decode_case(split_kv=split_kv, b=1, sq=sq, skv=skv, heads=(1, 1), dtype=torch.float8_e5m2, output_dtype=output_dtype, attn_scale=1.0)
    for name, value in (("q", q), ("k", k), ("v", v)):
        bufs[name].copy_(torch.full(bufs[name].shape, value, device="cuda").to(torch.float8_e5m2))
    for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o"):
        bufs[name].fill_(scales.get(name, 1.0))
    g.execute(vp, ws)
    torch.cuda.synchronize()
    return bufs


@pytest.mark.L0
def test_sm90_fp8_decode_equal_large_logits_keep_the_p_bias():
    """Q = K = 3072 makes every logit 128 * 3072^2: uniform probabilities give O = Amax_O = 1 exactly (the 2^8 P bias
    is applied to the centered score, not lost in the rounding of a large scaled maximum)."""
    bufs = _constant_decode(q=3072.0, k=3072.0, v=1.0)
    assert torch.equal(bufs["o"].float(), torch.ones_like(bufs["o"].float())), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == 1.0


@pytest.mark.L0
@pytest.mark.parametrize("split_kv", [1, 2])
@pytest.mark.parametrize(
    "output_dtype,v,descale_v,scale_o,want_o,want_amax",
    [
        # Pre-scale O = 131072 passes FP16's range; scale_o brings it to 16384 in E5M2.
        (torch.float8_e5m2, 32768.0, 4.0, 1 / 8, 16384.0, 131072.0),
        # A scaled O of 2^-26 rounds to 0 in FP16; Amax_O is still the pre-scale 1.
        (torch.float16, 1.0, 1.0, 2.0**-26, 0.0, 1.0),
        # Pre-scale O = 2^124: a split's combine weight times its partial must not pass FP32's range.
        (torch.bfloat16, 1.0, 2.0**124, 2.0**-124, 1.0, 2.0**124),
    ],
)
def test_sm90_fp8_decode_split_keeps_the_pre_scale_range(split_kv, output_dtype, v, descale_v, scale_o, want_o, want_amax):
    """Split partials hold O before scale_o at full range: split and unsplit write the exact O and Amax_O."""
    bufs = _constant_decode(q=0.0, k=0.0, v=v, split_kv=split_kv, output_dtype=output_dtype, skv=256, descale_v=descale_v, scale_o=scale_o)
    assert torch.equal(bufs["o"].float(), torch.full_like(bufs["o"].float(), want_o)), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == want_amax


@pytest.mark.L0
@pytest.mark.parametrize("split_kv", [1, 2])
def test_sm90_fp8_decode_underflowing_score_scale(split_kv):
    """Descales of 2^-80 make the runtime score scale underflow to zero in FP32: the visible keys weigh equally and the
    masked tail of the last tile stays at zero, so O = Amax_O = 1."""
    bufs = _constant_decode(q=0.0, k=0.0, v=1.0, split_kv=split_kv, skv=200, descale_q=2.0**-80, descale_k=2.0**-80)
    assert torch.equal(bufs["o"].float(), torch.ones_like(bufs["o"].float())), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == 1.0


@pytest.mark.L0
@pytest.mark.parametrize("split_kv", [1, 2])
@pytest.mark.parametrize("qk,descale_qk", [(4096.0, 1.0), (6144.0, 1024.0)])
def test_sm90_fp8_decode_split_weights_keep_the_key_count_at_large_logits(split_kv, qk, descale_qk):
    """Q = K = 4096 makes every logit 2^31 (and 6144 with descales of 1024 about 2^52); V is 1 on keys 0..127 and -128 on key 128,
    so uniform attention gives O = Amax_O = 0. Split 2 puts 128 keys in one split and 1 in the other: their weights must stay
    128 : 1 although the scaled maximum's FP32 spacing (256, and 2^29) swallows log(128)."""
    g, vp, ws, bufs, _ = _decode_case(split_kv=split_kv, b=1, sq=1, skv=129, heads=(1, 1), dtype=torch.float8_e5m2, output_dtype=torch.bfloat16, attn_scale=1.0)
    for name in ("q", "k"):
        bufs[name].copy_(torch.full(bufs[name].shape, qk, device="cuda").to(torch.float8_e5m2))
    v = torch.ones(bufs["v"].shape, device="cuda")
    v[:, :, 128] = -128.0
    bufs["v"].copy_(v.to(torch.float8_e5m2))
    for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o"):
        bufs[name].fill_(descale_qk if name in ("descale_q", "descale_k") else 1.0)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    assert torch.equal(bufs["o"].float(), torch.zeros_like(bufs["o"].float())), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == 0.0


@pytest.mark.L0
@pytest.mark.parametrize("k", [6144.0, -6144.0])
@pytest.mark.parametrize("split_kv,skv,sq", [(1, 256, 1), (2, 256, 1), (32, 4096, 1), (32, 4096, 3)])
def test_sm90_fp8_decode_split_weights_centre_on_the_heaviest_split(split_kv, skv, sq, k):
    """Q = 6144 and K = +-6144 put every logit near +-2^32, where a split's log-sum carries the scaled maximum's FP32 rounding
    residual (up to the spacing, 512): uncentred weights would overflow or vanish.  V is 1 on even 128-key tiles and 2 on odd
    ones, so uniform attention gives O = 1.5 and Stats = logit + log(skv) to FP32 spacing.  The splits reach the combine's
    lean (2 splits), decode (32, one query row) and serial (32, three rows) forms."""
    g, vp, ws, bufs, _ = _decode_case(
        split_kv=split_kv, b=1, sq=sq, skv=skv, heads=(1, 1), dtype=torch.float8_e5m2, output_dtype=torch.bfloat16, attn_scale=1.0
    )
    bufs["q"].copy_(torch.full(bufs["q"].shape, 6144.0, device="cuda").to(torch.float8_e5m2))
    bufs["k"].copy_(torch.full(bufs["k"].shape, k, device="cuda").to(torch.float8_e5m2))
    v = torch.ones(bufs["v"].shape, device="cuda")
    v[:, :, (torch.arange(skv, device="cuda") // 128) % 2 == 1] = 2.0
    bufs["v"].copy_(v.to(torch.float8_e5m2))
    for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o"):
        bufs[name].fill_(1.0)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    assert torch.equal(bufs["o"].float(), torch.full_like(bufs["o"].float(), 1.5)), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == 1.5
    want = bufs["q"].shape[-1] * 6144.0 * k + math.log(skv)
    spacing = 2.0 ** (math.floor(math.log2(abs(want))) - 23)
    assert (bufs["lse"].double() - want).abs().max().item() <= 2 * spacing, (bufs["lse"].flatten()[:4], want)


@pytest.mark.L0
@pytest.mark.parametrize("split_kv,skv,sq", [(1, 2048, 1), (16, 2048, 1), (32, 4096, 1), (32, 4096, 3)])
def test_sm90_fp8_decode_split_gain_follows_the_fold(split_kv, skv, sq):
    """descale_v = 2^124 with scale_o = 2^-124 over equal splits: O = 1 and Amax_O = 2^124, although 16 gained partials
    would sum to 2^128 before the divide.  The splits reach the combine's lean (16), decode (32, one query row) and
    serial (32, three rows) forms."""
    bufs = _constant_decode(q=0.0, k=0.0, v=1.0, split_kv=split_kv, skv=skv, sq=sq, descale_v=2.0**124, scale_o=2.0**-124)
    assert torch.equal(bufs["o"].float(), torch.ones_like(bufs["o"].float())), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == 2.0**124


@pytest.mark.L0
@pytest.mark.parametrize("split_kv,sq", [(1, 1), (2, 1), (32, 1), (32, 3)])
def test_sm90_fp8_decode_light_split_survives_a_large_gain(split_kv, sq):
    """Logits of -125 ln 2 on the first 4096 of 8192 keys and 0 on the rest, V = 2^-14 on key 0 only, descale_v = 2^124 and
    scale_o = 2^27: O = 1 and Amax_O = 2^-27 as unsplit, although the first split's weight (2^-125) times its partial
    (2^-26 at two splits) underflows FP32 before the gain.  The splits reach the combine's lean (2), decode (32, one
    query row) and serial (32, three rows) forms."""
    g, vp, ws, bufs, _ = _decode_case(
        split_kv=split_kv, b=1, sq=sq, skv=8192, heads=(1, 1), dtype=torch.float8_e5m2, output_dtype=torch.bfloat16, attn_scale=125 * math.log(2)
    )
    q = torch.zeros(bufs["q"].shape, device="cuda")
    q[..., 0] = 1.0
    k = torch.zeros(bufs["k"].shape, device="cuda")
    k[:, :, :4096, 0] = -1.0
    v = torch.zeros(bufs["v"].shape, device="cuda")
    v[:, :, 0] = 2.0**-14
    for name, value in (("q", q), ("k", k), ("v", v)):
        bufs[name].copy_(value.to(torch.float8_e5m2))
    for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o"):
        bufs[name].fill_({"descale_v": 2.0**124, "scale_o": 2.0**27}.get(name, 1.0))
    g.execute(vp, ws)
    torch.cuda.synchronize()
    assert torch.equal(bufs["o"].float(), torch.ones_like(bufs["o"].float())), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == pytest.approx(2.0**-27, rel=1e-3)


@pytest.mark.L0
@pytest.mark.parametrize("split_kv", [1, 2])
def test_sm90_fp8_decode_reciprocal_s_scales_cancel(split_kv):
    """descale_s * scale_s = 1 with descale_v = descale_s = 2^-80: O = 1 and the pre-scale Amax_O is 2^-80, although
    descale_v * descale_s alone underflows FP32."""
    bufs = _constant_decode(q=0.0, k=0.0, v=1.0, split_kv=split_kv, skv=256, descale_v=2.0**-80, descale_s=2.0**-80, scale_s=2.0**80, scale_o=2.0**80)
    assert torch.equal(bufs["o"].float(), torch.ones_like(bufs["o"].float())), bufs["o"].flatten()[:4]
    assert bufs["amax_o"].item() == 2.0**-80


@pytest.mark.L0
def test_sm90_fp8_decode_nan_descale_reaches_o():
    """An unsplit launch propagates a NaN descale_q to O rather than clamping it into uniform weights (a split's NaN
    partials follow the shared combine's contract)."""
    bufs = _constant_decode(q=1.0, k=1.0, v=1.0, skv=200, descale_q=float("nan"))
    assert torch.isnan(bufs["o"].float()).all(), bufs["o"].flatten()[:4]


@pytest.mark.L0
@pytest.mark.parametrize("n_split", [1, 3])
def test_sm90_fp8_decode_tile_range_at_the_int32_capacity(n_split):
    """At the largest paged capacity (2^31 - 64 keys at page 64) the splits' tile ranges are nonnegative and tile
    [0, 2^24) exactly; a split past the tiles is empty."""
    import cutlass
    from cudnn.sdpa.fwd.kernels.sm90.decode_fp8.kernel import kv_tile_range

    kv_len = cutlass.Int32(2**31 - 64)
    ranges = [tuple(int(t) for t in kv_tile_range(kv_len, cutlass.Int32(s), n_split)) for s in range(n_split + 1)]
    assert ranges[0][0] == 0 and ranges[n_split - 1][1] == 2**24, ranges
    assert all(t0 <= t1 and t1 == ranges[s + 1][0] for s, (t0, t1) in enumerate(ranges[:-1])), ranges
    assert ranges[n_split][0] == ranges[n_split][1] == 2**24, ranges


@pytest.mark.L0
@pytest.mark.parametrize("n_split", [1, 3])
@pytest.mark.parametrize("tokens", [(0, 0, 1), (0, 7, 8)], ids=["sq1", "sq8"])
def test_sm90_fp8_decode_window_tile_range_at_the_int32_capacity(n_split, tokens):
    """At the largest paged capacity (2^31 - 64 keys at page 64), a 31-key bottom-right window walks the last tile alone:
    the window end rounds up past Int32 without wrapping, and the splits tile [2^24 - 1, 2^24) between them."""
    import cutlass
    from cudnn.sdpa.fwd.kernels.sm90.decode_fp8.kernel import kv_tile_range, window_tiles

    first_tok, last_tok, q_len = tokens
    kv_len = cutlass.Int32(2**31 - 64)
    lo_key, first, end = (int(t) for t in window_tiles(kv_len, cutlass.Int32(q_len), first_tok, last_tok, 31, False))
    assert lo_key == 2**31 - 64 - q_len - 31 and (first, end) == (2**24 - 1, 2**24), (lo_key, first, end)
    ranges = [tuple(int(t) for t in kv_tile_range(kv_len, cutlass.Int32(s), n_split, first, end)) for s in range(n_split)]
    walked = sorted(t for t0, t1 in ranges for t in range(t0, t1))
    assert walked == [2**24 - 1], ranges


@pytest.mark.L0
@pytest.mark.parametrize("page", [8, 16, 32, 64, 128])
def test_sm90_fp8_decode_tile_mask_at_the_int32_capacity(page):
    """At a paged capacity of 2^31 - page keys, one bottom-right query under a 127-key window keeps exactly 128 keys across
    the tiles it walks: the consumers' mask predicate still cuts the last tile (zero-filled keys past the end stay out of
    the softmax sum), and a causal walk without a window masks a partial last tile too."""
    import cutlass
    from cudnn.sdpa.fwd.kernels.sm90.decode_fp8.kernel import tile_needs_mask, window_tiles

    kv, left = 2**31 - page, 127
    limit, start = kv, kv - 1 - left
    _, first, end = (int(t) for t in window_tiles(cutlass.Int32(kv), cutlass.Int32(1), 0, 0, left, False))
    kept = 0
    for t in range(first, end):
        base = t * 128
        if tile_needs_mask(cutlass.Int32(base), cutlass.Int32(limit), cutlass.Int32(start), True):
            kept += sum(start <= base + i < limit for i in range(128))
        else:
            kept += 128
    assert kept == left + 1, (page, first, end, kept)
    last = (kv - 1) // 128 * 128
    assert bool(tile_needs_mask(cutlass.Int32(last), cutlass.Int32(kv), cutlass.Int32(0), False)) == (kv % 128 != 0)


@pytest.mark.L0
@pytest.mark.parametrize("heads,sq", [((24, 2), 6), ((12, 1), 10), ((36, 4), 13), ((20, 2), 8), ((16, 1), 8), ((8, 1), 1)])
@pytest.mark.parametrize("bottom_right", [True, False])
def test_sm90_fp8_decode_split_prices_the_longest_chunk_walk(heads, sq, bottom_right):
    """Under a window the split model's KV tiles equal the longest walk the kernel's row chunks take (window_tiles), a second
    chunk that starts inside a token's group included; with device KV lengths the declared count bounds every shorter one."""
    import cutlass
    from cudnn.sdpa.fwd import engines, heuristics
    from cudnn.sdpa.fwd.kernels.sm90.decode_fp8 import contract
    from cudnn.sdpa.fwd.kernels.sm90.decode_fp8.kernel import window_tiles
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    caps = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm90_decode_fp8").capabilities
    h_q, h_kv = heads
    g = h_q // h_kv
    chunks, rows = contract.row_chunks(h_q, h_kv, sq)

    def walk(kv_len, left):
        spans = []
        for c in range(chunks):
            last = (min((c + 1) * rows, g * sq) - 1) // g
            _, first, end = window_tiles(cutlass.Int32(kv_len), cutlass.Int32(sq), c * rows // g, last, left, not bottom_right)
            spans.append(max(0, min(int(end), -(-kv_len // 128)) - int(first)))
        return max(spans)

    for skv, left, padded in product((130, 258, 261, 387, 513, 700), (1, 16, 100, 127, 128, 300), (False, True)):
        facts = SdpaGraphFacts(
            b=1, h_q=h_q, h_kv=h_kv, s_q=sq, s_kv=skv, d_qk=128, d_v=128, dtype=cudnn.data_type.FP8_E4M3, device_cc=(9, 0),
            device_sm_count=132, causal=True, bottom_right=bottom_right, window_left=left, padded=padded,
        )  # fmt: skip
        priced = heuristics._split_launch(caps, facts, 64, 128, 1, g).kv_tiles
        if padded and bottom_right:
            assert all(walk(kv, left) <= priced for kv in range(sq, skv + 1)), (skv, left)
        else:
            assert priced == walk(skv, left), (skv, left, priced, walk(skv, left))


@pytest.mark.L0
@pytest.mark.parametrize("entry", [dict(quantized=False), dict(quantized=True, has_amax=True, has_scale_o=True, dtype_o="e4m3", has_sink=True)])
def test_split_combine_takes_the_raw_max_slab_on_the_quantized_sink_free_entry_only(entry):
    """The raw-max Stats slab is read by the quantized sink-free entry, whose launch is always the module's own forms; every
    other entry (the half ones that name the decode-grid, lean-walk or chain-walk forms, and the sink entries) refuses it."""
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine

    with pytest.raises(ValueError, match="lse_planes"):
        split_combine.compile_ptr(**entry, lse_planes=split_combine.RAW_STATS_PLANES)


@pytest.mark.L0
def test_sm90_fp8_decode_declines_too_many_query_rows():
    """Sixteen query heads per KV head over nine tokens are 144 rows, past the body's two 64-row chunks."""
    with pytest.raises((cudnn.cudnnGraphNotSupportedError, NotImplementedError), match="128 query rows"):
        _decode_case(b=1, sq=9, skv=256, heads=(16, 1))


@pytest.mark.L0
def test_sm90_fp8_decode_declines_a_grid_past_65535_head_chunks():
    """32768 MHA heads over 65 tokens are two row chunks per head: 65536 CTAs on grid y, one past CUDA's limit."""
    with pytest.raises((cudnn.cudnnGraphNotSupportedError, NotImplementedError), match="grid y"):
        _decode_case(b=1, sq=65, skv=8, heads=(32768, 32768))


@pytest.mark.L0
@pytest.mark.parametrize(
    "split_kv,output_dtype,heads,sq,left",
    [
        (1, torch.float8_e4m3fn, (32, 8), 2, None),
        (3, torch.bfloat16, (32, 8), 2, None),
        (2, torch.float8_e4m3fn, (20, 2), 8, None),
        (3, torch.float8_e4m3fn, (32, 8), 2, 300),
        (2, torch.float8_e4m3fn, (64, 8), 4, None),
        (3, torch.bfloat16, (64, 8), 8, 200),
    ],
)
def test_sm90_fp8_decode_is_repeatable(split_kv, output_dtype, heads, sq, left):
    """Two executes over fresh outputs write the same O, Stats and Amax_O bytes, split partials, two row chunks and a sliding
    window included."""
    mask = _CAUSAL["bottom_right"] if left is None else _window("bottom_right", left)
    g, vp, ws, bufs, tensors = _decode_case(split_kv=split_kv, b=3, sq=sq, skv=2000, heads=heads, output_dtype=output_dtype, sdpa_kwargs=mask)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    first = {name: bufs[name].clone() for name in ("o", "lse", "amax_o")}
    for name in first:
        bufs[name] = torch.full_like(bufs[name], float("nan")) if bufs[name].dtype == torch.float32 else torch.zeros_like(bufs[name])
        vp[tensors[name]] = bufs[name]
    ws.fill_(0xA5)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for name, value in first.items():
        assert torch.equal(value.view(torch.uint8), bufs[name].view(torch.uint8)), name


@pytest.mark.L0
@pytest.mark.parametrize(
    "split_kv,page_size,heads,sq,left",
    [
        (1, 0, (16, 2), 3, None),
        (4, 32, (16, 2), 3, None),
        (2, 16, (20, 2), 8, None),
        (3, 16, (16, 2), 3, 200),
        (2, 16, (64, 8), 4, None),
        (3, 32, (64, 8), 8, 100),
    ],
)
def test_sm90_fp8_decode_batch_invariance(split_kv, page_size, heads, sq, left):
    """At a fixed split, a sequence's O and Stats bytes are the same planned alone and placed first, middle and last in a
    larger batch (each CTA reads one sequence; the split count is the plan's, not the batch's), in one or two row chunks and
    under a sliding window."""
    mask = _CAUSAL["bottom_right"] if left is None else _window("bottom_right", left)
    shape = dict(heads=heads, sq=sq, skv=1500, output_dtype=torch.float8_e4m3fn, sdpa_kwargs=mask, page_size=page_size)
    g, vp, ws, alone, _ = _decode_case(split_kv=split_kv, b=1, **shape)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    want = {name: alone[name][0].contiguous().clone() for name in ("o", "lse")}
    g, vp, ws, bufs, _ = _decode_case(split_kv=split_kv, b=5, **shape)
    for slot in (0, 2, 4):
        for name in ("q", "k", "v"):
            bufs[name][slot].view(torch.uint8).copy_(alone[name][0].view(torch.uint8))
        if page_size:
            for name in ("k", "v"):
                table = bufs[name + "_table"].view(5, -1)
                for p, page in enumerate(table[slot].tolist()):
                    rows = alone[name][0, :, p * page_size : (p + 1) * page_size].view(torch.uint8)
                    bufs[name + "_pool"].view(torch.uint8)[page, :, : rows.shape[1]] = rows
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for slot in (0, 2, 4):
        for name, value in want.items():
            assert torch.equal(value.view(torch.uint8), bufs[name][slot].contiguous().view(torch.uint8)), (name, slot)


@pytest.mark.L0
@pytest.mark.parametrize("split_kv", [1, 2])
def test_sm90_fp8_decode_warm_refill(split_kv):
    """Thirty-two 128-key tiles per sequence refill the two-slot K, raw V, V^T and P rings many times within each CTA,
    over several waves of CTAs: every warm launch writes the cold launch's bytes."""
    from determinism_utils import snapshot
    from warm_stress import StressCase, assert_warm_stress

    b, h_kv = 64, 8
    g, vp, ws, bufs, _ = _decode_case(split_kv=split_kv, b=b, sq=1, skv=4096, heads=(32, h_kv), output_dtype=torch.float8_e4m3fn)
    outputs = {"o": bufs["o"].transpose(1, 2), "lse": bufs["lse"], "amax": bufs["amax_o"]}

    def launch():
        g.execute(vp, ws)

    launch()
    torch.cuda.synchronize()
    _check(bufs, "none")
    reference = snapshot(outputs)
    assert_warm_stress(
        StressCase(
            f"SM90 FP8 decode split {split_kv}", launch, outputs, thread_blocks=split_kv * h_kv * b, refills_per_launch=32 // split_kv // 2, reference=reference
        ),
        warm=64,
        poisoned=64,
    )
