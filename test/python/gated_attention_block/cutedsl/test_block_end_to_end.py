# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The whole block, one call, against the FP32 oracle.

This is the test the other five files exist to make possible: every stage is
individually correct, so what is under test here is the ASSEMBLY — the workspace
carve, the strided column slices of the fused projection, the stage order, and
in particular that the gate is applied AFTER the SDPA's dead-row substitution.

The oracle tests run in two arms, ``norm`` and ``rope_only``
(``GatedAttentionBlockGeometry.qk_norm``): RoPE-only Q/K takes ``None`` for both
norm weights and writes no rstd, and the two are the SAME assembly with one
kernel traced differently -- so both must pass the same oracle bar.
"""

import os

import pytest
import torch

from cudnn.frost.buffers import cutedsl_requirement_error

requirement_error = cutedsl_requirement_error("Gated attention block tests")
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

pytestmark = pytest.mark.L0


import sys  # noqa: E402

from cudnn.gated_attention_block import DENSE_SERVING_CCS, GatedAttentionBlockFwd, GatedAttentionBlockGeometry, SavedForBackward  # noqa: E402
from cudnn.gated_attention_block.api import _FusedQkvProjection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gated_block_reference import RefGeometry, build_rope_tables, gated_attention_block_reference, make_inputs  # noqa: E402
from gated_block_stream_probe import park_the_default_stream  # noqa: E402

_SM107 = (10, 7)


def _cc():
    return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None


requires_rubin = pytest.mark.skipif(_cc() != _SM107, reason=f"a Rubin (SM107) accept test; found {_cc()}")
# 2026-10-29: the dense bf16 / f16 inference form runs on every part of DENSE_SERVING_CCS (cc 10.7 and cc 10.0); the cells both parts run
# take this marker, the Rubin-only cells (the fused projection fork, the fused gate, the quantized pipelines, training) keep requires_rubin
requires_dense_part = pytest.mark.skipif(
    _cc() not in DENSE_SERVING_CCS, reason=f"an accept test of the dense form on a served part {DENSE_SERVING_CCS}; found {_cc()}"
)
requires_blackwell = pytest.mark.skipif(
    not (_cc() in DENSE_SERVING_CCS and _cc() != _SM107), reason=f"a cc 10.0 (admitted Blackwell-line part) cell; found {_cc()}"
)

_COMMON = dict(d_model=512, h_q=8, h_kv=2, d_head=256, rope_dim=64)
_QK_NORM = pytest.mark.parametrize("qk_norm", [True, False], ids=["norm", "rope_only"])


def _fork_supports_qk_norm() -> bool:
    """True once the GEMM forks carry ``NormRopeFusionParams.qk_norm`` (PR-B slice
    S2). Until then ``qk_norm=False + fuse_norm_rope=True`` is a typed decline;
    the tests below INVERT on that fact rather than skipping, so either landing
    order is green."""
    return _FusedQkvProjection._fork_supports_qk_norm()


def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (a @ b / (a.norm() * b.norm())).item()


def _run_block(geom_kw, batch, seq_len, dtype=torch.bfloat16, seq_lens=None, **blk_kw):
    block_geom = GatedAttentionBlockGeometry(**geom_kw)
    ref_geom = RefGeometry(**geom_kw)
    inp = make_inputs(ref_geom, batch=batch, seq_len=seq_len, dtype=dtype)
    ref = gated_attention_block_reference(**inp, geom=ref_geom, seq_lens=seq_lens)

    out = torch.empty(batch, seq_len, block_geom.d_model, device="cuda", dtype=dtype)
    blk = GatedAttentionBlockFwd(
        inp["h"],
        inp["w_qkvg"],
        inp["w_q_norm"],
        inp["w_k_norm"],
        inp["cos"],
        inp["sin"],
        inp["w_o"],
        out,
        block_geom,
        seq_lens_present=seq_lens is not None,
        **blk_kw,
    )
    blk.check_support()
    blk.compile()
    ws = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
    blk.execute(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, ws, seq_lens=seq_lens)
    torch.cuda.synchronize()
    return out, ref, blk


def test_workspace_layout_is_the_declared_composition():
    """The intermediates are a DECLARATION-time fact (``_plan_workspace``), so the
    carve is asserted against its composition on any device: the in-place default
    reserves PROJ and O only, each padded to the 256 B carve alignment, with the
    sub-engines' scratch appended AFTER them.  ``get_workspace_size()`` is a
    POST-compile query by contract (the scratch it adds exists only once the plans
    do -- ``_Projection.workspace_bytes`` raises before ``compile()``), so that
    half runs where the block compiles (Rubin): the carve must be its prefix, the
    remainder at least what every sub-engine asked for, the whole a multiple of
    the alignment (contract § 10: honest, never exceeded)."""
    from cudnn.gated_attention_block.api import _WS_ALIGN, _align_up, _itemsize

    b, s = 4, 128
    g = GatedAttentionBlockGeometry(**_COMMON)
    inp = make_inputs(RefGeometry(**_COMMON), batch=b, seq_len=s, dtype=torch.bfloat16)
    out = torch.empty(b, s, g.d_model, device="cuda", dtype=torch.bfloat16)
    blk = GatedAttentionBlockFwd(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, g)
    assert blk.inplace_qkv, "the inference default is in-place: PROJ + O only"
    t, e = b * s, _itemsize(torch.bfloat16)
    proj_bytes = _align_up(t * g.n_qkvg * e)
    o_bytes = _align_up(t * g.h_q * g.d_head * e)
    lay = blk._layout()
    assert (lay.proj, lay.o) == (0, proj_bytes), (lay.proj, lay.o, proj_bytes)
    assert lay.q == lay.k == lay.v == -1, "in-place reserves no compact Q/K/V slot"
    assert lay.engine_scratch == lay.total_bytes == proj_bytes + o_bytes
    assert lay.total_bytes % _WS_ALIGN == 0
    if _cc() == _SM107:
        blk.check_support()
        blk.compile()
        ws = blk.get_workspace_size()
        asked = max(blk._proj.workspace_bytes(), blk._out_proj.workspace_bytes(), blk._sdpa.scratch_workspace_bytes(), 1)
        assert ws >= lay.total_bytes + asked, f"workspace {ws} does not cover the carve {lay.total_bytes} plus the engines' scratch {asked}"
        assert (ws - lay.total_bytes) % _WS_ALIGN == 0 and ws % _WS_ALIGN == 0, "the engine region and the total must keep the carve alignment"


@requires_dense_part
@_QK_NORM
@pytest.mark.parametrize("seq_len", [256, 512])
def test_matches_the_fp32_oracle(seq_len, qk_norm):
    out, ref, blk = _run_block({**_COMMON, "qk_norm": qk_norm}, batch=2, seq_len=seq_len)
    assert torch.isfinite(out.float()).all()
    c = _cos(out, ref.out)
    assert c > 0.999, f"block output cos {c}"
    assert blk._norm_rope.want_rstd is False and blk._norm_rope._recipe.apply_norm is qk_norm
    assert (ref.rstd_q is None) is (not qk_norm)


@requires_dense_part
def test_rope_only_passthrough_dims_are_bit_exact_through_the_block():
    """Out-of-place (``inplace_qkv=False``) keeps the pre-RoPE slab AND the compact
    rotated Q/K in the workspace, so the block-level proof of the RoPE-only
    contract is direct: the dims ``[rope_dim, D)`` of compact Q/K equal the slab's
    columns bit for bit (no fp32 op touched them), and the rope band differs."""
    from cudnn.gated_attention_block.api import _cols, _view

    geom_kw = {**_COMMON, "qk_norm": False}
    block_geom = GatedAttentionBlockGeometry(**geom_kw)
    inp = make_inputs(RefGeometry(**geom_kw), batch=1, seq_len=256, dtype=torch.bfloat16)
    assert inp["w_q_norm"] is None and inp["w_k_norm"] is None
    out = torch.empty(1, 256, block_geom.d_model, device="cuda", dtype=torch.bfloat16)
    blk = GatedAttentionBlockFwd(inp["h"], inp["w_qkvg"], None, None, inp["cos"], inp["sin"], inp["w_o"], out, block_geom, inplace_qkv=False)
    blk.check_support()
    blk.compile()
    ws = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
    blk.execute(inp["h"], inp["w_qkvg"], None, None, inp["cos"], inp["sin"], inp["w_o"], out, ws)
    torch.cuda.synchronize()
    g, lay, t, r = block_geom, blk._ws, 256, block_geom.rope_dim
    proj = _view(ws, lay.proj, (t, g.n_qkvg), torch.bfloat16)
    o_q, _, o_k, _ = g.qkvg_offsets
    q_pre, k_pre = _cols(proj, o_q, g.h_q, g.d_head), _cols(proj, o_k, g.h_kv, g.d_head)
    q_c = _view(ws, lay.q, (t, g.h_q, g.d_head), torch.bfloat16)
    k_c = _view(ws, lay.k, (t, g.h_kv, g.d_head), torch.bfloat16)
    assert torch.equal(q_c[..., r:], q_pre[..., r:]) and torch.equal(k_c[..., r:], k_pre[..., r:]), "RoPE-only passthrough dims are not a bit-exact copy"
    assert not torch.equal(q_c[..., :r], q_pre[..., :r]), "the rope band did not rotate"
    assert torch.isfinite(out.float()).all()


@requires_dense_part
def test_non_causal_arm():
    """Mask arms are ``const_expr``-folded: a causal PASS proves nothing here."""
    out, ref, _ = _run_block({**_COMMON, "is_causal": False}, batch=1, seq_len=512)
    assert _cos(out, ref.out) > 0.999


@requires_dense_part
def test_dead_rows_do_not_poison_the_gate():
    """The ordering hazard the whole pipeline is arranged around.

    Batch entry 1 has NO valid KV column, so the SDPA epilogue substitutes
    ``O := 0`` by SELECT. If stage (5) ran before that substitution — or on
    accumulator residue — the sigmoid would multiply a NaN bit pattern and the
    out-projection would smear it across the whole row. Assert the OUTPUT
    directly: a diff against a reference that is itself NaN proves nothing.
    """
    s = 512
    seq_lens = torch.tensor([s, 0], device="cuda", dtype=torch.int32)
    out, ref, _ = _run_block(_COMMON, batch=2, seq_len=s, seq_lens=seq_lens)
    assert torch.isfinite(out.float()).all(), "dead rows leaked a non-finite value into the output"
    assert (out[1] == 0).all(), f"dead batch should project from an all-zero O; max|out| = {out[1].abs().max().item()}"
    assert _cos(out[0], ref.out[0]) > 0.999


@requires_dense_part
def test_a_second_execute_reuses_the_plan_and_agrees():
    """No per-execute compile, no per-execute allocation: the same block object
    run twice must give bit-identical output (Rule 4's cache-hit contract, and a
    cheap cold-cache race probe -- a non-zero delta here is a missing fence)."""
    out1, ref, blk = _run_block(_COMMON, batch=1, seq_len=256)
    out2 = torch.empty_like(out1)
    inp = make_inputs(RefGeometry(**_COMMON), batch=1, seq_len=256, dtype=torch.bfloat16)
    ws = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
    blk.execute(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out2, ws)
    blk.execute(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out1, ws)
    torch.cuda.synchronize()
    torch.testing.assert_close(out1, out2, rtol=0, atol=0)


@requires_dense_part
@pytest.mark.parametrize("how", ["ambient", "explicit"])
def test_a_caller_stream_orders_every_stage(how):
    """Every stage -- the CuTe-DSL kernels AND the two FROST GEMMs -- launches on
    ONE stream, the caller's: ambient (``with torch.cuda.stream(s):``) or explicit
    (``current_stream=``).  The GEMMs take it through ``run_proj_gemm(stream=)``
    (the JIT plan's own ``stream=``; a cached per-(device, stream) cuDNN handle on
    the graph route).  Before that they launched on the DEFAULT stream regardless,
    so under a caller stream the SDPA consumed a slab the projection had not
    written yet -- all-zero output, reproduced on SM107 (Rule 5).  This is the
    inverse of the refusal the v1 block shipped.

    The probe makes the race DETERMINISTIC rather than lucky.  The workspace is
    zero-filled and the default stream is parked behind a long spin, so a stage
    enqueued there runs late: a late PRODUCER leaves its consumers reading zeros,
    and a late CONSUMER (out_proj) reads the zeros the side stream writes over the
    workspace right after the block.  Correct threading gives an output
    BIT-IDENTICAL to the default-stream run (the block is deterministic --
    ``test_a_second_execute_reuses_the_plan_and_agrees``)."""
    import cuda.bindings.driver as cuda_drv

    out_ref, _, blk = _run_block(_COMMON, batch=1, seq_len=256)  # default stream, synchronized
    assert out_ref.abs().max().item() > 0
    inp = make_inputs(RefGeometry(**_COMMON), batch=1, seq_len=256, dtype=torch.bfloat16)
    ws = torch.zeros(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
    out = torch.zeros_like(out_ref)
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    args = (inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, ws)
    park_the_default_stream()
    if how == "ambient":
        with torch.cuda.stream(side):
            blk.execute(*args)
    else:
        blk.execute(*args, current_stream=cuda_drv.CUstream(side.cuda_stream))
    with torch.cuda.stream(side):
        ws.zero_()  # ordered AFTER the block on the side stream; a consumer parked on the default stream would read this instead
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref), (
        f"a stage ran off the caller's stream ({how}): max|diff| = {(out.float() - out_ref.float()).abs().max().item()}, "
        f"zeros = {(out == 0).float().mean().item():.0%}"
    )


def test_run_proj_gemm_refuses_a_handle_bound_to_another_stream():
    """Given BOTH a handle and a stream, they must agree: a handle bound elsewhere
    would run the GEMM off the launch stream the caller ordered everything else on
    -- the race the stream threading closes -- so it is a typed ``ValueError``
    before any route is taken (no graph, no JIT, no launch).  Runs on any device:
    the check needs only a cuDNN handle."""
    import cudnn
    from cudnn.gated_attention_block.kernels.proj_gemm import ProjGemmPlan, run_proj_gemm

    side = torch.cuda.Stream()
    h = cudnn.create_handle()
    cudnn.set_stream(handle=h, stream=side.cuda_stream)
    plan = ProjGemmPlan(graph=None, a=None, b=None, c=None, m=1, k=1, n=1, label="probe")  # never launched: the check precedes every route
    with pytest.raises(ValueError, match="bound to stream"):
        run_proj_gemm(plan, None, None, None, None, h, stream=torch.cuda.default_stream().cuda_stream)


def test_graph_route_handles_are_cached_per_device_and_stream():
    """The graph route's cuDNN handle is created ONCE per (device, stream) and
    stays bound to that stream -- never re-``set_stream``ed, so two streams driving
    a block concurrently never share one; and never created per execute (Rule 1)."""
    import cudnn
    from cudnn.gated_attention_block.kernels.proj_gemm import handle_for_stream

    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    h1 = handle_for_stream(torch.device("cuda"), s1.cuda_stream)
    assert handle_for_stream(torch.device("cuda", torch.cuda.current_device()), s1.cuda_stream) is h1, "same (device, stream) must hit the cache"
    assert cudnn.get_stream(h1) == s1.cuda_stream
    h2 = handle_for_stream(torch.device("cuda"), s2.cuda_stream)
    assert h2 is not h1 and cudnn.get_stream(h2) == s2.cuda_stream
    assert cudnn.get_stream(h1) == s1.cuda_stream, "creating a second handle must not rebind the first"


# ---------------------------------------------------------------------------
# In-place Q/K/V: the workspace win, and the backward guard that bounds it
# ---------------------------------------------------------------------------

_GEOM_KW = dict(d_model=512, h_q=8, h_kv=2, d_head=64, rope_dim=32)


def _make_block(batch=1, seq_len=256, dtype=torch.bfloat16, geom_kw=None, **kw):
    """A declared (not yet compiled) block plus the inputs it was declared for.
    ``geom_kw`` overrides ``_GEOM_KW`` (e.g. ``qk_norm=False`` -> None norm weights)."""
    geom_kw = _GEOM_KW if geom_kw is None else geom_kw
    block_geom = GatedAttentionBlockGeometry(**geom_kw)
    ref_geom = RefGeometry(**geom_kw)
    inp = make_inputs(ref_geom, batch=batch, seq_len=seq_len, dtype=dtype)
    out = torch.empty(batch, seq_len, block_geom.d_model, device="cuda", dtype=dtype)
    blk = GatedAttentionBlockFwd(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, block_geom, **kw)
    return blk, inp, out


# ---------------------------------------------------------------------------
# qk_norm=False (RoPE-only Q/K): the knob and its weight / rstd contract
# ---------------------------------------------------------------------------


def test_qk_norm_is_on_by_default_and_declares_no_rstd_when_off():
    assert GatedAttentionBlockGeometry(**_GEOM_KW).qk_norm is True
    on, _, _ = _make_block(save_for_backward=True)
    off, inp, _ = _make_block(save_for_backward=True, geom_kw={**_GEOM_KW, "qk_norm": False})
    assert inp["w_q_norm"] is None and inp["w_k_norm"] is None
    # Same stage list, same launch count: the norm is folded out of ONE kernel, not a stage removed.
    assert [s.name for s in on._stages] == [s.name for s in off._stages]
    assert on._norm_rope.want_rstd is True and off._norm_rope.want_rstd is False
    assert off._descs["w_q_norm"] is None and off._descs["w_k_norm"] is None
    # SavedForBackward carries None rstd for a RoPE-only forward (positional slots kept).
    z = torch.empty(0)
    assert SavedForBackward(h=z, gate=z, o=z, lse=z, rstd_q=None, rstd_k=None).rstd_q is None


def test_qk_norm_flag_and_weights_must_agree():
    """Both directions, typed, naming ``geometry.qk_norm`` -- at DECLARATION.

    Load-bearing: ``_make_tensor_desc(None)`` returns None silently, so without
    this check a norm-on block declared with None weights would only die in
    ``check_support``'s dtype loop with an untyped AttributeError."""
    geom_on = GatedAttentionBlockGeometry(**_GEOM_KW)
    geom_off = GatedAttentionBlockGeometry(**{**_GEOM_KW, "qk_norm": False})
    inp = make_inputs(RefGeometry(**_GEOM_KW), batch=1, seq_len=256, dtype=torch.bfloat16)
    out = torch.empty(1, 256, geom_on.d_model, device="cuda", dtype=torch.bfloat16)
    w = inp["w_q_norm"]
    decl = lambda geom, wq, wk: GatedAttentionBlockFwd(inp["h"], inp["w_qkvg"], wq, wk, inp["cos"], inp["sin"], inp["w_o"], out, geom)  # noqa: E731
    with pytest.raises(ValueError, match="qk_norm=True") as ei:
        decl(geom_on, None, None)  # norm ON, no weights
    assert "qk_norm=False" in str(ei.value), "the message must name the knob to flip"
    with pytest.raises(ValueError, match="qk_norm=False"):
        decl(geom_off, w, w)  # norm OFF, weights given
    for wq, wk in ((w, None), (None, w)):  # mixed, either geometry
        with pytest.raises(ValueError, match="together"):
            decl(geom_on, wq, wk)
        with pytest.raises(ValueError, match="together"):
            decl(geom_off, wq, wk)
    # The consistent pairs declare fine.
    decl(geom_on, w, w)
    decl(geom_off, None, None)


@pytest.mark.host_only_test
def test_qk_norm_off_with_rope_dim_zero_is_refused_at_the_geometry():
    """No norm and no RoPE would make stage (2)+(3) an identity copy: refuse, do not launch."""
    with pytest.raises(ValueError, match="identity copy"):
        GatedAttentionBlockGeometry(**{**_GEOM_KW, "rope_dim": 0, "qk_norm": False}).validate()
    # qk_norm_eps stays validated regardless of the knob (D10: the fused fork re-checks it after eligibility).
    with pytest.raises(ValueError, match="qk_norm_eps"):
        GatedAttentionBlockGeometry(**{**_GEOM_KW, "qk_norm": False, "qk_norm_eps": 0.0}).validate()


def test_rope_only_with_fuse_norm_rope_is_a_typed_decline_until_the_fork_knows_the_knob():
    """``qk_norm=False + fuse_norm_rope=True`` needs the GEMM forks' RoPE-only
    epilogue (``NormRopeFusionParams.qk_norm``, PR-B slice S2). Before it lands
    the stage declines with a NotImplementedError naming the knob -- never a
    silently norm-ON artifact; once it lands, ``params()`` carries the field."""
    blk, _, _ = _make_block(fuse_norm_rope=True, geom_kw={**_COMMON, "qk_norm": False})
    assert isinstance(blk._proj, _FusedQkvProjection)
    if _fork_supports_qk_norm():
        assert blk._proj.params().qk_norm is False
    else:
        with pytest.raises(NotImplementedError, match="qk_norm"):
            blk._proj.check_support()
        with pytest.raises(NotImplementedError, match="qk_norm"):
            blk._proj.params()
    # The unfused chain never needs the fork: qk_norm=False is served there on any checkout.
    unfused, _, _ = _make_block(geom_kw={**_COMMON, "qk_norm": False})
    assert unfused._norm_rope is not None and unfused._norm_rope.want_rstd is False


@requires_rubin
def test_qk_norm_execute_checks_weights_against_the_geometry_both_ways():
    """The same contract at EXECUTE, on a compiled block, before any launch."""
    for qk_norm in (True, False):
        blk, inp, out = _make_block(geom_kw={**_GEOM_KW, "qk_norm": qk_norm})
        blk.check_support()
        blk.compile()
        ws = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
        w = torch.ones(blk.geom.d_head, device="cuda", dtype=torch.bfloat16)
        wrong = (None, None) if qk_norm else (w, w)
        with pytest.raises(ValueError, match=f"qk_norm={qk_norm}"):
            blk.execute(inp["h"], inp["w_qkvg"], *wrong, inp["cos"], inp["sin"], inp["w_o"], out, ws)
        with pytest.raises(ValueError, match="together"):
            blk.execute(inp["h"], inp["w_qkvg"], w, None, inp["cos"], inp["sin"], inp["w_o"], out, ws)


@pytest.mark.host_only_test
def test_bwd_declaration_contracts_fire_first():
    """The backward's four declaration-time contracts are typed ValueErrors that
    fire BEFORE anything else in ``__init__`` -- pinned in the stub era so a later
    edit could not silently drop them, and INVERTED (never deleted) when the block backward
    made the constructor real: item 4 now asserts that a consistent declaration
    CONSTRUCTS (``test_block_backward.py`` carries the rest of the contract).
    Nothing here touches a GPU: the checks read None-ness and the geometry only,
    so placeholders stand in for every tensor except ``sample_dy``, whose
    ``[B, S, d_model]`` shape the real constructor reads."""
    from cudnn.gated_attention_block import GatedAttentionBlockBwd

    z = torch.empty(0)
    dy = torch.empty(1, 8, _GEOM_KW["d_model"])
    w = torch.ones(_GEOM_KW["d_head"])
    geom_on = GatedAttentionBlockGeometry(**_GEOM_KW)
    geom_off = GatedAttentionBlockGeometry(**{**_GEOM_KW, "qk_norm": False})
    saved = lambda rstd: SavedForBackward(h=z, gate=z, o=z, lse=z, rstd_q=rstd, rstd_k=rstd)  # noqa: E731
    decl = lambda geom, wq, wk, rstd, **kw: GatedAttentionBlockBwd(dy, saved(rstd), z, wq, wk, z, z, z, geom, **kw)  # noqa: E731
    # 1. sample weights agree with geometry.qk_norm, both ways -- the forward's helper, same messages.
    with pytest.raises(ValueError, match="qk_norm=True"):
        decl(geom_on, None, None, z)
    with pytest.raises(ValueError, match="qk_norm=False"):
        decl(geom_off, w, w, None)
    with pytest.raises(ValueError, match="together"):
        decl(geom_on, w, None, z)
    # 2. an explicit need_dw_norms=True under norm-off is a typed decline, never a silent False.
    with pytest.raises(ValueError, match="need_dw_norms=True"):
        decl(geom_off, None, None, None, need_dw_norms=True)
    # 3. the saved rstd must be None under norm-off (the forward wrote none).
    with pytest.raises(ValueError, match="rstd_q / rstd_k must be None"):
        decl(geom_off, None, None, z)
    # 4. consistent calls pass every contract and CONSTRUCT (the stub-era NotImplementedError pin,
    #    inverted); need_dw_norms=None resolves to the knob.
    for geom, wq, rstd, kw, want in (
        (geom_on, w, z, {}, True),
        (geom_on, w, z, {"need_dw_norms": False}, False),
        (geom_off, None, None, {}, False),
    ):
        obj = decl(geom, wq, wq, rstd, **kw)
        assert isinstance(obj, GatedAttentionBlockBwd)
        assert obj.need_dw_norms is want


@pytest.mark.L0
def test_inplace_qkv_is_the_default_for_inference_and_off_for_training():
    """The flag follows `save_for_backward` unless the caller overrides it."""
    assert _make_block(save_for_backward=False)[0].inplace_qkv is True, "inference should default to in-place"
    assert _make_block(save_for_backward=True)[0].inplace_qkv is False, "training must default to out-of-place"


@pytest.mark.L0
def test_inplace_qkv_with_save_for_backward_raises_naming_the_tensor_it_would_destroy():
    """Explicit True + save_for_backward is a REJECT, not a silent downgrade.

    Norming in place overwrites `q_pre`/`k_pre`, which the RMSNorm backward
    needs. The message has to name that, because otherwise the failure surfaces
    much later as a wrong gradient.
    """
    with pytest.raises(ValueError, match="q_pre"):
        _make_block(save_for_backward=True, inplace_qkv=True)


@pytest.mark.L0
def test_inplace_qkv_drops_the_three_compact_buffers_from_the_workspace():
    """The whole point: q_c + k_c + v_c stop existing.

    The layout is a DECLARATION-time fact (``_plan_workspace``), so the byte
    arithmetic runs on every device; ``get_workspace_size()`` is the same
    number plus the engines' scratch and is a POST-compile query by contract,
    so that half runs only where the block can compile (Rubin).
    """
    b, s = 1, 256
    g = GatedAttentionBlockGeometry(**_GEOM_KW)
    want = (b * s * g.h_q * g.d_head + 2 * b * s * g.h_kv * g.d_head) * 2

    on, _, _ = _make_block(batch=b, seq_len=s, inplace_qkv=True)
    off, _, _ = _make_block(batch=b, seq_len=s, inplace_qkv=False)
    lay_on, lay_off = on._layout(), off._layout()
    saved = lay_off.total_bytes - lay_on.total_bytes
    assert saved >= want * 0.99, f"expected ~{want} bytes saved, got {saved}"
    assert lay_on.q == lay_on.k == lay_on.v == -1, "in-place must reserve no compact Q/K/V slot"
    assert min(lay_off.q, lay_off.k, lay_off.v) >= 0
    # The stage is GONE, not merely skipped: one that never runs must not be
    # compiled, and must not report support for a shape it will not serve.
    assert on._compact_v is None and off._compact_v is not None
    assert not any(getattr(st, "name", "") == "compact_v" for st in on._stages)
    if _cc() == _SM107:
        for blk in (on, off):
            blk.check_support()
            blk.compile()
        saved_ws = off.get_workspace_size() - on.get_workspace_size()
        assert saved_ws >= want * 0.99, f"expected ~{want} bytes saved post-compile, got {saved_ws}"


@requires_dense_part
def test_inplace_qkv_matches_out_of_place_bit_for_bit():
    """Same math, one fewer copy: IDENTICAL outputs, not merely close.

    Nothing in the in-place path changes arithmetic. Q and K are normed over
    their own slab columns (row-local, so no lane reads a row another lane
    already wrote), V is never moved, and the SDPA compiles its TMA descriptors
    at the slab's token stride instead of reading a repacked copy.
    """
    torch.manual_seed(0)
    outs = {}
    for flag in (False, True):
        blk, inp, out = _make_block(inplace_qkv=flag)
        blk.check_support()
        blk.compile()
        ws = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
        out.zero_()
        blk.execute(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, ws)
        torch.cuda.synchronize()
        outs[flag] = out.clone()
    assert outs[True].abs().max().item() > 0, "in-place wrote nothing"
    assert torch.equal(outs[True], outs[False]), (outs[True].float() - outs[False].float()).abs().max().item()


# ---------------------------------------------------------------------------
# fuse_norm_rope: stages (2)+(3) inside stage (1)'s epilogue
# ---------------------------------------------------------------------------


@requires_rubin
@_QK_NORM
@pytest.mark.parametrize("seq_len", [256, 1000])  # 1000: tail tile + rows past M in the fused epilogue
def test_fuse_norm_rope_matches_the_fp32_oracle(seq_len, qk_norm):
    """Same block, same oracle, one launch fewer.  Not bit-identical to the
    unfused chain BY DESIGN (the fork norms the fp32 accumulator; the chain
    norms bf16-rounded values), so both are scored against the fp32 reference.
    ``rope_only`` INVERTS while the fork lacks the knob: a typed decline, not a
    silently norm-ON artifact (see ``_fork_supports_qk_norm``)."""
    geom_kw = {**_COMMON, "qk_norm": qk_norm}
    if not qk_norm and not _fork_supports_qk_norm():
        with pytest.raises(NotImplementedError, match="qk_norm"):
            _run_block(geom_kw, batch=2, seq_len=seq_len, fuse_norm_rope=True)
        return
    out_f, ref, blk = _run_block(geom_kw, batch=2, seq_len=seq_len, fuse_norm_rope=True)
    assert blk.fuse_norm_rope and blk._norm_rope is None and len(blk._stages) == 4
    assert torch.isfinite(out_f.float()).all()
    c = _cos(out_f, ref.out)
    assert c > 0.999, f"fused block output cos {c}"
    out_u, _, _ = _run_block(geom_kw, batch=2, seq_len=seq_len, fuse_norm_rope=False)
    assert _cos(out_f, out_u) > 0.999


def test_fuse_norm_rope_requires_the_inplace_layout():
    """No q_pre/k_pre ever exist on the fused path, so training and out-of-place
    are declined at declaration with the reason, not at execute."""
    with pytest.raises(ValueError, match="inplace_qkv=True"):
        _make_block(save_for_backward=True, fuse_norm_rope=True)
    with pytest.raises(ValueError, match="inplace_qkv=True"):
        _make_block(inplace_qkv=False, fuse_norm_rope=True)


def test_fuse_norm_rope_is_off_by_default():
    assert _make_block()[0].fuse_norm_rope is False


# ---------------------------------------------------------------------------
# fuse_gate: stage (5) inside stage (4)'s epilogue (the production SDPA's epilogue_gate)
# ---------------------------------------------------------------------------


@requires_rubin
@_QK_NORM
@pytest.mark.parametrize("seq_len", [256, 1000])  # 1000: tail tile + rows past S
def test_fuse_gate_matches_the_fp32_oracle_causal(seq_len, qk_norm):
    """The block default is CAUSAL and the kernel's mask arms are const_expr-folded,
    so this exercises the arm a dense pass proves nothing about."""
    geom_kw = {**_COMMON, "qk_norm": qk_norm}
    out_f, ref, blk = _run_block(geom_kw, batch=2, seq_len=seq_len, fuse_gate=True)
    assert blk.fuse_gate and blk._gate is None and len(blk._stages) == 4
    assert torch.isfinite(out_f.float()).all()
    c = _cos(out_f, ref.out)
    assert c > 0.999, f"fused-gate block output cos {c}"
    out_u, _, _ = _run_block(geom_kw, batch=2, seq_len=seq_len, fuse_gate=False)
    assert _cos(out_f, out_u) > 0.999


@requires_rubin
def test_fuse_gate_dense_arm():
    out_f, ref, _ = _run_block({**_COMMON, "is_causal": False}, batch=1, seq_len=512, fuse_gate=True)
    assert _cos(out_f, ref.out) > 0.999


@requires_rubin
@pytest.mark.parametrize("seq_len", [256, 1000])
def test_fully_fused_block_matches_the_fp32_oracle(seq_len):
    """Both knobs: proj(+norm+rope) -> sdpa(+gate) -> out_proj, three launches."""
    out_f, ref, blk = _run_block(_COMMON, batch=2, seq_len=seq_len, fuse_gate=True, fuse_norm_rope=True)
    assert blk._gate is None and blk._norm_rope is None and len(blk._stages) == 3
    assert torch.isfinite(out_f.float()).all()
    c = _cos(out_f, ref.out)
    assert c > 0.999, f"fully fused block output cos {c}"


def test_fuse_gate_declines_training_naming_the_tensor_it_destroys():
    with pytest.raises(ValueError, match="pre-gate O"):
        _make_block(save_for_backward=True, fuse_gate=True)


def test_fuse_gate_is_off_by_default():
    assert _make_block()[0].fuse_gate is False


def _run_block_with_lse(geom_kw, batch, seq_len, **blk_kw):
    """Like ``_run_block`` but with ``return_lse=True`` and the LSE bound; returns (out, lse, ref)."""
    block_geom = GatedAttentionBlockGeometry(**geom_kw)
    ref_geom = RefGeometry(**geom_kw)
    inp = make_inputs(ref_geom, batch=batch, seq_len=seq_len, dtype=torch.bfloat16)
    ref = gated_attention_block_reference(**inp, geom=ref_geom)
    out = torch.empty(batch, seq_len, block_geom.d_model, device="cuda", dtype=torch.bfloat16)
    lse = torch.full((batch, block_geom.h_q, seq_len), float("nan"), device="cuda", dtype=torch.float32)
    blk = GatedAttentionBlockFwd(
        inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, block_geom, return_lse=True, **blk_kw
    )
    blk.check_support()
    blk.compile()
    ws = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
    blk.execute(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, ws, lse=lse)
    torch.cuda.synchronize()
    return out, lse, ref


@requires_rubin
def test_fuse_gate_dead_rows_do_not_poison_the_output():
    """The gate epilogue applies the gate AFTER the dead-row select, per element:
    a batch entry with no valid KV column must project from an all-zero O,
    exactly as the unfused pipeline does (``test_dead_rows_do_not_poison_the_gate``)."""
    s = 512
    seq_lens = torch.tensor([s, 0], device="cuda", dtype=torch.int32)
    out, ref, blk = _run_block(_COMMON, batch=2, seq_len=s, seq_lens=seq_lens, fuse_gate=True)
    assert blk.fuse_gate and blk._gate is None
    assert torch.isfinite(out.float()).all(), "dead rows leaked a non-finite value through the fused gate"
    assert (out[1] == 0).all(), f"dead batch should project from an all-zero gated O; max|out| = {out[1].abs().max().item()}"
    assert _cos(out[0], ref.out[0]) > 0.999


@requires_rubin
def test_fuse_gate_with_lse_matches_the_unfused_block():
    """``return_lse=True`` compiles the gated specialization with ``has_lse``; the
    LSE is a softmax statistic the gate cannot touch, and gate-on / gate-off are
    the SAME kernel differing only in the epilogue, so the LSE must be
    BIT-IDENTICAL to the unfused block's -- not merely close."""
    out_f, lse_f, ref = _run_block_with_lse(_COMMON, batch=2, seq_len=512, fuse_gate=True)
    out_u, lse_u, _ = _run_block_with_lse(_COMMON, batch=2, seq_len=512, fuse_gate=False)
    assert torch.isfinite(lse_f).all() and torch.isfinite(lse_u).all()
    assert torch.equal(lse_f, lse_u), (lse_f - lse_u).abs().max().item()
    assert _cos(out_f, ref.out) > 0.999


@requires_rubin
def test_fuse_gate_with_out_of_place_qkv():
    """Compact Q/K/V fakes plus a slab-strided GATE fake in ONE artifact -- the
    only combination where the four declared strides differ."""
    out_f, ref, blk = _run_block(_COMMON, batch=1, seq_len=512, fuse_gate=True, inplace_qkv=False)
    assert not blk.inplace_qkv and blk._compact_v is not None
    assert _cos(out_f, ref.out) > 0.999


def test_fuse_gate_declines_a_head_dim_the_gate_rows_do_not_serve():
    """The adapter would route d_head=64 to the d128 flavor; the gate epilogue is
    wired on the d256 kernels only (the Rubin rows' ``epilogue_gate_d_shapes``),
    so the block must decline BEFORE eligibility passes -- on any device, with
    the head dim AND the knob to flip in the message."""
    blk, _, _ = _make_block(fuse_gate=True)  # _GEOM_KW has d_head=64
    with pytest.raises(NotImplementedError, match="256") as ei:
        blk.check_support()
    assert "fuse_gate" in str(ei.value)


@requires_blackwell
def test_on_cc_10_0_the_dense_form_declines_the_rubin_only_knobs_by_name():
    """On the part itself (cc 10.0, 2026-10-29): the fused projection fork (``fuse_norm_rope=True`` past decode row counts) is the
    sm_107a rendering's typed decline, ``fuse_gate=True`` the SM100 row's (no gate epilogue on the SM100 d256 kernels), training
    (``save_for_backward=True``) the block's part row naming the Rubin SDPA backward -- each at ``check_support``, before any stage
    that would compile; the plain dense inference block passes the part rows (the oracle cells above run it)."""
    fork, _, _ = _make_block(geom_kw=_COMMON, fuse_norm_rope=True)
    assert fork.fuse_norm_rope_effective and fork._norm_rope is None
    with pytest.raises(NotImplementedError, match=rf"rendered for sm_107a \(Rubin\); this device is SM{_cc()[0]}{_cc()[1]}"):
        fork.check_support()
    gated, _, _ = _make_block(geom_kw=_COMMON, fuse_gate=True)
    with pytest.raises(NotImplementedError, match="fuse_gate=True is not served by the f16/bf16 SM100 SDPA engine row") as e:
        gated.check_support()
    assert f"cc {_cc()[0]}.{_cc()[1]}" in str(e.value) and "fuse_gate=False" in str(e.value)
    train, _, _ = _make_block(geom_kw=_COMMON, save_for_backward=True)
    with pytest.raises(NotImplementedError, match=rf"save_for_backward=True on cc {_cc()[0]}\.{_cc()[1]}") as e:
        train.check_support()
    assert "SdpaBwdDslSm107" in str(e.value)
    plain, _, _ = _make_block(geom_kw=_COMMON)
    plain._check_declaration()
    plain._check_part_support()
    assert plain._sdpa._device_row_arch() == "sm100" and plain._sdpa.fuse_gate is False


def _make_gate_block(**kw):
    """A declared (not compiled) d256 block with fuse_gate=True plus its inputs."""
    block_geom = GatedAttentionBlockGeometry(**_COMMON)
    inp = make_inputs(RefGeometry(**_COMMON), batch=1, seq_len=256, dtype=torch.bfloat16)
    out = torch.empty(1, 256, block_geom.d_model, device="cuda", dtype=torch.bfloat16)
    blk = GatedAttentionBlockFwd(
        inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, block_geom, fuse_gate=True, **kw
    )
    return blk, block_geom


def test_fuse_gate_uses_the_production_adapter():
    """``fuse_gate`` is the shipped adapter with a gate descriptor -- no fork, no
    private launch path.  Declaration-time facts, so this runs on every device:
    the stage builds a ``SdpaFwdDslSm100`` (its constructor touches no device)
    whose ``gate_desc`` is the GATE as a column slice of the projection slab
    (BHSD strides ``(S*N, D, N, 1)``), and nothing of the retired fork machinery
    survives on the stage.  On Rubin the compiled record must carry the gate."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    blk, g = _make_gate_block()
    st = blk._sdpa
    assert st.fuse_gate and st.gate_token_stride == g.n_qkvg and st.gate_dtype == torch.bfloat16
    assert [a for a in dir(st) if "fork" in a.lower()] == [], "the retired SDPA fork machinery must not survive on the stage"
    impl = st._build_impl()
    assert isinstance(impl, SdpaFwdDslSm100)
    assert impl.gate_desc is not None and impl.gate_desc.dtype == torch.bfloat16
    assert tuple(impl.gate_desc.shape) == (1, g.h_q, 256, g.d_head)
    assert tuple(impl.gate_desc.stride) == (256 * g.n_qkvg, g.d_head, g.n_qkvg, 1)
    assert impl.has_amax_o is True, "the bf16 path has no amax to fold out; the default is legacy"
    if _cc() == _SM107:
        blk.check_support()
        assert blk._sdpa._impl.template_params().epilogue_gate is True
        assert blk._sdpa._impl.gate_desc is not None


def test_fuse_gate_off_builds_an_ungated_adapter():
    """The gate-off block compiles the ungated specialization: no gate descriptor,
    so the module the adapter loads is byte-identical to the standalone SDPA's."""
    block_geom = GatedAttentionBlockGeometry(**_COMMON)
    inp = make_inputs(RefGeometry(**_COMMON), batch=1, seq_len=256, dtype=torch.bfloat16)
    out = torch.empty(1, 256, block_geom.d_model, device="cuda", dtype=torch.bfloat16)
    blk = GatedAttentionBlockFwd(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, block_geom)
    impl = blk._sdpa._build_impl()
    assert impl.gate_desc is None
    if _cc() == _SM107:
        blk.check_support()
        assert blk._sdpa._impl.template_params().epilogue_gate is False


def test_fuse_gate_execute_contract_is_both_directions():
    """A gate tensor is REQUIRED by a gated stage and REFUSED by an ungated one --
    both typed ValueErrors, checked before anything reaches the adapter."""
    from cudnn.gated_attention_block.api import _Sdpa

    g = GatedAttentionBlockGeometry(**_COMMON)
    t = torch.empty(1, 256, g.h_q, g.d_head, device="cuda", dtype=torch.bfloat16)
    kv = torch.empty(1, 256, g.h_kv, g.d_head, device="cuda", dtype=torch.bfloat16)
    gated = _Sdpa(g, batch=1, seq_len=256, dtype=torch.bfloat16, device=torch.device("cuda"), want_lse=False, fuse_gate=True, gate_dtype=torch.bfloat16)
    plain = _Sdpa(g, batch=1, seq_len=256, dtype=torch.bfloat16, device=torch.device("cuda"), want_lse=False)

    # The pinned contract: execute() validates its OWN arguments before it
    # touches the adapter (so the checks run on any device, pre-compile).
    # Any attribute access on the stand-in fails with that sentence, so a
    # future reorder reads as a contract change, not as a test bug.
    class _NeverReached:
        def __getattr__(self, attr):
            pytest.fail(f"_Sdpa.execute touched the adapter (._impl.{attr}) before validating its own arguments")

    gated._impl = plain._impl = _NeverReached()
    with pytest.raises(ValueError, match="requires the GATE"):
        gated.execute(t, kv, kv, t)
    with pytest.raises(ValueError, match="fuse_gate=True"):
        plain.execute(t, kv, kv, t, gate=t)
    with pytest.raises(ValueError, match="FP8"):
        plain.execute(t, kv, kv, t, descale_q=torch.ones(1, device="cuda"))


# ---------------------------------------------------------------------------
# The Qwen3.8 family end to end: Flash-Next's attention layer at TP 1 / 2 / 4 and
# the two dense siblings, with the weights a HF checkpoint hands over
# ---------------------------------------------------------------------------
#
# All five share d_head 256 and rope_dim 64 and differ in d_model and the head
# counts -- the stage-(1) N-axis map, the GQA ratio (12 / 12 / 6 / 6 / 16) and
# the norm kernel's tiling (a 12- or 16-row TMA tile, or no tile at all at 6 / 1,
# where the LDG kernel serves the geometry).  The CPU side of the contract is
# test_layout_contract.py; these are the Rubin cells behind it.  The weights go
# through ``qkvg_from_hf``: the per-head [q_h | gate_h] split of ``q_proj`` and the
# zero-centered QK-norm weights handed in as ``(1 + w)``, so what runs here is the
# path a HF checkpoint takes, not a layout the oracle happens to share.

_FLASH_NEXT_KW = dict(d_model=2560, h_q=24, h_kv=2, d_head=256, rope_dim=64)  # TP 1
_FLASH_NEXT_TP2_KW = dict(d_model=2560, h_q=12, h_kv=1, d_head=256, rope_dim=64)
_FLASH_NEXT_TP4_KW = dict(d_model=2560, h_q=6, h_kv=1, d_head=256, rope_dim=64)  # no TMA norm tile fits: the LDG kernel
_Q38_27B_KW = dict(d_model=5120, h_q=24, h_kv=4, d_head=256, rope_dim=64)
_Q38_2P4T_KW = dict(d_model=8192, h_q=64, h_kv=4, d_head=256, rope_dim=64)

# (geometry, batch, the norm kernel the stage must resolve to, its fitted tile_rows -- None where no tile fits)
_QWEN38_FAMILY = [
    pytest.param(_FLASH_NEXT_KW, 2, "tma", 12, id="flash_next_tp1_24_2"),
    pytest.param(_FLASH_NEXT_TP2_KW, 2, "tma", 12, id="flash_next_tp2_12_1"),
    pytest.param(_FLASH_NEXT_TP4_KW, 2, "ldg", None, id="flash_next_tp4_6_1"),
    pytest.param(_Q38_27B_KW, 1, "tma", 12, id="q38_27b_24_4"),  # B = 1: the two dense siblings cost the most
    pytest.param(_Q38_2P4T_KW, 1, "tma", 16, id="q38_2p4t_64_4"),
]
# 2051 is the last visible length at which Flash-Next's indexer selection is the identity (floor(n / 4) <= 512 complete
# 4-token blocks), so the dense block IS its sparse layer there; it is also a tail tile (2051 % 128 != 0) in every kernel.
_QWEN38_SEQ_LENS = [512, 2051]


def _make_hf_layer_inputs(ref_geom, batch, seq_len, *, norm_sigma=0.1, seed=0, dtype=torch.bfloat16):
    """Block inputs built the way a HF Qwen checkpoint is loaded.

    The layer's tensors are drawn in the checkpoint's own shapes -- ``q_proj
    [2*H_q*D, d_model]`` with each head's ``[q_h | gate_h]`` rows adjacent, ``k_proj`` /
    ``v_proj [H_kv*D, d_model]``, zero-centered ``q_norm`` / ``k_norm [D]`` (``w ~ N(0, sigma)``
    stored in the activation dtype) -- and handed to ``qkvg_from_hf``, which assembles
    ``W_qkvg`` and the block-form norm weights ``(1 + w)`` rounded once into ``dtype``.
    Returns ``(inp, w_q_norm_fp32, w_k_norm_fp32)``: the block's inputs plus the UNROUNDED
    fp32 ``(1 + w)`` the model itself multiplies by, for the HF-faithful oracle."""
    from cudnn.gated_attention_block import qkvg_from_hf

    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, std=0.02):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32) * std

    d, h_q, h_kv, d_model = ref_geom.d_head, ref_geom.h_q, ref_geom.h_kv, ref_geom.d_model
    q_proj = randn(2 * h_q * d, d_model).to(dtype)
    k_proj = randn(h_kv * d, d_model).to(dtype)
    v_proj = randn(h_kv * d, d_model).to(dtype)
    q_norm = randn(d, std=norm_sigma).to(dtype)
    k_norm = randn(d, std=norm_sigma).to(dtype)
    block_geom = GatedAttentionBlockGeometry(d_model=d_model, h_q=h_q, h_kv=h_kv, d_head=d, rope_dim=ref_geom.rope_dim)
    w_qkvg, w_q_norm, w_k_norm = qkvg_from_hf(q_proj, k_proj, v_proj, q_norm, k_norm, block_geom, act_dtype=dtype)
    assert w_qkvg.shape == (ref_geom.n_qkvg, d_model) and w_q_norm.dtype == w_k_norm.dtype == dtype
    cos, sin = build_rope_tables(seq_len, ref_geom.rope_dim, base=ref_geom.rope_base, batch=batch, device="cuda", dtype=dtype)
    inp = {
        "h": randn(batch, seq_len, d_model, std=1.0).to(dtype),
        "w_qkvg": w_qkvg,
        "w_q_norm": w_q_norm,
        "w_k_norm": w_k_norm,
        "cos": cos,
        "sin": sin,
        "w_o": randn(d_model, h_q * d).to(dtype),
    }
    return inp, 1.0 + q_norm.float(), 1.0 + k_norm.float()


def _run_hf_block(geom_kw, batch, seq_len, **blk_kw):
    """The block on HF-form weights against TWO fp32 oracles: the one fed the SAME
    (rounded) norm weights the block reads, and the HF-faithful one fed the fp32
    ``(1 + w)`` the model multiplies by.  Returns ``(out, blk, ref_same, ref_hf)``."""
    block_geom = GatedAttentionBlockGeometry(**geom_kw)
    ref_geom = RefGeometry(**geom_kw)
    inp, wq32, wk32 = _make_hf_layer_inputs(ref_geom, batch, seq_len)
    ref_same = gated_attention_block_reference(**inp, geom=ref_geom)
    ref_hf = gated_attention_block_reference(**{**inp, "w_q_norm": wq32, "w_k_norm": wk32}, geom=ref_geom)
    out = torch.empty(batch, seq_len, block_geom.d_model, device="cuda", dtype=inp["h"].dtype)
    blk = GatedAttentionBlockFwd(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, block_geom, **blk_kw)
    blk.check_support()
    blk.compile()
    ws = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device="cuda")
    blk.execute(inp["h"], inp["w_qkvg"], inp["w_q_norm"], inp["w_k_norm"], inp["cos"], inp["sin"], inp["w_o"], out, ws)
    torch.cuda.synchronize()
    return out, blk, ref_same, ref_hf


def _check_against_both_oracles(label, out, ref_same, ref_hf):
    """``isfinite`` first (a cosine against NaN proves nothing), then the dense suite's
    budget against BOTH oracles.  The second is the pin behind the loader's documented
    claim that rounding ``(1 + w)`` into the activation dtype stays inside that budget."""
    assert torch.isfinite(out.float()).all(), f"{label}: non-finite output"
    c_same, c_hf = _cos(out, ref_same.out), _cos(out, ref_hf.out)
    print(f"{label}: cos vs the oracle on the block's weights {c_same:.6f}; vs the HF-faithful fp32 (1 + w) oracle {c_hf:.6f}")
    assert c_same > 0.999, f"{label}: block output cos {c_same}"
    assert c_hf > 0.999, f"{label}: block output cos {c_hf} against the HF-faithful oracle"


@requires_dense_part
@pytest.mark.parametrize("seq_len", _QWEN38_SEQ_LENS)
@pytest.mark.parametrize("geom_kw,batch,norm_impl,tile_rows", _QWEN38_FAMILY)
def test_qwen38_family_matches_the_fp32_oracle(geom_kw, batch, norm_impl, tile_rows, seq_len):
    """The unfused bf16 pipeline at each family geometry, and the norm stage on the
    kernel the layout contract predicts for it (the 6 / 1 geometry fits no TMA tile
    and must run the LDG kernel; the others their fitted 12- or 16-row tile)."""
    out, blk, ref_same, ref_hf = _run_hf_block(geom_kw, batch, seq_len)
    _check_against_both_oracles(f"{geom_kw['h_q']}/{geom_kw['h_kv']} d_model={geom_kw['d_model']} B={batch} S={seq_len}", out, ref_same, ref_hf)
    assert blk._norm_rope._impl == norm_impl, f"the norm stage ran {blk._norm_rope._impl!r}, the geometry's kernel is {norm_impl!r}"
    if tile_rows is not None:
        assert blk._norm_rope.resolve_tile_rows() == tile_rows
    assert blk._norm_rope._recipe.apply_norm is True


@requires_rubin
@pytest.mark.parametrize("seq_len", _QWEN38_SEQ_LENS)
def test_qwen38_flash_next_fully_fused_matches_the_fp32_oracle(seq_len):
    """The fully fused inference pipeline at Flash-Next's TP-1 geometry: the fused
    projection fork (norm + RoPE on the fp32 accumulator, one GEMM output tile per
    head at d_head 256) and the SDPA epilogue gate -- three launches."""
    out, blk, ref_same, ref_hf = _run_hf_block(_FLASH_NEXT_KW, 2, seq_len, fuse_norm_rope=True, fuse_gate=True)
    assert blk.fuse_norm_rope and blk.fuse_gate and blk._norm_rope is None and blk._gate is None and len(blk._stages) == 3
    _check_against_both_oracles(f"24/2 fully fused B=2 S={seq_len}", out, ref_same, ref_hf)


# ---------------------------------------------------------------------------
# The Qwen3.5-397B tensor-parallel shards (d_model 4096, d_head 256, rope_dim 64): the query heads divided across the ranks,
# the two KV heads divided at TP 2 and replicated from TP 4 on.  The layout contract (test_layout_contract.py) pins their
# N-axis maps and fitted norm tiles; these are the dense end-to-end cells, one per shard, on HF-form weights.
# ---------------------------------------------------------------------------

_Q35_TP2_KW = dict(d_model=4096, h_q=16, h_kv=1, d_head=256, rope_dim=64)  # TP 2
_Q35_TP4_KW = dict(d_model=4096, h_q=8, h_kv=1, d_head=256, rope_dim=64)  # TP 4: the serving deployment's shard
_Q35_TP8_KW = dict(d_model=4096, h_q=4, h_kv=1, d_head=256, rope_dim=64)  # TP 8

# (geometry, batch, the norm kernel the stage must resolve to, its fitted tile_rows): every shard fits a TMA tile (16 / 8 / 4 rows)
_QWEN35_SHARDS = [
    pytest.param(_Q35_TP2_KW, 1, "tma", 16, id="q35_397b_tp2_16_1"),
    pytest.param(_Q35_TP4_KW, 1, "tma", 8, id="q35_397b_tp4_8_1"),
    pytest.param(_Q35_TP8_KW, 1, "tma", 4, id="q35_397b_tp8_4_1"),
]
_QWEN35_SEQ_LEN = 512  # four KV tiles at the dense prefill tile; the serving forms' cells for the same shards sit in the serving modules


@requires_rubin
@pytest.mark.parametrize("geom_kw,batch,norm_impl,tile_rows", _QWEN35_SHARDS)
def test_qwen35_shards_match_the_fp32_oracle(geom_kw, batch, norm_impl, tile_rows):
    """The unfused bf16 pipeline at each 397B shard (16 / 1, 8 / 1, 4 / 1 over d_model 4096) against BOTH fp32 oracles under the
    dense suite's budget, and the norm stage on the TMA kernel at the fitted tile the layout contract names for it (16 / 8 / 4
    rows -- the 4-row tile is one row per warp, a tiling no other pinned geometry reaches)."""
    out, blk, ref_same, ref_hf = _run_hf_block(geom_kw, batch, _QWEN35_SEQ_LEN)
    _check_against_both_oracles(f"{geom_kw['h_q']}/{geom_kw['h_kv']} d_model={geom_kw['d_model']} B={batch} S={_QWEN35_SEQ_LEN}", out, ref_same, ref_hf)
    assert blk._norm_rope._impl == norm_impl, f"the norm stage ran {blk._norm_rope._impl!r}, the geometry's kernel is {norm_impl!r}"
    assert blk._norm_rope.resolve_tile_rows() == tile_rows
    assert blk._norm_rope._recipe.apply_norm is True
