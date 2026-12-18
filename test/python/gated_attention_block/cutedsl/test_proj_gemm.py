# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stages (1) and (6) — the two dense projections, on the shipped FROST GEMM.

These write no kernel, so what is under test is the WIRING and the block's
claims about it: that the weight is consumed in its checkpoint ``[N, K]``
layout with no repack, that the ``frost_gemm`` plan is actually the one that
ran, and that the result matches a reference.

The engine is an sm100-family template (sm_100..sm_119), so on any other device
these skip — and the skip is deliberate rather than a silent pass: a projection
measured on a backend plan would not be measuring FROST at all.
"""

import dataclasses
import gc
import os
import weakref

import pytest
import torch

from cudnn.frost.buffers import cutedsl_requirement_error

requirement_error = cutedsl_requirement_error("Gated attention block tests")
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

pytestmark = pytest.mark.L0

# The FROST GEMM is opt-in and the flag is read at import; set it before the
# first `import cudnn` in this process. conftest's autouse fixture covers the
# SDPA engines, not this one.

from cudnn.gated_attention_block import GatedAttentionBlockGeometry  # noqa: E402
from cudnn.gated_attention_block.api import _FusedQkvProjection, _out_projection, _qkv_gate_projection  # noqa: E402
from cudnn.gated_attention_block.kernels.proj_gemm import (  # noqa: E402
    FusedProjGemmPlan,
    NormRopeFusionParams,
    build_fused_proj_gemm,
    build_proj_gemm,
    run_fused_proj_gemm,
    run_fused_proj_gemm_fp8,
    run_proj_gemm,
    validate_norm_rope_params,
)


def _frost_gemm_unavailable() -> str | None:
    if not torch.cuda.is_available():
        return "no CUDA device"
    from cudnn.gemm.frost.kernel_registry import PIPELINE_ARCH_RANGES

    cc = torch.cuda.get_device_capability()
    arch = cc[0] * 10 + cc[1]
    spans = PIPELINE_ARCH_RANGES.get("sm100", ())
    if not any(lo <= arch < hi for lo, hi in spans):
        return f"the sm100 GEMM template family does not run on sm_{arch}"
    return None


requires_frost_gemm = pytest.mark.skipif(_frost_gemm_unavailable() is not None, reason=_frost_gemm_unavailable() or "")

GEOM = GatedAttentionBlockGeometry(d_model=4096, h_q=32, h_kv=2, d_head=256, rope_dim=64)


def _run(plan, a, w, out):
    ws = torch.empty(plan.workspace_bytes, dtype=torch.uint8, device="cuda")
    run_proj_gemm(plan, a, w, out, ws)
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Shape algebra — no GPU
# ---------------------------------------------------------------------------


@pytest.mark.host_only_test
def test_the_two_projections_have_the_shapes_the_block_claims():
    """397B full-attention layer: 17408x4096 in, 4096x8192 out."""
    p1 = _qkv_gate_projection(GEOM, batch=1, seq_len=8192, dtype=torch.bfloat16)
    p6 = _out_projection(GEOM, batch=1, seq_len=8192, dtype=torch.bfloat16)
    assert (p1.m, p1.k, p1.n) == (8192, 4096, 17408)
    assert (p6.m, p6.k, p6.n) == (8192, 8192, 4096)
    assert p1.flops() == 2 * 8192 * 17408 * 4096
    assert p1.n == GEOM.n_qkvg and p6.k == GEOM.h_q * GEOM.d_head


@pytest.mark.host_only_test
@pytest.mark.parametrize("dtype", [torch.float32, torch.int8])
def test_declines_unsupported_dtypes(dtype):
    p = _qkv_gate_projection(GEOM, batch=1, seq_len=128, dtype=dtype)
    with pytest.raises(NotImplementedError, match="bf16/f16"):
        p.check_support()


@pytest.mark.host_only_test
def test_missing_frost_plan_raises_rather_than_falling_back():
    """The failure mode this guards is silent: an unpinned graph runs a cuDNN
    backend plan and every number measured off it is of that kernel. The
    message must name WHY -- arch or the opt-in flag -- because the two look
    identical from the call site."""
    from cudnn.gated_attention_block.kernels.proj_gemm import _why_no_frost_plan

    why = _why_no_frost_plan()
    assert "Refusing to fall back" in why
    assert ("sm100 GEMM template family" in why) or ("CUDNN_FRONTEND_ENABLE_FROST_ENGINES" in why) or ("declined this shape" in why)


class _FakeJit:
    """A stand-in for a forced-tile JIT on the ``run_resolved`` route: the two attributes ``_resolved_pack`` keys on (``binding``,
    ``run_resolved``) and a call log; no ``__call__`` and no ``workspace_bytes`` (the route without a split-K workspace)."""

    binding = object()

    def __init__(self):
        self.calls = []

    def run_resolved(self, resolved, stream=None, workspace=None):
        self.calls.append((dict(resolved), stream, workspace))


def _plan_with_fake_jit(label, m=8, k=16, n=32):
    from cudnn.gated_attention_block.kernels.proj_gemm import ProjGemmPlan

    # the graph tensors are the pack's keys: three distinct sentinels per plan, exactly as distinct graph tensor objects would be
    return ProjGemmPlan(graph=None, a=object(), b=object(), c=object(), m=m, k=k, n=n, label=label, jit=_FakeJit())


def _counting_resolver(monkeypatch, bound_ids):
    """Replace the compiler's ``resolve_variant_pack`` (imported lazily inside ``_resolved_pack``) with one that maps each pack
    key through ``bound_ids`` -- ``{id(bound tensor): buffer}``, the shape the real one returns -- and counts its calls."""
    import cudnn.gemm.frost.graph_analyzer as ga

    calls = []

    def fake(vp, binding):
        calls.append(binding)
        return {bound_ids[k]: buf for k, buf in vp.items()}

    monkeypatch.setattr(ga, "resolve_variant_pack", fake)
    return calls


@pytest.mark.host_only_test
def test_pack_resolution_is_taken_once_per_plan_and_dies_with_it(monkeypatch):
    """The forced-tile JIT route resolves the pack's graph-tensor keys to the JIT's bound tensors ONCE per plan (the keys are the
    plan's own graph tensors) and keeps that resolution on the plan: a second plan resolves its own, a key the entry has not seen
    re-resolves exactly once more, and a dropped plan leaves NOTHING behind -- its JIT is collectable, and the module holds no
    table of JITs.  The predecessor kept every JIT ever resolved in a module-level dict keyed by ``id(jit)`` (a strong reference
    so the id stayed valid, never evicted): every dropped block leaked its four forced-tile JITs, bindings and graph tensors."""
    from cudnn.gated_attention_block.kernels import proj_gemm
    from cudnn.gated_attention_block.kernels.proj_gemm import _resolved_pack

    plan, plan2 = _plan_with_fake_jit("p1"), _plan_with_fake_jit("p2")
    bound = {plan.a: 101, plan.b: 202, plan.c: 303, plan2.a: 111, plan2.b: 222, plan2.c: 333}
    calls = _counting_resolver(monkeypatch, bound)
    a, w, out = object(), object(), object()
    vp = {plan.a: a, plan.b: w, plan.c: out}
    assert _resolved_pack(plan, vp) == {101: a, 202: w, 303: out}
    assert len(calls) == 1
    # the same plan again with fresh buffers: the cached keys, no second resolution; the per-call buffers map through
    a2, w2, out2 = object(), object(), object()
    assert _resolved_pack(plan, {plan.a: a2, plan.b: w2, plan.c: out2}) == {101: a2, 202: w2, 303: out2}
    assert _resolved_pack(plan, vp) == {101: a, 202: w, 303: out} and len(calls) == 1
    # the second plan resolves ITS keys once (per plan, not per process), and does not disturb the first plan's entry
    assert _resolved_pack(plan2, {plan2.a: a, plan2.b: w, plan2.c: out}) == {111: a, 222: w, 333: out}
    assert len(calls) == 2 and _resolved_pack(plan, vp) == {101: a, 202: w, 303: out} and len(calls) == 2
    # a key the entry has not seen (an alpha bound later) re-resolves exactly once, then the widened entry serves
    alpha_key, alpha = object(), object()
    bound[alpha_key] = 404
    vp_alpha = {**vp, alpha_key: alpha}
    assert _resolved_pack(plan, vp_alpha) == {101: a, 202: w, 303: out, 404: alpha} and len(calls) == 3
    assert _resolved_pack(plan, vp_alpha) == {101: a, 202: w, 303: out, 404: alpha} and len(calls) == 3
    # a JIT swapped under the plan is re-resolved against the new binding (the entry is keyed on the JIT's identity)
    plan.jit = _FakeJit()
    assert _resolved_pack(plan, vp) == {101: a, 202: w, 303: out} and len(calls) == 4
    # nothing without `run_resolved` is resolved (the plain __call__ route)
    plan2.jit = object()
    assert _resolved_pack(plan2, vp) is None and len(calls) == 4
    # dropping the plans drops their JITs -- plan's current one, and plan2's ORIGINAL one, which since the swap above only its slot
    # holds: no module-level table keeps either (the leak this pins)
    jit_ref, jit2_ref = weakref.ref(plan.jit), weakref.ref(plan2._resolved_keys[0])
    del plan, plan2, vp, vp_alpha
    gc.collect()
    assert jit_ref() is None and jit2_ref() is None, "a dropped plan's JIT is still reachable -- something outside the plan holds it"
    assert not hasattr(proj_gemm, "_RESOLVED_KEYS"), "the module-level JIT table is back"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for the launch-side tensors")
def test_run_proj_gemm_resolves_the_pack_once_per_plan(monkeypatch):
    """The same contract through the driver: ``run_proj_gemm`` on a forced-tile plan resolves once, then every launch hands
    ``run_resolved`` the bound-id-keyed pack over the per-call buffers (the rank-3 views of a / w / out, in that order of ids) and
    the resolved launch stream; a dropped plan's JIT is collectable afterwards."""
    from cudnn.gated_attention_block.kernels.proj_gemm import ProjGemmPlan, run_proj_gemm

    plan = _plan_with_fake_jit("drv")
    calls = _counting_resolver(monkeypatch, {plan.a: 1, plan.b: 2, plan.c: 3})
    a = torch.zeros(8, 16, dtype=torch.bfloat16, device="cuda")
    w = torch.zeros(32, 16, dtype=torch.bfloat16, device="cuda")
    out = torch.zeros(8, 32, dtype=torch.bfloat16, device="cuda")
    ws = torch.empty(1, dtype=torch.uint8, device="cuda")
    for _ in range(3):
        run_proj_gemm(plan, a, w, out, ws)
    assert len(calls) == 1 and len(plan.jit.calls) == 3
    stream = torch.cuda.current_stream(out.device).cuda_stream
    for resolved, s, workspace in plan.jit.calls:
        assert s == stream and workspace is None
        assert {k: v.data_ptr() for k, v in resolved.items()} == {1: a.data_ptr(), 2: w.data_ptr(), 3: out.data_ptr()}
        assert all(v.ndim == 3 for v in resolved.values())
    assert isinstance(plan, ProjGemmPlan) and plan._resolved_keys[0] is plan.jit
    jit_ref = weakref.ref(plan.jit)
    del plan
    gc.collect()
    assert jit_ref() is None


@pytest.mark.host_only_test
def test_pack_resolution_is_by_role_so_one_tensor_may_be_bound_as_a_and_w(monkeypatch):
    """The key resolution names the plan's ROLES -- which bound tensor each graph tensor is -- never the identity of a call's
    buffers: a square projection binds ONE rank-3 tensor as both A and W (``_rank3`` passes rank-3 through unchanged) and the
    resolved pack still carries both roles.  The predecessor resolved the real pack and inverted it over ``id(buffer)``: the alias
    collapsed A and W onto one bound id (``run_resolved``: ``KeyError: 'variant pack is missing a buffer for A operand[0]'``) and
    that two-role mapping was CACHED before the failure, so a distinct-buffer rebind of the same plan failed the same way.  Cold
    cache under the alias, then the rebind; and the resolver is handed the plan's graph tensors, never this call's buffers."""
    import cudnn.gemm.frost.graph_analyzer as ga
    from cudnn.gated_attention_block.kernels.proj_gemm import _resolved_pack

    plan = _plan_with_fake_jit("alias", m=256, k=256, n=256)
    bound = {plan.a: 101, plan.b: 202, plan.c: 303}
    seen = []

    def resolver(vp, binding):
        seen.append((list(vp), list(vp.values())))
        return {bound[k]: buf for k, buf in vp.items()}

    monkeypatch.setattr(ga, "resolve_variant_pack", resolver)
    x, out = object(), object()
    # COLD cache, aliased: the same buffer object under A and under W -> both roles resolved, one resolution
    assert _resolved_pack(plan, {plan.a: x, plan.b: x, plan.c: out}) == {101: x, 202: x, 303: out}
    assert len(seen) == 1
    # the entry taken under the alias serves a distinct-buffer rebind of the SAME plan (the poisoned-cache shape): no re-resolution
    a2, w2, out2 = object(), object(), object()
    assert _resolved_pack(plan, {plan.a: a2, plan.b: w2, plan.c: out2}) == {101: a2, 202: w2, 303: out2}
    assert _resolved_pack(plan, {plan.a: x, plan.b: x, plan.c: out}) == {101: x, 202: x, 303: out}
    assert len(seen) == 1
    # the resolver saw the plan's three graph tensors as the keys, and NONE of the call's buffers among the values
    keys, values = seen[0]
    assert {id(k) for k in keys} == {id(plan.a), id(plan.b), id(plan.c)}
    assert all(v is not x and v is not out for v in values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for the launch-side tensors")
def test_run_proj_gemm_hands_run_resolved_both_roles_of_an_aliased_operand(monkeypatch):
    """The same through the driver: ``run_proj_gemm(plan, x, x, out)`` with a rank-3 ``x`` -- the object ``_rank3`` passes
    through as A and as W -- hands ``run_resolved`` a pack with ALL THREE bound ids, A and W at ``x``'s pointer; the
    distinct-buffer launch that follows on the same plan carries its own three.  One resolution serves both."""
    from cudnn.gated_attention_block.kernels.proj_gemm import run_proj_gemm

    plan = _plan_with_fake_jit("drv-alias", m=256, k=256, n=256)
    calls = _counting_resolver(monkeypatch, {plan.a: 1, plan.b: 2, plan.c: 3})
    x, out, a, w, out2 = (torch.zeros(1, 256, 256, dtype=torch.bfloat16, device="cuda") for _ in range(5))
    ws = torch.empty(1, dtype=torch.uint8, device="cuda")
    run_proj_gemm(plan, x, x, out, ws)  # COLD cache: one object as A and as W
    run_proj_gemm(plan, a, w, out2, ws)  # then distinct buffers on the same plan
    assert len(calls) == 1 and len(plan.jit.calls) == 2
    ptrs = [{k: v.data_ptr() for k, v in resolved.items()} for resolved, _, _ in plan.jit.calls]
    assert ptrs[0] == {1: x.data_ptr(), 2: x.data_ptr(), 3: out.data_ptr()}
    assert ptrs[1] == {1: a.data_ptr(), 2: w.data_ptr(), 3: out2.data_ptr()}


# ---------------------------------------------------------------------------
# Numerics — needs an sm100-family device
# ---------------------------------------------------------------------------


@requires_frost_gemm
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m, k, n", [(256, 256, 256), (1024, 4096, 2176), (512, 2048, 512)])
def test_matches_torch_linear(dtype, m, k, n):
    """The weight goes in as a checkpoint holds it -- ``[N, K]`` row-major, read
    transposed by the graph's declared stride. If this ever needed a repack, the
    block would be paying a hidden copy per execute (Rule 2)."""
    torch.manual_seed(0)
    a = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.1).to(dtype)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.05).to(dtype)
    out = torch.empty(m, n, device="cuda", dtype=dtype)

    plan = build_proj_gemm(m=m, k=k, n=n, dtype=dtype, label="test")
    _run(plan, a, w, out)

    ref = torch.nn.functional.linear(a.float(), w.float())
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"cos {cos}"
    assert torch.isfinite(out.float()).all()


@requires_frost_gemm
def test_rank2_and_rank3_binds_agree():
    """The graph declares rank-3 operands; the block holds rank-2 [M, K]
    matrices. The adapter must bind a VIEW, so both spellings give bit-identical
    output and neither allocates."""
    m, k, n, dtype = 512, 1024, 512, torch.bfloat16
    torch.manual_seed(0)
    a = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.1).to(dtype)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.05).to(dtype)
    plan = build_proj_gemm(m=m, k=k, n=n, dtype=dtype, label="rank")
    o2 = torch.empty(m, n, device="cuda", dtype=dtype)
    o3 = torch.empty(1, m, n, device="cuda", dtype=dtype)
    _run(plan, a, w, o2)
    _run(plan, a.unsqueeze(0), w.unsqueeze(0), o3)
    torch.testing.assert_close(o2, o3[0], rtol=0, atol=0)


@requires_frost_gemm
def test_square_projection_binds_one_tensor_as_a_and_w_then_rebinds_distinct_buffers():
    """``x @ x^T`` on the forced-tile JIT route: a square projection binds the SAME rank-3 read-only tensor as A and as W (the
    object ``_rank3`` passes through for both roles).  Cold cache under the alias -> the result matches torch and is BITWISE the
    launch over a clone of ``x`` as W (same kernel, same bytes, two objects); then a distinct-buffer launch on the SAME plan
    matches torch too -- the key resolution taken under the alias is the plan's, not that call's.  Before the role-keyed
    resolution the aliased launch raised ``KeyError: 'variant pack is missing a buffer for A operand[0]'`` and, the partial
    mapping cached, so did every launch of the plan after it."""
    m = k = n = 256
    dtype = torch.bfloat16
    torch.manual_seed(0)
    x = (torch.randn(1, m, k, device="cuda", dtype=torch.float32) * 0.1).to(dtype)
    plan = build_proj_gemm(m=m, k=k, n=n, dtype=dtype, label="alias")
    assert plan.jit is not None, f"the square 256 projection is the forced-tile JIT route this pins; got route={plan.route!r}"
    out = torch.empty(1, m, n, device="cuda", dtype=dtype)
    _run(plan, x, x, out)  # COLD cache: one object as A and as W
    ref = x[0].float() @ x[0].float().T
    assert torch.isfinite(out.float()).all()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"cos {cos}"
    ctrl = torch.empty_like(out)
    _run(plan, x, x.clone(), ctrl)  # two objects, the same bytes
    torch.testing.assert_close(out, ctrl, rtol=0, atol=0)
    a = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.1).to(dtype)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.05).to(dtype)
    out2 = torch.empty(m, n, device="cuda", dtype=dtype)
    _run(plan, a, w, out2)  # distinct buffers on the plan whose key resolution was taken under the alias
    ref2 = torch.nn.functional.linear(a.float(), w.float())
    assert torch.isfinite(out2.float()).all()
    cos2 = torch.nn.functional.cosine_similarity(out2.float().flatten(), ref2.flatten(), dim=0).item()
    assert cos2 > 0.999, f"cos {cos2}"


@requires_frost_gemm
def test_output_is_not_silently_zero():
    """Guards the >256 KiB tcgen05 SMEM-descriptor hazard specifically.

    On Rubin the tile catalog sizes its pipeline from the OVERSIZED 327 KiB
    carveout, and the GEMM templates carry no ``desc_version`` handling. A
    version-0 descriptor's ``start_address`` is 14 bits, so an MMA-operand
    buffer at or past 262144 wraps to the bottom of SMEM and the accumulator
    comes out EXACTLY ZERO -- no crash, no error, and a cosine check against a
    zero tensor is NaN rather than a clean failure. Assert non-zero explicitly.
    """
    m, k, n = 1024, 4096, 4096
    a = torch.full((m, k), 0.05, device="cuda", dtype=torch.bfloat16)
    w = torch.full((n, k), 0.05, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
    plan = build_proj_gemm(m=m, k=k, n=n, dtype=torch.bfloat16, label="nonzero")
    _run(plan, a, w, out)
    nonzero = (out != 0).float().mean().item()
    assert nonzero > 0.99, f"only {100 * nonzero:.1f}% of the output is non-zero -- suspect the >256 KiB SMEM descriptor version"
    torch.testing.assert_close(out.float().mean().item(), 0.05 * 0.05 * k, rtol=2e-2, atol=0)


@requires_frost_gemm
def test_block_shapes_run_end_to_end():
    """The real 397B geometry at a small M, through the stage objects."""
    m_tokens = 256
    for factory, k_in in ((_qkv_gate_projection, GEOM.d_model), (_out_projection, GEOM.h_q * GEOM.d_head)):
        st = factory(GEOM, batch=1, seq_len=m_tokens, dtype=torch.bfloat16)
        st.check_support()
        st.compile()
        a = (torch.randn(st.m, st.k, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w = (torch.randn(st.n, st.k, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)
        out = torch.empty(st.m, st.n, device="cuda", dtype=torch.bfloat16)
        ws = torch.empty(st.workspace_bytes(), dtype=torch.uint8, device="cuda")
        st.execute(a, w, out, ws)
        torch.cuda.synchronize()
        assert st.k == k_in
        ref = torch.nn.functional.linear(a.float(), w.float())
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        assert cos > 0.999, f"{st.name}: cos {cos}"


# ---------------------------------------------------------------------------
# The FORK: norm+RoPE fused into the epilogue (Rubin bf16 only)
# ---------------------------------------------------------------------------

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gated_block_reference import apply_partial_rope, build_rope_tables, qk_norm_rope_reference  # noqa: E402

_SM107 = (10, 7)
requires_rubin = pytest.mark.skipif(
    not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != _SM107, reason="the fused stage-(1) fork is rendered for sm_107a"
)
# Small geometry: the fusion's constraints are on d_head (== the 256-wide tile)
# and rope_dim (whole subtile pairs), not on head counts, so h_q=4 keeps the
# N=3072 slab cheap while every Q | GATE | K | V arm is still exercised.
_FUSED_GEOM = GatedAttentionBlockGeometry(d_model=1024, h_q=4, h_kv=2, d_head=256, rope_dim=64)


def _fused_stage(geom=_FUSED_GEOM, m=1000, want_rstd=True, dtype=torch.bfloat16):
    return _FusedQkvProjection(geom, batch=1, seq_len=m, dtype=dtype, want_rstd=want_rstd)


@pytest.mark.host_only_test
@pytest.mark.parametrize(
    "bad, match", [(dict(d_head=128, rope_dim=64), "d_head == 256"), (dict(d_head=256, rope_dim=32), "rope_dim"), (dict(d_head=256, rope_dim=256), "rope_dim")]
)
def test_fused_stage_declines_geometry_the_epilogue_cannot_tile(bad, match):
    """The tile constraint is checked BEFORE the device, so the decline reads the
    same on every box and names what it is about -- not a JIT error later."""
    geom = GatedAttentionBlockGeometry(d_model=512, h_q=4, h_kv=2, **bad)
    with pytest.raises(NotImplementedError, match=match):
        _fused_stage(geom).check_support()


@pytest.mark.host_only_test
def test_fused_stage_declines_f16():
    with pytest.raises(NotImplementedError, match="bf16"):
        _fused_stage(dtype=torch.float16).check_support()


@pytest.mark.host_only_test
def test_fusion_params_offsets_follow_the_layout_contract():
    p = NormRopeFusionParams(d_head=256, rope_dim=64, h_q=32, h_kv=2)
    assert p.offsets == _FUSED_GEOM.__class__(d_model=4096, h_q=32, h_kv=2, d_head=256, rope_dim=64).qkvg_offsets
    assert p.n_qkvg == 17408
    validate_norm_rope_params(p)
    with pytest.raises(ValueError, match="norm_source"):
        validate_norm_rope_params(NormRopeFusionParams(norm_source="tma"))


@pytest.mark.host_only_test
def test_qk_norm_knob_is_appended_and_validated():
    """``qk_norm`` (then ``quant_mxfp8``, ``weight_fp4``, and the paged write-through's ``kv_pool_page_size`` /
    ``kv_slot_i64``) are APPENDED with defaults that spell every existing key identically -- a norm-on render's
    template-loader cache key is unchanged.  Under
    ``qk_norm=False`` there is no rstd to emit and no weight load to delete (``const_w`` has
    no meaning; ``const_cs`` == ``const``); ``off`` and the FP8 fork stay legal."""
    assert NormRopeFusionParams() == NormRopeFusionParams(qk_norm=True)
    assert NormRopeFusionParams() == NormRopeFusionParams(qk_norm=True, quant_mxfp8=False)
    names = [f.name for f in dataclasses.fields(NormRopeFusionParams)]
    assert names[-6:] == [
        "quant_fp8",
        "qk_norm",
        "quant_mxfp8",
        "weight_fp4",
        "kv_pool_page_size",
        "kv_slot_i64",
    ], names  # the FROZEN order (PR-B section 1.5; the write-through's two fields appended after weight_fp4)
    with pytest.raises(ValueError, match="want_rstd"):
        validate_norm_rope_params(NormRopeFusionParams(qk_norm=False, want_rstd=True))
    with pytest.raises(ValueError, match="const_w"):
        validate_norm_rope_params(NormRopeFusionParams(qk_norm=False, norm_source="const_w", quant_fp8=True))
    validate_norm_rope_params(NormRopeFusionParams(qk_norm=False, norm_source="const_cs", quant_fp8=True))  # == const under norm-off
    validate_norm_rope_params(NormRopeFusionParams(qk_norm=False, norm_source="off"))  # bf16 control: legal
    validate_norm_rope_params(NormRopeFusionParams(qk_norm=False, quant_fp8=True))
    validate_norm_rope_params(NormRopeFusionParams(qk_norm=False, norm_source="const"))


@pytest.mark.host_only_test
def test_quant_mxfp8_key_loads_the_twin_and_stays_exclusive():
    """The MXFP8 twin (kernels/proj_gemm_norm_rope_mxfp8.py) is selected by ``quant_mxfp8`` and by
    nothing else: its geometry rules hold, the two quant flags are exclusive, and an MXFP8 key
    loads the TWIN's template -- never the bf16 rendering.  Import-time only (no cute compile):
    the launch-level proofs live in test_proj_gemm_mxfp8.py."""
    from cudnn.frost.template_loader import load_template
    from cudnn.gated_attention_block.kernels import proj_gemm as _pg

    with pytest.raises(ValueError, match="at most one"):
        validate_norm_rope_params(NormRopeFusionParams(quant_fp8=True, quant_mxfp8=True))
    with pytest.raises(ValueError, match="want_rstd"):
        validate_norm_rope_params(NormRopeFusionParams(quant_mxfp8=True, want_rstd=True))
    with pytest.raises(ValueError, match="off"):
        validate_norm_rope_params(NormRopeFusionParams(quant_mxfp8=True, norm_source="off"))
    validate_norm_rope_params(NormRopeFusionParams(quant_mxfp8=True))
    validate_norm_rope_params(NormRopeFusionParams(quant_mxfp8=True, qk_norm=False))
    assert os.path.basename(_pg._FUSED_TEMPLATE_MXFP8) == "proj_gemm_norm_rope_mxfp8.py" and os.path.exists(_pg._FUSED_TEMPLATE_MXFP8)
    mod = load_template(_pg._FUSED_TEMPLATE_MXFP8, NormRopeFusionParams(quant_mxfp8=True), tag="proj_gemm_norm_rope_mxfp8_keycheck")
    assert mod.PARAMS.quant_mxfp8 is True and mod.PARAMS.quant_fp8 is False


@pytest.mark.host_only_test
def test_fused_runners_check_the_weights_against_the_artifact_before_launch():
    """Norm weights present iff the params say ``qk_norm`` -- both directions, on the host, before
    the (None) launch handle is touched: a mismatch would otherwise be a tvm-ffi ABI error."""
    m, k, dt = 64, 128, torch.bfloat16
    p_on = NormRopeFusionParams(d_head=256, rope_dim=64, h_q=4, h_kv=2)
    p_off = NormRopeFusionParams(d_head=256, rope_dim=64, h_q=4, h_kv=2, qk_norm=False)
    a, w, out = torch.zeros(m, k, dtype=dt), torch.zeros(p_on.n_qkvg, k, dtype=dt), torch.zeros(m, p_on.n_qkvg, dtype=dt)
    cs = torch.zeros(m, 64, dtype=dt)
    wd = torch.ones(256, dtype=dt)
    plan_on = FusedProjGemmPlan(params=p_on, module=None, launch=None)
    plan_off = FusedProjGemmPlan(params=p_off, module=None, launch=None)
    with pytest.raises(ValueError, match="qk_norm=True"):
        run_fused_proj_gemm(plan_on, a, w, out, None, None, cs, cs, stream=0)
    with pytest.raises(ValueError, match="qk_norm=False"):
        run_fused_proj_gemm(plan_off, a, w, out, wd, wd, cs, cs, stream=0)
    with pytest.raises(ValueError, match="qk_norm=False"):
        run_fused_proj_gemm(plan_off, a, w, out, None, wd, cs, cs, stream=0)  # one of the two: still a mismatch
    # the FP8 runner shares the check (its tables are bf16 regardless of the e4m3 operands)
    if _FP8 is not None:
        p8_off = NormRopeFusionParams(**{**p_off.__dict__, "quant_fp8": True})
        plan8 = FusedProjGemmPlan(params=p8_off, module=None, launch=None, fp8=True)
        a8, w8 = torch.zeros(m, k, dtype=_FP8), torch.zeros(p_on.n_qkvg, k, dtype=_FP8)
        outs = (
            torch.zeros(m, p_on.n_q, dtype=_FP8),
            torch.zeros(m, p_on.n_kv, dtype=_FP8),
            torch.zeros(m, p_on.n_kv, dtype=_FP8),
            torch.zeros(m, p_on.n_gate, dtype=dt),
        )
        with pytest.raises(ValueError, match="qk_norm=False"):
            run_fused_proj_gemm_fp8(plan8, a8, w8, *outs, wd, wd, cs, cs, torch.zeros(4), stream=0)


def _bf16_fork_params(geom=_FUSED_GEOM, **kw) -> NormRopeFusionParams:
    return NormRopeFusionParams(d_head=geom.d_head, rope_dim=geom.rope_dim, h_q=geom.h_q, h_kv=geom.h_kv, eps=geom.qk_norm_eps, **kw)


@requires_rubin
@pytest.mark.parametrize("mode", ["norm", "rope_only", "rope_only_stage"])
@pytest.mark.parametrize("m", [1000, 256])  # 1000: a tail tile (not a multiple of 256) + rows past M
def test_fused_stage_matches_the_fp32_oracle(m, mode):
    """Q/K normed + rotated on the fp32 ACCUMULATOR with one rounding; GATE/V untouched; rstd exact.

    ``rope_only`` (``qk_norm=False``): the Q/K tiles are rotated only -- no pass A, no rsqrt,
    no weight loads, no rstd; the weights are None at the ABI.  Its oracle is the fp32 GEMM +
    partial RoPE with one rounding; its PROVABLE bitwise control is the same params at
    ``norm_source='off'`` (the plain rendered GEMM): the passthrough dims ``[rope_dim, d)`` of
    every Q/K head and every GATE / V cell are the raw accumulator rounded once in both, so
    they must be ``torch.equal`` (NOT vs ``proj32.to(bf16)``: TF32 + another accumulation order).

    ``rope_only`` drives the fork DIRECTLY (``build_fused_proj_gemm`` / ``run_fused_proj_gemm``:
    the bitwise claim is about the kernel); ``rope_only_stage`` drives the SAME artifact through
    the block's stage object on a ``qk_norm=False`` geometry -- ``_FusedQkvProjection.params()``
    spelling ``qk_norm=False``, ``check_support`` admitting it, ``execute`` taking ``None``
    weights -- i.e. the plumbing the block itself uses under ``fuse_norm_rope=True``.
    """
    qk_norm = mode == "norm"
    g = _FUSED_GEOM if qk_norm else dataclasses.replace(_FUSED_GEOM, qk_norm=False)
    torch.manual_seed(0)
    dt = torch.bfloat16
    stream = torch.cuda.current_stream().cuda_stream
    if mode != "rope_only":
        st = _FusedQkvProjection(g, batch=1, seq_len=m, dtype=dt, want_rstd=qk_norm)
        st.check_support()
        st.compile()
        launch = lambda out, rq, rk, wq, wk: st.execute(
            h, w, out, wq, wk, cos, sin, rq if qk_norm else None, rk if qk_norm else None, stream=stream
        )  # noqa: E731
    else:
        plan = build_fused_proj_gemm(_bf16_fork_params(g, qk_norm=False, want_rstd=False))
        launch = lambda out, rq, rk, wq, wk: run_fused_proj_gemm(plan, h, w, out, wq, wk, cos, sin, None, None, stream=stream)  # noqa: E731
    h = (torch.randn(m, g.d_model, device="cuda") * 0.5).to(dt)
    w = (torch.randn(g.n_qkvg, g.d_model, device="cuda") * 0.02).to(dt)
    wq = (1.0 + 0.1 * torch.randn(g.d_head, device="cuda")).to(dt) if qk_norm else None
    wk = (1.0 + 0.1 * torch.randn(g.d_head, device="cuda")).to(dt) if qk_norm else None
    cos, sin = build_rope_tables(m, g.rope_dim, batch=1, device="cuda", dtype=dt)
    out = torch.full((m, g.n_qkvg), 1.5e30, device="cuda", dtype=dt)  # sentinel: a survivor is a never-written cell
    rq = torch.full((m, g.h_q), -1.0, device="cuda")
    rk = torch.full((m, g.h_kv), -1.0, device="cuda")
    launch(out, rq, rk, wq, wk)
    torch.cuda.synchronize()
    assert not (out.float() == 1.5e30).any()

    proj32 = torch.nn.functional.linear(h.float(), w.float())
    ref = proj32.to(dt).clone()
    o_q, o_g, o_k, o_v = g.qkvg_offsets
    refr = {}
    for off, hh, wn in ((o_q, g.h_q, wq), (o_k, g.h_kv, wk)):
        x4 = proj32[:, off : off + hh * g.d_head].view(1, m, hh, g.d_head)
        if qk_norm:
            y, r = qk_norm_rope_reference(x4, wn, cos, sin, g.rope_dim, g.qk_norm_eps)
            refr[off] = r.view(m, hh)
        else:
            y = apply_partial_rope(x4.float(), cos, sin, g.rope_dim).to(dt)
        ref[:, off : off + hh * g.d_head] = y.view(m, hh * g.d_head)
    for off, hh in ((o_q, g.h_q), (o_g, g.h_q), (o_k, g.h_kv), (o_v, g.h_kv)):
        got, exp = out[:, off : off + hh * g.d_head].float(), ref[:, off : off + hh * g.d_head].float()
        cos_sim = torch.nn.functional.cosine_similarity(got.flatten(), exp.flatten(), dim=0).item()
        assert cos_sim > 0.9999, f"block at col {off}: cos {cos_sim}"
        assert torch.isfinite(got).all()
    if qk_norm:
        torch.testing.assert_close(rq, refr[o_q], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(rk, refr[o_k], rtol=1e-4, atol=1e-5)
    # two-launch trick: a first-launch race would show here
    out2 = torch.empty_like(out)
    launch(out2, rq, rk, wq, wk)
    torch.cuda.synchronize()
    torch.testing.assert_close(out2, out, rtol=0, atol=0)
    if not qk_norm:
        # the bitwise control: the plain rendered GEMM (norm_source='off') at the same params
        ctrl = build_fused_proj_gemm(_bf16_fork_params(g, qk_norm=False, want_rstd=False, norm_source="off"))
        out_off = torch.empty_like(out)
        run_fused_proj_gemm(ctrl, h, w, out_off, None, None, cos, sin, None, None, stream=stream)
        torch.cuda.synchronize()
        assert torch.equal(out[:, o_g:o_k], out_off[:, o_g:o_k]), "GATE block differs from the plain GEMM under rope_only"
        assert torch.equal(out[:, o_v:], out_off[:, o_v:]), "V block differs from the plain GEMM under rope_only"
        for off, hh in ((o_q, g.h_q), (o_k, g.h_kv)):
            got4 = out[:, off : off + hh * g.d_head].view(m, hh, g.d_head)
            ctl4 = out_off[:, off : off + hh * g.d_head].view(m, hh, g.d_head)
            assert torch.equal(got4[..., g.rope_dim :], ctl4[..., g.rope_dim :]), f"Q/K passthrough dims at col {off} differ from the plain GEMM"
            assert not torch.equal(got4[..., : g.rope_dim], ctl4[..., : g.rope_dim]), "the rotated dims must NOT equal the un-rotated GEMM"


# ---------------------------------------------------------------------------
# FP8 E4M3 inputs + the per-tensor descale (alpha) epilogue
# ---------------------------------------------------------------------------

_FP8 = getattr(torch, "float8_e4m3fn", None)
_FP8_MAX = 448.0
requires_fp8 = pytest.mark.skipif(_FP8 is None, reason="this torch has no float8_e4m3fn")


def _quant_e4m3(x: torch.Tensor):
    """Per-tensor amax/448 quantization; returns ``(x_fp8, descale)`` like the SDPA FP8 suite's ``_quant``."""
    dq = (x.abs().amax().clamp_min(1e-8) / _FP8_MAX).item()
    return (x / dq).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8), dq


def _fp8_case(m, k, n, alpha_val, *, use_alpha=True, seed=0):
    torch.manual_seed(seed)
    a32 = torch.randn(m, k, device="cuda") * 0.5
    w32 = torch.randn(n, k, device="cuda") * 0.02
    a8, dqa = _quant_e4m3(a32)
    w8, dqw = _quant_e4m3(w32)
    alpha = torch.tensor([alpha_val], dtype=torch.float32, device="cuda")
    plan = build_proj_gemm(m=m, k=k, n=n, dtype=_FP8, label="fp8", alpha=use_alpha)
    out = torch.full((m, n), 1.5e30, device="cuda", dtype=torch.bfloat16)  # sentinel
    ws = torch.empty(plan.workspace_bytes, dtype=torch.uint8, device="cuda")
    run_proj_gemm(plan, a8, w8, out, ws, alpha=alpha if use_alpha else None)
    torch.cuda.synchronize()
    ref32 = torch.nn.functional.linear(a8.float(), w8.float()) * (alpha_val if use_alpha else 1.0)
    return plan, out, ref32


def _assert_bf16_of_fp32(out, ref32, label):
    """The kernel accumulates the SAME fp8 products in fp32 and rounds once to
    bf16, so it must match the fp32 reference to bf16 rounding: one ulp of the
    output's magnitude, plus fp32 reassociation noise."""
    assert not (out.float() == 1.5e30).any(), f"{label}: sentinel survivors"
    assert torch.isfinite(out.float()).all()
    err = (out.float() - ref32).abs()
    scale = ref32.abs().max().item()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref32.flatten(), dim=0).item()
    assert cos > 0.9999, f"{label}: cos {cos}"
    # bf16 has 8 significand bits: 1 ulp at the max magnitude is scale * 2^-8; allow 2 ulps + reassociation.
    assert err.max().item() <= 2.0 * scale * 2.0**-8 + 1e-3 * scale, f"{label}: max|err| {err.max().item():.3e} vs scale {scale:.3e}"


@requires_frost_gemm
@requires_fp8
@pytest.mark.parametrize("m, k, n", [(256, 256, 256), (1000, 4096, 17408), (512, 8192, 4096)])
def test_fp8_matmul_with_alpha_matches_fp32_reference(m, k, n):
    """E4M3 x E4M3 -> fp32 accumulate -> * alpha -> bf16, vs the exact fp32
    reference of the SAME quantized operands. M=1000 is a tail tile; the other
    two are the block's qkv_gate_proj (K=4096, N=17408) and out_proj (K=8192,
    N=4096) geometries."""
    plan, out, ref32 = _fp8_case(m, k, n, 0.37)
    assert plan.has_alpha and plan.dtype == _FP8 and plan.out_dtype == torch.bfloat16
    _assert_bf16_of_fp32(out, ref32, f"fp8 {m}x{k}x{n}")


@requires_frost_gemm
@requires_fp8
def test_fp8_alpha_is_actually_applied():
    """alpha=0.5 must halve the output of alpha=1.0 -- guards a silently-dropped aux binding."""
    _, out_half, _ = _fp8_case(256, 512, 512, 0.5)
    _, out_one, _ = _fp8_case(256, 512, 512, 1.0)
    torch.testing.assert_close(out_half.float(), 0.5 * out_one.float(), rtol=1e-2, atol=1e-3)


@requires_frost_gemm
@requires_fp8
def test_fp8_without_alpha_still_runs():
    plan, out, ref32 = _fp8_case(256, 512, 768, 1.0, use_alpha=False)
    assert not plan.has_alpha
    _assert_bf16_of_fp32(out, ref32, "fp8 no-alpha")
    with pytest.raises(ValueError, match="no alpha"):
        run_proj_gemm(
            plan,
            torch.empty(256, 512, dtype=_FP8, device="cuda"),
            torch.empty(768, 512, dtype=_FP8, device="cuda"),
            out,
            torch.empty(1, dtype=torch.uint8, device="cuda"),
            alpha=torch.ones(1, device="cuda"),
        )


@requires_frost_gemm
@requires_fp8
def test_fp8_alpha_plan_refuses_a_missing_alpha():
    plan = build_proj_gemm(m=256, k=512, n=512, dtype=_FP8, label="fp8", alpha=True)
    a = torch.zeros(256, 512, dtype=_FP8, device="cuda")
    w = torch.zeros(512, 512, dtype=_FP8, device="cuda")
    out = torch.empty(256, 512, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="alpha="):
        run_proj_gemm(plan, a, w, out, torch.empty(1, dtype=torch.uint8, device="cuda"))


@pytest.mark.host_only_test
def test_fp8_needs_k_multiple_of_16():
    if _FP8 is None:
        pytest.skip("no float8_e4m3fn")
    with pytest.raises(ValueError, match="K % 16"):
        build_proj_gemm(m=256, k=200, n=256, dtype=_FP8, label="fp8", pin_frost=False)


@pytest.mark.host_only_test
def test_unsupported_dtype_message_names_fp8():
    with pytest.raises(ValueError, match="fp8-e4m3"):
        build_proj_gemm(m=16, k=16, n=16, dtype=torch.float32, label="x", pin_frost=False)


# ---------------------------------------------------------------------------
# The FP8 FORK: norm+RoPE AND the e4m3 quantization of Q/K/V fused into the FP8
# GEMM epilogue (Rubin).  Oracle = the fp32 chain of the FP8 fusion design
# contract, quantized ONCE with torch's saturating e4m3 cast.
# ---------------------------------------------------------------------------

_E4M3_NAN_BYTE = 0x7F  # e4m3fn NaN; `cvt.rn.satfinite` never produces it, so a surviving byte is a never-written cell


def _e4m3_ulp(x: torch.Tensor) -> torch.Tensor:
    """Spacing of e4m3 at magnitude |x|: 2^(e-3) for normals (|x| >= 2^-6), 2^-9 for subnormals.

    Built from the fp32 exponent bits (exact) -- NOT ``torch.exp2`` / ``torch.log2``,
    which torch JIT-compiles through NVRTC and which fails on cc 10.7
    ("invalid value for --gpu-architecture").
    """
    a = x.float().abs()
    _, e = torch.frexp(a.clamp_min(2.0**-6))  # a = m * 2^e with m in [0.5, 1)  ->  floor(log2 a) = e - 1
    k = e.to(torch.int32) - 1 - 3  # exponent of the ulp for a normal e4m3 (3 mantissa bits)
    ulp_normal = ((k + 127) << 23).to(torch.int32).view(torch.float32)  # exactly 2^k
    return torch.where(a >= 2.0**-6, ulp_normal, torch.full_like(a, 2.0**-9))


def compare_e4m3(got8: torch.Tensor, ref8: torch.Tensor) -> dict:
    """Bit-equal fraction, max |diff| and max |diff| in e4m3 ulps (of the larger magnitude) between two e4m3 tensors."""
    g, r = got8.float(), ref8.float()
    d = (g - r).abs()
    ulps = d / _e4m3_ulp(torch.maximum(g.abs(), r.abs()))
    return dict(
        bit_equal=torch.equal(got8.view(torch.uint8), ref8.view(torch.uint8)),
        bit_equal_frac=(got8.view(torch.uint8) == ref8.view(torch.uint8)).float().mean().item(),
        max_abs_diff=d.max().item(),
        max_ulps=ulps.max().item(),
        n_off=(d > 0).sum().item(),
    )


def fp8_fused_oracle(a8, w8, wq, wk, cos, sin, p: NormRopeFusionParams, alpha: float, scale_q: float, scale_k: float, scale_v: float) -> dict:
    """The design contract's fp32 chain, one rounding per output.

    ``y = alpha * acc`` (exact fp32 products of the SAME e4m3 operands); Q/K:
    ``rsqrt(mean(y^2) + eps)`` (== ``rsqrt(sum(acc^2) * alpha^2 / d + eps)``, the
    form the kernel folds), ``* w``, RoPE, ``e4m3_satfinite(x * scale)``; V:
    ``e4m3_satfinite(y * scale_v)``; GATE: ``y`` in fp32 (the test rounds to bf16).
    ``p.qk_norm=False``: Q/K skip the norm (``rsqrt`` / ``w``) and are rotated only.
    Returns the e4m3 references in the fork's OUTPUT layout -- the COMPACT
    per-tensor ``q8 [m, h_q*d]`` / ``k8 [m, h_kv*d]`` / ``v8 [m, h_kv*d]`` (round 2:
    there is no ``[m, n_qkv]`` slab) -- plus the fp32 chain per class.
    """
    m = a8.shape[-2]
    d, r = p.d_head, p.rope_dim
    o_q, o_g, o_k, o_v = p.offsets
    y = torch.nn.functional.linear(a8.float(), w8.float()) * alpha
    cos3, sin3 = cos.reshape(1, m, r), sin.reshape(1, m, r)
    q4, k4 = y[:, o_q : o_q + p.h_q * d].view(1, m, p.h_q, d), y[:, o_k : o_k + p.h_kv * d].view(1, m, p.h_kv, d)
    if p.qk_norm:
        qn, _ = qk_norm_rope_reference(q4, wq, cos3, sin3, r, p.eps)
        kn, _ = qk_norm_rope_reference(k4, wk, cos3, sin3, r, p.eps)
    else:  # RoPE only: the descaled accumulator rotated, no norm, no weights
        qn, kn = apply_partial_rope(q4, cos3, sin3, r), apply_partial_rope(k4, cos3, sin3, r)
    qn, kn = qn.view(m, p.h_q * d), kn.view(m, p.h_kv * d)
    v32 = y[:, o_v : o_v + p.h_kv * d]
    q8 = (qn * scale_q).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8)
    k8 = (kn * scale_k).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8)
    v8 = (v32 * scale_v).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8)
    assert q8.shape == (m, p.n_q) and k8.shape == v8.shape == (m, p.n_kv)
    return dict(q8=q8, k8=k8, v8=v8, gate32=y[:, o_g : o_g + p.h_q * d], qn32=qn, kn32=kn, v32=v32)


def fp8_fused_inputs(m: int, k: int, p: NormRopeFusionParams, seed: int = 0) -> dict:
    """e4m3 h / W (amax/448 per tensor), bf16 norm weights + RoPE tables, and the scales
    calibrated on the oracle's own fp32 activations (the block's offline-calibration stand-in)."""
    torch.manual_seed(seed)
    dt = torch.bfloat16
    a32 = torch.randn(m, k, device="cuda") * 0.5
    w32 = torch.randn(p.n_qkvg, k, device="cuda") * 0.02
    a8, dqa = _quant_e4m3(a32)
    w8, dqw = _quant_e4m3(w32)
    alpha = dqa * dqw
    # qk_norm=False: no norm weights exist (the runner requires both None)
    wq = (1.0 + 0.1 * torch.randn(p.d_head, device="cuda")).to(dt) if p.qk_norm else None
    wk = (1.0 + 0.1 * torch.randn(p.d_head, device="cuda")).to(dt) if p.qk_norm else None
    cos, sin = build_rope_tables(m, p.rope_dim, batch=1, device="cuda", dtype=dt)
    cos2, sin2 = cos.reshape(m, p.rope_dim).contiguous(), sin.reshape(m, p.rope_dim).contiguous()
    pre = fp8_fused_oracle(a8, w8, wq, wk, cos2, sin2, p, alpha, 1.0, 1.0, 1.0)
    amax_scale = lambda t: float(_FP8_MAX / t.float().abs().amax().clamp_min(1e-8))  # noqa: E731
    # Three DIFFERENT scales (and alpha != 1) so a swapped class / dropped fold is caught, not masked.
    scale_q, scale_k, scale_v = amax_scale(pre["qn32"]), amax_scale(pre["kn32"]) * 0.5, amax_scale(pre["v32"]) * 2.0
    ref = fp8_fused_oracle(a8, w8, wq, wk, cos2, sin2, p, alpha, scale_q, scale_k, scale_v)
    qscal = torch.tensor([alpha, scale_q, scale_k, scale_v], dtype=torch.float32, device="cuda")
    return dict(a8=a8, w8=w8, wq=wq, wk=wk, cos=cos2, sin=sin2, qscal=qscal, alpha=alpha, scales=(scale_q, scale_k, scale_v), ref=ref)


def fp8_fused_sentinels(m: int, p: NormRopeFusionParams):
    """Sentinel-filled outputs in the fork's compact layout: ``(q8, k8, v8, gate16)``.

    e4m3 outputs get the NaN byte (``cvt.rn.satfinite`` never produces it), the
    bf16 gate ``1.5e30``; a survivor after the launch is a never-written cell.
    """

    def _e4m3(width):
        return torch.full((m, width), _E4M3_NAN_BYTE, dtype=torch.uint8, device="cuda").view(_FP8)

    gate16 = torch.full((m, p.n_gate), 1.5e30, dtype=torch.bfloat16, device="cuda")
    return _e4m3(p.n_q), _e4m3(p.n_kv), _e4m3(p.n_kv), gate16


def fp8_fused_sentinel_survivors(q8, k8, v8, gate16) -> dict:
    """Never-written cells per output (all four must be 0 after a launch)."""
    return dict(
        q8=int((q8.view(torch.uint8) == _E4M3_NAN_BYTE).sum().item()),
        k8=int((k8.view(torch.uint8) == _E4M3_NAN_BYTE).sum().item()),
        v8=int((v8.view(torch.uint8) == _E4M3_NAN_BYTE).sum().item()),
        gate16=int((gate16.float() == 1.5e30).sum().item()),
    )


def _fused_fp8_params(geom=_FUSED_GEOM, **kw) -> NormRopeFusionParams:
    return NormRopeFusionParams(d_head=geom.d_head, rope_dim=geom.rope_dim, h_q=geom.h_q, h_kv=geom.h_kv, eps=geom.qk_norm_eps, quant_fp8=True, **kw)


@pytest.mark.host_only_test
def test_fp8_fusion_params_are_inference_only_and_keep_the_bf16_keys():
    """``quant_fp8`` is the LAST field with a False default, so every bf16 params key
    (the template-loader cache key) is unchanged; under FP8 there is no rstd and no
    ``off`` arm, and the slab widths follow the layout contract."""
    assert NormRopeFusionParams() == NormRopeFusionParams(quant_fp8=False)
    p = NormRopeFusionParams(d_head=256, rope_dim=64, h_q=32, h_kv=2, quant_fp8=True)
    validate_norm_rope_params(p)
    assert (p.n_gate, p.n_qkv, p.n_qkvg) == (8192, 9216, 17408)
    assert (p.n_q, p.n_kv) == (8192, 512)  # the compact q8 / k8 / v8 widths (round 2: no slab)
    with pytest.raises(ValueError, match="want_rstd"):
        validate_norm_rope_params(NormRopeFusionParams(quant_fp8=True, want_rstd=True))
    with pytest.raises(ValueError, match="off"):
        validate_norm_rope_params(NormRopeFusionParams(quant_fp8=True, norm_source="off"))
    validate_norm_rope_params(NormRopeFusionParams(want_rstd=True, norm_source="off"))  # bf16: both still legal


@pytest.mark.host_only_test
def test_fused_runners_refuse_the_other_fork_before_touching_a_tensor():
    """The bf16 and FP8 plans have different ABIs; each runner refuses the other's plan
    on the ``fp8`` flag alone (Rule 1: no silent misbind)."""
    p8 = _fused_fp8_params()
    fake8 = FusedProjGemmPlan(params=p8, module=None, launch=None, fp8=True)
    fake16 = FusedProjGemmPlan(params=NormRopeFusionParams(**{**p8.__dict__, "quant_fp8": False}), module=None, launch=None)
    with pytest.raises(ValueError, match="run_fused_proj_gemm_fp8"):
        run_fused_proj_gemm(fake8, None, None, None, None, None, None, None, stream=0)
    with pytest.raises(ValueError, match="bf16 fork"):
        run_fused_proj_gemm_fp8(fake16, None, None, None, None, None, None, None, None, None, None, None, stream=0)


@requires_rubin
@requires_fp8
@pytest.mark.parametrize("qk_norm", [True, False], ids=["norm", "rope_only"])
@pytest.mark.parametrize("m", [1000, 256])  # 1000: a tail tile (not a multiple of 256) + rows past M, clipped by TMA on all FOUR outputs
def test_fused_fp8_stage_matches_the_e4m3_oracle(m, qk_norm):
    """Q/K normed + rotated on the fp32 accumulator and quantized ONCE; V descaled +
    quantized; GATE bf16(alpha * acc) -- each against the contract's fp32 chain,
    each landing in its OWN compact tensor (q8 / k8 / v8 / gate16, round 2).

    Q/K/V are compared as e4m3 to the oracle's e4m3: the vast majority of cells
    bit-equal, the rest within ONE e4m3 ulp (fp32 reassociation flips midpoints).
    The NaN-byte sentinel proves every cell of all four outputs was written --
    which is also the check that each descriptor's own-width OOB clip is right.

    ``rope_only`` (``qk_norm=False``): the Q/K per-row multiplier is ``alpha * scale``
    (the V arm's form), no pass A / rsqrt / weight loads; the weights are None.
    """
    g = _FUSED_GEOM
    p = _fused_fp8_params(g, qk_norm=qk_norm)
    plan = build_fused_proj_gemm(p)
    assert plan.fp8
    inp = fp8_fused_inputs(m, g.d_model, p)
    q8, k8, v8, gate16 = fp8_fused_sentinels(m, p)
    stream = torch.cuda.current_stream().cuda_stream
    run_fused_proj_gemm_fp8(plan, inp["a8"], inp["w8"], q8, k8, v8, gate16, inp["wq"], inp["wk"], inp["cos"], inp["sin"], inp["qscal"], stream=stream)
    torch.cuda.synchronize()
    surv = fp8_fused_sentinel_survivors(q8, k8, v8, gate16)
    assert all(v == 0 for v in surv.values()), f"sentinel survivors (never-written cells): {surv}"

    ref = inp["ref"]
    for name, got, exp, x32, sc in (
        ("Q", q8, ref["q8"], ref["qn32"], inp["scales"][0]),
        ("K", k8, ref["k8"], ref["kn32"], inp["scales"][1]),
        ("V", v8, ref["v8"], ref["v32"], inp["scales"][2]),
    ):
        c = compare_e4m3(got, exp)
        assert c["bit_equal_frac"] > 0.99, f"{name}: only {100 * c['bit_equal_frac']:.2f}% of cells bit-equal to the e4m3 oracle ({c})"
        assert c["max_ulps"] <= 1.0, f"{name}: max |diff| {c['max_abs_diff']:.3e} = {c['max_ulps']:.2f} e4m3 ulps ({c})"
        # Against the UNquantized fp32 chain the fused output can only be as close as e4m3
        # itself allows (3 mantissa bits + the saturation these scales provoke: ~0.998 for V),
        # so the bar is the ORACLE's own e4m3, not a fixed constant.
        cos_sim = torch.nn.functional.cosine_similarity(got.float().flatten() / sc, x32.flatten(), dim=0).item()
        cos_oracle = torch.nn.functional.cosine_similarity(exp.float().flatten() / sc, x32.flatten(), dim=0).item()
        assert cos_sim >= cos_oracle - 1e-4, f"{name}: cos vs the fp32 chain {cos_sim} (the oracle's own e4m3: {cos_oracle})"
    _assert_bf16_of_fp32(gate16, ref["gate32"], "GATE")

    # two-launch trick on all FOUR outputs: a first-launch race shows as a non-zero delta
    q8_2, k8_2, v8_2, gate16_2 = fp8_fused_sentinels(m, p)
    run_fused_proj_gemm_fp8(plan, inp["a8"], inp["w8"], q8_2, k8_2, v8_2, gate16_2, inp["wq"], inp["wk"], inp["cos"], inp["sin"], inp["qscal"], stream=stream)
    torch.cuda.synchronize()
    for a_, b_ in ((q8_2, q8), (k8_2, k8), (v8_2, v8)):
        assert torch.equal(a_.view(torch.uint8), b_.view(torch.uint8))
    assert torch.equal(gate16_2, gate16)


@requires_rubin
@requires_fp8
def test_fused_fp8_scales_and_alpha_are_actually_applied():
    """Halving scale_q halves q8 (dequantized Q agrees) and leaves k8 / v8 untouched;
    halving alpha halves GATE and leaves the normed q8 unchanged (alpha cancels in the
    norm) but changes v8 -- guards a dropped / misplaced qscal read (it is read once per
    tile BEFORE the accumulator wait) or a class -> descriptor / scale swap."""
    g = _FUSED_GEOM
    p = _fused_fp8_params(g)
    plan = build_fused_proj_gemm(p)
    m = 256
    inp = fp8_fused_inputs(m, g.d_model, p)
    stream = torch.cuda.current_stream().cuda_stream

    def run(qscal):
        q8, k8, v8, gate16 = fp8_fused_sentinels(m, p)
        run_fused_proj_gemm_fp8(plan, inp["a8"], inp["w8"], q8, k8, v8, gate16, inp["wq"], inp["wk"], inp["cos"], inp["sin"], qscal, stream=stream)
        torch.cuda.synchronize()
        return q8, k8, v8, gate16

    _u8 = lambda t: t.view(torch.uint8)  # noqa: E731
    alpha, (sq, sk, sv) = inp["alpha"], inp["scales"]
    base_q, base_k, base_v, base_g = run(torch.tensor([alpha, sq, sk, sv], device="cuda"))
    dbl_q, dbl_k, dbl_v, _ = run(torch.tensor([alpha, 0.5 * sq, sk, sv], device="cuda"))
    # half the scale -> half the e4m3 magnitude (exact in e4m3 unless the value was saturated / subnormal)
    torch.testing.assert_close(dbl_q.float(), 0.5 * base_q.float(), rtol=0.13, atol=0.02)
    assert torch.equal(_u8(dbl_k), _u8(base_k)) and torch.equal(_u8(dbl_v), _u8(base_v))  # K / V untouched
    half_q, half_k, half_v, half_g = run(torch.tensor([0.5 * alpha, sq, sk, sv], device="cuda"))
    torch.testing.assert_close(half_g.float(), 0.5 * base_g.float(), rtol=1e-2, atol=1e-3)
    # alpha cancels in Q/K's norm (up to eps and rounding) but NOT in V
    assert (_u8(half_q) == _u8(base_q)).float().mean().item() > 0.99
    assert (_u8(half_k) == _u8(base_k)).float().mean().item() > 0.99
    assert not torch.equal(_u8(half_v), _u8(base_v))


@requires_rubin
@requires_fp8
def test_fused_fp8_runner_rejects_wrong_bindings():
    g = _FUSED_GEOM
    p = _fused_fp8_params(g)
    plan = build_fused_proj_gemm(p)
    m = 256
    inp = fp8_fused_inputs(m, g.d_model, p)
    q8, k8, v8, gate16 = fp8_fused_sentinels(m, p)
    ok = dict(a=inp["a8"], w=inp["w8"], q=q8, k=k8, v=v8, g=gate16, wq=inp["wq"], wk=inp["wk"], cos=inp["cos"], sin=inp["sin"], qs=inp["qscal"])

    def launch(**over):
        kw = {**ok, **over}
        run_fused_proj_gemm_fp8(
            plan,
            kw["a"],
            kw["w"],
            kw["q"],
            kw["k"],
            kw["v"],
            kw["g"],
            kw["wq"],
            kw["wk"],
            kw["cos"],
            kw["sin"],
            kw["qs"],
            stream=torch.cuda.current_stream().cuda_stream,
        )

    with pytest.raises(ValueError, match="out_q8"):
        launch(q=torch.empty(m, p.n_qkv, dtype=_FP8, device="cuda"))  # the round-1 slab width, not h_q*d
    with pytest.raises(ValueError, match="out_k8"):
        launch(k=torch.empty(m, p.n_q, dtype=_FP8, device="cuda"))  # q8's width handed as k8
    with pytest.raises(ValueError, match="out_v8"):
        launch(v=torch.empty(m, p.n_kv, dtype=torch.bfloat16, device="cuda"))  # right shape, wrong dtype
    with pytest.raises(ValueError, match="out_v8"):
        launch(v=torch.empty(m, 2 * p.n_kv, dtype=_FP8, device="cuda")[:, p.n_kv :])  # a non-contiguous column slice
    with pytest.raises(ValueError, match="out_gate16"):
        launch(g=torch.empty(m, p.n_gate, dtype=torch.float16, device="cuda"))
    with pytest.raises(ValueError, match="qscal"):
        launch(qs=inp["qscal"].to(torch.bfloat16))
    with pytest.raises(ValueError, match="qscal"):
        launch(qs=inp["qscal"][:3])
    with pytest.raises(ValueError, match="bf16 table"):
        launch(cos=inp["cos"].to(_FP8))  # the table dtype is the ACTIVATION dtype, not a.dtype
    with pytest.raises(ValueError, match="e4m3 operands"):
        launch(a=inp["a8"].to(torch.bfloat16))


# ---------------------------------------------------------------------------
# The SMALL-M route: the serving DECODE / MTP row counts (T = B x S_q <= 128)
# ---------------------------------------------------------------------------

from cudnn.gated_attention_block.kernels.proj_gemm import _FORCED_TILE_NAME, SMALL_M_MAX, large_m_tile_config, small_m_tile_config  # noqa: E402

# The Flash-Next 24/2 shard's two projections: the fused QKV + gate slab (N = (2 h_q + 2 h_kv) d_head) and the out projection.
_FLASH_NEXT_24_2 = dict(d_model=2560, n_qkvg=(2 * 24 + 2 * 2) * 256, k_o=24 * 256)
_RUBIN_SMS = 212


@pytest.mark.host_only_test
@pytest.mark.parametrize(
    "m, n, k, expect",
    [
        # the WIDE slab: a 64-row weight tile fills the machine (208 CTAs on 212 SMs) -> the 2x1-cluster swap-AB tile, tokens as the N tile
        (1, _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_64x8x128_64x8x32_cluster2x1_1ctamma_swapAB"),
        (4, _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_64x8x128_64x8x32_cluster2x1_1ctamma_swapAB"),
        (9, _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_64x16x128_64x16x32_cluster2x1_1ctamma_swapAB"),
        (32, _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_64x32x128_64x32x32_cluster2x1_1ctamma_swapAB"),
        (64, _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_64x64x128_64x64x32_cluster2x1_1ctamma_swapAB"),
        (128, _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_128x64x128_128x64x32_cluster1x1_1ctamma"),
        # the NARROW out projection: 20 weight tiles of 128 rows -> split-K 8 fills one wave
        (1, _FLASH_NEXT_24_2["d_model"], _FLASH_NEXT_24_2["k_o"], "CONFIG_sm100_128x8x128_128x8x32_cluster1x1_1ctamma_splitK8_swapAB"),
        (32, _FLASH_NEXT_24_2["d_model"], _FLASH_NEXT_24_2["k_o"], "CONFIG_sm100_128x32x128_128x32x32_cluster1x1_1ctamma_splitK8_swapAB"),
        (64, _FLASH_NEXT_24_2["d_model"], _FLASH_NEXT_24_2["k_o"], "CONFIG_sm100_128x64x128_128x64x32_cluster1x1_1ctamma_splitK8_swapAB"),
        # past 64 tokens the narrow projection takes the plain 64x32 tile while that grid fits one wave (2 x 80 CTAs here)
        (128, _FLASH_NEXT_24_2["d_model"], _FLASH_NEXT_24_2["k_o"], "CONFIG_sm100_64x32x128_64x32x32_cluster1x1_1ctamma"),
        # the 32/2 shard: 272 64-row tiles overflow a wave -> 128-row weight tiles (136 CTAs), no split; its out projection
        # (32 tiles of 128 rows over K 8192) splits 6 ways = one wave; past 64 tokens 2 x 128 plain tiles overflow -> the split
        (1, (2 * 32 + 2 * 2) * 256, 4096, "CONFIG_sm100_128x8x128_128x8x32_cluster1x1_1ctamma_swapAB"),
        (128, (2 * 32 + 2 * 2) * 256, 4096, "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma_swapAB"),
        (1, 4096, 32 * 256, "CONFIG_sm100_128x8x128_128x8x32_cluster1x1_1ctamma_splitK6_swapAB"),
        (128, 4096, 32 * 256, "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma_splitK6_swapAB"),
        # the 8/1 shard's slab: 72 64-row tiles (a third of the machine) -> the 64-row tile without the pair's multicast
        (1, (2 * 8 + 2 * 1) * 256, 4096, "CONFIG_sm100_64x8x128_64x8x32_cluster1x1_1ctamma_swapAB"),
        # its out projection is narrow but SHALLOW (K 2048 = 32 K tiles): no split pays -> the 64-row swap-AB tile, the plain
        # 64x32 past 64 tokens
        (1, 4096, 8 * 256, "CONFIG_sm100_64x8x128_64x8x32_cluster1x1_1ctamma_swapAB"),
        (128, 4096, 8 * 256, "CONFIG_sm100_64x32x128_64x32x32_cluster1x1_1ctamma"),
        # the 24/2 slab WITH the indexer band (N 13312 + 640 = 13952, off the 256 grid): its 218 64-row tiles overflow the wave, so the
        # overflow branch's 128-row weight tiles -- which divide 13952 exactly (109 CTAs) -- carry it: the one N off the 256 grid the
        # route names a tile for, the same names as the 32/2 slab; the token tile as everywhere
        (1, _FLASH_NEXT_24_2["n_qkvg"] + 640, _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_128x8x128_128x8x32_cluster1x1_1ctamma_swapAB"),
        (4, _FLASH_NEXT_24_2["n_qkvg"] + 640, _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_128x8x128_128x8x32_cluster1x1_1ctamma_swapAB"),
        (32, _FLASH_NEXT_24_2["n_qkvg"] + 640, _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_128x32x128_128x32x32_cluster1x1_1ctamma_swapAB"),
        (128, _FLASH_NEXT_24_2["n_qkvg"] + 640, _FLASH_NEXT_24_2["d_model"], "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma_swapAB"),
    ],
)
def test_small_m_route_names_a_swap_ab_tile_for_decode_row_counts(m, n, k, expect):
    """The route is a pure function of the shape and the SM count: the token tile is the power of two >= T, the weight
    tile and the slice count follow the weight's width.  Every name it spells resolves in the catalog grammar, and the weight
    tile it names divides N (no partial weight tile on any row -- the 128-row tiles of the band slab included)."""
    from cudnn.gemm.frost.tile_config import by_name

    name = small_m_tile_config(m, n, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS)
    assert name == expect
    cfg = by_name(name)
    assert cfg.swap_ab == name.endswith("_swapAB")
    assert cfg.cta_tile_n >= min(m, 128) or not cfg.swap_ab  # the token tile covers the step
    assert n % (cfg.cta_tile_m if cfg.swap_ab else cfg.cta_tile_n) == 0  # the WEIGHT tile (MMA M under swap-AB, MMA N otherwise) divides N


@pytest.mark.host_only_test
def test_small_m_route_leaves_prefill_rows_on_the_forced_tile(monkeypatch):
    """Past SMALL_M_MAX nothing changes: the 256-wide forced tile is the prefill / training plan it always was (on the route's
    own compiler family; an ``sm120`` process keeps the forced tile at every row count -- its own cell below)."""
    n, k = _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"]
    assert small_m_tile_config(SMALL_M_MAX + 1, n, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None
    assert small_m_tile_config(8192, n, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None
    from cudnn.gemm.frost import arch_family
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_name

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    assert _auto_tile_name(8192, n, k, dtype=torch.bfloat16, a_major="k", b_major="k", block_scale=False, alpha=False) == _FORCED_TILE_NAME
    assert _auto_tile_name(1, n, k, dtype=torch.bfloat16, a_major="k", b_major="k", block_scale=False, alpha=False) != _FORCED_TILE_NAME


@pytest.mark.host_only_test
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype=torch.float8_e4m3fn),  # the fp8 plans keep their validated forced tile (and the alpha epilogue)
        dict(dtype=torch.bfloat16, alpha=True),
        dict(dtype=torch.bfloat16, block_scale=True),
        dict(dtype=torch.bfloat16, a_major="m"),  # the backward's transposed operands
        dict(dtype=torch.bfloat16, b_major="n"),
    ],
    ids=["fp8", "alpha", "block_scale", "a_mmajor", "b_nmajor"],
)
def test_small_m_route_is_dense_k_major_bf16_only(kwargs):
    assert small_m_tile_config(4, _FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"], sm_count=_RUBIN_SMS, **kwargs) is None


@pytest.mark.host_only_test
@pytest.mark.parametrize("m, n, k", [(1, 0, 32 * 256), (0, 2560, 6144), (1, 2560, 0), (-1, 2560, 6144)], ids=["n0_deep_k", "m0", "k0", "m_negative"])
def test_small_m_route_declines_non_positive_extents(m, n, k):
    """A non-positive extent never reaches the route's one-wave arithmetic (``n = 0`` with a deep K divided by a zero CTA count
    before the driver's own extent check could name it; ``m = 0`` or ``k = 0`` spelled a tile): the route declines, and
    ``build_proj_gemm`` names the extent as it always did."""
    assert small_m_tile_config(m, n, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None
    with pytest.raises(ValueError, match="must be > 0"):
        build_proj_gemm(m=m, k=k, n=n, dtype=torch.bfloat16, label="extent")


@pytest.mark.host_only_test
def test_small_m_route_admits_the_indexer_band_slab_off_the_256_grid_and_keeps_other_off_grid_shapes_on_todays_resolution(monkeypatch):
    """The indexer band's slab (N 13312 + 640 = 13952, ``QsaSpec.index_band``) is the ONE N off the 256 grid the route names a tile
    for: 128 divides it and its 218 64-row tiles overflow the wave, so the overflow branch's 128-row swap-AB tiles (109 CTAs, no
    partial tile) carry it at every decode row count -- ``tile_config="auto"`` resolves the same name (the live part's SM count: the
    overflow branch below 218 SMs) and a ``capture_safe`` declaration builds (the Rubin cell below).  Past ``SMALL_M_MAX`` the band
    slab has no forced tile either (256 does not divide it); there the LARGE-M rule names the GEMM engine's own baseline pick for it
    (the kernel the graph route ran: its own cells below), so the resolver reads a name at every row count.  Every other off-grid N
    keeps today's resolution at decode row counts: one that 128 does not divide (13376 = 13312 + 64) on every branch and at every
    row count, and one that 128 divides but 256 does not whose 64-row tiles FIT one wave (13440 = 13312 + 128: 210 tiles on 212 SMs,
    unmeasured on the small-M route) -- None, the graph route, up to 128 rows (past them the 128 grid is the large-M rule's)."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gemm.frost.tile_config import _sm_count, select_config
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_name

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    kw = dict(dtype=torch.bfloat16, a_major="k", b_major="k", block_scale=False, alpha=False)
    n, k = _FLASH_NEXT_24_2["n_qkvg"] + 640, _FLASH_NEXT_24_2["d_model"]
    assert n % 256 and n % 128 == 0 and -(-n // 64) > _RUBIN_SMS
    band = "CONFIG_sm100_128x8x128_128x8x32_cluster1x1_1ctamma_swapAB"
    assert small_m_tile_config(1, n, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) == band
    ctas_64 = -(-n // 64)  # 218: the route's one-wave boundary for this N, one over any served part's SM count
    assert ctas_64 == 218
    assert small_m_tile_config(1, n, k, dtype=torch.bfloat16, sm_count=ctas_64 - 1) == band  # the largest part that overflows the wave
    assert small_m_tile_config(1, n, k, dtype=torch.bfloat16, sm_count=ctas_64) is None  # a wave that holds the 64-row tiles: the graph route
    # the live resolver reads the live part's SM count: the band tile below the boundary, None at or above it (no served part today)
    live = small_m_tile_config(1, n, k, dtype=torch.bfloat16)
    assert _auto_tile_name(1, n, k, **kw) == live and live == (band if _sm_count() < ctas_64 else None), (_sm_count(), live)
    assert small_m_tile_config(SMALL_M_MAX + 1, n, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None  # the small-M route ends at 128 rows
    # past them the large-M rule names the engine's baseline for the band slab (at the live part's SM count; its own cells below)
    past = _auto_tile_name(SMALL_M_MAX + 1, n, k, **kw)
    assert (
        past == large_m_tile_config(SMALL_M_MAX + 1, n, k, dtype=torch.bfloat16) == select_config(SMALL_M_MAX + 1, n, 1, K=k, sm_count=_sm_count()).name
    ), past
    off = _FLASH_NEXT_24_2["n_qkvg"] + 64  # 13376: no catalog weight tile divides it
    assert off % 128 and off % 8 == 0
    assert small_m_tile_config(1, off, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None
    assert _auto_tile_name(1, off, k, **kw) is None and _auto_tile_name(SMALL_M_MAX + 1, off, k, **kw) is None  # off the 128 grid at every row count
    with pytest.raises(NotImplementedError, match="capture_safe=True needs the forced-tile JIT route"):
        build_proj_gemm(m=1, k=k, n=off, dtype=torch.bfloat16, label="off128", capture_safe=True)
    fits = _FLASH_NEXT_24_2["n_qkvg"] + 128  # 13440 = 105 x 128: its 210 64-row tiles fit one wave of 212 -> not the overflow branch
    assert fits % 256 and fits % 128 == 0 and -(-fits // 64) <= _RUBIN_SMS
    assert small_m_tile_config(1, fits, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None
    assert small_m_tile_config(128, fits, k, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None


@pytest.mark.host_only_test
def test_small_m_route_is_an_sm100_family_selection(monkeypatch):
    """The route's names are the tcgen05 tree's: a process on the ``sm120`` compiler family (SM 12.x) keeps the forced tile
    for a small-M projection instead of a name its compiler would refuse; the ``sm100`` family takes the route."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_name

    kw = dict(dtype=torch.bfloat16, a_major="k", b_major="k", block_scale=False, alpha=False)
    monkeypatch.setattr(arch_family, "active_family", lambda: "sm120")
    assert _auto_tile_name(32, 768, 4096, **kw) == _FORCED_TILE_NAME  # the forced tile, as before the route
    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    assert _auto_tile_name(32, 768, 4096, **kw) == small_m_tile_config(32, 768, 4096, dtype=torch.bfloat16) != _FORCED_TILE_NAME


@requires_rubin
@pytest.mark.parametrize("m", [1, 4, 32, 128])
@pytest.mark.parametrize("shape", ["qkvg", "out", "band"])
def test_small_m_plans_run_the_named_tile_and_match_torch_linear(m, shape):
    """The block's own driver at the 24/2 shard's shapes and the decode row counts: the plan names the small-M tile (never
    the forced one), the kernel matches the fp32 reference within the module's budget, and two launches agree bitwise
    (the split-K reducer is fixed-order).  ``band`` is the slab WITH the indexer band (N 13952, off the 256 grid): the overflow
    branch's 128-row swap-AB tile, capture-safe on the JIT-only route like the other two."""
    n, k = {
        "qkvg": (_FLASH_NEXT_24_2["n_qkvg"], _FLASH_NEXT_24_2["d_model"]),
        "out": (_FLASH_NEXT_24_2["d_model"], _FLASH_NEXT_24_2["k_o"]),
        "band": (_FLASH_NEXT_24_2["n_qkvg"] + 640, _FLASH_NEXT_24_2["d_model"]),
    }[shape]
    torch.manual_seed(0)
    a = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    plan = build_proj_gemm(m=m, k=k, n=n, dtype=torch.bfloat16, label=f"small_m_{shape}", capture_safe=True)
    assert plan.tile_config_name != _FORCED_TILE_NAME
    assert plan.tile_config_name == small_m_tile_config(m, n, k, dtype=torch.bfloat16)
    assert plan.route == "jit-only" and plan.capture_safe
    if shape == "band":
        assert plan.tile_config_name.startswith("CONFIG_sm100_128x") and plan.tile_config_name.endswith("_swapAB") and "splitK" not in plan.tile_config_name
    _run(plan, a, w, out)
    first = out.clone()
    _run(plan, a, w, out)
    assert torch.equal(first.view(torch.int16), out.view(torch.int16))
    ref = torch.nn.functional.linear(a.float(), w.float())
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"cos {cos}"
    assert torch.isfinite(out.float()).all()


# ---------------------------------------------------------------------------
# The LARGE-M rule: past SMALL_M_MAX the indexer band's slab rides the GEMM engine's OWN baseline tile on the JIT route
# ---------------------------------------------------------------------------

# The 24/2 shard's slab WITH the indexer band: N 13312 + 640 = 13952 = 109 x 128 (off the 256 grid), K = d_model 2560.
_BAND_N, _BAND_K = _FLASH_NEXT_24_2["n_qkvg"] + 640, _FLASH_NEXT_24_2["d_model"]
_KW_DENSE = dict(dtype=torch.bfloat16, a_major="k", b_major="k", block_scale=False, alpha=False)
_LARGE_M_ROWS = [256, 512, 1024, 2048, 8192]


def _dense_chain(m, k, n):
    """The engine's analyzed view of the graph ``build_proj_gemm`` declares for a dense bf16 ``[m, k] x [k, n]`` (the same tensors, strides and
    output dtype), validated and built on the host -- no backend plan, no kernel; what ``_baseline_config`` / ``_auto_split_k`` read."""
    import cudnn
    from cudnn.gemm.frost.graph_analyzer import (
        analyze,
    )  # importing the submodule loads the package (the op-recording hook the analyzer reads the graph through)

    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    a = g.tensor(name="A", dim=[1, m, k], stride=[m * k, k, 1])
    b = g.tensor(name="B", dim=[1, k, n], stride=[k * n, 1, k])
    c = g.matmul(A=a, B=b, name="probe")
    c.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    chain = analyze(g)
    assert chain is not None and (chain.matmul.M, chain.matmul.N, chain.matmul.K) == (m, n, k) and chain.matmul.batch == 1
    return chain


@pytest.mark.host_only_test
@pytest.mark.parametrize("sm", [212, 204], ids=["sm212", "sm204"])
@pytest.mark.parametrize("m", _LARGE_M_ROWS)
def test_large_m_rule_names_the_engines_baseline_for_the_band_slab_past_small_m(monkeypatch, m, sm):
    """Past ``SMALL_M_MAX`` the band slab's ``tile_config="auto"`` resolves the GEMM engine's own baseline pick -- ``select_config(m, n, 1, K=k)``
    at the part's SM count, the call ``_baseline_config`` makes for a dense K-major bf16 chain -- so the kernel is the one the graph route ran
    for the same shape and only the ROUTE changes (JIT-only, no backend plan, no cuDNN handle, capture-safe).  A 2-CTA pair tile at a 128-
    or-wider N tile, unsplit, the catalog's K-32 spelling, never swap-AB (from 4096 rows the scorer's 256-wide pick spells the forced
    tile's NAME -- a geometry the forced route never admitted at this N, which 256 does not divide: ragged, 128 live columns of the last
    tile); the 256 grid (13312) keeps the forced tile at the same row counts.  The pick follows the SM count (212 vs 204: the cluster
    shapes differ), so a recorded plan name replays within one SM-count class -- the small-M route's existing rule."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gemm.frost.tile_config import by_name, select_config
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_name

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    expect = select_config(m, _BAND_N, 1, K=_BAND_K, sm_count=sm)
    name = _auto_tile_name(m, _BAND_N, _BAND_K, **_KW_DENSE, sm_count=sm)
    assert name == large_m_tile_config(m, _BAND_N, _BAND_K, dtype=torch.bfloat16, sm_count=sm) == expect.name, (name, expect.name)
    cfg = by_name(name)
    assert cfg == expect and cfg.pipeline == "sm100" and cfg.split_k_slices == 1 and cfg.mma_tile_k_bytes == 32 and not cfg.swap_ab
    assert cfg.cta_tile_n >= 128 and getattr(cfg, "cta_group", 1) == 2 and (name != _FORCED_TILE_NAME or m >= 4096), (m, name)
    assert large_m_tile_config(m, _BAND_N, _BAND_K, dtype=torch.float16, sm_count=sm) == name  # f16: the same 2-byte pick
    assert _auto_tile_name(m, _FLASH_NEXT_24_2["n_qkvg"], _BAND_K, **_KW_DENSE, sm_count=sm) == _FORCED_TILE_NAME


@pytest.mark.host_only_test
@pytest.mark.parametrize("m", _LARGE_M_ROWS)
def test_band_slab_projection_stage_resolves_a_jit_tile_past_small_m_on_the_live_part(monkeypatch, m):
    """The block's own predicate (``_Projection.resolves_a_jit_tile``, what sets ``capture_safe`` on a paged declaration's slab stage) reads
    True for the band slab past 128 rows at the live part's SM count -- the large-M rule's name is the engine's baseline there (every served
    part fills a wave with the pick's grid at 256 rows and more, so the split guard admits it)."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gemm.frost.tile_config import _sm_count, select_config
    from cudnn.gated_attention_block import QsaSpec

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    geom = GatedAttentionBlockGeometry(d_model=2560, h_q=24, h_kv=2, d_head=256, rope_dim=64, qsa=QsaSpec(index_band=True))
    assert geom.n_qkvg == _BAND_N and geom.d_model == _BAND_K
    st = _qkv_gate_projection(geom, batch=1, seq_len=m, dtype=torch.bfloat16)
    assert (st.m, st.k, st.n) == (m, _BAND_K, _BAND_N)
    assert st.resolves_a_jit_tile() is True
    live = large_m_tile_config(m, _BAND_N, _BAND_K, dtype=torch.bfloat16)
    assert live == select_config(m, _BAND_N, 1, K=_BAND_K, sm_count=_sm_count()).name, (_sm_count(), live)
    assert small_m_tile_config(m, _BAND_N, _BAND_K, dtype=torch.bfloat16) is None  # the small-M route ends at 128 rows


@pytest.mark.host_only_test
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype=torch.float8_e4m3fn, alpha=True),  # the fp8 plans keep today's resolution (the graph route off the 256 grid)
        dict(dtype=torch.float8_e4m3fn),
        dict(dtype=torch.bfloat16, alpha=True),
        dict(dtype=torch.bfloat16, block_scale=True),
        dict(dtype=torch.bfloat16, a_major="m"),  # the backward's transposed operands
        dict(dtype=torch.bfloat16, b_major="n"),
        dict(dtype=torch.float32),
    ],
    ids=["fp8_alpha", "fp8", "alpha", "block_scale", "a_mmajor", "b_nmajor", "f32"],
)
def test_large_m_rule_is_dense_k_major_bf16_f16_only(monkeypatch, kwargs):
    """Everything the small-M route declines, the large-M rule declines too: fp8 (with or without the alpha epilogue), a bf16 alpha plan, a
    block-scale plan, an MN-major operand, a dtype other than bf16 / f16 -- None from the rule, and ``tile_config="auto"`` resolves exactly
    what it did before (None off the 256 grid: the graph route), so the per-tensor-fp8 and block-scale projections are untouched."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_name

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    assert large_m_tile_config(256, _BAND_N, _BAND_K, sm_count=_RUBIN_SMS, **kwargs) is None
    full = dict(_KW_DENSE, **kwargs)
    assert _auto_tile_name(256, _BAND_N, _BAND_K, **full, sm_count=_RUBIN_SMS) is None


@pytest.mark.host_only_test
def test_large_m_rule_keeps_the_small_m_rows_the_256_grid_and_the_off_grid_shapes_to_their_own_routes(monkeypatch):
    """The rule's domain is exactly the 128 grid off the 256 grid past ``SMALL_M_MAX``: up to 128 rows it is None (the small-M route's rows,
    whose names are unchanged on the band slab); an N that 256 divides is None at every row count (the forced tile); an N off the 128 grid
    (13376 = 13312 + 64) is None at every row count (the graph route, and under ``capture_safe`` the typed refusal); a non-positive extent
    and an extent the TMA 16-byte rule refuses are None; the ``sm120`` family keeps its forced-tile fallback (no tile off the 256 grid)."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_name

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    bf16 = dict(dtype=torch.bfloat16, sm_count=_RUBIN_SMS)
    for m in (1, 4, 32, 64, 128):
        assert large_m_tile_config(m, _BAND_N, _BAND_K, **bf16) is None
        small_name = small_m_tile_config(m, _BAND_N, _BAND_K, **bf16)
        assert small_name is not None
        assert _auto_tile_name(m, _BAND_N, _BAND_K, **_KW_DENSE, sm_count=_RUBIN_SMS) == small_name
    for m in (129, 256, 8192):
        assert large_m_tile_config(m, _FLASH_NEXT_24_2["n_qkvg"], _BAND_K, **bf16) is None  # 13312: the forced tile's grid
        assert _auto_tile_name(m, _FLASH_NEXT_24_2["n_qkvg"], _BAND_K, **_KW_DENSE, sm_count=_RUBIN_SMS) == _FORCED_TILE_NAME
        off = _FLASH_NEXT_24_2["n_qkvg"] + 64  # 13376: off the 128 grid
        assert large_m_tile_config(m, off, _BAND_K, **bf16) is None and _auto_tile_name(m, off, _BAND_K, **_KW_DENSE, sm_count=_RUBIN_SMS) is None
    for m, n, k in ((256, 0, _BAND_K), (0, _BAND_N, _BAND_K), (256, _BAND_N, 0), (256, _BAND_N, 2564), (256, 13960, _BAND_K)):
        assert large_m_tile_config(m, n, k, **bf16) is None, (m, n, k)
    with pytest.raises(NotImplementedError, match="capture_safe=True needs the forced-tile JIT route.*large-M rule"):
        build_proj_gemm(m=256, k=_BAND_K, n=_FLASH_NEXT_24_2["n_qkvg"] + 64, dtype=torch.bfloat16, label="off128_large_m", capture_safe=True)
    monkeypatch.setattr(arch_family, "active_family", lambda: "sm120")
    assert _auto_tile_name(256, _BAND_N, _BAND_K, **_KW_DENSE, sm_count=_RUBIN_SMS) is None


@pytest.mark.host_only_test
def test_large_m_rule_keeps_the_graph_route_where_the_engines_planner_could_re_plan():
    """GUARD 1 -- the identity with the graph route needs the engine's device-aware planner to return its baseline: ``planning.select_strategies``
    ranks other strategies only under a cost profile, and ``profile_for`` claims a shape only inside the profile's M / N / K bounds.  The rule
    reads the planner ENVELOPE the catalog module publishes (``tile_config.planner_may_claim``: ``PLANNER_MN_BOUNDS`` on M and N,
    ``PLANNER_K_BOUNDS``, ``PLANNER_MAX_BATCH`` -- ``CostProfile``'s defaults), never the planner module, so the guard is pinned two ways: every
    live profile's bounds lie inside the envelope (a wider profile reddens this cell instead of widening the resolver silently), and the guard
    IS the envelope at its edges.  A shape every profile could claim (M 256, N 640 = 5 x 128, K 2048) keeps the graph route (None); the band
    slabs lie past every profile's N bound, and the planner, asked directly for the band chain with a modelled Rubin part and a modelled
    B200, returns ``[baseline]``."""
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.tile_config import PLANNER_K_BOUNDS, PLANNER_MAX_BATCH, PLANNER_MN_BOUNDS, planner_may_claim, select_config
    from cudnn.gated_attention_block.kernels.proj_gemm import _planner_may_replan

    profiles = list(planning._PROFILES.values())
    assert profiles
    for p in profiles:
        assert PLANNER_MN_BOUNDS[0] <= p.mn_bounds[0] <= p.mn_bounds[1] <= PLANNER_MN_BOUNDS[1], p.name
        assert PLANNER_K_BOUNDS[0] <= p.k_bounds[0] <= p.k_bounds[1] <= PLANNER_K_BOUNDS[1], p.name
        assert p.max_batch <= PLANNER_MAX_BATCH, p.name
    (lo, hi), (klo, khi) = PLANNER_MN_BOUNDS, PLANNER_K_BOUNDS
    for m, n, k, claimed in (
        (lo, lo, klo, True),
        (hi, hi, khi, True),
        (lo - 1, lo, klo, False),
        (lo, hi + 1, klo, False),
        (lo, lo, klo - 1, False),
        (hi, hi, khi + 1, False),
    ):
        assert _planner_may_replan(m, n, k) is planner_may_claim(m, n, k) is claimed, (m, n, k)
    assert planner_may_claim(lo, lo, klo, batch=PLANNER_MAX_BATCH) and not planner_may_claim(lo, lo, klo, batch=PLANNER_MAX_BATCH + 1)
    assert all(p.mn_bounds[0] <= 256 <= p.mn_bounds[1] and p.mn_bounds[0] <= 640 <= p.mn_bounds[1] and p.k_bounds[0] <= 2048 <= p.k_bounds[1] for p in profiles)
    assert _planner_may_replan(256, 640, 2048) and large_m_tile_config(256, 640, 2048, dtype=torch.bfloat16, sm_count=_RUBIN_SMS) is None
    for n in (_BAND_N, _FLASH_NEXT_24_2["n_qkvg"] + 1024 + 640):  # the 24/2 band slab and the 24/4 one (14336 + 640 = 14976 = 117 x 128)
        assert all(p.mn_bounds[1] < n for p in profiles) and not _planner_may_replan(2048, n, _BAND_K)
    chain = _dense_chain(2048, _BAND_K, _BAND_N)
    for dev in (planning.DeviceProperties(107, "NVIDIA Graphics Device", 212, 126 << 20), planning.DeviceProperties(100, "NVIDIA B200", 148, 126 << 20)):
        cfg = select_config(2048, _BAND_N, 1, K=_BAND_K, sm_count=dev.sm_count)
        assert planning.profile_for(chain, cfg, dev) is None
        never = lambda *_: (_ for _ in ()).throw(AssertionError("the planner probed a candidate for a shape no profile claims"))  # noqa: E731
        assert planning.select_strategies(chain, cfg, probe=never, device=dev) == [cfg]


@pytest.mark.host_only_test
def test_large_m_rule_resolves_without_the_planner_module(monkeypatch):
    """The resolver runs at DECLARATION (``_Projection.resolves_a_jit_tile`` sets the capture flag of a paged declaration's slab stage) and
    reaches no graph-route module: a JIT-only deployment of this driver carries the catalog (``tile_config``) and the compiler, not the planner
    (``gemm/frost/planning.py``), where an import of it would be a bare ``ModuleNotFoundError`` at declaration, never a typed decline.  With the
    planner module made unimportable in this process the large-M rule, the small-M route and ``_auto_tile_name`` still resolve the band slab at
    every row count, and the rule still reads the envelope (the planner-claimed shape keeps the graph route)."""
    import importlib
    import sys

    from cudnn.gemm.frost import arch_family

    frost_pkg = importlib.import_module("cudnn.gemm.frost")
    from cudnn.gemm.frost.tile_config import select_config
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_name

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    monkeypatch.delattr(frost_pkg, "planning", raising=False)
    monkeypatch.setitem(sys.modules, "cudnn.gemm.frost.planning", None)  # any `import cudnn.gemm.frost.planning` raises here
    with pytest.raises(ImportError):
        import cudnn.gemm.frost.planning  # noqa: F401  (the tripwire is armed)
    bf16 = dict(dtype=torch.bfloat16, sm_count=_RUBIN_SMS)
    for m in (129, 256, 2048, 8192):
        assert large_m_tile_config(m, _BAND_N, _BAND_K, **bf16) == select_config(m, _BAND_N, 1, K=_BAND_K, sm_count=_RUBIN_SMS).name
        assert _auto_tile_name(m, _BAND_N, _BAND_K, **_KW_DENSE, sm_count=_RUBIN_SMS) == large_m_tile_config(m, _BAND_N, _BAND_K, **bf16)
    small_name_64 = small_m_tile_config(64, _BAND_N, _BAND_K, **bf16)
    assert small_name_64 is not None
    assert _auto_tile_name(64, _BAND_N, _BAND_K, **_KW_DENSE, sm_count=_RUBIN_SMS) == small_name_64
    assert large_m_tile_config(256, 640, 2048, **bf16) is None  # the planner-claimed shape keeps the graph route, read off the envelope


@pytest.mark.host_only_test
def test_large_m_rule_split_k_mirror_follows_the_compilers_auto_split_k(monkeypatch):
    """GUARD 2 -- the rule names a pick only where the engine's ``_auto_split_k`` would leave it unsplit, and its mirror ``_auto_split_k_slices``
    is pinned against the compiler's own function on analyzed graphs: at the band slab's shapes (M 129 .. 8192) and every served SM count the
    compiler splits nothing (M 129 at 212 SMs is a no-op through ``slices = 212 // 189 = 1``, not through a full wave); a split the compiler
    WOULD layer -- N 4224 (33 x 128, past the planner's bound), M 129, K 16384 on a hypothetical 1024-SM part: ten slices -- the mirror reads
    identically and the resolver keeps None there.  No split is reachable on a served part past the planner guard: with N > 4096 the pick's N
    tile is at least 128 (``select_config``'s wide choices past 128 rows), so there are at least 33 N tiles, and 64-row M tiles up to 512 rows
    (the scorer prefers the fuller grid) give at least 3 M tiles -- at least 99 CTAs, so ``SMs // tiles <= 2`` on every part up to 212 SMs."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gemm.frost.sm100.compiler import _auto_split_k
    from cudnn.gemm.frost.tile_config import select_config
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_split_k_slices, _auto_tile_name

    monkeypatch.setattr(arch_family, "active_family", lambda: "sm100")
    for m in (129, 256, 512, 1024, 2048, 8192):
        chain = _dense_chain(m, _BAND_K, _BAND_N)
        for sm in (212, 204, 148, 108):
            cfg = select_config(m, _BAND_N, 1, K=_BAND_K, sm_count=sm)
            assert _auto_split_k(chain, cfg, sm_count=sm).split_k_slices == 1 == _auto_split_k_slices(m, _BAND_N, _BAND_K, cfg, sm), (m, sm, cfg.name)
            assert _auto_tile_name(m, _BAND_N, _BAND_K, **_KW_DENSE, sm_count=sm) == cfg.name
    n, k = 4224, 16384
    chain = _dense_chain(129, k, n)
    for sm in (1024, 212):
        cfg = select_config(129, n, 1, K=k, sm_count=sm)
        split = _auto_split_k(chain, cfg, sm_count=sm).split_k_slices
        assert split == _auto_split_k_slices(129, n, k, cfg, sm), (sm, cfg.name, split)
        assert (_auto_tile_name(129, n, k, **_KW_DENSE, sm_count=sm) is None) is (split != 1)
        if sm == 1024:
            assert split == 10, (cfg.name, split)
    shallow = select_config(256, 5760, 1, K=512, sm_count=_RUBIN_SMS)  # the test geometry's band slab: 180 CTAs under a wave, K too shallow to split
    assert (
        _auto_split_k(_dense_chain(256, 512, 5760), shallow, sm_count=_RUBIN_SMS).split_k_slices
        == 1
        == _auto_split_k_slices(256, 5760, 512, shallow, _RUBIN_SMS)
    )
    assert _auto_tile_name(256, 5760, 512, **_KW_DENSE, sm_count=_RUBIN_SMS) == shallow.name


@pytest.mark.host_only_test
@pytest.mark.parametrize("arch", [100, 103, 107])
def test_large_m_rule_pick_passes_the_engines_preferred_strategy_unchanged(monkeypatch, arch):
    """The remaining step of the engine's ``_baseline_config`` -- ``preferred_strategy`` -- is the identity for a dense bf16 chain on every
    sm100-family part: the pipeline stays ``sm100`` (its plain-matmul template is active there) and the MMA K width stays the catalog's 32, so
    ``select_config``'s name IS the baseline.  The arch probe is modelled (this host's part may be another family); the device cell pins the
    engine's live automatic pick against the plan."""
    from cudnn.gemm.frost import compiler as C
    from cudnn.gemm.frost.kernel_registry import preferred_pipeline, preferred_strategy
    from cudnn.gemm.frost.tile_config import select_config

    monkeypatch.setattr(C, "_current_arch", lambda device=None: arch)
    chain = _dense_chain(2048, _BAND_K, _BAND_N)
    assert preferred_pipeline(chain) == "sm100"
    for m in _LARGE_M_ROWS:
        cfg = select_config(m, _BAND_N, 1, K=_BAND_K, sm_count=_RUBIN_SMS)
        assert preferred_strategy(chain, cfg) == cfg and preferred_strategy(chain, cfg).name == cfg.name


@requires_frost_gemm
@pytest.mark.parametrize("m", [256, 2048])
def test_band_slab_past_small_m_runs_the_engines_baseline_on_the_jit_route_and_matches_torch_linear(m):
    """The block's own driver on the band slab (N 13952, K 2560) past 128 rows under the serving declaration (``capture_safe=True``): the plan
    is on the ``jit-only`` route (no ranked list, no backend plan, no cuDNN handle created), its tile is the large-M rule's name = the engine's
    baseline at this part's SM count, and that name is what the engine's own automatic planner picks for THIS graph on THIS device
    (``_auto_tile_config``: the identity with the graph route, read live); the kernel matches the fp32 reference within the module's budget,
    two launches agree bitwise, and the output is finite."""
    from cudnn.gated_attention_block.kernels import proj_gemm
    from cudnn.gated_attention_block.kernels.proj_gemm import _auto_tile_config
    from cudnn.gemm.frost.tile_config import _sm_count, select_config

    n, k = _BAND_N, _BAND_K
    torch.manual_seed(0)
    a = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    handles_before = dict(proj_gemm._GRAPH_HANDLES)
    plan = build_proj_gemm(m=m, k=k, n=n, dtype=torch.bfloat16, label=f"band_large_m_{m}", capture_safe=True)
    assert plan.route == "jit-only" and plan.capture_safe and plan.jit is not None and plan.graph.plans == [], (plan.route, plan.jit)
    expect = select_config(m, n, 1, K=k, sm_count=_sm_count()).name
    assert plan.tile_config_name == large_m_tile_config(m, n, k, dtype=torch.bfloat16) == expect, (plan.tile_config_name, expect)
    assert "swapAB" not in plan.tile_config_name and "splitK" not in plan.tile_config_name and plan.tile_config_name.endswith("_2ctamma")
    assert _auto_tile_config(plan.graph).name == plan.tile_config_name  # the engine's live automatic pick for this graph: the same kernel
    _run(plan, a, w, out)
    first = out.clone()
    _run(plan, a, w, out)
    assert torch.equal(first.view(torch.int16), out.view(torch.int16))
    ref = torch.nn.functional.linear(a.float(), w.float())
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"cos {cos}"
    assert torch.isfinite(out.float()).all()
    assert dict(proj_gemm._GRAPH_HANDLES) == handles_before, "the jit-only route created a cuDNN handle"
