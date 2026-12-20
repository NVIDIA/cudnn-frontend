# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper dense d64 / d128 / d192x128 / d256 backward: the key-owner kernel with the dQ relay (ordered under
use_deterministic_algorithm), its selection, workspace, numerics and replay."""

from types import SimpleNamespace

import pytest
import torch

from frost_test_utils import cuda_launch_names, requires_dsl, select_engine
from test_sdpa_bwd_dsl_sm107 import _bshd_empty, _build_graph, _causal_keep, _check, _reference64

pytestmark = [pytest.mark.L0, requires_dsl]
_ENGINE = "sdpa_bwd_sm90"
_WIDE = (192, 128)
requires_hopper = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires SM90 (cc 9.0)")


@pytest.mark.cpu_only_test
def test_geometry():
    from cudnn.frost.template_loader import load_template
    from cudnn.sdpa.bwd.kernels.sm90 import bprop_f16 as kernel

    assert (kernel.DQK, kernel.DV, kernel.RATIO, kernel.STAGES, kernel.THREADS) == (128, 128, 1, 3, 384)
    wide = load_template(kernel.__file__, (*_WIDE, 1), tag="test_sm90_wide_geometry")
    assert (wide.DQK, wide.DV, wide.STAGES, wide.SPLIT, wide.DS_BUFS) == (192, 128, 2, 2, 1)
    d256 = load_template(kernel.__file__, (256, 1), tag="test_sm90_d256_geometry")
    assert (d256.HALVES, d256.OWN_QK, d256.OWN_V, d256.DS_BUFS) == (2, 128, 128, 1)
    for k in (kernel, wide, d256):
        assert k.SMEM_BYTES <= 227 * 1024 and k.SMEM_BYTES % 1024 == 0
        # D 256 stages the dQ partial's first slab over the dS^T tile, so the two regions overlap there by one tile
        overlap = k.DS_BYTES if k.HALVES > 1 else 0
        dq_staging = k.DS_BUFS * k.DS_BYTES + k.DQS_BYTES - overlap
        assert k.BARS == k.RESIDENT_K_BYTES + k.RESIDENT_V_BYTES + k.STAGES * k.STAGE_BYTES + dq_staging + k.STAGES * k.STATS_BYTES
        assert k.DQS_BYTES >= overlap
        assert k.PRODUCER_REGS * 128 + k.CONSUMER_REGS * 256 <= 65536
        # the epilogue stages both warpgroups' dV and dK columns in the ring
        assert 2 * k.STEP_ROWS * (k.OWN_QK + k.OWN_V) * k.BPE <= k.STAGES * k.STAGE_BYTES
    for bad in ((96, 1), (192, 192, 1), (128, 64, 1), (256, 128, 1)):
        with pytest.raises(ValueError):
            load_template(kernel.__file__, bad, tag=f"test_sm90_bad_head_dim_{len(bad)}_{bad[0]}_{bad[1]}")


@pytest.mark.cpu_only_test
def test_engine_row_and_placement(monkeypatch):
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS
    from cudnn.sdpa.bwd.heuristics import TRAIL_ONLY_ROWS

    spec = next(s for s in ENGINE_SPECS if s.name == _ENGINE)
    caps = spec.capabilities
    assert (
        (caps.sm_lo, caps.sm_hi) == (90, 90)
        and caps.d == frozenset({64, 128, 192, 256})
        and caps.dqk_ge_dv
        and caps.deterministic
        and caps.gqa
        and caps.causal
        and caps.bottom_right
        and not caps.swa
        and not caps.thd
    )
    # Offered by default behind the backend (TRAIL_ONLY_ROWS): it serves a graph only when no backend plan builds.
    assert _ENGINE in TRAIL_ONLY_ROWS
    family = next(f for f in MANIFEST if f.name == "frost_sdpa_bwd")
    assert not family.slots[_ENGINE].opt_in
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    assert _ENGINE in family.offered_ids()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("b,hq,hkv", [(65536, 1, 1), (1, 65536, 65536)], ids=["batch", "heads"])
def test_declaration_declines_grid_limits(b, hq, hkv):
    import cudnn
    from cudnn.sdpa.bwd.engines import _sm90_declaration_mismatch
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    def facts(**over):
        base = dict(is_backward=True, b=b, h_q=hq, h_kv=hkv, s_q=2, s_kv=2, d_qk=64, d_v=64, dtype=cudnn.data_type.BFLOAT16, causal=True, device_cc=(9, 0))
        return SdpaGraphFacts(**{**base, **over})

    version = ("nvidia-cutlass-dsl", "4.8.0")
    assert "(D_QK, D_V)" in _sm90_declaration_mismatch(facts(d_qk=128, d_v=64, b=1, h_q=1, h_kv=1), version)
    assert _sm90_declaration_mismatch(facts(d_qk=192, d_v=128, b=1, h_q=1, h_kv=1), version) is None
    assert "S_q <= S_kv" in _sm90_declaration_mismatch(facts(bottom_right=True, s_q=3, s_kv=2), version)
    assert "65535" in _sm90_declaration_mismatch(facts(), version)
    assert _sm90_declaration_mismatch(facts(b=min(b, 65535), h_q=min(hq, 65535), h_kv=min(hkv, 65535)), version) is None


@pytest.mark.cpu_only_test
def test_unaligned_pitch_declined_when_ranking(monkeypatch):
    """A non-overlapping Q whose head pitch is 258 bytes has no TMA tile: the row declines it from the graph's facts, before
    any plan is built. The device is faked as cc 9.0 so the pitch, not the arch gate, answers."""
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS, mismatch
    from test_sdpa_bwd_dsl_sm107 import _half_bwd_graph

    monkeypatch.setattr(ga, "_device_cc", lambda: (9, 0))
    spec = next(s for s in ENGINE_SPECS if s.name == _ENGINE)

    def reason(q_stride):
        g, _, _ = _half_bwd_graph(b=2, hq=2, hkv=2, sq=128, skv=128, d=128, use_causal_mask=True, stride_fn={"q": lambda shape: list(q_stride)})
        return mismatch(spec.capabilities, ga.analyze(g))

    assert "pitches" in reason((33024, 129, 258, 1))
    assert reason((32768, 128, 256, 1)) is None


def _dims(d):
    """``d`` is one head width or a (D_QK, D_V) pair."""
    return (d, d) if isinstance(d, int) else d


def _tensors(dt, d, causal, b, hq, hkv, sq, sk, seed=729, bottom_right=False):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dqk, dv = _dims(d)

    def draw(s, h, width):
        return torch.randn(b, s, h, width, generator=gen).to(device="cuda", dtype=dt).permute(0, 2, 1, 3)

    q, k, v, do = draw(sq, hq, dqk), draw(sk, hkv, dqk), draw(sk, hkv, dv), draw(sq, hq, dv)
    keep = _causal_keep(sq, sk, bottom_right=bottom_right) if causal else None
    o64, lse, _, *expected = _reference64(q, k, v, do, keep, group=hq // hkv)
    tensors = dict(q=q, k=k, v=v, do=do, o=_bshd_empty(b, sq, hq, dv, dt).copy_(o64), stats=lse.float().unsqueeze(-1).contiguous())
    tensors.update(
        dq=_bshd_empty(b, sq, hq, dqk, dt, fill=float("nan")),
        dk=_bshd_empty(b, sk, hkv, dqk, dt, fill=float("nan")),
        dv=_bshd_empty(b, sk, hkv, dv, dt, fill=float("nan")),
    )
    return tensors, expected, keep


def _case(dt, d, causal, b, hq, hkv, sq, sk, deterministic=True, seed=729, bottom_right=False, workspace_fill=0xA5):
    """A dense graph pinned to the Hopper chain: its three launches, its workspace, the fp64 gate."""
    from cudnn.sdpa.bwd.d128_contract import relay_workspace_layout

    tensors, expected, keep = _tensors(dt, d, causal, b, hq, hkv, sq, sk, seed, bottom_right)
    dqk, dv = _dims(d)
    graph, refs, outputs = _build_graph(
        b=b,
        hq=hq,
        hkv=hkv,
        sq=sq,
        skv=sk,
        d=dqk,
        d_v=dv,
        dt=dt,
        use_causal_mask=causal and not bottom_right,
        use_causal_mask_bottom_right=bottom_right,
        scale="default",
        use_deterministic_algorithm=deterministic,
    )
    select_engine(graph, _ENGINE)
    graph.check_support()
    graph.build_plans()
    prepared = graph._compiled_plans[graph._plan_index]._prepared
    assert prepared.spec.artifact.implementation == "relay"
    required = graph.get_workspace_size()
    assert required == prepared.spec.workspace_bytes >= relay_workspace_layout(b, hq, sq, dqk)[1]
    refs.update(zip(("dq", "dk", "dv"), outputs))
    pack = {refs[n]: value for n, value in tensors.items()}
    workspace = torch.full((required,), workspace_fill, dtype=torch.uint8, device="cuda")
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    case = SimpleNamespace(graph=graph, tensors=tensors, refs=refs, pack=pack, expected=expected, keep=keep, dt=dt, workspace=workspace)
    _check_case(case)
    return case


def _check_case(case):
    for name, want in zip(("dq", "dk", "dv"), case.expected):
        got = case.tensors[name]
        if bool((want == 0).all()):
            # an identically-zero gradient (one query over one key): the separately rounded delta leaves a residual of a few ulp
            assert bool(torch.isfinite(got.float()).all()) and got.float().abs().max().item() <= 1e-5, f"{name}: expected (near) zeros"
        else:
            _check(name, got, want, case.dt)


@requires_hopper
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "d,causal,hq,hkv,sq,sk",
    [
        (128, False, 3, 3, 512, 512),
        (128, True, 3, 3, 512, 512),
        (128, False, 3, 3, 257, 193),
        (128, True, 3, 3, 257, 385),
        (128, True, 2, 2, 1, 2),
        (128, False, 4, 2, 384, 256),
        (128, True, 8, 1, 333, 333),
        (64, False, 3, 3, 512, 512),
        (64, True, 3, 3, 1024, 1024),
        (64, True, 4, 2, 257, 385),
        (64, False, 6, 2, 193, 257),
        (_WIDE, False, 3, 3, 512, 512),
        (_WIDE, True, 3, 3, 512, 512),
        (_WIDE, False, 3, 3, 257, 193),
        (_WIDE, True, 3, 3, 257, 385),
        (_WIDE, True, 2, 2, 1, 2),
        (_WIDE, False, 4, 2, 384, 256),
        (_WIDE, True, 8, 1, 333, 333),
        (256, False, 3, 3, 512, 512),
        (256, True, 3, 3, 257, 385),
        (256, True, 2, 2, 1, 2),
        (256, False, 4, 2, 384, 256),
        (256, True, 8, 1, 333, 333),
    ],
    ids=[
        "d128-dense",
        "d128-causal",
        "d128-dense-tail",
        "d128-causal-tail",
        "d128-one-query",
        "d128-4of2",
        "d128-mqa8-causal",
        "d64-dense",
        "d64-causal",
        "d64-4of2-causal",
        "d64-6of2-tail",
        "d192x128-dense",
        "d192x128-causal",
        "d192x128-dense-tail",
        "d192x128-causal-tail",
        "d192x128-one-query",
        "d192x128-4of2",
        "d192x128-mqa8-causal",
        "d256-dense",
        "d256-causal-tail",
        "d256-one-query",
        "d256-4of2",
        "d256-mqa8-causal",
    ],
)
def test_chain_matches_fp64(dt, d, causal, hq, hkv, sq, sk):
    _case(dt, d, causal, 2, hq, hkv, sq, sk)


@requires_hopper
@pytest.mark.parametrize(
    "d,causal,hq,hkv,sq,sk",
    [(64, True, 4, 2, 1024, 1024), (128, False, 3, 3, 257, 385), (128, True, 8, 1, 640, 640), (_WIDE, True, 4, 2, 513, 513), (256, True, 4, 2, 513, 513)],
    ids=["d64-causal-gqa", "d128-dense-tail", "d128-mqa8-causal", "d192x128-causal-gqa", "d256-causal-gqa"],
)
def test_default_request_matches_fp64_with_repeatable_dk_dv(d, causal, hq, hkv, sq, sk):
    """Without use_deterministic_algorithm the dQ adds land as staged, so only dQ's summation order varies: dK and dV are
    owned per key tile and repeat bitwise; all three match fp64."""
    case = _case(torch.bfloat16, d, causal, 2, hq, hkv, sq, sk, deterministic=False)
    first = {name: case.tensors[name].clone() for name in ("dk", "dv")}
    for name in ("dq", "dk", "dv"):
        case.tensors[name].fill_(float("nan"))
    case.graph.execute(case.pack, case.workspace)
    torch.cuda.synchronize()
    _check_case(case)
    for name, expected in first.items():
        assert torch.equal(case.tensors[name].contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)), f"{name} changed across executions"


@requires_hopper
@pytest.mark.parametrize(
    "d,causal,bottom_right,deterministic,sq,sk",
    [
        (128, False, False, False, 257, 193),
        (128, True, False, True, 257, 257),
        (128, True, False, False, 257, 257),
        (64, True, True, True, 130, 257),
        (_WIDE, True, False, True, 129, 129),
        (_WIDE, False, False, False, 257, 385),
        (256, True, False, False, 257, 257),
        (256, True, True, True, 129, 450),
    ],
    ids=[
        "d128-dense",
        "d128-causal-det",
        "d128-causal",
        "d64-bottom-right-det",
        "d192x128-causal-det",
        "d192x128-dense",
        "d256-causal",
        "d256-bottom-right-det",
    ],
)
def test_nan_workspace_does_not_reach_dq(d, causal, bottom_right, deterministic, sq, sk):
    """The chain writes every dQ scratch row it reads, so a NaN-filled workspace still gives the fp64 result."""
    _case(torch.bfloat16, d, causal, 2, 4, 2, sq, sk, deterministic=deterministic, bottom_right=bottom_right, workspace_fill=0xFF)


@requires_hopper
@pytest.mark.parametrize("sq", [128, 129, 133])
def test_d192_cast_at_the_scratch_row_boundary(sq):
    """D192 casts five 24-lane rows per block, so the grid runs past the last row; one head and batch put the scratch's end there.
    Run it under compute-sanitizer memcheck with PYTORCH_NO_CUDA_MEMORY_CACHING=1 (the scratch's end is then an allocation's end) to see
    an out-of-range read; the fp64 gate checks the rows it does store."""
    _case(torch.bfloat16, _WIDE, True, 1, 1, 1, sq, sq)


@requires_hopper
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "d,hq,hkv,sq,sk",
    [(64, 4, 2, 65, 65), (128, 2, 2, 129, 192), (64, 8, 1, 193, 258), (128, 4, 2, 1, 513), (_WIDE, 4, 2, 129, 450)],
    ids=["square-control", "diagonal-before-q-tile", "diagonal-after-q-tile", "single-query-multiple-key-tiles", "d192x128-gqa"],
)
def test_bottom_right_matches_fp64(dt, d, hq, hkv, sq, sk):
    _case(dt, d, True, 2, hq, hkv, sq, sk, bottom_right=True)


@requires_hopper
def test_bottom_right_and_top_left_at_the_same_geometry():
    # Alternating the masks on identical descriptors also exercises compiled-plan reuse.
    for causal, bottom_right in [(True, False), (True, True), (False, False), (True, True)]:
        _case(torch.bfloat16, 64, causal, 1, 4, 2, 65, 194, bottom_right=bottom_right)


@requires_hopper
@pytest.mark.parametrize("d", [128, 256], ids=["d128", "d256"])
@pytest.mark.parametrize("bottom_right", [False, True], ids=["top-left", "bottom-right"])
def test_deterministic_request_replays_bitwise(bottom_right, d):
    case = _case(torch.bfloat16, d, True, 2, 4, 2, 640, 833 if bottom_right else 640, deterministic=True, bottom_right=bottom_right)
    expected_bits = {name: case.tensors[name].clone() for name in ("dq", "dk", "dv")}
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            case.graph.execute(case.pack, case.workspace)
    for fill, replay in ((0x5A, False), (0x00, True), (0xFF, True)):
        case.workspace.fill_(fill)
        for name in expected_bits:
            case.tensors[name].fill_(float("nan"))
        if replay:
            graph.replay()
        else:
            case.graph.execute(case.pack, case.workspace)
        torch.cuda.synchronize()
        for name, expected in expected_bits.items():
            got = case.tensors[name].contiguous().view(torch.uint8)
            assert torch.equal(got, expected.contiguous().view(torch.uint8)), f"{name} changed across identical executions"
    # the captured graph reads its buffers, not values fixed at capture: a changed dO reproduces a fresh fp64 reference
    generator = torch.Generator(device="cuda").manual_seed(731)
    case.tensors["do"].copy_((torch.randn(case.tensors["do"].shape, device="cuda", generator=generator) * 0.5).to(case.dt))
    graph.replay()
    torch.cuda.synchronize()
    _, _, _, *fresh = _reference64(case.tensors["q"], case.tensors["k"], case.tensors["v"], case.tensors["do"], case.keep, group=2)
    for name, ref in zip(("dq", "dk", "dv"), fresh):
        _check(name, case.tensors[name], ref, case.dt)


@requires_hopper
@pytest.mark.parametrize(
    "dt,d,causal,b,hq,hkv,sq,sk,bottom_right",
    [
        (torch.bfloat16, 128, False, 2, 4, 4, 512, 4096, False),
        (torch.float16, 64, True, 3, 8, 4, 1536, 1536, False),
        (torch.bfloat16, 64, True, 2, 8, 4, 129, 2177, True),
        (torch.bfloat16, _WIDE, True, 2, 8, 8, 1536, 1536, False),
        (torch.float16, 256, True, 2, 8, 4, 1536, 2177, True),
        # past the causal round-order limits: 65 key tiles a head, 2080 CTAs in head-major order
        (torch.bfloat16, 64, True, 1, 32, 32, 128, 8320, True),
    ],
    ids=[
        "d128-dense-256cta",
        "d64-causal-144cta",
        "d64-bottom-right-gqa-144cta",
        "d192x128-causal-192cta",
        "d256-bottom-right-gqa-288cta",
        "d64-bottom-right-head-major-2080cta",
    ],
)
def test_multiwave_grid_matches_fp64_and_repeats(dt, d, causal, b, hq, hkv, sq, sk, bottom_right):
    assert (sk + 127) // 128 * hkv * b > torch.cuda.get_device_properties(0).multi_processor_count
    case = _case(dt, d, causal, b, hq, hkv, sq, sk, bottom_right=bottom_right)
    expected = {name: case.tensors[name].clone() for name in ("dq", "dk", "dv")}
    case.workspace.fill_(0x5A)
    for name in expected:
        case.tensors[name].fill_(float("nan"))
    case.graph.execute(case.pack, case.workspace)
    torch.cuda.synchronize()
    for name, bits in expected.items():
        assert torch.equal(
            case.tensors[name].contiguous().view(torch.uint8), bits.contiguous().view(torch.uint8)
        ), f"{name} changed across identical executions"


@requires_hopper
@pytest.mark.parametrize(
    "dt,d,causal,hq,hkv,bottom_right",
    [
        (torch.bfloat16, 128, True, 4, 2, False),
        (torch.float16, 64, False, 4, 4, False),
        (torch.bfloat16, 64, True, 4, 4, False),
        (torch.float16, 128, False, 4, 2, False),
        (torch.float16, 64, True, 4, 2, True),
        (torch.bfloat16, 128, True, 4, 2, True),
        (torch.bfloat16, _WIDE, True, 4, 2, False),
        (torch.float16, _WIDE, False, 4, 4, False),
        (torch.bfloat16, 256, True, 4, 2, False),
        (torch.float16, 256, False, 4, 4, False),
    ],
    ids=[
        "bf16-d128-causal-gqa",
        "fp16-d64-dense-mha",
        "bf16-d64-causal-mha",
        "fp16-d128-dense-gqa",
        "fp16-d64-bottom-right",
        "bf16-d128-bottom-right",
        "bf16-d192x128-causal-gqa",
        "fp16-d192x128-dense-mha",
        "bf16-d256-causal-gqa",
        "fp16-d256-dense-mha",
    ],
)
def test_batch_invariance(dt, d, causal, hq, hkv, bottom_right):
    b, sq, sk = 3, 320, 449 if bottom_right else 257
    case = _case(dt, d, causal, b, hq, hkv, sq, sk, bottom_right=bottom_right)
    inputs = {name: case.tensors[name].clone() for name in ("q", "k", "v", "o", "do", "stats")}
    grads = {name: case.tensors[name].clone() for name in ("dq", "dk", "dv")}

    def bits(tensor):
        return tensor.contiguous().view(torch.uint8)

    for order in ([2, 0, 1], [0, 0, 2], [1, 1, 1]):
        for name, source in inputs.items():
            case.tensors[name].copy_(source[order])
        for name in grads:
            case.tensors[name].fill_(float("nan"))
        case.graph.execute(case.pack, case.workspace)
        torch.cuda.synchronize()
        for name, expected in grads.items():
            assert torch.equal(bits(case.tensors[name]), bits(expected[order])), f"{name} depends on the batch order {order}"
    # the same sequence declared alone
    dqk, dv = _dims(d)
    graph, refs, outputs = _build_graph(
        b=1,
        hq=hq,
        hkv=hkv,
        sq=sq,
        skv=sk,
        d=dqk,
        d_v=dv,
        dt=dt,
        use_causal_mask=causal and not bottom_right,
        use_causal_mask_bottom_right=bottom_right,
        scale="default",
        use_deterministic_algorithm=True,
    )
    select_engine(graph, _ENGINE)
    graph.check_support()
    graph.build_plans()
    refs.update(zip(("dq", "dk", "dv"), outputs))
    single = {name: _bshd_empty(1, grads[name].shape[2], grads[name].shape[1], grads[name].shape[3], dt, fill=float("nan")) for name in grads}
    pack = {refs[name]: inputs[name][1:2].clone() for name in inputs}
    pack.update({refs[name]: single[name] for name in single})
    graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    for name, expected in grads.items():
        assert torch.equal(bits(single[name]), bits(expected[1:2])), f"{name} depends on the batch size"


@requires_hopper
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "unmasked"])
@pytest.mark.parametrize("d", [128, _WIDE, 256], ids=["d128", "d192x128", "d256"])
def test_runtime_scale_changes_between_executes(d, causal):
    """One plan of a graph whose attn_scale is a pass-by-value FP32 tensor (the form TransformerEngine binds) runs with scales
    that change between executes, negative and zero included. Each matches fp64; each nonzero one also matches the plan of a
    graph declaring the same scale statically, byte for byte."""
    dt, (dqk, dv) = torch.bfloat16, _dims(d)
    b, hq, hkv, sq, sk = 2, 4, 2, 257, 385
    tensors, _, keep = _tensors(dt, d, causal, b, hq, hkv, sq, sk)

    def build(scale):
        graph, refs, outputs = _build_graph(
            b=b, hq=hq, hkv=hkv, sq=sq, skv=sk, d=dqk, d_v=dv, dt=dt, use_causal_mask=causal, scale=scale, use_deterministic_algorithm=True
        )
        select_engine(graph, _ENGINE)
        graph.check_support()
        graph.build_plans()
        refs.update(zip(("dq", "dk", "dv"), outputs))
        return graph, refs, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    def run(graph, refs, workspace, value=None):
        pack = {refs[n]: tensors[n] for n in ("q", "k", "v", "o", "do", "stats", "dq", "dk", "dv")}
        if value is not None:
            pack[refs["attn_scale"]] = torch.full((1, 1, 1, 1), value, dtype=torch.float32)
        for name in ("dq", "dk", "dv"):
            tensors[name].fill_(float("nan"))
        graph.execute(pack, workspace)
        torch.cuda.synchronize()
        return {name: tensors[name].clone() for name in ("dq", "dk", "dv")}

    runtime = build("runtime")
    for scale in (dqk**-0.5, 2 * dqk**-0.5, -(dqk**-0.5), 0.0):
        o64, lse, _, *expected = _reference64(tensors["q"], tensors["k"], tensors["v"], tensors["do"], keep, group=hq // hkv, scale=scale)
        tensors["o"].copy_(o64)
        tensors["stats"].copy_(lse.float().unsqueeze(-1))
        got = run(*runtime, scale)
        for name, want in zip(("dq", "dk", "dv"), expected):
            _check(name, got[name], want, dt)
        if scale != 0.0:
            static = run(*build(scale))
            for name in got:
                assert torch.equal(got[name].view(torch.uint8), static[name].view(torch.uint8)), f"scale {scale}: {name} differs from the static plan"


@requires_hopper
@pytest.mark.parametrize("d", [64, 128, _WIDE, 256], ids=["d64", "d128", "d192x128", "d256"])
@pytest.mark.parametrize("layout", ["bs3hd", "sb3hd", "bshd_bs2hd"])
def test_packed_views_bind_as_declared(layout, d):
    """TransformerEngine binds Q / K / V and dQ / dK / dV as strided slices of one interleaved buffer (``bs3hd`` / ``sb3hd``, or
    Q apart and K / V in ``bs2hd``), each declared (B, H, S, D) with its own strides; O and dO follow the leading layout."""
    dt, (dqk, dv) = torch.bfloat16, _dims(d)
    b, h, s = 2, 4, 257
    gen = torch.Generator(device="cpu").manual_seed(11)
    lead = (s, b) if layout.startswith("sb") else (b, s)

    def bhsd(t):
        return t.permute(1, 2, 0, 3) if layout.startswith("sb") else t.permute(0, 2, 1, 3)

    def buffer(widths, fill):
        # one buffer holding ``len(widths)`` interleaved slots per token and head group; slot i has width widths[i]
        if fill is None:
            buf = torch.randn(*lead, h, sum(widths), generator=gen).to(device="cuda", dtype=dt)
        else:
            buf = torch.full((*lead, h, sum(widths)), fill, device="cuda", dtype=dt)
        starts = [sum(widths[:i]) for i in range(len(widths))]
        if len(set(widths)) == 1:  # [.., n, h, d]: slots are whole head groups apart, as TransformerEngine packs them
            buf = buf.view(*lead, len(widths), h, widths[0])
            return [bhsd(buf[:, :, i]) for i in range(len(widths))]
        return [bhsd(buf[..., st : st + w]) for st, w in zip(starts, widths)]

    def operands(fill=None):
        if layout == "bshd_bs2hd" or dqk != dv:
            return buffer([dqk], fill) + buffer([dqk, dv], fill)
        return buffer([dqk, dqk, dv], fill)

    q, k, v = operands()
    dq, dk, dv_ = operands(float("nan"))
    (do,), (o,) = buffer([dv], None), buffer([dv], 0.0)
    keep = _causal_keep(s, s)
    o64, lse, _, *expected = _reference64(q, k, v, do, keep)
    o.copy_(o64)
    tensors = dict(q=q, k=k, v=v, o=o, do=do, stats=lse.float().unsqueeze(-1).contiguous(), dq=dq, dk=dk, dv=dv_)
    strides = {name: (lambda shape, t=t: list(t.stride())) for name, t in tensors.items() if name != "stats"}
    graph, refs, outputs = _build_graph(b=b, hq=h, hkv=h, sq=s, skv=s, d=dqk, d_v=dv, dt=dt, use_causal_mask=True, stride_fn=strides)
    select_engine(graph, _ENGINE)
    graph.check_support()
    graph.build_plans()
    refs.update(zip(("dq", "dk", "dv"), outputs))
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    graph.execute({refs[n]: t for n, t in tensors.items()}, workspace)
    torch.cuda.synchronize()
    for name, want in zip(("dq", "dk", "dv"), expected):
        _check(name, tensors[name], want, dt)


@requires_hopper
def test_three_launches_without_allocation_or_sync():
    case = _case(torch.bfloat16, 64, True, 2, 3, 3, 257, 385)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.set_sync_debug_mode("error")
    try:
        case.graph.execute(case.pack, case.workspace)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.cuda.memory_allocated() == before
    names = cuda_launch_names(lambda: case.graph.execute(case.pack, case.workspace))
    if names is None:
        pytest.skip("the profiler records no CUDA activity on this device")
    assert len(names[0]) == 3, names[0]
    for name, expected in zip(names[0], ("dot_do_o_kernel", "bprop_sm90_kernel", "cast_dq_d128_kernel")):
        assert expected in name, names[0]


@requires_hopper
def test_sequence_lengths_share_one_compiled_artifact(monkeypatch):
    """Two sequence lengths build one artifact: the extents, strides and workspace offsets are runtime arguments. An extension
    whose binder cannot frame them gets the artifact specialized on S (its own key) with the same raw bits."""
    from cudnn import _pybind_module
    from cudnn.sdpa.bwd.kernels.sm90 import prepared_host

    keys = []
    compile_cached = prepared_host.compile_cached
    monkeypatch.setattr(prepared_host, "compile_cached", lambda *a, **k: keys.append(k["cache_key"]) or compile_cached(*a, **k))
    runs = [_case(torch.bfloat16, 128, True, 2, 3, 3, s, s) for s in (500, 700)]
    assert len(keys) == 2 and keys[0] == keys[1], "a new sequence length recompiled the chain"

    binder = _pybind_module._SdpaBwdBinder

    class OlderBinder:  # an extension built before runtime_ints: same binder, no capability
        supports_zero_workspace = True

        def __new__(cls, spec, declared):
            return binder(spec, declared)

    monkeypatch.setattr(_pybind_module, "_SdpaBwdBinder", OlderBinder)
    static = _case(torch.bfloat16, 128, True, 2, 3, 3, 700, 700)
    assert keys[2] != keys[1]
    for name in ("dq", "dk", "dv"):
        got, want = runs[1].tensors[name], static.tensors[name]
        assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)), f"{name} differs from the S-specialized artifact"


@pytest.mark.cpu_only_test
def test_group_split_choice():
    """The split divides the head ratio, leaves MHA alone and splits an under-filled GQA grid."""
    from cudnn.sdpa.bwd.d128_contract import relay_group_splits

    for d in (64, 128, 192, 256):
        for ratio in (1, 2, 3, 4, 8, 16):
            for s in (1, 129, 877, 4096):
                for offset in (None, 0):
                    picks = {relay_group_splits(b, 2, s, s, d, ratio, 132, offset) for b in (1, 4, 32)}
                    assert all(ratio % p == 0 for p in picks)
                    assert ratio > 1 or picks == {1}
    assert relay_group_splits(1, 3, 877, 877, 128, 16, 132) > 1
    assert relay_group_splits(1, 2, 1024, 1024, 128, 16, 132, 0) > 1


@requires_hopper
@pytest.mark.parametrize("deterministic", [True, False], ids=["deterministic", "default"])
@pytest.mark.parametrize("d,causal", [(128, True), (64, False), (_WIDE, True), (256, False)], ids=["d128-causal", "d64", "d192x128-causal", "d256"])
def test_split_group_matches_fp64_and_repeats_dk_dv(d, causal, deterministic):
    """A default request on an under-filled GQA grid splits each KV head's query heads across CTAs: their fp32 dK / dV partial
    planes fold in plane order after the main kernel, so dK and dV still repeat bitwise. A deterministic request keeps one CTA
    per key tile (the split follows the batch count) and repeats dQ too."""
    case = _case(torch.bfloat16, d, causal, 1, 16, 2, 385, 385, deterministic=deterministic)
    names = cuda_launch_names(lambda: case.graph.execute(case.pack, case.workspace))
    if names is not None:
        assert sum("fold_dkv" in name for name in names[0]) == (0 if deterministic else 2), names[0]
    torch.cuda.synchronize()
    repeat = ("dq", "dk", "dv") if deterministic else ("dk", "dv")
    first = {name: case.tensors[name].clone() for name in repeat}
    case.workspace.fill_(0x5A)
    for name in ("dq", "dk", "dv"):
        case.tensors[name].fill_(float("nan"))
    case.graph.execute(case.pack, case.workspace)
    torch.cuda.synchronize()
    _check_case(case)
    for name, expected in first.items():
        assert torch.equal(case.tensors[name].contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)), f"{name} changed across executions"


def _adapter(b, hq, hkv, s, d, **kw):
    from cudnn.sdpa.bwd.api_dsl_sm90 import SdpaBwdDslSm90

    dt = torch.bfloat16

    def empty(h):
        return _bshd_empty(b, s, h, d, dt)

    tensors = dict(
        q=empty(hq),
        k=empty(hkv),
        v=empty(hkv),
        o=empty(hq),
        do=empty(hq),
        stats=torch.zeros(b, hq, s, 1, device="cuda"),
        dq=empty(hq),
        dk=empty(hkv),
        dv=empty(hkv),
    )
    return SdpaBwdDslSm90(**{"sample_" + name: value for name, value in tensors.items()}, deterministic=True, **kw)


@requires_hopper
@pytest.mark.parametrize(
    "kw,token",
    [
        (dict(window_size_left=128), "sliding"),
        (dict(causal_bottom_right=True, is_causal=False), "bottom-right"),
        (dict(hkv=3), "integral head ratio"),
        (dict(d=96), "D_QK, D_V"),
        (dict(scale_softmax=float("inf")), "finite"),
        (dict(b=65536, hq=1, hkv=1, s=2, d=64), "65535"),
        (dict(hq=65536, hkv=65536, s=2, d=64), "65535"),
    ],
)
def test_adapter_declines_by_name(kw, token):
    kw = dict(kw)
    api = _adapter(kw.pop("b", 1), kw.pop("hq", 4), kw.pop("hkv", 4), kw.pop("s", 128), kw.pop("d", 128), **kw)
    with pytest.raises(NotImplementedError, match=token):
        api.check_support()


@requires_hopper
def test_adapter_accepts_the_grid_limit():
    _adapter(65535, 1, 1, 2, 64).check_support()
