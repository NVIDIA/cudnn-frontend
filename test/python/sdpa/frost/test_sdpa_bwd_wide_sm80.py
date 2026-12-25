# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wide half backward off the SM120 line: the SM120 wide body on cc 8.0, 8.6, 8.9, 9.0, 10.0, 10.3 and 10.7 (D_QK or D_V
above 256, D_QK up to 576, D_V up to 512). The (576, 512) geometry and the wider-value-head checks also run on the SM120 line.

The declaration cases need no GPU of the family; the GPU cases check every gradient against an FP64 reference.
"""

import math

import pytest
import torch

from frost_test_utils import _SM, requires_dsl
from test_sdpa_bwd_dsl_sm107 import _bshd_empty, _build_graph, _causal_keep, _check, _decline_reason, _reference64

pytestmark = [pytest.mark.L0, requires_dsl]
_ROWS = {80: ("sdpa_bwd_sm80", "sdpa_bwd_sm80_f16_two_subgroup"), 86: ("sdpa_bwd_sm89",), 89: ("sdpa_bwd_sm89",), 90: ("sdpa_bwd_sm90_f16_two_subgroup",)}
_OWNER = {
    80: ("sdpa_bwd_sm80_f16_two_subgroup", 20620),
    86: ("sdpa_bwd_sm89", 20635),
    89: ("sdpa_bwd_sm89", 20635),
    90: ("sdpa_bwd_sm90_f16_two_subgroup", 20639),
}
_ON_FAMILY = pytest.mark.skipif(_SM not in _ROWS, reason="requires cc 8.0, cc 8.6, cc 8.9 or cc 9.0")
_SM120_WIDE = ("sdpa_bwd_sm120_f16_two_subgroup", 20621)
_D576 = {
    100: ("sdpa_bwd_sm100_f16_two_subgroup", 20640),
    103: ("sdpa_bwd_sm100_f16_two_subgroup", 20640),
    107: ("sdpa_bwd_sm100_f16_two_subgroup", 20640),
    120: _SM120_WIDE,
    121: _SM120_WIDE,
}
_ON_D576 = pytest.mark.skipif(_SM not in _ROWS and _SM not in _D576, reason="requires cc 8.0, 8.6, 8.9, 9.0, 10.0, 10.3, 10.7, 12.0 or 12.1")


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "engine,cc", [("sdpa_bwd_sm80_f16_two_subgroup", (8, 0)), ("sdpa_bwd_sm89", (8, 6)), ("sdpa_bwd_sm89", (8, 9)), ("sdpa_bwd_sm90_f16_two_subgroup", (9, 0))]
)
@pytest.mark.parametrize(
    "d,dv,served",
    [
        (264, 264, True),
        (320, 320, True),
        (512, 512, True),
        (512, 8, True),
        (448, 128, True),
        (576, 512, True),
        (544, 256, True),
        (320, 384, True),
        (64, 384, True),
        (256, 512, True),
        (8, 264, True),
        (384, 520, False),
        (520, 520, False),
        (576, 576, False),
        (584, 512, False),
    ],
)
def test_wide_pair_admission(monkeypatch, engine, cc, d, dv, served):
    reason = _decline_reason(monkeypatch, engine=engine, cc=cc, d=d, d_v=dv)
    assert (reason is None) == served, reason


@pytest.mark.cpu_only_test
def test_cc_9_0_row_serves_every_pair_of_the_body(monkeypatch):
    """The cc 9.0 row runs the SM80 two-subgroup body from D8 up, D_V > D_QK included up to D256; other parts decline."""
    for d, dv in ((256, 256), (128, 128), (192, 128), (64, 128), (8, 256), (160, 160)):
        assert _decline_reason(monkeypatch, engine="sdpa_bwd_sm90_f16_two_subgroup", cc=(9, 0), d=d, d_v=dv) is None, (d, dv)
    for cc in ((8, 0), (10, 0), (12, 0)):
        assert _decline_reason(monkeypatch, engine="sdpa_bwd_sm90_f16_two_subgroup", cc=cc, d=512, d_v=512) is not None
    assert _decline_reason(monkeypatch, engine="sdpa_bwd_sm90_f16_two_subgroup", cc=(9, 0), d=512, d_v=512, bias=True) is not None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "engine,cc", [("sdpa_bwd_sm80_f16_two_subgroup", (8, 0)), ("sdpa_bwd_sm89", (8, 6)), ("sdpa_bwd_sm89", (8, 9)), ("sdpa_bwd_sm90_f16_two_subgroup", (9, 0))]
)
def test_wide_adapter_is_the_sm120_wide_body(engine, cc):
    from cudnn.sdpa.bwd.api_dsl_sm120_wide import SdpaBwdDslSm120Wide
    from cudnn.sdpa.bwd.api_dsl_sm80_wide import SdpaBwdDslSm80Wide
    from cudnn.sdpa.bwd.api_dsl_sm90_wide import SdpaBwdDslSm90Wide
    from cudnn.sdpa.bwd.sm120_wide_contract import SM80_WIDE_PARTS, SM90_WIDE_PARTS

    for adapter in (SdpaBwdDslSm80Wide, SdpaBwdDslSm90Wide):
        assert issubclass(adapter, SdpaBwdDslSm120Wide)
        assert adapter._native_template_overrides == SdpaBwdDslSm120Wide._native_template_overrides
    assert cc in SM80_WIDE_PARTS + SM90_WIDE_PARTS


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize(
    "d,dv,served",
    [
        (576, 512, True),
        (544, 256, True),
        (520, 8, True),
        (512, 512, True),
        (320, 320, True),
        (128, 128, True),
        (64, 128, True),
        (64, 384, True),
        (384, 512, True),
        (256, 520, False),
        (576, 576, False),
        (584, 512, False),
    ],
)
def test_d576_row_admission(monkeypatch, cc, d, dv, served):
    """cc 10.0 / 10.3 / 10.7: the row runs the SM80 two-subgroup body on every pair up to (576, 512)."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)
    reason = _decline_reason(monkeypatch, engine="sdpa_bwd_sm100_f16_two_subgroup", cc=cc, d=d, d_v=dv)
    assert (reason is None) == served, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(9, 0), (10, 6), (11, 0), (12, 0)])
def test_d576_row_declines_other_parts(monkeypatch, cc):
    assert _decline_reason(monkeypatch, engine="sdpa_bwd_sm100_f16_two_subgroup", cc=cc, d=576, d_v=512) is not None


def _owner():
    """The engine that owns a wide graph on this part: ``(names for select_engine, owner name, public id)``."""
    if _SM in _D576:
        return (_D576[_SM][0],), *_D576[_SM]
    return _ROWS[_SM], *_OWNER[_SM]


def _dense_case(dt, dqk, dv, causal, bottom_right, b, hq, hkv, sq, sk, seed=11, scale=None):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def draw(s, h, width):
        return torch.randn(b, s, h, width, generator=gen).to(device="cuda", dtype=dt).permute(0, 2, 1, 3)

    q, k, v, do = draw(sq, hq, dqk), draw(sk, hkv, dqk), draw(sk, hkv, dv), draw(sq, hq, dv)
    keep = _causal_keep(sq, sk, bottom_right=bottom_right) if causal else None
    o64, lse, _, *expected = _reference64(q, k, v, do, keep, group=hq // hkv, scale=scale)
    tensors = dict(q=q, k=k, v=v, do=do, o=_bshd_empty(b, sq, hq, dv, dt).copy_(o64), stats=lse.float().unsqueeze(-1).contiguous())
    tensors.update(
        dq=_bshd_empty(b, sq, hq, dqk, dt, fill=float("nan")),
        dk=_bshd_empty(b, sk, hkv, dqk, dt, fill=float("nan")),
        dv=_bshd_empty(b, sk, hkv, dv, dt, fill=float("nan")),
    )
    from frost_test_utils import select_engine

    graph, refs, outputs = _build_graph(
        b=b, hq=hq, hkv=hkv, sq=sq, skv=sk, d=dqk, d_v=dv, dt=dt,
        use_causal_mask=causal and not bottom_right, use_causal_mask_bottom_right=bottom_right, scale="default" if scale is None else scale,
    )  # fmt: skip
    select_engine(graph, _owner()[0])
    graph.check_support()
    graph.build_plans()
    refs.update(zip(("dq", "dk", "dv"), outputs))
    workspace = torch.full((max(graph.get_workspace_size(), 1),), 0xA5, dtype=torch.uint8, device="cuda")
    graph.execute({refs[n]: value for n, value in tensors.items()}, workspace)
    torch.cuda.synchronize()
    for name, want in zip(("dq", "dk", "dv"), expected):
        _check(name, tensors[name], want, dt)


@_ON_FAMILY
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "d,causal,bottom_right,hq,hkv,sq,sk",
    [
        ((264, 264), False, False, 2, 2, 129, 65),
        ((320, 320), True, False, 4, 4, 300, 300),
        ((512, 512), True, True, 8, 2, 257, 513),
        ((512, 256), True, False, 4, 1, 64, 200),
        ((448, 128), False, False, 6, 2, 193, 257),
        ((512, 8), True, True, 2, 2, 77, 300),
    ],
    ids=["d264-dense-tail", "d320-causal", "d512-gqa-bottom-right", "d512x256-mqa-causal", "d448x128-6of2", "d512x8-bottom-right"],
)
def test_wide_dense_matches_fp64(dt, d, causal, bottom_right, hq, hkv, sq, sk):
    _dense_case(dt, d[0], d[1], causal, bottom_right, 2, hq, hkv, sq, sk)


@_ON_D576
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "d,causal,bottom_right,hq,hkv,sq,sk",
    [((576, 512), True, True, 8, 2, 257, 513), ((544, 256), False, False, 2, 2, 129, 65), ((576, 8), True, False, 4, 1, 64, 200)],
    ids=["d576x512-gqa-bottom-right", "d544x256-dense-tail", "d576x8-mqa-causal"],
)
def test_d576_dense_matches_fp64(dt, d, causal, bottom_right, hq, hkv, sq, sk):
    """Above D_QK 512 the body computes on its (576, 512) geometry."""
    _dense_case(dt, d[0], d[1], causal, bottom_right, 2, hq, hkv, sq, sk)


@_ON_D576
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "d,causal,bottom_right,hq,hkv,sq,sk",
    [((64, 384), True, False, 4, 4, 300, 300), ((256, 512), True, True, 8, 2, 257, 513), ((384, 512), False, False, 2, 2, 129, 65)],
    ids=["d64x384-causal", "d256x512-gqa-bottom-right", "d384x512-dense-tail"],
)
def test_wide_value_head_wider_than_query_head_matches_fp64(dt, d, causal, bottom_right, hq, hkv, sq, sk):
    """A value head above 256 that is wider than the query head computes on the (512, 512) geometry."""
    _dense_case(dt, d[0], d[1], causal, bottom_right, 2, hq, hkv, sq, sk)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("scale", [-0.1, 0.0], ids=["negative-scale", "zero-scale"])
@pytest.mark.parametrize(
    "d,causal,bottom_right,hq,hkv,sq,sk",
    [
        pytest.param((320, 320), True, False, 4, 4, 300, 300, marks=_ON_FAMILY, id="d320-causal"),
        pytest.param((512, 256), True, True, 8, 2, 257, 513, marks=_ON_FAMILY, id="d512x256-gqa-bottom-right"),
        pytest.param((576, 512), False, False, 2, 2, 129, 65, marks=_ON_D576, id="d576x512-dense-tail"),
        pytest.param((544, 256), True, False, 4, 1, 64, 200, marks=_ON_D576, id="d544x256-mqa-causal"),
    ],
)
def test_wide_dense_nonpositive_scale_matches_fp64(dt, scale, d, causal, bottom_right, hq, hkv, sq, sk):
    """The wide geometries take a negative and a zero attn_scale over the mask-free tail, the diagonal and the
    bottom-right diagonal; at zero the reference dQ and dK are exactly zero."""
    _dense_case(dt, d[0], d[1], causal, bottom_right, 2, hq, hkv, sq, sk, scale=scale)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "engine,cc",
    [
        ("sdpa_bwd_sm80_f16_two_subgroup", (8, 0)),
        ("sdpa_bwd_sm89", (8, 6)),
        ("sdpa_bwd_sm89", (8, 9)),
        ("sdpa_bwd_sm90_f16_two_subgroup", (9, 0)),
        ("sdpa_bwd_sm100_f16_two_subgroup", (10, 0)),
    ],
)
@pytest.mark.parametrize("d", [64, 256, 512])
def test_single_query_graph_admission(monkeypatch, engine, cc, d):
    """S_q == 1 is served by the two-subgroup body on every part that runs it."""
    assert _decline_reason(monkeypatch, engine=engine, cc=cc, d=d, d_v=d, sq=1) is None


@pytest.mark.skipif(_SM not in (80, 86, 89, 90, 100, 103, 107), reason="requires cc 8.0, 8.6, 8.9, 9.0, 10.0, 10.3 or 10.7")
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [64, 256, 512])
def test_single_query_graph_matches_fp64(dt, d):
    _dense_case(dt, d, d, True, True, 2, 2, 2, 1, 300)


@_ON_FAMILY
@pytest.mark.parametrize("d,dv", [(320, 320), (512, 256)])
@pytest.mark.parametrize("causal", [False, True], ids=["mask-free", "causal"])
def test_wide_packed_backward_matches_fp64(monkeypatch, d, dv, causal):
    _packed_case(monkeypatch, d, dv, causal)


@_ON_D576
@pytest.mark.parametrize("causal", [False, True], ids=["mask-free", "causal"])
def test_d576_packed_backward_matches_fp64(monkeypatch, causal):
    _packed_case(monkeypatch, 576, 512, causal)


@_ON_D576
@pytest.mark.parametrize("causal", [False, True], ids=["mask-free", "causal"])
def test_wide_value_head_wider_than_query_head_packed_matches_fp64(monkeypatch, causal):
    _packed_case(monkeypatch, 128, 384, causal)


def _packed_case(monkeypatch, d, dv, causal):
    """Packed THD through the torch operator: the lse goes in packed and is declared the way the serving plan reads it."""
    from cudnn.sdpa.fwd import torch_op

    monkeypatch.setattr(torch_op, "_graph_cache", {})
    monkeypatch.setattr(torch_op, "_unsupported", {})
    lens, hq, hkv, dt = [200, 77, 129], 4, 2, torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(5)
    total = sum(lens)
    cu = torch.tensor([0, lens[0], lens[0] + lens[1], total], dtype=torch.int32, device="cuda")
    q, do = (torch.randn(total, hq, w, generator=gen).to("cuda", dt) for w in (d, dv))
    k, v = (torch.randn(total, hkv, w, generator=gen).to("cuda", dt) for w in (d, dv))
    q64, k64, v64 = (t.double().requires_grad_(True) for t in (q, k, v))
    outs, lses, start = [], [], 0
    for n in lens:
        qs = q64[start : start + n].transpose(0, 1)
        ks = k64[start : start + n].transpose(0, 1).repeat_interleave(hq // hkv, 0)
        vs = v64[start : start + n].transpose(0, 1).repeat_interleave(hq // hkv, 0)
        s = qs @ ks.transpose(1, 2) / math.sqrt(d)
        if causal:
            s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
        outs.append((torch.softmax(s, -1) @ vs).transpose(0, 1))
        lses.append(torch.logsumexp(s, -1).transpose(0, 1))
        start += n
    o64 = torch.cat(outs)
    want = torch.autograd.grad(o64, (q64, k64, v64), do.double())
    o = o64.detach().to(dt)
    lse = torch.cat(lses).detach().float().unsqueeze(-1).contiguous()
    got = torch.ops.cudnn.sdpa_bwd(
        do, q, k, v, o, lse, 1 / math.sqrt(d), is_causal=causal,
        cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max(lens), max_seqlen_kv=max(lens),
    )  # fmt: skip
    torch.cuda.synchronize()
    for name, g, w in zip(("dq", "dk", "dv"), got, want):
        _check(name, g, w, dt)


def _graph_case(case):
    """A packed graph of the shared THD harness pinned to this part's engine."""
    from d128_thd_test_utils import make_graph, make_workspace, variant_pack

    _, name, engine_id = _owner()
    graph, refs = make_graph(case, engine_name=name, engine_id=engine_id)
    return graph, refs, variant_pack(case, refs), make_workspace(graph.get_workspace_size())


_ON_LATER_PARTS = pytest.mark.skipif(_SM not in (90, 100, 103, 107), reason="requires cc 9.0, 10.0, 10.3 or 10.7")


@_ON_LATER_PARTS
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "d,causal,bottom_right,hq,hkv,sq,sk",
    [
        ((64, 64), True, False, 4, 4, 300, 300),
        ((256, 256), True, True, 8, 2, 257, 513),
        ((64, 128), False, False, 2, 2, 129, 65),
        ((192, 128), True, False, 4, 1, 64, 200),
    ],
    ids=["d64-causal-tail", "d256-gqa-bottom-right", "d64x128-dense-tail", "d192x128-mqa-causal"],
)
def test_two_subgroup_dense_up_to_d256_matches_fp64(dt, d, causal, bottom_right, hq, hkv, sq, sk):
    """Up to D256 the part's row runs the SM80 two-subgroup body on its flavor tiles."""
    _dense_case(dt, d[0], d[1], causal, bottom_right, 2, hq, hkv, sq, sk)


@_ON_LATER_PARTS
@pytest.mark.parametrize(
    "declared",
    [
        dict(d_qk=64, d_v=64, causal=True),
        dict(d_qk=64, d_v=128),
        dict(d_qk=256, d_v=256, kv_heads=1, causal=True, bottom_right=True, window_left=40),
        dict(d_qk=128, d_v=128, window_left=3),
        dict(d_qk=128, d_v=128, scale=-0.1, causal=True),
        dict(d_qk=256, d_v=256, scale=0.0),
        dict(d_qk=128, d_v=128, causal=True, deterministic=True),
    ],
    ids=["d64-causal", "d64x128", "d256-mqa-bottom-right-window", "d128-left-window", "d128-negative-scale", "d256-zero-scale", "d128-deterministic"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_two_subgroup_packed_up_to_d256_matches_fp64(dtype, declared):
    """Packed graphs up to D256 on the part's row: empty sequences, independent origins, every gradient against FP64."""
    from d128_thd_test_utils import check_case, make_case, poison

    case = make_case((65, 0, 130, 1), (70, 129, 140, 0), dtype=dtype, **declared)
    graph, _, pack, workspace = _graph_case(case)
    for _ in range(2):
        poison(case, workspace)
        graph.execute(pack, workspace.tensor)
        check_case(case, workspace)


@pytest.mark.skipif(_SM not in (80, 86, 89, 90, 100, 103, 107), reason="requires cc 8.0, 8.6, 8.9, 9.0, 10.0, 10.3 or 10.7")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("d", [64, 256])
def test_two_subgroup_deterministic_replay_batch_and_capture(dtype, d):
    """The wide suite's replay, batch and capture checks on the body's flavor tiles up to D256."""
    from test_sdpa_bwd_sm120_wide import check_deterministic_replay_batch_and_capture

    check_deterministic_replay_batch_and_capture(dtype, _graph_case, None, dims=(d, d))


@_ON_FAMILY
@pytest.mark.parametrize("d", [192, 256])
def test_two_subgroup_single_stage_reload_warm_stress(d):
    """The single Q/dO stage is refilled every Q-tile: after B2 while the dQ phase runs on the SM8x parts, after the dQ
    phase on SM90. Warm stress on a dense deterministic shape, after a cold check against the fp64 oracle."""
    from cudnn.sdpa.bwd.sm120_thd_contract import native_tiles
    from frost_test_utils import select_engine
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    b, hq, hkv, s, dt = 3, 16, 4, 512, torch.bfloat16  # 384 (64x64) or 768 (32x32) thread blocks: above 2 per SM on A100 and L40S
    tile_q, tile_kv = native_tiles(d, d) if _SM in (86, 89) else (64, 64)
    gen = torch.Generator(device="cpu").manual_seed(5)
    q, k, v, do = (torch.randn(b, s, h, d, generator=gen).to("cuda", dt).permute(0, 2, 1, 3) for h in (hq, hkv, hkv, hq))
    o64, lse, _, *want = _reference64(q, k, v, do, None, group=hq // hkv, scale=None)
    tensors = dict(q=q, k=k, v=v, do=do, o=_bshd_empty(b, s, hq, d, dt).copy_(o64), stats=lse.float().unsqueeze(-1).contiguous())
    grads = dict(dq=_bshd_empty(b, s, hq, d, dt), dk=_bshd_empty(b, s, hkv, d, dt), dv=_bshd_empty(b, s, hkv, d, dt))
    graph, refs, outputs = _build_graph(b=b, hq=hq, hkv=hkv, sq=s, skv=s, d=d, d_v=d, dt=dt, use_deterministic_algorithm=True)
    select_engine(graph, _owner()[0])
    graph.check_support()
    graph.build_plans()
    refs.update(zip(grads, outputs))
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    pack = {refs[n]: t for n, t in {**tensors, **grads}.items()}
    storage = {n: t.permute(0, 2, 1, 3) for n, t in grads.items()}
    assert all(t.is_contiguous() for t in storage.values())
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    for name, ref in zip(("dq", "dk", "dv"), want):
        _check(name, grads[name], ref, dt)
    refill = "late" if _SM == 90 else "early"
    assert_warm_stress(
        StressCase(
            f"sm80 two-subgroup d{d} single-stage {refill} reload", lambda: graph.execute(pack, workspace), storage, (s // tile_kv) * hq * b, s // tile_q - 1
        ),
        validation=stress_validation(),
    )


@_ON_FAMILY
@pytest.mark.parametrize(
    "dtype,deterministic,mask",
    [(torch.bfloat16, True, "br_swa"), (torch.float16, False, "causal"), (torch.bfloat16, False, "full")],
    ids=["bf16-deterministic-bottom-right-window", "fp16-causal", "bf16-unmasked"],
)
def test_wide_packed_graph_head_major_stats(dtype, deterministic, mask):
    """The SM120 line's packed graph check on this part's engine: head-major Stats, empty sequences, GQA."""
    from test_sdpa_bwd_sm120_wide import check_graph_wide_thd

    check_graph_wide_thd(dtype, deterministic, mask, _graph_case)


@_ON_FAMILY
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_wide_deterministic_replay_batch_and_capture(dtype):
    """The wide body's deterministic request on this family: the SM120 line's replay, batch and capture checks, this part's engine."""
    from test_sdpa_bwd_sm120_wide import check_deterministic_replay_batch_and_capture

    check_deterministic_replay_batch_and_capture(dtype, _graph_case, None)


@_ON_D576
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_d576_deterministic_replay_batch_and_capture(dtype):
    """The same replay, batch and capture checks on the (576, 512) geometry."""
    from test_sdpa_bwd_sm120_wide import check_deterministic_replay_batch_and_capture

    check_deterministic_replay_batch_and_capture(dtype, _graph_case, None, dims=(576, 512))


@_ON_D576
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_wide_value_head_wider_than_query_head_deterministic_replay_batch_and_capture(dtype):
    """The same replay, batch and capture checks with a value head wider than the query head."""
    from test_sdpa_bwd_sm120_wide import check_deterministic_replay_batch_and_capture

    check_deterministic_replay_batch_and_capture(dtype, _graph_case, None, dims=(256, 512))


@_ON_FAMILY
@pytest.mark.parametrize(
    "dtype,deterministic,mask,padded",
    [
        (torch.bfloat16, True, "swa", True),
        (torch.float16, True, "br_swa", True),
        (torch.bfloat16, False, "br_swa", False),
        (torch.float16, False, "full", True),
    ],
    ids=["bf16-deterministic-window-padded", "fp16-deterministic-bottom-right-window-padded", "bf16-bottom-right-window", "fp16-unmasked-padded"],
)
def test_wide_dense_padding_windows_and_deterministic_request(dtype, deterministic, mask, padded):
    """The SM120 line's dense graph check on this part's engine: padding masks, left windows, strided storage."""
    from test_sdpa_bwd_sm120_wide import check_graph_wide_dense

    check_graph_wide_dense(dtype, deterministic, mask, padded, _OWNER[_SM][0])
