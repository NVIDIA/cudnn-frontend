# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Rectangular half backward: real QK/V widths, poisoned replay and rebinding."""

import pytest
import torch

from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell, select_engine
from test_sdpa_bwd_dsl_sm107 import _bshd_empty, _build_graph, _causal_keep, _check, _reference64

pytestmark = [pytest.mark.L0, requires_dsl]
_ENGINE = "sdpa_bwd_sm100_d256"


@requires_pre_rubin_blackwell
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("fused", [False, True], ids=["raw-legacy", "raw-fused"])
def test_rectangular_raw_stage2_frame(dt, fused):
    """The default raw frame stays usable; fusion appends its explicit dK output."""
    from cudnn.frost.template_loader import load_template
    from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_FP16
    from cudnn.sdpa.bwd.api_dsl import _sm100_kernel_path
    from cudnn.sdpa.bwd.config_d256_2x2 import TemplateParams2x2

    b, h, sq, sk = 2, 2, 256, 512
    params = TemplateParams2x2(
        datapath_2x2_profile=1, head_dim_qk=192, head_dim_v=128, dtype_qkv=DTYPE_BF16 if dt == torch.bfloat16 else DTYPE_FP16, fuse_dk=fused
    )
    mod = load_template(_sm100_kernel_path("sm100/d256_f16_2x2/kernel.py"), params, tag="d192_raw_frame")
    fn = mod.compile(b=b, qh=h, kh=h, sq=sq, skv=sk)
    gen = torch.Generator(device="cpu").manual_seed(81)

    def draw(rows, dim):
        return torch.randn(b, rows, h, dim, generator=gen).to(device="cuda", dtype=dt)

    q, k, v, do = draw(sq, 192), draw(sk, 192), draw(sk, 128), draw(sq, 128)
    qh, kh, vh, doh = (x.permute(0, 2, 1, 3) for x in (q, k, v, do))
    keep = _causal_keep(sq, sk, causal=False)
    o64, lse64, _, _, dk_ref, dv_ref = _reference64(qh, kh, vh, doh, keep, 1)
    delta = (o64 * doh.double()).sum(-1).float().contiguous()
    ds = torch.full((b, h, sk, sq), float("nan"), device="cuda", dtype=dt)
    dv = torch.full_like(v, float("nan"))
    dk = torch.full_like(k, float("nan"))
    lens = torch.full((b,), sk, dtype=torch.int32, device="cuda")
    extra = {"dk_tensor": dk} if fused else {}

    def execute():
        fn(
            q,
            do,
            k,
            v,
            dv,
            ds,
            lse64.float().contiguous(),
            delta,
            lens,
            (b, h, h, sq, sk, h, b, sq, sk),
            192**-0.5,
            0,
            0,
            stream=torch.cuda.current_stream().cuda_stream,
            **extra,
        )

    execute()
    torch.cuda.synchronize()
    _check("dV", dv.permute(0, 2, 1, 3), dv_ref, dt)
    assert torch.isfinite(ds).all()
    if fused:
        _check("dK", dk.permute(0, 2, 1, 3), dk_ref, dt)
    else:
        assert torch.isnan(dk).all()


@requires_pre_rubin_blackwell
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "sq,sk,hk,causal,br,left,budget",
    [
        (256, 512, 4, False, False, None, None),
        (257, 385, 2, True, True, None, None),
        (257, 513, 1, True, False, 128, None),
        (257, 385, 2, False, False, 128, None),
        (257, 385, 4, True, False, None, None),
        (512, 512, 2, True, False, None, 1 << 20),
        (512, 512, 1, False, False, None, 1 << 19),
    ],
    ids=["dense", "gqa-tail-br", "mqa-window", "window-noncausal", "mha-tail", "chunk-partials", "head-subgroups"],
)
def test_rectangular_backward_replay_and_rebind(monkeypatch, dt, sq, sk, hk, causal, br, left, budget):
    check_backward_replay_and_rebind(monkeypatch, dt, sq, sk, hk, causal, br, left, budget)


@requires_pre_rubin_blackwell
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "d,dv,sq,sk,hk,causal,br,left,deterministic",
    [
        (192, 192, 256, 512, 4, False, False, None, False),
        (192, 192, 257, 385, 2, True, True, None, False),
        (192, 192, 257, 513, 1, True, False, 128, False),
        (192, 192, 512, 512, 2, True, False, None, True),
        (256, 192, 256, 512, 4, False, False, None, False),
        (256, 192, 257, 385, 1, True, False, None, True),
        (224, 192, 257, 385, 2, True, True, None, False),
        (200, 192, 256, 512, 4, False, False, 128, False),
        (128, 128, 257, 385, 2, True, False, None, False),
        (96, 96, 256, 512, 4, False, False, None, False),
        (64, 64, 257, 385, 1, True, True, None, False),
        (32, 32, 512, 512, 2, True, False, None, True),
        (8, 8, 257, 513, 4, True, False, 128, False),
        (160, 160, 257, 385, 2, True, False, None, True),
        (128, 96, 256, 512, 4, False, False, None, False),
        (64, 32, 257, 385, 1, True, False, None, False),
        (64, 128, 257, 385, 2, True, True, None, True),
        (8, 256, 257, 385, 2, True, True, None, True),
        (72, 200, 257, 385, 2, True, True, None, True),
    ],
    ids=[
        "d192-dense",
        "d192-gqa-br",
        "d192-mqa-window",
        "d192-det",
        "d256x192-dense",
        "d256x192-mqa-det",
        "d224x192-gqa-br",
        "d200x192-window",
        "d128-gqa",
        "d96-dense",
        "d64-mqa-br",
        "d32-gqa-det",
        "d8-window",
        "d160-gqa-det",
        "d128x96-dense",
        "d64x32-mqa",
        "d64x128-gqa-br-det",
        "d8x256-gqa-br-det",
        "d72x200-gqa-br-det",
    ],
)
def test_head_pair_envelope_replay_and_rebind(monkeypatch, dt, d, dv, sq, sk, hk, causal, br, left, deterministic):
    """Dense head pairs under (256, 256), with either head the wider one, run the (256, 256) body over real-width tensor maps."""
    check_backward_replay_and_rebind(monkeypatch, dt, sq, sk, hk, causal, br, left, None, d=d, dv=dv, deterministic=deterministic)


def check_backward_replay_and_rebind(
    monkeypatch, dt, sq, sk, hk, causal, br, left, budget, *, d=192, dv=128, deterministic=False, api_type=None, engine=_ENGINE, scale=None, batch_pitch=False
):
    """Check native geometry, FP64 gradients and replay after changing data/pointers."""
    if budget is not None:
        from cudnn.sdpa.bwd import api_dsl_sm107

        monkeypatch.setattr(api_dsl_sm107, "_SM107_WS_BUDGET_BYTES", budget)
    from cudnn.sdpa.bwd.api_dsl_sm100_d256 import SdpaBwdDslSm100D256
    from cudnn.sdpa.bwd.kernels.sm107 import prepared_host

    api_type = api_type or SdpaBwdDslSm100D256
    compiled_hosts = []
    original_host = prepared_host.compile_host_f16

    native_d192 = (d, dv) == (192, 128)
    geometry = (d, dv) if native_d192 or (d, dv) == (256, 256) else (256, 256)

    def record_host(main, mm_dk, mm_dq, *args, **kwargs):
        assert (mm_dk is None) == native_d192, "D192x128 must omit the separate dK GEMM; D256 and its envelope must retain it"
        compiled_hosts.append(main)
        return original_host(main, mm_dk, mm_dq, *args, **kwargs)

    monkeypatch.setattr(prepared_host, "compile_host_f16", record_host)

    compiled_geometry = []
    original_compile = api_type._compile_plan

    def record_compile(api, main, mm_dk, mm_dq):
        compiled_geometry.append((main.CFG.TILE_K, main.CFG.TILE_O))
        assert compiled_geometry[-1] == geometry, "native pairs compile their own geometry; envelope pairs the (256, 256) body"
        assert bool(main.CFG.FUSE_DK) == native_d192
        for stage3 in (mm_dk, mm_dq):
            if stage3 is None:
                continue
            assert stage3.PARAMS.cgrp_tile_mn == ((128, 192) if native_d192 else (256, 256))
            assert stage3.cta_group == (1 if native_d192 else 2)
        return original_compile(api, main, mm_dk, mm_dq)

    monkeypatch.setattr(api_type, "_compile_plan", record_compile)
    b, hq = 2, 4
    keep = _causal_keep(sq, sk, causal=causal, bottom_right=br, left=left)
    kwargs = dict(use_deterministic_algorithm=deterministic)
    if causal:
        kwargs["use_causal_mask_bottom_right" if br else "use_causal_mask"] = True
    if left is not None:
        kwargs["diagonal_band_left_bound"] = left
    if scale is not None:
        kwargs["scale"] = scale
    if batch_pitch:
        kwargs["stride_fn"] = lambda shape: [(shape[2] + 17) * shape[1] * shape[3], shape[3], shape[1] * shape[3], 1]
    g, ports, grad_ports = _build_graph(b=b, hq=hq, hkv=hk, sq=sq, skv=sk, d=d, d_v=dv, dt=dt, **kwargs)
    select_engine(g, engine)
    g.check_support()
    g.build_plans()
    assert compiled_geometry
    assert compiled_hosts
    assert g._compiled_plans[g._plan_index]._prepared is not None
    ws = torch.empty(max(1, g.get_workspace_size()), dtype=torch.uint8, device="cuda")
    padding = []

    def empty(s, h, dim):
        if not batch_pitch:
            return _bshd_empty(b, s, h, dim, dt)
        storage = torch.full((b, s + 17, h, dim), -31, device="cuda", dtype=dt)
        padding.append((storage, s))
        return storage[:, :s].permute(0, 2, 1, 3)

    grads = (empty(sq, hq, d), empty(sk, hk, d), empty(sk, hk, dv))

    def inputs(seed):
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def draw(s, h, dim):
            value = torch.randn(b, s, h, dim, generator=gen).to(device="cuda", dtype=dt).permute(0, 2, 1, 3)
            return empty(s, h, dim).copy_(value) if batch_pitch else value

        q, k, v, do = draw(sq, hq, d), draw(sk, hk, d), draw(sk, hk, dv), draw(sq, hq, dv)
        o64, lse64, dead, *refs = _reference64(q, k, v, do, keep, hq // hk, scale=scale)
        o = empty(sq, hq, dv)
        o.copy_(o64.to(dt))
        stats = lse64.float().masked_fill(dead, 0).unsqueeze(-1).contiguous()
        return dict(q=q, k=k, v=v, do=do, o=o, stats=stats), refs

    def pack(values):
        return {**{ports[name]: value for name, value in values.items()}, **dict(zip(grad_ports, grads))}

    def poison():
        ws.fill_(255)
        for grad in grads:
            grad.fill_(float("nan"))

    def check(refs):
        for name, got, ref in zip(("dQ", "dK", "dV"), grads, refs):
            _check(name, got, ref, dt)
        for storage, live in padding:
            assert (storage[:, live:] == -31).all(), "physical batch padding changed"

    values, refs = inputs(31)
    bindings = pack(values)
    poison()
    g.execute(bindings, ws)
    torch.cuda.synchronize()
    check(refs)
    if deterministic:
        expected = [grad.clone() for grad in grads]
        for _ in range(2):
            poison()
            g.execute(bindings, ws)
            torch.cuda.synchronize()
            check(refs)
            for got, want in zip(grads, expected):
                assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture, stream=stream):
            g.execute(bindings, ws)
        torch.cuda.current_stream().wait_stream(stream)
        fresh, fresh_refs = inputs(47)
        for name, value in values.items():
            value.copy_(fresh[name])
        poison()
        capture.replay()
        torch.cuda.synchronize()
        check(fresh_refs)
        expected = [grad.clone() for grad in grads] if deterministic else None
        poison()
        g.execute(pack(fresh), ws)
        torch.cuda.synchronize()
        check(fresh_refs)
        if deterministic:
            for got, want in zip(grads, expected):
                assert torch.equal(got.view(torch.int16), want.view(torch.int16)), "rebind differs from retained replay"
            poison()
            capture.replay()
            torch.cuda.synchronize()
            check(fresh_refs)
            for got, want in zip(grads, expected):
                assert torch.equal(got.view(torch.int16), want.view(torch.int16)), "retained replay changed raw gradient bits"
    finally:
        capture.reset()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "d,dv,thd,served",
    [
        (192, 128, False, True),
        (192, 128, True, True),
        (128, 128, False, True),
        (128, 128, True, True),
        (192, 192, False, True),
        (192, 192, True, True),
        (256, 192, False, True),
        (224, 192, False, True),
        (160, 160, False, True),
        (256, 160, False, True),
        (192, 136, False, True),
        (256, 128, False, True),
        (64, 64, False, True),
        (64, 64, True, True),
        (8, 8, False, True),
        (64, 32, False, True),
        (64, 128, False, True),
        (8, 256, True, True),
        (60, 60, False, False),
        (264, 264, False, False),
        (256, 256, False, True),
    ],
)
def test_exact_head_pair_admission(monkeypatch, d, dv, thd, served):
    from test_sdpa_bwd_d256_sm100 import _decline_reason

    reason = _decline_reason(monkeypatch, d=d, d_v=dv, thd=thd)
    assert (reason is None) == served, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "d,h_kv,dtype",
    [
        (64, 2, "BFLOAT16"),
        (128, 2, "HALF"),
        (128, 1, "BFLOAT16"),
        (128, 1, "HALF"),
        (64, 1, "BFLOAT16"),
        (96, 2, "BFLOAT16"),
    ],
    ids=["d64-mha", "d128-mha-fp16", "d128-mqa-bf16", "d128-mqa-fp16", "d64-mqa", "d96-mha"],
)
def test_envelope_pair_lists_after_the_rows_native_to_it(monkeypatch, d, h_kv, dtype):
    """The (256, 256) body serves a smaller dense pair last among the rows written for the part: the rows native to
    that pair, when one accepts the graph, stay ahead of it. Only the SM80 body's row trails it."""
    import cudnn
    from cudnn.sdpa.bwd import engines, heuristics
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    monkeypatch.setattr(engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    facts = SdpaGraphFacts(is_backward=True, b=2, h_q=2, h_kv=h_kv, s_q=256, s_kv=256, d_qk=d, d_v=d, dtype=getattr(cudnn.data_type, dtype), device_cc=(10, 0))
    offered = {spec.name: 20_000 + i for i, spec in enumerate(engines.ENGINE_SPECS)}
    name_of = {engine_id: name for name, engine_id in offered.items()}

    def plans_for(offer):
        return [name_of[plan.engine_id] for plan in heuristics.recommend("A", facts, offer)]

    plans = plans_for(offered)
    trailing = plans.pop()
    assert trailing == "sdpa_bwd_sm100_f16_two_subgroup"
    assert plans[-1] == _ENGINE and plans.count(_ENGINE) == 1, plans
    native = plans_for({name: engine_id for name, engine_id in offered.items() if name != _ENGINE})
    assert plans[:-1] + [trailing] == native, plans


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("profile,thd,dqk,dv", [(2, False, 192, 128), (1, False, 128, 128), (1, False, 256, 128)])
def test_unqualified_native_geometry_is_rejected(profile, thd, dqk, dv):
    from cudnn.sdpa.bwd.config_d256_2x2 import FAMILY_F16, TemplateParams2x2, make_cfg_d256_2x2

    params = TemplateParams2x2(datapath_2x2_profile=profile, thd_varlen=thd, head_dim_qk=dqk, head_dim_v=dv)
    with pytest.raises(ValueError, match="head geometry"):
        make_cfg_d256_2x2(params, FAMILY_F16)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("sm", [100, 103, 106, 107, 119])
@pytest.mark.parametrize("d,dv", [(192, 128), (256, 256)])
def test_stage3_native_width_stays_on_the_sm100_half_line(sm, d, dv):
    from types import SimpleNamespace

    from cudnn.sdpa.bwd.api_dsl_sm100_d256 import SdpaBwdDslSm100D256

    api = SimpleNamespace(head_dim_qk=d, head_dim_v=dv)
    tile = SdpaBwdDslSm100D256._stage3_tile_mn(api, sm)
    if sm <= 106 and d == 192:
        assert tile == (128, 192)
    else:
        assert tile == (256, 256), "D256 and other architecture lines retain their existing stage3 tile"


@pytest.mark.cpu_only_test
def test_stage3_native_width_keeps_fp8_on_its_validated_tiles():
    from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3
    from cudnn.sdpa.bwd.config_sm100 import EPI_NONE, EPI_QUANT, MatmulTemplateParams, validate_matmul_params

    validate_matmul_params(MatmulTemplateParams(dtype_qkv=DTYPE_E4M3, cgrp_tile_mn=(256, 192), epi_mode=EPI_QUANT))
    with pytest.raises(ValueError, match="rows only"):
        validate_matmul_params(MatmulTemplateParams(dtype_qkv=DTYPE_E4M3, cgrp_tile_mn=(128, 192), epi_mode=EPI_QUANT))
    with pytest.raises(ValueError, match=r"\(256, 256\) row only"):
        validate_matmul_params(MatmulTemplateParams(dtype_qkv=DTYPE_E4M3, cgrp_tile_mn=(256, 192), epi_mode=EPI_NONE, block_scale=True))
    validate_matmul_params(MatmulTemplateParams(dtype_qkv=DTYPE_BF16, cgrp_tile_mn=(256, 192)))
