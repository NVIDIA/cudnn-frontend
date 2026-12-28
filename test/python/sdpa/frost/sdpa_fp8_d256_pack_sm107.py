# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native D256 packed-row contracts, collected by the SM107 architecture entry."""

from dataclasses import replace

import pytest
import torch

import cudnn
import test_sdpa_prepared_fp8 as dense
from sdpa_fp8_d256_padding import _check, _clone_with_slack

_CASES = [
    (256, 256, 2, 17, 257, False, False, None, False, 0),
    (224, 208, 4, 129, 512, True, False, None, True, 1),
    (16, 144, 8, 33, 257, True, True, None, True, 0),
    (224, 16, 16, 17, 128, True, False, 64, True, 1),
    (160, 160, 32, 129, 256, True, True, 64, True, 0),
    (256, 208, 4, 127, 256, False, False, None, True, 1),
    (224, 256, 8, 1, 4096, False, False, None, False, 1),
]


def _check_half_unpacked_control(g, bufs, tensors, check):
    """The same HALF plan and input bindings must produce identical packed/unpacked results."""
    selected_index = g._plan_index
    selected = g.plans[selected_index]
    control = {name: _clone_with_slack(value, float("nan") if value.is_floating_point() else 0) for name, value in bufs.items()}
    # Retain the physical output canary and bind its logical view.
    if "o_storage" in control:
        control["o"] = control["o_storage"][..., : bufs["o"].shape[-1]].transpose(1, 2)
    try:
        g.create_execution_plan(selected.engine_id, replace(selected.knobs, pack_gqa=False, sched_policy=0))
        g.select_plan(len(g.plans) - 1)
        g.check_support()
        g.build_plans()
        workspace = torch.empty(max(1, g.get_workspace_size()), dtype=torch.uint8, device="cuda")
        for name in ("o", "lse", "amax_o"):
            control[name].fill_(float("nan"))
        g.execute({tensor: control[name] for name, tensor in tensors.items()}, workspace)
        _check(control, **check)
        for name in ("o", "lse", "amax_o"):
            assert torch.equal(bufs[name].view(torch.uint8), control[name].view(torch.uint8)), name
        if "o_storage" in control:
            assert torch.all(control["o_storage"][..., bufs["o"].shape[-1] :] == 12)
    finally:
        g.select_plan(selected_index)


def _run_packed(case, dtype, output, monkeypatch, half=False, adapter=False, split=1, pack=True):
    d, dv, group, sq, skv, causal, bottom_right, window, sink, sched = case
    heads = 2 * group
    kwargs = dict(softmax_precision=cudnn.data_type.HALF) if half else {}
    if causal:
        kwargs.update(right_bound=0, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT if bottom_right else cudnn.diagonal_alignment.TOP_LEFT)
    if window is not None:
        kwargs["left_bound"] = window
    sinks = torch.linspace(-5, 8, heads, device="cuda").view(1, heads, 1, 1) if sink else None
    qlens, klens = [sq, max(sq - 3, 0)], [skv, max(skv - 37, 0)]
    g, vp, ws, bufs, tensors = dense._case(
        arch="sm107",
        d=d,
        dv=dv,
        b=2,
        sq=sq,
        skv=skv,
        dtype=dtype,
        output_dtype=output,
        sink=sinks,
        padded=True,
        output_padding=16,
        heads=(heads, 2),
        seq_lens=(qlens, klens),
        sdpa_kwargs=kwargs,
    )
    selected = g.plans[g._plan_index]
    g.create_execution_plan(selected.engine_id, replace(selected.knobs, pack_gqa=pack, split_kv=split, sched_policy=sched, cga=1))
    g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(1, g.get_workspace_size()), dtype=torch.uint8, device="cuda")
    compiled = g._compiled_plans[g._plan_index]._compiled
    assert compiled.kernel_module.__file__.endswith("sm107/d256_fp8_single_q/kernel.py")
    from cudnn.sdpa.fwd.kernels.sm107.d256_fp8_single_q.contract import NAME

    # The explicit implementation also owns its narrower D256 envelopes.
    assert g.selected_engine.name == NAME, g.selected_engine.name
    assert g.plans[g._plan_index].knobs.pack_gqa == pack
    for name in ("q", "k", "v"):
        value = bufs[name]
        value._base[..., value.shape[-1] :].fill_(float("nan"))
        value.copy_((value.float() * 2.5).to(dtype))
    # Split chunks use independent maxima before FP8 P quantization. Compare
    # them to a partitioned FP64 reference, not one unsplit rounding trajectory.
    # HALF uses its independent per-partition P-rounding allowance; FLOAT and
    # Stats/Amax keep their existing bounds.
    check = dict(causal=causal, bottom_right=bottom_right, window=window, split=split, pack=pack, softmax_f16=half)
    g.execute(vp, ws)
    _check(bufs, **check)
    if half and split == 1:
        _check_half_unpacked_control(g, bufs, tensors, check)
    if adapter:
        plan = g._compiled_plans[g._plan_index]
        prepared = plan._prepared
        assert prepared is not None
        frames = []
        original = prepared.spec.fn

        def record(*args):
            frames.append(args)
            return original(*args)

        monkeypatch.setattr(prepared.spec, "fn", record)
        if prepared.spec.native is not None:
            monkeypatch.setattr(prepared.spec, "native", type(prepared.spec.native)(prepared.spec))
        g.execute(vp, ws)
        _check(bufs, **check)
        takes_variant_pack = plan.takes_variant_pack
        plan._prepared, plan.takes_variant_pack = None, False
        try:
            g.execute(vp, ws)
            _check(bufs, **check)
        finally:
            plan._prepared, plan.takes_variant_pack = prepared, takes_variant_pack
        assert len(frames) == 2
        for i, name in enumerate(prepared.spec.order):
            if name != "stream":
                assert str(frames[0][i]) == str(frames[1][i]), name
    assert torch.all(bufs["o_storage"][..., dv:] == 12)
    with dense._cuda_graph() as capture:
        with torch.cuda.graph(capture):
            g.execute(vp, ws)
        fresh = {n: _clone_with_slack(v, 0 if v.dtype == torch.int32 else float("nan")) for n, v in bufs.items() if n != "o_storage"}
        fresh["descale_q"].fill_(1.1)
        fresh["scale_o"].fill_(0.6)
        if sink:
            fresh["sinks"].copy_(sinks.flip(1))
        g.execute({t: fresh[n] for n, t in tensors.items()}, torch.empty_like(ws))

        _check(fresh, **check)
        if half and split == 1:
            _check_half_unpacked_control(g, fresh, tensors, check)
        bufs["seq_q"].copy_(torch.tensor([min(sq, 7), 0], device="cuda", dtype=torch.int32).view(2, 1, 1, 1))
        bufs["seq_kv"].copy_(torch.tensor([min(skv, 129), 0], device="cuda", dtype=torch.int32).view(2, 1, 1, 1))
        bufs["descale_v"].fill_(0.3)
        if sink:
            bufs["sinks"].copy_(sinks.flip(1) - 4)
        for name in ("o", "lse", "amax_o"):
            bufs[name].fill_(float("nan"))
        capture.replay()
        _check(bufs, **check)
        if half and split == 1:
            _check_half_unpacked_control(g, bufs, tensors, check)
        assert torch.all(bufs["o_storage"][..., dv:] == 12)


@pytest.mark.parametrize("case", _CASES, ids=["exact", "causal", "narrow_qk", "narrow_v", "swa", "wide_qk", "short_q"])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output", [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2])
def test_native_d256_pack_rebind_replay(case, dtype, output, monkeypatch):
    _run_packed(case, dtype, output, monkeypatch)


@pytest.mark.parametrize("case", [_CASES[1], _CASES[2]], ids=["causal", "narrow_qk"])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output", [torch.bfloat16, torch.float8_e4m3fn])
def test_native_d256_pack_half_softmax(case, dtype, output, monkeypatch):
    _run_packed(case, dtype, output, monkeypatch, half=True)


@pytest.mark.parametrize("group", [64, 128])
def test_native_d256_pack_large_group_adapter(group, monkeypatch):
    case = (224, 208, group, 3, 257, True, True, None, True, 1)
    _run_packed(case, torch.float8_e5m2, torch.bfloat16, monkeypatch, adapter=True)


@pytest.mark.parametrize("group,sq,split", [(6, 1, 1), (6, 44, 1), (10, 8, 2), (3, 4, 4)], ids=["g6-q1", "g6-q44", "g10-q8-split2", "g3-q4-split4"])
def test_native_d256_whole_group_pack(group, sq, split, monkeypatch):
    """A per-tensor FP8 group that does not divide the 128-row tile packs whole; its dead tail rows store nothing (44 tokens
    of G6 span three Q tiles, so a dead lane names the next tile's first token)."""
    _run_packed((256, 256, group, sq, 1025, True, True, None, True, 0), torch.float8_e4m3fn, torch.bfloat16, monkeypatch, split=split)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"qh_per_kh": 256}, "whole head group"),
        ({"thd_varlen": True, "seq_kv_lens_present": True}, "dense-only"),
        ({"epilogue_gate": True}, "gate"),
    ],
)
def test_native_d256_pack_declines(overrides, message):
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams
    from cudnn.sdpa.fwd.config_sm107 import make_cfg_d256

    params = dict(dtype_qkv=0, dtype_o=2, cta_mma=1, pack_gqa=True, qh_per_kh=4)
    params.update(overrides)
    with pytest.raises(ValueError, match=message):
        make_cfg_d256(TemplateParams(**params))
