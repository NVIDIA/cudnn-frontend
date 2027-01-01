# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 additive bias (engines 20546 / 20547 / 20548): declared storage, broadcasts, numerics, rebinding and capture."""

import cudnn
import pytest
import torch

from frost_test_utils import _SM, half_engine_names, requires_dsl, select_engine

requires_later_part = pytest.mark.skipif(_SM not in (90, 100, 103, 107, 120, 121), reason="needs a part the later-parts row serves")
requires_sm80_row = pytest.mark.skipif(_SM not in (80, 86, 89), reason="needs a part the SM80 rows serve (cc 8.0, 8.6 or 8.9)")
pytestmark = [pytest.mark.L0, requires_dsl]

K_PREFETCH, D256, WIDE = "sdpa_fwd_sm80_f16_k_prefetch", "sdpa_fwd_sm80_d256_kv_prefetch", "sdpa_fwd_sm80_wide_cooperative"
LATER_PARTS = "sdpa_fwd_prefill_sm80_later_parts"
B, H, HK, SQ, SK, PITCH = 2, 4, 2, 67, 139, 144


def _owner(d):
    if _SM not in (80, 86, 89):
        return LATER_PARTS
    return K_PREFETCH if max(d) <= 192 else D256 if max(d) <= 256 else WIDE


def _bias_storage(broadcast, layout, dtype, sq=SQ):
    """A (1|B, 1|H, S_q, S_kv) view and its storage: a key-padded pitch, strided keys, or a stride-0 batch."""
    if layout == "pitch":
        raw = torch.randn(*broadcast, sq, PITCH, dtype=dtype, device="cuda") * 1.5
        return raw[..., :SK], raw
    if layout == "strided-keys":
        raw = torch.randn(*broadcast, sq, 2 * SK, dtype=dtype, device="cuda") * 1.5
        return raw[..., ::2], raw
    assert layout == "expanded-batch" and broadcast[0] == B
    raw = torch.randn(1, broadcast[1], sq, PITCH, dtype=dtype, device="cuda") * 1.5
    return raw[..., :SK].expand(B, -1, -1, -1), raw


def _case(
    dtype=torch.bfloat16,
    bias_fp32=True,
    broadcast=(B, H),
    mask="none",
    d=(128, 128),
    scale=None,
    stats=True,
    stats_log2=False,
    sink=False,
    layout="pitch",
    knobs=None,
    sq=SQ,
    bias_rows=None,
    runtime_scale=False,
):
    """A graph on the SM80 owner of ``d`` over strided Q/K/V/O, a declared bias view of ``bias_rows`` query rows (None: S_q)
    and strided Stats. ``runtime_scale`` declares attn_scale as a pass-by-value FP32 tensor."""
    torch.manual_seed(381)
    d_qk, d_v = d
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    bufs, tensors, vp, storage = {}, {}, {}, {}
    for name, heads, seq, width in (("q", H, sq, d_qk), ("k", HK, SK, d_qk), ("v", HK, SK, d_v), ("o", H, sq, d_v)):
        raw = torch.randn(B, seq, heads, width + 8, dtype=dtype, device="cuda") * 0.4
        if name == "o":
            raw.fill_(123)
        buf = raw[..., :width].transpose(1, 2)
        storage[name], bufs[name] = raw, buf
        if name != "o":
            tensors[name] = g.tensor_like(buf, name=name)
            vp[tensors[name]] = buf
    bufs["bias"], storage["bias"] = _bias_storage(broadcast, layout, torch.float32 if bias_fp32 else dtype, bias_rows or sq)
    tensors["bias"] = g.tensor_like(bufs["bias"], name="bias")
    vp[tensors["bias"]] = bufs["bias"]
    kwargs = {}
    if mask in ("causal", "window"):
        kwargs["use_causal_mask"] = True
    if mask == "band":
        kwargs = {"diagonal_band_right_bound": 7}
    if mask == "padded":
        for name, values in (("seq_q", [min(51, sq), sq]), ("seq_kv", [0, 107])):
            buf = torch.tensor(values, dtype=torch.int32, device="cuda").view(B, 1, 1, 1)
            tensors[name] = g.tensor_like(buf, name=name)
            bufs[name], vp[tensors[name]] = buf, buf
        kwargs.update(use_padding_mask=True, seq_len_q=tensors["seq_q"], seq_len_kv=tensors["seq_kv"])
    if mask == "window":
        kwargs["diagonal_band_left_bound"] = 25
    if sink:
        bufs["sinks"] = torch.randn(1, H, 1, 1, device="cuda", dtype=torch.float32)
        tensors["sinks"] = g.tensor_like(bufs["sinks"], name="sink")
        vp[tensors["sinks"]] = bufs["sinks"]
        kwargs["sink_token"] = tensors["sinks"]
    scale = d_qk**-0.5 if scale is None else scale
    if runtime_scale:
        tensors["scale"] = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
        vp[tensors["scale"]] = torch.tensor([scale], dtype=torch.float32)
        scale = tensors["scale"]
    o, stats_tensor = g.sdpa(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        bias=tensors["bias"],
        attn_scale=scale,
        generate_stats=stats,
        stats_use_log2=stats_log2,
        **kwargs,
    )
    o.set_output(True).set_dim(bufs["o"].shape).set_stride(bufs["o"].stride())
    tensors["o"], vp[o] = o, bufs["o"]
    if stats:
        raw = torch.full((B, H, sq * 2), float("nan"), device="cuda")
        storage["lse"], bufs["lse"] = raw, raw[..., ::2]
        stats_tensor.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([B, H, sq, 1]).set_stride([H * sq * 2, sq * 2, 2, 1])
        tensors["lse"], vp[stats_tensor] = stats_tensor, bufs["lse"]
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    selected = select_engine(g, _owner(d))
    if knobs is not None:
        g.create_execution_plan(selected.engine_id, knobs)
        g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    return g, vp, ws, bufs, tensors, storage


def _check(bufs, storage, mask, scale=None, stats_log2=False):
    """Compare O and Stats with an FP64 reference: logits are scale * Q.K + bias, then masks."""
    q, k, v = (bufs[n].double() for n in ("q", "k", "v"))
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    scores = (q @ k.repeat_interleave(H // HK, 1).transpose(-1, -2)) * scale + bufs["bias"].double()
    qr = torch.arange(q.shape[-2], device="cuda")[:, None]
    kr = torch.arange(k.shape[-2], device="cuda")[None, :]
    if mask in ("causal", "window", "band"):
        # Top-left alignment: the graph API refuses a bottom-right causal mask together with a bias.
        scores.masked_fill_(kr > qr + (7 if mask == "band" else 0), -float("inf"))
    if mask == "padded":
        for batch in range(q.shape[0]):
            scores[batch, :, int(bufs["seq_q"].flatten()[batch]) :] = -float("inf")
            scores[batch, :, :, int(bufs["seq_kv"].flatten()[batch]) :] = -float("inf")
    if mask == "window":
        scores.masked_fill_(kr < qr - 24, -float("inf"))
    logits = scores
    if "sinks" in bufs:
        logits = torch.cat((scores, bufs["sinks"].double().reshape(1, H, 1, 1).expand(q.shape[0], H, q.shape[2], 1)), -1)
    ref = logits.softmax(-1).nan_to_num()[..., : k.shape[-2]] @ v.repeat_interleave(H // HK, 1)
    torch.testing.assert_close(bufs["o"].double(), ref, atol=2e-3, rtol=2e-2)
    if "lse" in bufs:
        expected = logits.logsumexp(-1) * (1.4426950408889634 if stats_log2 else 1)
        torch.testing.assert_close(bufs["lse"].double(), expected, atol=3e-4, rtol=3e-4)
        assert torch.isnan(storage["lse"][..., 1::2]).all()
    assert torch.all(storage["o"][..., bufs["o"].shape[-1] :] == 123)


def _rebind(bufs, vp, tensors, storage, names, layout="pitch"):
    """Move each named operand to fresh storage with the same declared view."""
    for name in names:
        storage[name] = storage[name].clone()
        if name == "bias":
            raw = storage[name]
            bufs[name] = {"pitch": raw[..., :SK], "strided-keys": raw[..., ::2], "expanded-batch": raw[..., :SK].expand(B, -1, -1, -1)}[layout]
        elif name == "lse":
            bufs[name] = storage[name][..., ::2]
        else:
            bufs[name] = storage[name][..., : bufs[name].shape[-1]].transpose(1, 2)
        vp[tensors[name]] = bufs[name]


def _capture_replay(g, vp, ws, cudnn_handle, mutate, check):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    previous_stream = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, stream.cuda_stream)
        with torch.cuda.graph(captured, stream=stream):
            g.execute(vp, ws, handle=cudnn_handle)
        torch.cuda.current_stream().wait_stream(stream)
        mutate()
        captured.replay()
        check()
    finally:
        cudnn.set_stream(cudnn_handle, previous_stream)
        captured.reset()


def _prepared_bias(g):
    """The bias operand the plan's native binder was built with."""
    prepared = g._compiled_plans[g._plan_index]._prepared
    assert prepared is not None and prepared.spec.native is not None
    return prepared.spec.operands[8]


@requires_sm80_row
@pytest.mark.parametrize(
    "dtype,bias_fp32,broadcast,mask,layout",
    [
        (torch.float16, False, (1, 1), "none", "pitch"),
        (torch.float16, True, (B, H), "none", "pitch"),
        (torch.bfloat16, False, (B, 1), "causal", "pitch"),
        (torch.bfloat16, True, (1, H), "window", "pitch"),
        (torch.bfloat16, True, (B, H), "padded", "pitch"),
        (torch.float16, True, (B, 1), "none", "strided-keys"),
        (torch.bfloat16, False, (B, H), "causal", "expanded-batch"),
    ],
)
def test_sm80_bias_rebind_capture(dtype, bias_fp32, broadcast, mask, layout, monkeypatch, cudnn_handle):
    import cutlass.cute as cute

    g, vp, ws, bufs, tensors, storage = _case(dtype, bias_fp32, broadcast, mask, layout=layout)
    operand = _prepared_bias(g)
    assert operand.shape == tuple(bufs["bias"].shape)
    # Each stepped axis keeps its declared stride; a unit axis broadcasts at stride 0.
    assert operand.strides == tuple(st if n > 1 else 0 for n, st in zip(bufs["bias"].shape, bufs["bias"].stride()))
    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("execute must not compile"))
    for iteration in range(2):
        if iteration:
            _rebind(bufs, vp, tensors, storage, ("q", "k", "v", "o", "bias", "lse"), layout)
        g.execute(vp, ws)
        _check(bufs, storage, mask)

        def mutate():
            storage["bias"].mul_(-0.7)
            bufs["v"].mul_(0.6)
            bufs["o"].fill_(float("nan"))

        _capture_replay(g, vp, ws, cudnn_handle, mutate, lambda: _check(bufs, storage, mask))
    torch.cuda.set_sync_debug_mode("error")
    try:
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        g.execute(vp, ws)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    finally:
        torch.cuda.set_sync_debug_mode("default")


@requires_sm80_row
@pytest.mark.parametrize(
    "d,broadcast",
    [((64, 64), (B, H)), ((192, 128), (B, 1)), ((192, 192), (B, H)), ((256, 256), (B, H)), ((256, 256), (1, 1)), ((512, 512), (B, 1)), ((576, 512), (1, H))],
    ids=["d64", "d192x128", "d192", "d256", "d256-plane", "d512", "d576x512"],
)
def test_sm80_bias_head_dims(d, broadcast):
    """Each owner (K-prefetch, D256 K+V-prefetch, wide cooperative) reads the declared bias."""
    g, vp, ws, bufs, _, storage = _case(torch.bfloat16, False, broadcast, "causal", d=d)
    assert g.get_plan_name_at_index(g._plan_index).startswith(_owner(d))
    g.execute(vp, ws)
    _check(bufs, storage, "causal")


@requires_sm80_row
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["d128", "d256", "d512"])
@pytest.mark.parametrize("bias_fp32,broadcast", [(True, (1, 1)), (False, (B, 1)), (True, (B, H))], ids=["1x1", "Bx1", "BxH"])
def test_sm80_bias_key_row(d, bias_fp32, broadcast):
    """A bias declared with one query row ``[1|B, 1|H, 1, S_kv]`` (TransformerEngine's 111s form) adds that row to every query."""
    g, vp, ws, bufs, _, storage = _case(torch.bfloat16, bias_fp32, broadcast, "causal", d=d, bias_rows=1)
    assert _prepared_bias(g).shape == (*broadcast, 1, SK) and _prepared_bias(g).strides[2] == 0
    g.execute(vp, ws)
    _check(bufs, storage, "causal")


@requires_sm80_row
@pytest.mark.parametrize("dtype,bias_fp32", [(torch.float16, True), (torch.bfloat16, False)])
def test_sm80_bias_runtime_scale(dtype, bias_fp32):
    """A pass-by-value attn_scale is read at every execute and scales Q.K only, not the bias; the row refuses <= 0."""
    base = 128**-0.5
    g, vp, ws, bufs, tensors, storage = _case(dtype, bias_fp32, (B, 1), "causal", runtime_scale=True)
    for scale in (base, 3 * base):
        vp[tensors["scale"]] = torch.tensor([scale], dtype=torch.float32)
        g.execute(vp, ws)
        _check(bufs, storage, "causal", scale)
    vp[tensors["scale"]] = torch.tensor([-base], dtype=torch.float32)
    with pytest.raises(ValueError, match="attn_scale"):
        g.execute(vp, ws)


@requires_later_part
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["d128", "d256", "d512"])
@pytest.mark.parametrize("bias_fp32,broadcast,rows", [(False, (B, H), None), (True, (B, 1), None), (True, (B, 1), 1)], ids=["BxH", "Bx1", "Bx1-key-row"])
def test_sm80_bodies_on_later_parts_read_the_declared_bias(d, bias_fp32, broadcast, rows):
    """The row that compiles the three SM80 bodies for a later part serves the same declared bias forms."""
    g, vp, ws, bufs, _, storage = _case(torch.bfloat16, bias_fp32, broadcast, "causal", d=d, bias_rows=rows)
    bufs["bias"][:, :, 0, 0] = torch.finfo(bufs["bias"].dtype).min
    g.execute(vp, ws)
    _check(bufs, storage, "causal")


@requires_sm80_row
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["d128", "d256", "d512"])
@pytest.mark.parametrize("pack,splits", [(False, 3), (True, 1), (True, 3)], ids=["split3", "pack", "pack-split3"])
@pytest.mark.parametrize("broadcast", [(B, H), (B, 1), (1, H)], ids=["per-batch-head", "per-batch", "per-head"])
def test_sm80_bias_split_and_pack(d, pack, splits, broadcast, cudnn_handle):
    """Split-KV partials and packed head groups address the bias by (batch, head, row) like the plain plan."""
    knobs = {
        cudnn.knob_type.PACK_GQA: int(pack),
        cudnn.knob_type.TILE_M: 32,
        cudnn.knob_type.TILE_N: 16,
        cudnn.knob_type.SPLIT_KV: splits,
        cudnn.knob_type.SCHED_POLICY: 1,
    }
    g, vp, ws, bufs, _, storage = _case(torch.float16, True, broadcast, "causal", d=d, sink=True, knobs=knobs)
    assert g.get_engine_and_knobs_at_index(g._plan_index)[1] == knobs
    bufs["bias"][:, :, 0, :] = -float("inf")
    g.execute(vp, ws)
    _check(bufs, storage, "causal")

    def mutate():
        storage["bias"].mul_(0.5)
        bufs["sinks"].add_(1.0)
        bufs["o"].fill_(float("nan"))

    _capture_replay(g, vp, ws, cudnn_handle, mutate, lambda: _check(bufs, storage, "causal"))


@requires_sm80_row
@pytest.mark.parametrize("bias_fp32,fill", [(True, "finfo"), (False, "finfo"), (True, 3e38), (True, 1e12)], ids=["fp32-min", "io-min", "3e38", "1e12"])
@pytest.mark.parametrize("splits,sq", [(3, SQ), (7, 2), (17, 2), (17, SQ)], ids=["split3", "split7-decode", "split17-decode", "split17"])
@pytest.mark.parametrize("sink", [False, True], ids=["plain", "sink"])
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_split_keeps_rows_at_a_large_finite_bias(d, sink, splits, sq, bias_fp32, fill):
    """A row whose keys all carry one large finite bias keeps its softmax under split-KV: the splits hold unequal key counts,
    and each split's weight needs ln(sum), which its FP32 sum with a row max this large would lose."""
    knobs = {
        cudnn.knob_type.PACK_GQA: 0,
        cudnn.knob_type.TILE_M: 32,
        cudnn.knob_type.TILE_N: 16,
        cudnn.knob_type.SPLIT_KV: splits,
        cudnn.knob_type.SCHED_POLICY: 1,
    }
    g, vp, ws, bufs, _, storage = _case(torch.float16, bias_fp32, (B, H), d=d, sink=sink, knobs=knobs, sq=sq)
    assert g.get_engine_and_knobs_at_index(g._plan_index)[1] == knobs
    value = torch.finfo(bufs["bias"].dtype).min if fill == "finfo" else fill
    # Batch 0: every row is uniform. Batch 1, row 0: the last 5 keys keep an ordinary bias. Q is 0 on these rows: FP32 has no
    # room for Q.K beside such a bias, and the FP64 reference would keep it.
    bufs["q"][0].zero_()
    bufs["q"][1, :, 0].zero_()
    bufs["bias"][0] = value
    bufs["bias"][1, :, 0, : SK - 5] = value
    if sink:
        bufs["sinks"].fill_(value)
    g.execute(vp, ws)
    _check(bufs, storage, "none")


def _standalone(bufs, scale=128**-0.5, **kw):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80

    return SdpaFwdDslSm80(
        sample_q=bufs["q"],
        sample_k=bufs["k"],
        sample_v=bufs["v"],
        sample_o=bufs["o"],
        sample_lse=bufs["lse"],
        sample_bias=bufs["bias"],
        scale_softmax=scale,
        **kw,
    )


@requires_sm80_row
@pytest.mark.parametrize("dtype,bias_fp32,broadcast", [(torch.float16, True, (B, H)), (torch.bfloat16, False, (B, 1))])
def test_sm80_bias_standalone_and_validation(dtype, bias_fp32, broadcast):
    from cuda.bindings import driver as cuda_driver

    g, vp, ws, bufs, tensors, storage = _case(dtype, bias_fp32, broadcast)
    api = _standalone(bufs)
    api.check_support()
    api.compile()
    assert api._params.has_bias and api._params.bias_is_fp32 == bias_fp32

    for iteration in range(2):
        if iteration:
            _rebind(bufs, vp, tensors, storage, ("bias",))
            bufs["bias"].mul_(-0.6)
        api.execute(bufs["q"], bufs["k"], bufs["v"], bufs["o"], bufs["lse"], bias_tensor=bufs["bias"])
        _check(bufs, storage, "none")
        g.execute(vp, ws)
        _check(bufs, storage, "none")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        captured = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(captured, stream=stream):
                api.execute(
                    bufs["q"], bufs["k"], bufs["v"], bufs["o"], bufs["lse"], bias_tensor=bufs["bias"], current_stream=cuda_driver.CUstream(stream.cuda_stream)
                )
            torch.cuda.current_stream().wait_stream(stream)
            bufs["bias"].mul_(1.2)
            captured.replay()
            _check(bufs, storage, "none")
        finally:
            captured.reset()
    other_batch = bufs["bias"][:1] if broadcast[0] > 1 else bufs["bias"].expand(B, -1, -1, -1)
    for bad in (None, bufs["bias"][..., :-1], bufs["bias"].to(torch.float64), bufs["bias"][..., ::2], other_batch):
        bufs["o"].fill_(123)
        bufs["lse"].fill_(456)
        with pytest.raises(ValueError, match="bias"):
            api.execute(bufs["q"], bufs["k"], bufs["v"], bufs["o"], bufs["lse"], bias_tensor=bad)
        assert torch.all(bufs["o"] == 123)
        assert torch.all(bufs["lse"] == 456)
    api.execute(bufs["q"], bufs["k"], bufs["v"], bufs["o"], bufs["lse"], bias_tensor=bufs["bias"])
    _check(bufs, storage, "none")


@requires_sm80_row
@pytest.mark.parametrize(
    "declared,handed",
    [((1, H, 1), (1, 1, H)), ((1, 1, H), (1, H, 1)), ((B, H, 1), (B, 1, H)), ((1, H, H), (B, H, H)), ((1, 1, H), (B, 1, H))],
    ids=["head-as-row", "row-as-head", "per-batch-head-as-row", "one-plane-per-batch", "one-row-plane-per-batch"],
)
def test_sm80_bias_standalone_refuses_another_broadcast(declared, handed):
    """With H == S_q a head bias and a row bias have the same nonunit extents; neither may stand in for the other, and a
    per-batch bias is not read as plane 0 of a one-batch declaration."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80

    q, k, v = (torch.randn(B, heads, seq, 64, dtype=torch.float16, device="cuda") for heads, seq in ((H, H), (HK, SK), (HK, SK)))
    o = torch.empty_like(q)
    bias = torch.randn(*declared, SK, device="cuda")
    api = SdpaFwdDslSm80(q, k, v, o, sample_bias=bias, scale_softmax=0.125)
    api.check_support()
    api.compile()
    api.execute(q, k, v, o, bias_tensor=bias)
    _check({"q": q, "k": k, "v": v, "o": o, "bias": bias}, {"o": o}, "none", scale=0.125)
    o.fill_(7)
    with pytest.raises(ValueError, match="bias"):
        api.execute(q, k, v, o, bias_tensor=torch.randn(*handed, SK, device="cuda"))
    assert (o == 7).all()


@requires_sm80_row
@pytest.mark.parametrize("broadcast", [(B, H), (B, 1)], ids=["per-batch-head", "per-batch"])
def test_sm80_bias_wrapper_reads_every_batch_plane(broadcast):
    """The standalone wrapper declares the bias it is handed, so a per-batch bias is not read as plane 0."""
    from cudnn.sdpa.fwd.api_dsl import sdpa_fwd_wrapper_sm80

    _, _, _, bufs, _, storage = _case(torch.bfloat16, True, broadcast, stats=False)
    out = sdpa_fwd_wrapper_sm80(bufs["q"], bufs["k"], bufs["v"], scale_softmax=128**-0.5, bias_tensor=bufs["bias"])
    bufs["o"].copy_(out["o_tensor"])
    _check(bufs, storage, "none")


@requires_sm80_row
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask", ["band", "padded"])
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_mask_composition(dtype, mask, d):
    g, vp, ws, bufs, _, storage = _case(dtype, True, (B, H), mask, d=d)
    # A dead row spans every KV tile, the unmasked interior included.
    bufs["bias"][:, :, 0, :] = -float("inf")
    g.execute(vp, ws)
    _check(bufs, storage, mask)


@requires_sm80_row
@pytest.mark.parametrize("scale", [-0.25, 0.0, 1e-38, 1e12, 3e38])
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_scale_composition(scale, d):
    g, vp, ws, bufs, _, storage = _case(torch.bfloat16, True, (B, H), scale=scale, d=d)
    bufs["bias"].mul_(20)
    if scale > 1e30:
        bufs["q"].mul_(0.001)
    g.execute(vp, ws)
    _check(bufs, storage, "none", scale)
    api = _standalone(bufs, scale=scale)
    api.check_support()
    api.compile()
    for runtime_scale in (scale, scale * 0.5):
        api.execute(bufs["q"], bufs["k"], bufs["v"], bufs["o"], bufs["lse"], bias_tensor=bufs["bias"], scale_softmax=runtime_scale)
        _check(bufs, storage, "none", runtime_scale)


@requires_sm80_row
@pytest.mark.parametrize("stats,stats_log2,sink", [(False, False, False), (True, True, False), (True, False, True)])
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_optional_stats_and_sink(stats, stats_log2, sink, d):
    g, vp, ws, bufs, _, storage = _case(d=d, stats=stats, stats_log2=stats_log2, sink=sink)
    bufs["bias"][:, :, 0, :] = -float("inf")
    g.execute(vp, ws)
    _check(bufs, storage, "none", stats_log2=stats_log2)


@requires_sm80_row
@pytest.mark.parametrize("logit", [3e38, -3e38])
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_large_finite_logits(logit, d):
    g, vp, ws, bufs, _, storage = _case(d=d)
    bufs["bias"].fill_(logit)
    g.execute(vp, ws)
    _check(bufs, storage, "none")


@requires_sm80_row
@pytest.mark.parametrize(
    "bias_fp32,fill", [(True, -1e9), (True, -1e30), (True, "finfo"), (False, "finfo")], ids=["fp32-1e9", "fp32-1e30", "fp32-min", "io-min"]
)
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_large_negative_finite_masks(bias_fp32, fill, d):
    """HF-style (B, 1, S_q, S_kv) masks: masked keys carry a large finite negative bias, not -inf, so a row's logits spread
    far past the exponent's input range; the masked keys still get probability 0 and the rest a normal softmax."""
    g, vp, ws, bufs, _, storage = _case(torch.bfloat16, bias_fp32, (B, 1), d=d)
    value = torch.finfo(bufs["bias"].dtype).min if fill == "finfo" else fill
    bufs["bias"][1, :, :, 100:] = value
    bufs["bias"][0, :, :, 10:40] = value
    g.execute(vp, ws)
    _check(bufs, storage, "none")


@requires_sm80_row
@pytest.mark.parametrize("sink_logit", [-float("inf"), float("inf")])
@pytest.mark.parametrize("pack", [False, True], ids=["unpacked", "pack"])
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_sink_endpoints(sink_logit, pack, d, cudnn_handle):
    knobs = {cudnn.knob_type.PACK_GQA: 1, cudnn.knob_type.TILE_M: 32, cudnn.knob_type.TILE_N: 16, cudnn.knob_type.SPLIT_KV: 1} if pack else None
    g, vp, ws, bufs, _, storage = _case(sink=True, knobs=knobs, d=d)
    bufs["bias"][:, :, 0, :] = -float("inf")
    bufs["sinks"].fill_(sink_logit)
    g.execute(vp, ws)
    _check(bufs, storage, "none")

    def mutate():
        bufs["sinks"].fill_(0.7)

    _capture_replay(g, vp, ws, cudnn_handle, mutate, lambda: _check(bufs, storage, "none"))


@requires_sm80_row
@pytest.mark.parametrize("broadcast,mask", [((B, 1), "none"), ((B, H), "padded")], ids=["hf-mask", "per-batch-head-padded"])
@pytest.mark.parametrize("d", [(128, 128), (256, 256), (512, 512)], ids=["k-prefetch", "d256", "wide"])
def test_sm80_bias_single_query(broadcast, mask, d):
    """One live query row (the decode shape) reads its bias row at the declared strides."""
    g, vp, ws, bufs, _, storage = _case(torch.float16, True, broadcast, mask, sq=1, d=d)
    g.execute(vp, ws)
    _check(bufs, storage, mask)


@requires_sm80_row
@pytest.mark.parametrize("dtype,bias_fp32", [(torch.float16, True), (torch.bfloat16, False)])
def test_sm80_bias_over_paged_kv_compact_plane(dtype, bias_fp32):
    """Paged K/V keeps the compact (1, H_q, S_q, S_kv) plane and the same natural-unit logits."""
    torch.manual_seed(97)
    page, d = 16, 128
    npages = (SK + page - 1) // page
    count = B * npages + 3
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    bufs, storage = {}, {}
    storage["q"] = torch.randn(B, SQ, H, d + 8, dtype=dtype, device="cuda") * 0.4
    bufs["q"] = storage["q"][..., :d].transpose(1, 2)
    bufs["k"], bufs["v"] = (torch.randn(B, HK, SK, d, dtype=dtype, device="cuda") * 0.4 for _ in range(2))
    pools = [torch.zeros(count, HK, page, d, dtype=dtype, device="cuda") for _ in range(2)]
    table = torch.randperm(count, device="cuda")[: B * npages].view(B, npages).to(torch.int32)
    for batch in range(B):
        for logical in range(npages):
            n = min(page, SK - logical * page)
            for pool, dense in zip(pools, (bufs["k"], bufs["v"])):
                pool[table[batch, logical], :, :n] = dense[batch, :, logical * page : logical * page + n]
    bufs["bias"] = torch.randn(1, H, SQ, SK, dtype=torch.float32 if bias_fp32 else dtype, device="cuda") * 1.5
    storage["bias"] = bufs["bias"]
    bufs["seq_q"] = torch.tensor([SQ, 50], dtype=torch.int32, device="cuda").view(B, 1, 1, 1)
    bufs["seq_kv"] = torch.tensor([SK, 100], dtype=torch.int32, device="cuda").view(B, 1, 1, 1)
    storage["o"] = torch.full((B, SQ, H, d + 8), 123, dtype=dtype, device="cuda")
    bufs["o"] = storage["o"][..., :d].transpose(1, 2)
    storage["lse"] = torch.full((B, H, SQ * 2), float("nan"), device="cuda")
    bufs["lse"] = storage["lse"][..., ::2]
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    t = {name: g.tensor_like(bufs[name], name=name) for name in ("q", "bias", "seq_q", "seq_kv")}
    t["k"], t["v"] = (g.tensor_like(pool, name=name) for name, pool in zip(("k", "v"), pools))
    tables = [g.tensor(name=name, dim=(B, 1, npages, 1), stride=(npages, npages, 1, 1), data_type=cudnn.data_type.INT32) for name in ("kt", "vt")]
    o, stats = g.sdpa(
        q=t["q"],
        k=t["k"],
        v=t["v"],
        bias=t["bias"],
        attn_scale=d**-0.5,
        generate_stats=True,
        use_padding_mask=True,
        seq_len_q=t["seq_q"],
        seq_len_kv=t["seq_kv"],
        paged_attention_k_table=tables[0],
        paged_attention_v_table=tables[1],
        paged_attention_max_seq_len_kv=SK,
    )
    o.set_output(True).set_dim(bufs["o"].shape).set_stride(bufs["o"].stride())
    stats.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([B, H, SQ, 1]).set_stride([H * SQ * 2, SQ * 2, 2, 1])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    select_engine(g, K_PREFETCH)
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    pages = table.view(B, 1, npages, 1)
    vp = {t["q"]: bufs["q"], t["k"]: pools[0], t["v"]: pools[1], t["bias"]: bufs["bias"], t["seq_q"]: bufs["seq_q"], t["seq_kv"]: bufs["seq_kv"]}
    vp.update({tables[0]: pages, tables[1]: pages, o: bufs["o"], stats: bufs["lse"]})
    g.execute(vp, ws)
    _check(bufs, storage, "padded")


# ---- Host-only admission: no GPU needed.


class _Bias:
    def __init__(self, dtype=cudnn.data_type.FLOAT):
        self._dtype = dtype

    def get_data_type(self):
        return self._dtype


def _facts(**change):
    from cudnn.sdpa import graph_analyzer as ga

    base = dict(
        b=B,
        h_q=H,
        h_kv=HK,
        s_q=SQ,
        s_kv=SK,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        dtype_o=cudnn.data_type.BFLOAT16,
        device_cc=(8, 0),
        device_sm_count=108,
        has_bias=True,
        bias_t=_Bias(),
        bias_dim=(B, H, SQ, SK),
        bias_stride=(H * SQ * PITCH, SQ * PITCH, PITCH, 1),
    )
    base.update(change)
    return ga.SdpaGraphFacts(**base)


def _caps(name):
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    return next(s.capabilities for s in ENGINE_SPECS if s.name == name)


_PLANE = SQ * SK
_PAGED = {"has_paged_kv": True, "padded": True, "page_size": 16}
# (id, fact changes, served)
_GATE = [
    ("per-batch-head", {}, True),
    ("per-batch", {"bias_dim": (B, 1, SQ, SK), "bias_stride": (SQ * PITCH, SQ * PITCH, PITCH, 1)}, True),
    ("per-head", {"bias_dim": (1, H, SQ, SK), "bias_stride": (H * SQ * PITCH, SQ * PITCH, PITCH, 1)}, True),
    ("one-plane", {"bias_dim": (1, 1, SQ, SK), "bias_stride": (_PLANE, _PLANE, SK, 1)}, True),
    ("compact", {"bias_dim": (1, H, SQ, SK), "bias_stride": (H * _PLANE, _PLANE, SK, 1)}, True),
    ("strided-keys", {"bias_stride": (H * SQ * 2 * SK, SQ * 2 * SK, 2 * SK, 2)}, True),
    ("expanded-batch", {"bias_stride": (0, SQ * PITCH, PITCH, 1)}, True),
    ("key-row", {"bias_dim": (B, 1, 1, SK), "bias_stride": (PITCH, PITCH, PITCH, 1)}, True),
    ("io-bias", {"bias_t": _Bias(cudnn.data_type.BFLOAT16)}, True),
    ("mismatched-dtype", {"bias_t": _Bias(cudnn.data_type.HALF)}, False),
    ("negative-stride", {"bias_stride": (H * SQ * PITCH, SQ * PITCH, PITCH, -1)}, False),
    ("paged-compact", {**_PAGED, "bias_dim": (1, H, SQ, SK), "bias_stride": (H * _PLANE, _PLANE, SK, 1)}, True),
    ("paged-per-batch", _PAGED, False),
    ("paged-key-row", {**_PAGED, "bias_dim": (1, H, 1, SK), "bias_stride": (H * SK, SK, SK, 1)}, False),
    ("paged-one-plane", {**_PAGED, "bias_dim": (1, 1, SQ, SK), "bias_stride": (_PLANE, _PLANE, SK, 1)}, False),
]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("owner,d", [(K_PREFETCH, (128, 128)), (D256, (256, 256)), (WIDE, (512, 512))])
@pytest.mark.parametrize("change,served", [case[1:] for case in _GATE], ids=[case[0] for case in _GATE])
def test_sm80_bias_graph_capability_gate(owner, d, change, served):
    """Dense K/V: any (1|B, 1|H_q, 1|S_q, S_kv) declaration with nonnegative strides; paged K/V: the compact plane."""
    from cudnn.sdpa.fwd.engines import mismatch

    reason = mismatch(_caps(owner), _facts(d_qk=d[0], d_v=d[1], **change))
    assert (reason is None) == served, reason
    if not served:
        assert "bias" in reason, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("change", [{}, {"bias_dim": (B, 1, SQ, SK), "bias_stride": (SQ * PITCH, SQ * PITCH, PITCH, 1)}, {"s_q": 1}, {"h_q": 32, "h_kv": 4}])
def test_sm80_bias_default_discovery_offers_the_owner(change):
    """Automatic planning proposes the K-prefetch owner for a broadcast bias graph."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    names = {v: k for k, v in offered.items()}
    plans = heuristics.recommend("A", _facts(**change), offered)
    assert any(names[p.engine_id] == K_PREFETCH for p in plans), [names[p.engine_id] for p in plans]


@pytest.mark.cpu_only_test
def test_sm80_bias_owners_claim_the_bias():
    for name in half_engine_names("sm80"):
        assert _caps(name).bias, name


def _use_stale_binder(monkeypatch):
    """Load a binder that passes 1 / |scale|: the current one's other capabilities without the bias-declaration flag."""
    from cudnn import _pybind_module

    class StaleBinder:
        supports_paged_kv = supports_fp8_kv = supports_dense_bounded = True

        def __init__(self, spec):
            pytest.fail("a stale binder must be refused before it binds a bias plan")

    monkeypatch.setattr(_pybind_module, "_SdpaSm80FwdBinder", StaleBinder)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("owner,d", [(K_PREFETCH, (128, 128)), (D256, (256, 256)), (WIDE, (512, 512)), (LATER_PARTS, (128, 128))])
@pytest.mark.parametrize("change", [case[1] for case in _GATE if case[2]], ids=[case[0] for case in _GATE if case[2]])
def test_sm80_bias_graph_refuses_a_stale_binder(owner, d, change, monkeypatch):
    """A binder without the bias-declaration capability declines every bias form with a rebuild message; bias-free graphs keep it."""
    from cudnn.sdpa.fwd.engines import mismatch

    cc = {"device_cc": (9, 0), "device_sm_count": 132} if owner == LATER_PARTS else {}
    facts = _facts(d_qk=d[0], d_v=d[1], **change, **cc)
    assert mismatch(_caps(owner), facts) is None
    _use_stale_binder(monkeypatch)
    assert "rebuild the extension" in mismatch(_caps(owner), facts)
    assert mismatch(_caps(owner), _facts(d_qk=d[0], d_v=d[1], has_bias=False, bias_t=None, bias_dim=(), bias_stride=(), **cc)) is None


@pytest.mark.cpu_only_test
def test_sm80_bias_launch_build_refuses_a_stale_binder(monkeypatch):
    """The launch build shared by graph and standalone plans refuses a stale binder before it compiles."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd.prepared_sm80 import build_spec

    _use_stale_binder(monkeypatch)
    with pytest.raises(NotImplementedError, match="rebuild the extension"):
        build_spec(SimpleNamespace(_bias_present=True))


@pytest.mark.parametrize("declare", ["sample_bias", "bias_present", "wrapper"])
def test_sm80_bias_standalone_refuses_a_stale_binder(declare, monkeypatch):
    """The standalone adapter, declared either way, and its wrapper refuse a stale binder; no output is written."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80, sdpa_fwd_wrapper_sm80

    q, k, v = (torch.randn(B, heads, seq, 128, dtype=torch.bfloat16, device="cuda") for heads, seq in ((H, SQ), (HK, SK), (HK, SK)))
    o, lse = torch.full_like(q, 7), torch.full((B, H, SQ), 7.0, device="cuda")
    bias = torch.randn(1, H, SQ, SK, device="cuda")
    _use_stale_binder(monkeypatch)
    with pytest.raises(NotImplementedError, match="rebuild the extension"):
        if declare == "wrapper":
            sdpa_fwd_wrapper_sm80(q, k, v, bias_tensor=bias, scale_softmax=0.5)
        else:
            kwargs = {"sample_bias": bias} if declare == "sample_bias" else {"bias_present": True, "bias_fp32": True}
            SdpaFwdDslSm80(q, k, v, o, sample_lse=lse, scale_softmax=0.5, **kwargs).check_support()
    assert (o == 7).all() and (lse == 7).all()
