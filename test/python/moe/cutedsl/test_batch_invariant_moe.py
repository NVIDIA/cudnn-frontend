# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward-only routed experts. The rollout API has no gradient entry."""

import functools
import inspect
import re
import warnings
from pathlib import Path

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, assert_golden, assert_replays

RECIPES = ("bf16", "fp8_per_tensor", "nvfp4", "nvfp4_static", "mxfp4", "mxfp4_mxfp8", "mxfp4_bf16")
BF16_ACTIVATIONS = ("bf16", "mxfp4_bf16")


@pytest.fixture(autouse=True)
def supported():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (10, 7)}:
        pytest.skip("requires SM100, SM103 or SM107")
    from cudnn.quantize.batch_invariant.api import _require_cutedsl

    try:
        _require_cutedsl("batch-invariant MoE", torch.cuda.current_device())
    except ImportError as exc:
        pytest.skip(str(exc))


def make_inputs(identity=False, *, hidden=128, intermediate=128):
    # One generator on CPU gives the same operands when replayed on another device.
    g = torch.Generator().manual_seed(2207)
    T, E, H = 137, 4, hidden

    def rand(*shape):
        return (torch.randn(shape, generator=g) * 0.18).bfloat16().cuda()

    x = rand(T, H)
    w1, w2 = rand(E, H if identity else 2 * intermediate, H), rand(E, H, intermediate)
    if identity:
        x = torch.where(x < 0, -1.0, 1.0).bfloat16()
        w1 = torch.eye(H, device="cuda", dtype=torch.bfloat16).repeat(E, 1, 1)
        w2 = w1 * (2.0 ** torch.arange(E, device="cuda")).reshape(-1, 1, 1).bfloat16()
    ids = torch.randint(E, (T, 2), generator=g, dtype=torch.int32).cuda()
    scales = torch.rand(T, 2, generator=g).cuda()
    return x, w1, w2, ids, scales


def prepare(r, w1, w2, identity=False):
    kw = dict(hidden_states_scale_global=2.0, intermediate_scale_global=1.0) if r == "fp8_per_tensor" else {}
    if r == "nvfp4_static":
        kw.update(intermediate="static", intermediate_scales=torch.full((w1.shape[0],), 448.0, device=w1.device))
    return cudnn.ops.moe_prepare_weights(
        w1, w2, batch_invariant=True, recipe="nvfp4" if r == "nvfp4_static" else r, gated=not identity, activation="identity" if identity else None, **kw
    )


def forward(r):
    return functools.partial(cudnn.ops.moe_forward, batch_invariant=True)


def mxfp4_checkpoint(w):
    codes, sf = cudnn.ops.mxfp4_quantize_forward(w, sf_layout="linear")
    return codes, sf.reshape(*w.shape[:-1], -1)


def decode_mxfp4(codes, sf):
    # Decode checkpoint bytes independently of the kernel's scale layout and up/gate interleave.
    magnitude = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64, device=codes.device)
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
    values = torch.cat((magnitude, -magnitude))[nibbles.long()]
    return torch.ldexp(values, sf.int().repeat_interleave(32, dim=-1) - 127).bfloat16()


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES)
def test_forward_replay_and_batch(recipe):
    x, w1, w2, ids, scales = make_inputs(identity=True)
    w = prepare(recipe, w1, w2, True)
    fn = forward(recipe)
    inp = (x.float() * 2).to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x
    outputs = assert_replays(lambda: fn(inp, w, ids, scales), repeats=4)
    # Each expert's first matrix is I, its second matrix is 2**expert * I.
    # Static NVFP4 rounds the intermediate block scale 448 / 6 to E4M3 (72).
    intermediate = x.float()
    if recipe == "nvfp4_static":
        sf = torch.tensor(448.0 / 6).to(torch.float8_e4m3fn).float().item()
        intermediate = intermediate * (6 * sf / 448.0)
    expected = (intermediate * (2.0 ** ids.float() * scales).sum(-1, keepdim=True)).bfloat16()
    torch.testing.assert_close(outputs["output"], expected, rtol=0.02, atol=0.016)
    for idx in ([9], [9, 2, 0, 9, 136]):
        # Index raw bytes as torch's advanced indexing excludes some float8 dtypes.
        sub = inp.view(torch.uint8)[idx].view(inp.dtype)
        result = fn(sub, w, ids[idx], scales[idx])
        assert_bitwise(result, {"output": outputs["output"][idx]}, recipe)
    inputs = {"x": inp, "ids": ids, "scales": scales}
    if recipe == "mxfp4_bf16":
        inputs.update(fc1=w1, fc2=w2)
    assert_golden("bi_moe_" + recipe, inputs, {"output": outputs["output"]}, baseline_dir=Path(__file__).with_name("goldens"))


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES)
def test_top3_combine_slot_order(recipe):
    w1 = torch.eye(128, dtype=torch.bfloat16, device="cuda").repeat(3, 1, 1)
    w2 = w1.clone()
    w2[2].neg_()
    weights = prepare(recipe, w1, w2, identity=True)
    fn = forward(recipe)
    x = w1.new_ones((2, 128))
    x[1, ::2] = -1
    inp = (x.float() * 2).to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x

    # E0 and E1 produce v, E2 produces -v. At FP32 precision the small term
    # survives in (-v + v) + small but rounds away in (-v + small) + v.
    tiny = 2.0**-26
    ids = torch.tensor([[2, 0, 1], [2, 1, 0]], dtype=torch.int32, device=x.device)
    scores = torch.tensor([[1, 1, tiny], [1, tiny, 1]], dtype=torch.float32, device=x.device)
    # One expert captures each recipe's quantization of v without a multi-slot sum.
    (unit,) = fn(inp[:1], weights, ids.new_tensor([[1]]), scores.new_ones((1, 1)))
    residual = (unit.float() * tiny).bfloat16()
    assert torch.all(torch.isfinite(residual) & (residual > 0))
    expected = torch.cat((residual, torch.zeros_like(residual)))

    for rows in ([0], [1, 0], [0, 1, 0]):
        batch = inp.view(torch.uint8)[rows].view(inp.dtype)
        assert_bitwise(fn(batch, weights, ids[rows], scores[rows]), {"output": expected[rows]}, f"top-3 slot order {rows}")


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES)
def test_flashinfer_layer_parity(recipe):
    fi = pytest.importorskip("flashinfer.fused_moe")
    backend_name = {"bf16": "Bf16", "fp8_per_tensor": "Fp8PerTensor", "mxfp4_bf16": "W4A16"}.get(recipe, "Fp4")
    if not hasattr(fi, "MoELayer") or not hasattr(fi, f"BatchInvariant{backend_name}Config"):
        pytest.skip("FlashInfer lacks the batch-invariant MoELayer backends")
    from flashinfer.tllm_enums import RoutingMethodType

    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    quant = fi.QuantConfig()
    kw = {}
    if recipe == "bf16":
        backend = fi.BatchInvariantBf16Config()
    elif recipe == "mxfp4_bf16":
        backend = fi.BatchInvariantW4A16Config()
        quant = fi.QuantConfig(weight=fi.QuantFormat.MXFP4)
    elif recipe == "fp8_per_tensor":
        backend = fi.BatchInvariantFp8PerTensorConfig()
        quant = fi.QuantConfig(weight=fi.QuantFormat.FP8PerTensor, activation=fi.QuantFormat.FP8PerTensor)
        kw.update(hidden_states_scale_global=2.0, intermediate_scale_global=1.0)
    else:
        backend = fi.BatchInvariantFp4Config(intermediate="static" if recipe == "nvfp4_static" else "per_token")
        if recipe == "mxfp4_mxfp8" and not hasattr(fi, "BatchInvariantFp8BlockConfig"):
            pytest.skip("mixed FP4 requires FlashInfer #10175")
        wfmt = fi.QuantFormat.NVFP4 if recipe.startswith("nvfp4") else fi.QuantFormat.MXFP4
        quant = fi.QuantConfig(weight=wfmt, activation=fi.QuantFormat.MXFP8 if recipe == "mxfp4_mxfp8" else wfmt)
        kw.update(quant=quant)
        if recipe == "nvfp4_static":
            kw.update(intermediate="static", intermediate_scales=torch.full((4,), 448.0, device=x.device))
    config = fi.MoEConfig(
        routing=fi.RoutingConfig(num_experts=4, top_k=2, method=RoutingMethodType.Renormalize),
        quant=quant,
        experts=fi.ExpertConfig(intermediate_size=128),
        activation=fi.SwiGLU(),
        backend=fi.BackendOptions((backend,)),
        execution=fi.ExecutionConfig(enable_pdl=False, tune_max_num_tokens=256),
        finalize=fi.MoEFinalizeConfig(do_finalize=True),
    )
    layer = fi.MoELayer(config, device=x.device)
    weights = fi.MoEWeightPack({})
    key = "batch_invariant_" + {"bf16": "bf16", "fp8_per_tensor": "fp8_per_tensor", "mxfp4_bf16": "w4a16"}.get(recipe, "fp4")
    weights.prepare_for(key, backend.prepare_weights(w1, w2, activation=fi.SwiGLU(), **kw))
    act_kw = {"hidden_states_scale_global": 2.0} if recipe == "fp8_per_tensor" else {"quant": quant} if recipe != "bf16" else {}
    xq, sf = backend.prepare_activations(x, **act_kw)
    logits = x[:, :4].float().contiguous()
    for mode in ("logits", "packed", "unpacked"):
        ri = fi.RoutingInputMode
        if mode == "logits":
            fi_args = dict(routing_input_mode=ri.FromLogits, routing_logits=logits)
            fe_args = dict(routing_logits=logits, top_k=2)
        else:
            fi_args = dict(routing_input_mode=ri.PackedPrecomputed if mode == "packed" else ri.UnpackedPrecomputed, topk_ids=ids, topk_weights=scales)
            fe_args = dict(topk_ids=ids, topk_weights=scales, packed=mode == "packed")
        ref = layer(fi.MoEActivationPack(xq, sf, **fi_args), weights)
        out = forward(recipe)(xq if sf is None else (xq, sf), w, **fe_args)
        assert_bitwise(out, {"output": ref}, mode)
        if mode == "logits":
            small_input = xq[:3] if sf is None else (xq[:3], sf[:3])
            sub = forward(recipe)(small_input, w, routing_logits=logits[:3], top_k=2)
            assert_bitwise(sub, {"output": ref[:3]}, "decode logits")


CHECKPOINT_RECIPES = ("fp8_per_tensor", "nvfp4", "nvfp4_static", "mxfp4", "mxfp4_mxfp8")


def checkpoint_args(recipe, weights, *, prepared=False):
    kw = dict(recipe=recipe.removesuffix("_static"), batch_invariant=True, checkpoint_layout="prepared" if prepared else "linear")
    if recipe == "fp8_per_tensor":
        kw.update(weight_scales=(weights.s_w1, weights.s_w2), input_scales=(weights.s_x, weights.s_inter))
        if prepared:
            kw.update(hidden_states_scale_global=weights.m_x, intermediate_scale_global=weights.m_inter)
    if recipe.startswith("nvfp4"):
        kw.update(weight_scales=(weights.w1_alpha, weights.w2_alpha))
    if recipe == "nvfp4_static":
        kw.update(intermediate="static", intermediate_scales=weights.gs2)
        if prepared:
            kw.update(intermediate_scales_inv=weights.inv2)
    if prepared:
        if recipe == "fp8_per_tensor":
            return dict(kw, fc1=weights.w1q, fc2=weights.w2q)
        return dict(kw, fc1=weights.w1, fc2=weights.w2, block_scales=(weights.w1_sf, weights.w2_sf))
    return dict(kw, gate_first=True, **weights.restore_weights(gate_first=True))


def tensor_fields(view):
    return {k: v for k, v in view.items() if isinstance(v, torch.Tensor)}


@pytest.mark.L0
@pytest.mark.parametrize("recipe", CHECKPOINT_RECIPES)
def test_checkpoint_reload(recipe):
    x, w1, w2, ids, scores = make_inputs()
    reference = prepare(recipe, w1, w2)
    load = cudnn.ops.moe_prepare_weights
    kw = checkpoint_args(recipe, reference)
    pack = load(**kw)
    fields = tensor_fields(pack.view())
    assert_bitwise(fields, {k: reference.view()[k] for k in fields}, "repacked weights")
    inp = (x.float() * 2).to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x
    fn = forward(recipe)
    expected = fn(inp, reference, ids, scores)
    assert_bitwise(assert_replays(lambda: fn(inp, pack, ids, scores), repeats=4), expected, "checkpoint forward")
    idx = [136, 0, 7, 0]
    sub = inp.view(torch.uint8)[idx].view(inp.dtype)
    assert_bitwise(fn(sub, pack, ids[idx], scores[idx]), {"output": expected["output"][idx]}, "checkpoint subset")

    # Reuse the prepared buffers without reading a scale back to the host.
    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        shared = load(**checkpoint_args(recipe, pack, prepared=True))
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    for k, t in fields.items():
        assert shared.view()[k].data_ptr() == t.data_ptr()

    # Scale destinations must be refreshed, even if the caller retained the old pack.
    for k, t in fields.items():
        if t.ndim < 3:
            t.zero_()
    updated = load(**kw, inplace=True, out=pack)
    for k, t in fields.items():
        if t.ndim < 3:
            assert updated.view()[k].data_ptr() == t.data_ptr()
    assert_bitwise(tensor_fields(updated.view()), {k: reference.view()[k] for k in fields}, "reload")
    assert_bitwise(fn(inp, updated, ids, scores), expected, "reload forward")


@pytest.mark.L0
@pytest.mark.parametrize("recipe", CHECKPOINT_RECIPES)
def test_checkpoint_flashinfer_parity(recipe):
    fi = pytest.importorskip("flashinfer.fused_moe")
    fp8 = recipe == "fp8_per_tensor"
    backend = getattr(fi, "BatchInvariantFp8PerTensorConfig" if fp8 else "BatchInvariantFp4Config", None)
    if not hasattr(backend, "prepare_quantized_weights"):
        pytest.skip("requires FlashInfer prequantized weight support")
    if "gate_first" not in inspect.signature(backend.prepare_quantized_weights).parameters:
        pytest.skip("requires FlashInfer weight lifecycle support")
    _, w1, w2, _, _ = make_inputs()
    kw = checkpoint_args(recipe, prepare(recipe, w1, w2))
    pack = cudnn.ops.moe_prepare_weights(**kw)
    args = dict(gate_first=True, activation=fi.SwiGLU())
    if fp8:
        s1, s2 = kw["weight_scales"]
        args.update(w1_input_scale=kw["input_scales"][0], w2_input_scale=kw["input_scales"][1])
    else:
        s1, s2 = kw["block_scales"]
        fmt = fi.QuantFormat.NVFP4 if recipe.startswith("nvfp4") else fi.QuantFormat.MXFP4
        args.update(quant=fi.QuantConfig(weight=fmt, activation=fi.QuantFormat.MXFP8 if recipe == "mxfp4_mxfp8" else fmt))
        if recipe.startswith("nvfp4"):
            args.update(w1_global_scale=kw["weight_scales"][0], w2_global_scale=kw["weight_scales"][1])
        if recipe == "nvfp4_static":
            args.update(intermediate="static", intermediate_scales=kw["intermediate_scales"])
    view = backend.prepare_quantized_weights(kw["fc1"], s1, kw["fc2"], s2, **args)
    assert_bitwise(tensor_fields(pack.view()), tensor_fields(view), recipe)


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES)
def test_gated_swiglu_logits_decode_and_prefill_invariance(recipe):
    # Two and three K tiles exercise both W4A16 stage widths and different scale strides.
    x, w1, w2, ids, scales = make_inputs(hidden=256, intermediate=384) if recipe == "mxfp4_bf16" else make_inputs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        w = prepare(recipe, w1, w2)
        fn = forward(recipe)
        inp = (x.float() * 2).clamp(-448, 448).to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x
        logits = x[:, :4].float().contiguous()

        for args in (dict(routing_logits=logits, top_k=2), dict(topk_ids=ids, topk_weights=scales, packed=True)):
            full = assert_replays(lambda: fn(inp, w, **args), repeats=3)
            for idx in ([0, 1, 2], [9, 2, 0, 9, 136]):
                sub = inp.view(torch.uint8)[idx].view(inp.dtype)
                sub_args = (
                    dict(routing_logits=logits[idx], top_k=2) if "routing_logits" in args else dict(topk_ids=ids[idx], topk_weights=scales[idx], packed=True)
                )
                assert_bitwise(fn(sub, w, **sub_args), {"output": full["output"][idx]}, f"{recipe} {idx}")

        if recipe == "mxfp4_bf16":
            c1, s1 = mxfp4_checkpoint(w1)
            c2, s2 = mxfp4_checkpoint(w2)
            w1, w2 = decode_mxfp4(c1, s1), decode_mxfp4(c2, s2)
            checkpoint = cudnn.ops.moe_prepare_weights(c1, c2, recipe=recipe, batch_invariant=True, block_scales=(s1, s2))
            decoded = prepare("bf16", w1, w2)
            # With four experts and top-2 routing these cover all five token tiles.
            for n in (1, 17, 33, 65, len(x)):
                route = dict(routing_logits=logits[:n], top_k=2)
                expected = fn(x[:n], decoded, **route)
                assert_bitwise(fn(x[:n], checkpoint, **route), expected, "packed MXFP4 checkpoint")
                assert_bitwise(fn(x[:n], w, **route), expected, "MXFP4 quantized from BF16")

        # Reference check in FP64 (up rows then gate rows, SiLU(gate) * up -> fc2, slot-order combine).
        top_vals, top_idx = torch.topk(torch.softmax(logits.double(), dim=-1), k=2, dim=-1)
        top_w = top_vals / top_vals.sum(dim=-1, keepdim=True)
        x_d = inp.double() / 2.0 if recipe == "fp8_per_tensor" else x.double()
        ref = torch.zeros((x.shape[0], w2.shape[1]), dtype=torch.float64, device=x.device)
        I = w2.shape[2]
        for s in range(2):
            for e in range(w1.shape[0]):
                mask = top_idx[:, s] == e
                if mask.any():
                    proj = x_d[mask] @ w1[e].double().T
                    inter = torch.nn.functional.silu(proj[:, I:]) * proj[:, :I]
                    out_e = inter @ w2[e].double().T
                    ref[mask] += out_e * top_w[mask, s : s + 1]
        out_logits = fn(inp, w, routing_logits=logits, top_k=2)["output"]
        assert torch.isfinite(out_logits).all()
        tol = {"bf16": 0.02, "fp8_per_tensor": 0.035, "nvfp4": 0.12, "nvfp4_static": 0.12, "mxfp4": 0.18, "mxfp4_mxfp8": 0.12, "mxfp4_bf16": 0.02}[recipe]
        scale = max(ref.abs().max().item(), 1.0)
        torch.testing.assert_close(out_logits.double(), ref, rtol=tol, atol=tol * scale)

    moe_deprecations = [w_item for w_item in caught if "cudnn/moe/batch_invariant" in (w_item.filename or "")]
    assert not moe_deprecations, [str(w_item.message) for w_item in moe_deprecations]


@pytest.mark.L0
@pytest.mark.parametrize("recipe", BF16_ACTIVATIONS)
def test_bf16_routing_logits_storage_offset(recipe):
    x, w1, w2, _, _ = make_inputs(identity=True)
    weights = prepare(recipe, w1, w2, identity=True)
    fn = forward(recipe)
    # A contiguous BF16 view can start two bytes past a word boundary.
    for n in (3, 65):  # fused route + plan, then standalone routing
        logits = x.new_empty(n * 4 + 1)[1:].view(n, 4)
        logits.copy_(x[:n, :4])
        expected = fn(x[:n], weights, routing_logits=logits.clone(), top_k=2)
        assert_bitwise(fn(x[:n], weights, routing_logits=logits, top_k=2), expected, f"{recipe} with {n} tokens")


@pytest.mark.L0
@pytest.mark.parametrize("recipe", BF16_ACTIVATIONS)
def test_bf16_shard_unfinalized(recipe):
    x, w1, w2, ids, scales = make_inputs(identity=True)
    fn = forward(recipe)
    w = prepare(recipe, w1[1:3], w2[1:3], True)
    args = dict(local_expert_offset=1, num_experts=4, packed=True)
    (y,) = fn(x, w, ids, scales, **args)
    intermediate = assert_replays(lambda: fn(x, w, ids, scales, finalize=False, **args), repeats=4)
    rows, ws, index = (intermediate[key] for key in ("gemm2_output", "expert_weights", "expanded_idx_to_permuted_idx"))
    index = index.reshape_as(ids)
    assert torch.count_nonzero(rows[(index >= 0).sum().item() :]).item() == 0
    torch.testing.assert_close(index < 0, (ids < 1) | (ids > 2))
    assert_bitwise({"weights": ws}, {"weights": scales.bfloat16()})
    terms = torch.where(index[..., None] >= 0, rows[index.clamp(min=0)].float() * ws.float()[..., None], 0.0)
    assert_bitwise({"y": y}, {"y": (terms[:, 0] + terms[:, 1]).bfloat16()})


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES)
def test_empty_batch(recipe):
    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    inp = x[:0].to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x[:0]
    fn = forward(recipe)
    (y,) = fn(inp, w, routing_logits=x[:0, :4].float(), top_k=2)
    assert y.shape == (0, w2.shape[1]) and y.dtype == torch.bfloat16
    if recipe in BF16_ACTIVATIONS:
        rows, weights, index = fn(inp, w, ids[:0], scales[:0], finalize=False)
        assert rows.shape == y.shape and weights.shape == (0, 2) and index.shape == (0,)


@pytest.mark.L0
@pytest.mark.parametrize("recipe", ("nvfp4", "mxfp4", "mxfp4_mxfp8"))
def test_prequantized_input(recipe):
    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    fn = forward(recipe)
    reference = fn(x, w, ids, scales)
    if recipe == "mxfp4_mxfp8":
        pack = cudnn.ops.mxfp8_quantize_forward(x, sf_layout="linear")
        xsf_linear = pack["sf"].reshape(x.shape[0], -1)
        assert_bitwise(fn((pack["x_q"], xsf_linear), w, ids, scales), reference, "mxfp4_mxfp8 linear")
        assert_bitwise(fn((pack["x_q"], xsf_linear), w, ids, scales, sf_layout="linear"), reference, "mxfp4_mxfp8 explicit linear")
        with pytest.raises(TypeError, match="linear"):
            fn((pack["x_q"], pack["sf"]), w, ids, scales)
        with pytest.raises(ValueError, match="linear"):
            fn((pack["x_q"], xsf_linear), w, ids, scales, sf_layout="128x4")
        return
    for layout in ("linear", "128x4"):
        if recipe == "nvfp4":
            pack = cudnn.ops.nvfp4_quantize_forward(x, 1 / (448 * 6), sf_layout=layout, per_token=True)
            # Also exercise the 2-tuple unit-per-token-scale form at T=128 where 2-D linear and 128x4 shapes collide.
            unit_pack = cudnn.ops.nvfp4_quantize_forward(x[:128], 1.0, sf_layout=layout, per_token=False)
            if layout == "linear":
                with pytest.raises(ValueError, match="sf_layout"):
                    fn((unit_pack["fp4"], unit_pack["sf"]), w, ids[:128], scales[:128])
            unit_out = fn((unit_pack["fp4"], unit_pack["sf"]), w, ids[:128], scales[:128], sf_layout=layout)
            unit_ones = fn((unit_pack["fp4"], unit_pack["sf"], torch.ones(128, device=x.device)), w, ids[:128], scales[:128], sf_layout=layout)
            assert_bitwise(unit_out, unit_ones, f"nvfp4 unit 2-tuple {layout}")
        else:
            pack = cudnn.ops.mxfp4_quantize_forward(x, sf_layout=layout)
        assert_bitwise(fn(tuple(pack), w, ids, scales, sf_layout=layout), reference, layout)


@pytest.mark.L0
def test_mxfp4_bf16_checkpoint_scale_range():
    # Identity tokens and FC1 expose each decoded FC2 value. Use -1 and +0.5
    # so the products stay finite across all scale bytes, including 0 and 254.
    x = torch.eye(128, dtype=torch.bfloat16, device="cuda")
    c1, s1 = mxfp4_checkpoint(x[None])
    c2 = torch.full_like(c1, 0x1A)
    s2 = torch.arange(s1.numel() + 1, device=x.device).remainder(255).to(torch.uint8)[1:].reshape_as(s1)
    weights = cudnn.ops.moe_prepare_weights(c1, c2, recipe="mxfp4_bf16", block_scales=(s1, s2), gated=False, activation="identity", batch_invariant=True)
    ids = torch.zeros((len(x), 1), device=x.device, dtype=torch.int32)
    actual = forward("mxfp4_bf16")(x, weights, ids, torch.ones_like(ids, dtype=torch.float32))
    assert_bitwise(actual, {"output": decode_mxfp4(c2, s2)[0].T})


@pytest.mark.L0
def test_mxfp4_bf16_checkpoint_validation():
    x, w1, w2, ids, scales = make_inputs()
    c1, s1 = mxfp4_checkpoint(w1)
    c2, s2 = mxfp4_checkpoint(w2)
    pack = functools.partial(cudnn.ops.moe_prepare_weights, recipe="mxfp4_bf16", batch_invariant=True)
    host = pack(c1.cpu(), c2.cpu(), block_scales=(s1.cpu(), s2.cpu()))
    gpu = pack(w1.float().cpu(), w2.float().cpu(), device=x.device)
    for name in ("w1i", "s1t", "w2", "s2t"):
        assert torch.equal(getattr(host, name), getattr(gpu, name).cpu()), name

    # An adapter can restore the single K tile with stride 1 while retaining contiguity.
    def restore_tile(words):
        view = words.squeeze(1).unsqueeze(-1).transpose(1, 2)
        assert view.is_contiguous() and view.stride(1) == 1
        return view

    view = gpu.view()
    for key in ("s1t", "s2t"):
        view[key] = restore_tile(view[key])
    rebuilt = type(gpu).from_view(view)
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert getattr(rebuilt, key) is view[key]
    fn = forward("mxfp4_bf16")
    assert_bitwise(fn(x, rebuilt, ids, scales), fn(x, gpu, ids, scales), "reconstructed weights")
    with pytest.raises(TypeError, match="block_scales"):
        pack(c1, c2)
    with pytest.raises(ValueError, match="block_scales"):
        pack(c1, c2, recipe="mxfp4", block_scales=(s1, s2))
    with pytest.raises(ValueError, match="block_scales"):
        pack(c1, c2, block_scales=(s1,))
    with pytest.raises(ValueError, match="block_scales"):
        pack(c1, c2, block_scales=(s1, s2[..., :-1]))
    with pytest.raises(TypeError, match="uint8"):
        pack(c1, c2, block_scales=(s1, s2.float()))
    misaligned = c2.new_empty(c2.numel() + 1)[1:].view_as(c2)
    with pytest.raises(ValueError, match="16-byte"):
        pack(c1, misaligned, block_scales=(s1, s2))
    with pytest.raises(ValueError, match="128"):
        pack(w1[:, :128], w2[..., :64])
    too_wide = 65536 + 128
    with pytest.raises(ValueError, match="65536"):
        pack(w1[:1, :1].expand(1, 2 * too_wide, 128), w2[:1, :, :1].expand(1, 128, too_wide))
    with pytest.raises(TypeError, match="bf16"):
        forward("mxfp4_bf16")(x.float(), pack(w1, w2), ids, scales)
    with pytest.raises(ValueError, match="activation_params"):
        pack(w1, w2, activation="situ", activation_params=(None, None, None))
    with pytest.raises(ValueError, match="resolve_neg"):
        forward("mxfp4_bf16")(x, pack(w1, w2), ids, torch._neg_view(scales))


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("tile, experts, rows_per_expert", [(8, 1, 512), (64, 32, 17)], ids=["full", "masked"])
def test_mxfp4_bf16_warm_refill(tile, experts, rows_per_expert):
    from cudnn.moe.batch_invariant._bf16 import launch_grid
    from cudnn.moe.batch_invariant.api_w4a16 import _launch, _scale_words
    from cudnn.moe.batch_invariant.blocks.epilogue import GroupedChain
    from cudnn.moe.batch_invariant.blocks.swap_w4a16 import W4A16_RAW_STAGES_MAX
    from cudnn.moe.batch_invariant.spec_w4a16 import w4a16_knobs
    from warm_stress import StressCase, assert_warm_stress

    # Isolate the grouped GEMM so stress can poison and compare every byte it writes.
    # Each K sweep refills even the largest raw ring. The chosen dyadic products
    # and their partial sums are exactly representable in FP32.
    # With 17 of 64 tokens live, two epilogue warpgroups must release fully
    # masked subtiles. Each expert uses the same weights for the FP64 oracle.
    rows, n, k = experts * rows_per_expert, 1024, 4352
    g = torch.Generator().manual_seed(31)
    x = torch.randint(-3, 4, (rows + tile, k), generator=g).bfloat16().cuda()
    codes = torch.randint(256, (1, n, k // 2), dtype=torch.uint8, generator=g).cuda()
    sf = torch.randint(125, 130, (1, n, k // 32), dtype=torch.uint8, generator=g).cuda()
    expected = (x[:rows].double() @ decode_mxfp4(codes, sf)[0].double().T).bfloat16()
    codes = codes.expand(experts, -1, -1).contiguous()
    words = _scale_words(sf.expand(experts, -1, -1))
    out = torch.empty_like(expected)
    counts = torch.full((experts,), rows_per_expert, device=x.device, dtype=torch.int32)
    cfg = w4a16_knobs(tile)
    launch = functools.partial(_launch, x, codes, words, out, counts, cfg, GroupedChain())
    launch()
    assert_warm_stress(
        StressCase(
            f"W4A16 grouped GEMM tile {tile}",
            launch=launch,
            outputs={"out": out},
            thread_blocks=launch_grid(x.device, cfg, rows, experts, n),
            refills_per_launch=k // 256 - W4A16_RAW_STAGES_MAX,
            reference={"out": expected},
        )
    )


@pytest.mark.L0
def test_nvfp4_global_scales():
    x, w1, w2, _, _ = make_inputs(identity=True)
    experts = len(w1)
    ids = torch.arange(experts, dtype=torch.int32, device=x.device)[:, None]
    scores = torch.ones_like(ids, dtype=torch.float32)
    kwargs = dict(recipe="nvfp4", gated=False, activation="identity")
    # FC1 broadcasts one scale. FC2 clips expert 1's diagonal from 2 to 1
    # and preserves the other experts through their own global scales.
    peak = 448.0 * 6
    fc2_scales = torch.tensor([peak, peak, peak / 4, peak / 8], device=x.device)
    w = cudnn.ops.moe_prepare_weights(w1, w2, batch_invariant=True, global_scales=(peak, fc2_scales), **kwargs)
    y = forward("nvfp4")(x[:experts], w, ids, scores)
    factors = x.new_tensor([1, 1, 4, 8])[:, None]
    assert_bitwise(y, {"output": x[:experts] * factors})

    for invalid in (fc2_scales, (peak,), (peak, fc2_scales, peak)):
        with pytest.raises(ValueError, match="global_scales"):
            cudnn.ops.moe_prepare_weights(w1, w2, batch_invariant=True, global_scales=invalid, **kwargs)


@pytest.mark.L0
def test_fp8_weight_calibration_bounded_memory():
    g = torch.Generator().manual_seed(2208)
    fc1 = torch.randn(32, 512, 256, generator=g, dtype=torch.bfloat16).cuda()
    fc2 = torch.randn(32, 256, 256, generator=g, dtype=torch.bfloat16).cuda()
    fc1[0].zero_()
    fc1[1].fill_(torch.finfo(torch.bfloat16).tiny)

    def pack_from_parameters(n_experts: int):
        p1 = torch.nn.Parameter(fc1[:n_experts].clone())
        p2 = torch.nn.Parameter(fc2[:n_experts].clone())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.enable_grad():
            packed = cudnn.ops.moe_prepare_weights(
                p1, p2, batch_invariant=True, recipe="fp8_per_tensor", hidden_states_scale_global=2.0, intermediate_scale_global=1.5
            )
        retained = torch.cuda.memory_allocated() - base
        temp_overhead = torch.cuda.max_memory_allocated() - base - retained
        expected_bank_bytes = packed.w1q.nbytes + packed.w2q.nbytes
        # Retained bytes must match the packed E4M3 banks + small FP32 scale vectors (~6 MiB at E=32, never +24 MiB of autograd clamp state).
        assert retained <= expected_bank_bytes + 64 * 1024, (retained, expected_bank_bytes)
        return packed, temp_overhead

    _, temp_8 = pack_from_parameters(8)
    packed_32, temp_32 = pack_from_parameters(32)
    # Full-bank FP32 abs/interleave temporaries would grow by ~24 MiB from E=8 to E=32; bounded per-expert calibration stays flat.
    assert temp_32 < 4 * 1024 * 1024 and (temp_32 - temp_8) < 2 * 1024 * 1024, (temp_8, temp_32)

    for e in (0, 1, 7, 31):
        single = cudnn.ops.moe_prepare_weights(
            fc1[e : e + 1], fc2[e : e + 1], batch_invariant=True, recipe="fp8_per_tensor", hidden_states_scale_global=2.0, intermediate_scale_global=1.5
        )
        assert_bitwise(
            {"w1q": packed_32.w1q[e], "w2q": packed_32.w2q[e], "s_w1": packed_32.s_w1[e : e + 1], "s_w2": packed_32.s_w2[e : e + 1]},
            {"w1q": single.w1q[0], "w2q": single.w2q[0], "s_w1": single.s_w1, "s_w2": single.s_w2},
            f"fp8 per-expert calibration expert {e}",
        )

    # Every recipe detaches prepared inference weights from autograd when passed trainable nn.Parameters.
    _, w1_small, w2_small, _, _ = make_inputs()
    p1_small = torch.nn.Parameter(w1_small)
    p2_small = torch.nn.Parameter(w2_small)
    with torch.enable_grad():
        for recipe in RECIPES:
            prepared = prepare(recipe, p1_small, p2_small)
            tensors = [v for v in vars(prepared).values() if isinstance(v, torch.Tensor)]
            assert tensors and all(not t.requires_grad and t.grad_fn is None for t in tensors), recipe


@pytest.mark.L0
def test_routing_and_input_validation(monkeypatch):
    x, w1, w2, ids, scales = make_inputs()
    w = prepare("bf16", w1, w2)
    fn = forward("bf16")
    with pytest.raises(TypeError, match="torch.Tensor"):
        fn([1.0], w, ids, scales)
    with pytest.raises(ValueError, match="topk_ids"):
        fn(x, w, ids.long(), scales)
    with pytest.raises(ValueError, match="routing_logits"):
        fn(x, w, ids, scales, routing_logits=x[:, :4], top_k=2)
    with pytest.raises(TypeError, match="top_k"):
        fn(x, w, routing_logits=x[:, :4].float(), top_k=True)
    with pytest.raises(TypeError, match="top_k"):
        fn(x, w, routing_logits=x[:, :4].float(), top_k=2.0)
    with pytest.raises(TypeError, match="local_expert_offset"):
        fn(x, w, ids, scales, local_expert_offset=False, num_experts=4)
    with pytest.raises(TypeError, match="num_experts"):
        fn(x, w, ids, scales, local_expert_offset=0, num_experts=True)
    with pytest.raises(ValueError, match="local_expert_offset"):
        fn(x, w, ids, scales, local_expert_offset=1, num_experts=4)
    with pytest.raises(TypeError, match="aligned"):
        fn(x.flatten()[1 : 1 + 128].reshape(1, 128), w, ids[:1], scales[:1])
    with pytest.raises(TypeError, match="bf16"):
        fn(x[:0].float(), w, ids[:0], scales[:0])
    with pytest.raises(TypeError, match="aligned"):
        fn(torch.as_strided(x, (0, 128), (128, 2)), w, ids[:0], scales[:0])

    # Routing bias and scaling_factor dtype/device/bool validation.
    logits = x[:4, :4].float().contiguous()
    with pytest.raises(ValueError, match="bias"):
        fn(
            x[:4],
            w,
            routing_logits=logits,
            top_k=2,
            routing_method="sigmoid_renorm_bias_scaled",
            routing_bias=torch.zeros(4, dtype=torch.int32, device=x.device),
            routing_scale=1.0,
        )
    with pytest.raises(ValueError, match="device"):
        fn(
            x[:4],
            w,
            routing_logits=logits,
            top_k=2,
            routing_method="sigmoid_renorm_bias_scaled",
            routing_bias=torch.zeros(4, dtype=torch.float32),
            routing_scale=1.0,
        )
    with pytest.raises(TypeError, match="scaling_factor"):
        fn(
            x[:4],
            w,
            routing_logits=logits,
            top_k=2,
            routing_method="sigmoid_renorm_bias_scaled",
            routing_bias=torch.zeros(4, dtype=torch.float32, device=x.device),
            routing_scale=True,
        )
    with pytest.raises(ValueError, match="scaling_factor"):
        fn(
            x[:4],
            w,
            routing_logits=logits,
            top_k=2,
            routing_method="sigmoid_renorm_bias_scaled",
            routing_bias=torch.zeros(4, dtype=torch.float32, device=x.device),
            routing_scale=torch.ones(2, device=x.device),
        )

    # NaN logits are skipped when enough finite experts remain, and yield NaN output when fewer than top_k finite experts exist.
    nan_logits = torch.tensor([[float("nan"), 1.0, 2.0, -float("inf")], [float("nan"), float("nan"), 0.5, float("nan")]], device=x.device, dtype=torch.float32)
    finite_twin = torch.tensor([[-float("inf"), 1.0, 2.0, -float("inf")]], device=x.device, dtype=torch.float32)
    nan_out = fn(x[:2], w, routing_logits=nan_logits, top_k=2)["output"]
    twin_out = fn(x[:1], w, routing_logits=finite_twin, top_k=2)["output"]
    assert_bitwise({"row0": nan_out[:1]}, {"row0": twin_out}, "NaN logit skipped")
    assert torch.isnan(nan_out[1]).all()

    # Cross-recipe option rejection in moe_prepare_weights.
    with pytest.raises(ValueError, match="fp8_per_tensor"):
        cudnn.ops.moe_prepare_weights(w1, w2, batch_invariant=True, recipe="bf16", hidden_states_scale_global=1.0)
    with pytest.raises(ValueError, match="nvfp4"):
        cudnn.ops.moe_prepare_weights(w1, w2, batch_invariant=True, recipe="mxfp4", intermediate="static")
    with pytest.raises(ValueError, match="FP4"):
        cudnn.ops.moe_prepare_weights(w1, w2, batch_invariant=True, recipe="bf16", device=x.device)

    # batch_invariant=True is required, and an option of another recipe is rejected.
    with pytest.raises(ValueError, match="batch_invariant=True"):
        cudnn.ops.moe_prepare_weights(w1, w2, recipe="bf16")
    with pytest.raises(ValueError, match="batch_invariant=True"):
        cudnn.ops.moe_forward(x, w, ids, scales)
    with pytest.raises(TypeError, match="moe_prepare_weights"):
        fn(x, (w1, w2), ids, scales)
    with pytest.raises(ValueError, match="FP4"):
        fn(x, w, ids, scales, sf_layout="linear")

    # Misaligned / non-contiguous FP4 and MXFP8 activation packs.
    w_mxfp4 = prepare("mxfp4", w1, w2)
    with pytest.raises(ValueError, match="bf16"):
        forward("mxfp4")(x, w_mxfp4, ids, scales, finalize=False)
    pack4 = cudnn.ops.mxfp4_quantize_forward(x[:8], sf_layout="128x4")
    with pytest.raises(TypeError, match="2-D 128x4"):
        forward("mxfp4")((pack4["fp4"], pack4["sf"].reshape(64, 8)), w_mxfp4, ids[:8], scales[:8], sf_layout="128x4")
    w_mixed = prepare("mxfp4_mxfp8", w1, w2)
    pack8 = cudnn.ops.mxfp8_quantize_forward(x[:8], sf_layout="linear")
    strided_xq = torch.empty((8, 256), dtype=torch.float8_e4m3fn, device=x.device)[:, :128]
    with pytest.raises(TypeError, match="contiguous"):
        forward("mxfp4_mxfp8")((strided_xq, pack8["sf"].reshape(8, -1)), w_mixed, ids[:8], scales[:8])
    with pytest.raises(ValueError, match="16-byte aligned"):
        forward("mxfp4_mxfp8")(x.flatten()[1 : 1 + 8 * 128].reshape(8, 128), w_mixed, ids[:8], scales[:8])

    # Rule 7: runtime DSL version and SM107 compiler floor gates raise ImportError naming the version.
    from cudnn.quantize.batch_invariant import api as qapi

    monkeypatch.setattr(qapi, "cutedsl_requirement_error", lambda what, floor=None: f"{what} requires CuTe DSL >= 99.0.0")
    with pytest.raises(ImportError, match="99.0.0"):
        cudnn.ops.moe_prepare_weights(w1, w2, batch_invariant=True, recipe="bf16")
    monkeypatch.undo()

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 7))
    monkeypatch.setattr(qapi, "cutedsl_arch_requirement_error", lambda cc: None)
    monkeypatch.setattr(qapi, "_dsl_compiler_version", lambda: (12, 9))
    with pytest.raises(ImportError, match="13.4"):
        cudnn.ops.moe_prepare_weights(w1, w2, batch_invariant=True, recipe="bf16")


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES)
def test_current_stream_and_cuda_graph(recipe):
    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    inp = (x.float() * 2).to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x
    logits = x[:, :4].float().contiguous()
    fn = forward(recipe)
    # Warm up both precomputed and logits routing on the default stream first so entry-owned constants are populated.
    fn(inp, w, ids, scales)
    fn(inp[:3], w, routing_logits=logits[:3], top_k=2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            ref = fn(inp, w, ids, scales)
            ref_logits = fn(inp[:3], w, routing_logits=logits[:3], top_k=2)
            prev_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                warm = fn(inp, w, ids, scales)
                warm_logits = fn(inp[:3], w, routing_logits=logits[:3], top_k=2)
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
            assert_bitwise(warm, ref, "warm sync-free")
            assert_bitwise(warm_logits, ref_logits, "warm logits sync-free")
            with torch.cuda.graph(graph, stream=stream):
                prev_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    output = fn(inp, w, ids, scales)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_mode)
            graph.replay()
            assert_bitwise(output, ref, "capture")
            if recipe in CHECKPOINT_RECIPES:
                # A graph keeps the addresses captured for the first set of experts.
                # Refill those same addresses from a different checkpoint before replay.
                other = prepare(recipe, w1.flip(0), w2.flip(0))
                kw = checkpoint_args(recipe, other)
                dst = checkpoint_args(recipe, w, prepared=True)
                for key in ("fc1", "fc2"):
                    kw[key] = dst[key].copy_(kw[key])
                cudnn.ops.moe_prepare_weights(**kw, inplace=True, out=w)
                graph.replay()
                expected = fn(inp, other, ids, scales)
                assert not torch.equal(expected["output"], ref["output"])
                assert_bitwise(output, expected, "graph after reloading experts")
            scales.zero_()
            graph.replay()
            assert torch.count_nonzero(output["output"]).item() == 0
        torch.cuda.current_stream().wait_stream(stream)
    finally:
        graph.reset()


@pytest.mark.L1
def test_grouped_gemm_subset_barriers(tmp_path, monkeypatch):
    from cudnn.gemm.batch_invariant._quantized.operands import BAR_TMEM_ALLOC
    from cudnn.moe.batch_invariant import _compile as jit, schedule
    from cudnn.moe.batch_invariant.blocks import compile as kernels
    from cudnn.moe.batch_invariant.blocks.epilogue import BAR_EPI_JOIN

    options = jit.compile_options(torch.cuda.current_device())
    monkeypatch.setattr(jit, "compile_options", lambda device: f"{options} --keep-ptx --dump-dir={tmp_path}")
    monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", "1")
    chain = kernels.as_chain("plain")
    for candidates, accepts, build in (
        (schedule.grouped_knobs(), kernels.can_implement_grouped, kernels.compile_grouped_fn),
        (schedule.swapped_knobs(), kernels.can_implement_swapped, kernels.compile_swapped_fn),
    ):
        cfg = next(cfg for cfg in candidates if accepts(cfg, 128, 128, 4, chain))
        kernel = build(cfg, chain)(cfg.describe())
        # A participant count on bar.sync still promises CTA-wide convergence.
        # The TMEM and epilogue waits are reached only by their warp roles.
        counted = re.findall(r"\b(bar(?:rier)?\.(?:cta\.)?sync(?:\.aligned)?)\s+(\S+?)\s*,", kernel.__ptx__)
        assert {str(BAR_TMEM_ALLOC), str(BAR_EPI_JOIN)} <= {slot for _, slot in counted}
        assert all(op in {"barrier.sync", "barrier.cta.sync"} for op, _ in counted), counted


@pytest.mark.L1
@pytest.mark.parametrize("recipe", RECIPES)
def test_large_batch_matches_split(recipe):
    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    inp = (x.float() * 2).to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x
    fn = forward(recipe)
    (small,) = fn(inp, w, ids, scales)
    # 17,536 expert slots cross the single-block permutation plan's scheduling boundary.
    (large,) = fn(inp.repeat(64, 1), w, ids.repeat(64, 1), scales.repeat(64, 1))
    assert_bitwise({"output": large}, {"output": small.repeat(64, 1)}, "large batch")


@pytest.mark.L1
@pytest.mark.parametrize("recipe", BF16_ACTIVATIONS)
def test_grouped_routing_and_shard_decode(recipe):
    x, w1, w2, _, _ = make_inputs(identity=True)
    weights = prepare(recipe, w1[2:], w2[2:], True)
    bias = torch.tensor([9, 0, 6, 5], device=x.device, dtype=torch.float32)
    for n in (3, 65):
        logits = torch.zeros(n, 4, device=x.device)
        args = dict(num_experts=4, local_expert_offset=2)
        actual = forward(recipe)(
            x[:n], weights, routing_logits=logits, top_k=2, routing_method="sigmoid_renorm_bias_scaled_g2x1", routing_bias=bias, routing_scale=0.25, **args
        )
        # The two largest scores in group 1 sum to 12, versus 10 in group 0.
        # Both selected experts have sigmoid(0) = 0.5 before renormalization.
        expected = forward(recipe)(
            x[:n], weights, torch.tensor([2, 3], device=x.device, dtype=torch.int32).repeat(n, 1), torch.full((n, 2), 0.125, device=x.device), **args
        )
        assert_bitwise(actual, expected, "grouped routing on shard")
