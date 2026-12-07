# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward-only routed experts. The rollout API has no gradient entry."""

import re
from pathlib import Path

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, assert_golden, assert_replays

RECIPES = ("bf16", "fp8_per_tensor", "nvfp4", "nvfp4_static", "mxfp4", "mxfp4_mxfp8")


@pytest.fixture(autouse=True)
def supported():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (10, 7)}:
        pytest.skip("requires SM100, SM103 or SM107")
    from cudnn.frost.buffers import cutedsl_requirement_error

    reason = cutedsl_requirement_error("batch-invariant MoE", floor=(4, 8, 0))
    if reason:
        pytest.skip(reason)


def make_inputs(identity=False):
    # One generator on CPU gives the same operands when replayed on another device.
    g = torch.Generator().manual_seed(2207)
    T, E, H = 137, 4, 128

    def rand(*shape):
        return (torch.randn(shape, generator=g) * 0.18).bfloat16().cuda()

    x = rand(T, H)
    w1, w2 = rand(E, H if identity else 2 * H, H), rand(E, H, H)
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
    return cudnn.ops.prepare_batch_invariant_moe_weights(
        w1, w2, recipe="nvfp4" if r == "nvfp4_static" else r, gated=not identity, activation="identity" if identity else None, **kw
    )


def forward(r):
    if r == "bf16":
        return cudnn.ops.batch_invariant_moe_bf16_forward
    if r == "fp8_per_tensor":
        return cudnn.ops.batch_invariant_moe_fp8_per_tensor_forward
    return cudnn.ops.batch_invariant_moe_fp4_forward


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
    assert_golden("bi_moe_" + recipe, {"x": inp, "ids": ids, "scales": scales}, {"output": outputs["output"]}, baseline_dir=Path(__file__).with_name("goldens"))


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
    if any(not hasattr(fi, name) for name in ("MoELayer", "BatchInvariantBf16Config", "BatchInvariantFp8PerTensorConfig", "BatchInvariantFp4Config")):
        pytest.skip("FlashInfer lacks the batch-invariant MoELayer backends")
    from flashinfer.tllm_enums import RoutingMethodType

    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    backend = (
        fi.BatchInvariantBf16Config()
        if recipe == "bf16"
        else (
            fi.BatchInvariantFp8PerTensorConfig()
            if recipe == "fp8_per_tensor"
            else fi.BatchInvariantFp4Config(intermediate="static" if recipe == "nvfp4_static" else "per_token")
        )
    )
    quant = fi.QuantConfig()
    kw = {}
    if recipe == "fp8_per_tensor":
        quant = fi.QuantConfig(weight=fi.QuantFormat.FP8PerTensor, activation=fi.QuantFormat.FP8PerTensor)
        kw.update(hidden_states_scale_global=2.0, intermediate_scale_global=1.0)
    elif recipe != "bf16":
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
    key = "batch_invariant_" + (recipe if recipe in ("bf16", "fp8_per_tensor") else "fp4")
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


@pytest.mark.L0
def test_bf16_shard_unfinalized():
    x, w1, w2, ids, scales = make_inputs(identity=True)
    fn = forward("bf16")
    w = prepare("bf16", w1[1:3], w2[1:3], True)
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
    if recipe == "bf16":
        rows, weights, index = fn(inp, w, ids[:0], scales[:0], finalize=False)
        assert rows.shape == y.shape and weights.shape == (0, 2) and index.shape == (0,)


@pytest.mark.L0
@pytest.mark.parametrize("recipe", ("nvfp4", "mxfp4"))
def test_prequantized_input(recipe):
    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    fn = forward(recipe)
    reference = fn(x, w, ids, scales)
    for layout in ("linear", "128x4"):
        if recipe == "nvfp4":
            pack = cudnn.ops.nvfp4_quantize_forward(x, 1 / (448 * 6), sf_layout=layout, per_token=True)
        else:
            pack = cudnn.ops.mxfp4_quantize_forward(x, sf_layout=layout)
        assert_bitwise(fn(tuple(pack), w, ids, scales, sf_layout=layout), reference, layout)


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
    w = cudnn.ops.prepare_batch_invariant_moe_weights(w1, w2, global_scales=(peak, fc2_scales), **kwargs)
    y = forward("nvfp4")(x[:experts], w, ids, scores)
    factors = x.new_tensor([1, 1, 4, 8])[:, None]
    assert_bitwise(y, {"output": x[:experts] * factors})

    for invalid in (fc2_scales, (peak,), (peak, fc2_scales, peak)):
        with pytest.raises(ValueError, match="global_scales"):
            cudnn.ops.prepare_batch_invariant_moe_weights(w1, w2, global_scales=invalid, **kwargs)


@pytest.mark.L0
def test_routing_and_input_validation():
    x, w1, w2, ids, scales = make_inputs()
    w = prepare("bf16", w1, w2)
    fn = forward("bf16")
    with pytest.raises(ValueError, match="topk_ids"):
        fn(x, w, ids.long(), scales)
    with pytest.raises(ValueError, match="routing_logits"):
        fn(x, w, ids, scales, routing_logits=x[:, :4], top_k=2)
    with pytest.raises(ValueError, match="local_expert_offset"):
        fn(x, w, ids, scales, local_expert_offset=1, num_experts=4)
    with pytest.raises(TypeError, match="aligned"):
        fn(x.flatten()[1 : 1 + 128].reshape(1, 128), w, ids[:1], scales[:1])


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES)
def test_current_stream_and_cuda_graph(recipe):
    x, w1, w2, ids, scales = make_inputs()
    w = prepare(recipe, w1, w2)
    inp = (x.float() * 2).to(torch.float8_e4m3fn) if recipe == "fp8_per_tensor" else x
    fn = forward(recipe)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref = fn(inp, w, ids, scales)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = fn(inp, w, ids, scales)
        graph.replay()
        assert_bitwise(output, ref, "capture")
        scales.zero_()
        graph.replay()
        assert torch.count_nonzero(output["output"]).item() == 0
    torch.cuda.current_stream().wait_stream(stream)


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
def test_grouped_routing_and_shard_decode():
    x, w1, w2, _, _ = make_inputs(identity=True)
    weights = prepare("bf16", w1[2:], w2[2:], True)
    bias = torch.tensor([9, 0, 6, 5], device=x.device, dtype=torch.float32)
    for n in (3, 65):
        logits = torch.zeros(n, 4, device=x.device)
        args = dict(num_experts=4, local_expert_offset=2)
        actual = forward("bf16")(
            x[:n], weights, routing_logits=logits, top_k=2, routing_method="sigmoid_renorm_bias_scaled_g2x1", routing_bias=bias, routing_scale=0.25, **args
        )
        # The two largest scores in group 1 sum to 12, versus 10 in group 0.
        # Both selected experts have sigmoid(0) = 0.5 before renormalization.
        expected = forward("bf16")(
            x[:n], weights, torch.tensor([2, 3], device=x.device, dtype=torch.int32).repeat(n, 1), torch.full((n, 2), 0.125, device=x.device), **args
        )
        assert_bitwise(actual, expected, "grouped routing on shard")
