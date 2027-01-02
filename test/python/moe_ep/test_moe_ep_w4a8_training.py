# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native dual-output MXFP4 conversion and the torch training adapter."""

from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from cudnn import (
    BlockScaledTensor,
    MoeEp,
    MoeEpBackwardWeights,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpFc1WeightLayout,
    MoeEpForwardWeights,
    MoeEpModelConfig,
    MoeEpParallelConfig,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingSavedState,
    MoeEpTrainingWgradOutputs,
    MoeEpTuningConfig,
    MoeEpW4A8,
    MoeEpW4A8Weights,
    MoeFormat,
    pack_backward_weights,
    pack_forward_weights,
)
from cudnn.moe_ep._config import resolve_moe_ep_config
from moe_ep.moe_ep_test_support import _make_w4a8_weight_staging, _mxfp8_test_device, quantize_mxfp4


def _config(e=4, h=512, i=512, layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32):
    return MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=min(e, 2)),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=256),
        data_path=MoeEpDataPathConfig(operand_format=MoeFormat.MXFP4_MXFP8, fc1_weight_layout=layout),
        validation_mode="trusted",
    )


def _tensors(pair):
    matrices = (pair.forward.fc1, pair.forward.fc2, pair.backward.w2_transpose, pair.backward.w1_transpose)
    return {f"{j}.{field}": getattr(matrix, field).view(torch.uint8) for j, matrix in enumerate(matrices) for field in ("payload", "scale")}


def _expected(w1, w2, monkeypatch):
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_weights

    e, h, i = w2.shape
    forward, backward = _make_w4a8_weight_staging(e, h, i, w2.device)
    with monkeypatch.context() as m:
        m.setattr(_training_weights, "_pack_w4a8", lambda *args: False)
        fw = pack_forward_weights(MoeEpForwardWeights(quantize_mxfp4(w1.mT), quantize_mxfp4(w2.mT)), out=forward)
        bw = pack_backward_weights(MoeEpBackwardWeights(quantize_mxfp4(w2), quantize_mxfp4(w1)), out=backward)
    return _tensors(MoeEpW4A8Weights(fw, bw))


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_quantize_checks_target_before_allocating(monkeypatch):
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _w4a8_quantize

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    w1 = torch.empty(1, 256, 128, device=device)
    w2 = torch.empty(1, 128, 128, device=device)
    monkeypatch.setattr(_w4a8_quantize, "_KERNELS", {})
    monkeypatch.setattr(_w4a8_quantize, "_allocate", Mock(side_effect=AssertionError("allocated before checking target")))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 7))
    with MoeEp(_config(1, 128, 128)) as op, pytest.raises(NotImplementedError, match="Blackwell"):
        op.quantize_weights(w1, w2)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_dual_quantize(monkeypatch):
    import cutlass.cute as cute
    from determinism_utils import assert_bitwise, assert_replays
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _w4a8_quantize

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    monkeypatch.setattr(_w4a8_quantize, "_KERNELS", {})
    torch.manual_seed(2026)
    with patch.object(cute, "compile", wraps=cute.compile) as compiler:
        for dtindex, dtype in enumerate((torch.bfloat16, torch.float32)):
            for e, h, i in ((1, 256, 128), (3, 384, 512)):
                w1 = torch.randn(e, 2 * i, h, device=device, dtype=dtype)
                w2 = torch.randn(e, h, i, device=device, dtype=dtype)
                w1[0, :32, :32] = 0
                w1[0, 32:64, :32] = torch.tensor([0.25, -0.75, 1.25, 1.75, -2.5, 3.5, 5.0, 6.0], device=device).repeat(4)
                with MoeEp(_config(e, h, i)) as op:
                    pair = op.quantize_weights(w1, w2)
                    assert_bitwise(_tensors(pair), _expected(w1, w2, monkeypatch))
                    graph = torch.cuda.CUDAGraph()
                    try:
                        with torch.cuda.graph(graph):
                            op.quantize_weights(w1, w2, out=pair)
                        w1.normal_()
                        w2.normal_()
                        expected = _expected(w1, w2, monkeypatch)
                        outputs = _tensors(pair)

                        def replay():
                            for buf in outputs.values():
                                buf.fill_(255)
                            graph.replay()
                            return outputs

                        assert_bitwise(assert_replays(replay), expected)
                    finally:
                        graph.reset()
                    interleaved = w1.view(e, 2, i // 32, 32, h).transpose(1, 2).contiguous().view_as(w1)
                    op.quantize_weights(interleaved, w2, out=pair, fc1_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32)
                    assert_bitwise(outputs, expected)
                    assert compiler.call_count == (dtindex + 1) * 2
                    with pytest.raises(ValueError, match="contiguous"):
                        op.quantize_weights(torch._neg_view(w1), w2, out=pair)
                    with pytest.raises(ValueError, match="shape"):
                        op.quantize_weights(w1, w2[:, :-1], out=pair)
                    shared = replace(
                        pair.forward.fc1, payload=w1.view(torch.uint8).flatten()[: pair.forward.fc1.payload.numel()].view_as(pair.forward.fc1.payload)
                    )
                    overlap = replace(pair, forward=replace(pair.forward, fc1=shared))
                    with pytest.raises(ValueError, match="alias"):
                        op.quantize_weights(w1, w2, out=overlap)
                    assert_bitwise(outputs, expected)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_w4a8_autograd_lifecycle(dtype, monkeypatch):

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), MoeEpW4A8(_config(8, layout=MoeEpFc1WeightLayout.GATE_THEN_UP), device=device, dtype=dtype) as layer:
        assert set(layer.state_dict()) == {"fc1_weight", "fc2_weight"}
        quantize = Mock(wraps=layer._op.quantize_weights)
        monkeypatch.setattr(layer._op, "quantize_weights", quantize)
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.05)
        x = torch.randn(137, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.rand(137, 8, device=device).argsort(1)[:, :2].int().contiguous()
        p = torch.rand(137, 2, device=device, requires_grad=True)
        dy = torch.randn_like(x)
        inputs = (x, p, *layer.parameters())
        with pytest.raises(RuntimeError, match="stale"):
            layer(x, idx, p, is_first_microbatch=False)
        with pytest.raises(TypeError, match="contiguous torch.int32"):
            layer.forward_microbatches([(x, idx, p), (x, idx.long(), p)])
        quantize.assert_not_called()
        y = layer(x, idx, p)
        pair = layer._weights
        expected = y.detach().clone()
        grads = torch.autograd.grad(y, inputs, dy)
        first = layer(x, idx, p)
        second = layer(-x, idx, p, is_first_microbatch=False)
        torch.testing.assert_close(first, expected, atol=0, rtol=0)
        second.sum().backward()
        optimizer.zero_grad(set_to_none=True)
        x.grad = p.grad = None
        first.backward(dy)
        for value, ref in zip(inputs, grads):
            assert value.grad.dtype == value.dtype
            torch.testing.assert_close(value.grad, ref, atol=0, rtol=0)
        layer(x, idx, p).backward(dy)
        for value, ref in zip(inputs, grads):
            torch.testing.assert_close(value.grad, ref * 2, atol=0, rtol=0)
        assert quantize.call_count == 1
        optimizer.step()
        with pytest.raises(RuntimeError, match="stale"):
            layer(x, idx, p, is_first_microbatch=False)
        y = layer(x, idx, p)
        assert layer._weights is pair and quantize.call_count == 2
        assert not torch.equal(y, expected)
        layer.invalidate_weights()
        with pytest.raises(RuntimeError, match="before backward"):
            y.backward(dy)
        layer.refresh_weights()
        y = layer(x, idx, p, is_first_microbatch=True)
        assert quantize.call_count == 4
        with torch.no_grad():
            layer.fc2_weight.mul_(0.5)
        with pytest.raises(RuntimeError, match="changed or refreshed"):
            y.backward(dy)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
            hook_output = layer(x, idx, p)
            torch.autograd.grad(hook_output, inputs, dy)

        def unpack(t):
            if t.dtype == torch.bfloat16:
                return t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t)
            return t

        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
            unaligned = layer(x, idx, p)
        with monkeypatch.context() as patch:
            patch.setattr(layer._executor, "_stage", lambda *a, **kw: pytest.fail("staged an unaligned saved tensor"))
            with pytest.raises(ValueError, match="fc1_preact must be 128-byte aligned"):
                torch.autograd.grad(unaligned, inputs, dy)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                captured = layer(x, idx, p)
                captured_grads = torch.autograd.grad(captured, inputs, dy)
            with torch.no_grad():
                layer.fc1_weight.mul_(0.25)
            graph.replay()
            eager = layer(x, idx, p)
            torch.testing.assert_close(eager, captured, atol=0, rtol=0)
            for ref, g in zip(torch.autograd.grad(eager, inputs, dy), captured_grads):
                torch.testing.assert_close(g, ref, atol=0, rtol=0)
        finally:
            graph.reset()
        layer.load_state_dict(layer.state_dict())
        with pytest.raises(RuntimeError, match="stale"):
            layer(x, idx, p, is_first_microbatch=False)
        with torch.no_grad():
            layer(x, idx, p)
            layer.fc1_weight = torch.nn.Parameter(layer.fc1_weight.detach().clone())
            with pytest.raises(RuntimeError, match="stale"):
                layer(x, idx, p, is_first_microbatch=False)
        stream.synchronize()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_master_gradient_layouts():
    """Compare the 256x256 BF16 stores with an independent FP32 output specialization."""

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    torch.manual_seed(123)
    with MoeEpW4A8(_config(8), device=device) as layer:
        x, dy = torch.randn(2, 137, 512, device=device, dtype=torch.bfloat16).unbind()
        idx = torch.rand(137, 7, device=device).argsort(1)[:, :2].int().contiguous()
        p = torch.rand(137, 2, device=device)
        layer(x, idx, p).backward(dy)
        direct = [param.grad for param in layer.parameters()]
        # Repeat with FP32 masters that contain exactly the same values.
        layer.zero_grad(set_to_none=True)
        layer.float()
        layer(x, idx, p).backward(dy)
        for got, param in zip(direct, layer.parameters()):
            torch.testing.assert_close(got, param.grad.bfloat16(), atol=0, rtol=0)
            assert not got[-1].count_nonzero().item()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_prepare_requires_cuda_masters():
    with MoeEpW4A8(_config(), device="meta") as layer:
        with pytest.raises(ValueError, match="same CUDA device"):
            layer.prepare()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_memory_plan_checks_group_device(monkeypatch):
    group = _mock_ep_group(monkeypatch, 2)
    group.bound_device_id = torch.device("cuda:1")
    with MoeEpW4A8.from_model(_config().model, max_tokens_per_rank=64, ep_group=group, device="meta") as layer:
        with pytest.raises(ValueError, match="bound to cuda:1"):
            layer._op._w4a8_plan_state(torch.device("cuda:0"))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_grouped_backward_requires_all_gradients():
    from cudnn.moe_ep.w4a8 import _W4A8Function

    from contextlib import nullcontext

    layer = Mock(_accumulator=None, _generation=0)

    layer._first_launch.return_value = nullcontext()
    layer._executor.forward.side_effect = lambda x, *args, **kwargs: (x, ())
    layer._check_stream.side_effect = AssertionError("entered backward with a missing gradient")
    x = torch.ones(1, requires_grad=True)
    batch = (x, torch.zeros(1, dtype=torch.int32), torch.ones(1))
    first, _ = _W4A8Function.apply(layer, None, None, *batch, *batch)
    with pytest.raises(ValueError, match="require a gradient"):
        first.sum().backward()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_staged_backward_binds_saved_state():
    from cudnn.moe_ep import _w4a8_windows as windows

    plan = Mock(recompute=False, io={"backward_input": torch.empty(1)})
    saved = MoeEpTrainingSavedState(*(torch.empty(1) for _ in MoeEpTrainingSavedState._fields))
    with patch.object(windows, "launch_training_backward", autospec=True, return_value=(1, 2, 3)) as launch:
        windows.TrainingPlan._run_backward(plan, Mock(), None, None, False, saved)
    assert launch.call_args.kwargs["fc1_preact"] is saved.fc1_preact
    assert launch.call_args.kwargs["staged"]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_state_contract():
    from cudnn.moe_ep import _types

    assert {"MoeEpW4A8Weights", "MoeEpTrainingSavedState"} <= set(_types.__all__)
    x = torch.empty(1)
    out = MoeEpTrainingForwardOutputs(output=x, fc1_preact=None, fc1_a=x, fc1_sfa=x, valid_route_counts=x, expert_offsets=x)
    with pytest.raises(ValueError, match="five"):
        out.saved_state()
    tensors = [torch.empty(1) for _ in MoeEpTrainingSavedState._fields]
    out = MoeEpTrainingForwardOutputs(output=x, **dict(zip(MoeEpTrainingSavedState._fields, tensors)))
    state = out.saved_state()
    assert isinstance(state, MoeEpTrainingSavedState)
    assert all(got is expected for got, expected in zip(state, tensors))
    with MoeEp(_config()) as op:
        with pytest.raises(ValueError, match="mutually exclusive"):
            op.training_backward(x, x, x, weights=None, saved_state=state, fc1_a=x)
        with pytest.raises(TypeError, match="MoeEpTrainingSavedState"):
            op.training_backward(x, x, x, weights=None, saved_state=tuple(state))
    with pytest.raises(ValueError, match="MXFP4"):
        MoeEpW4A8(replace(_config(), data_path=MoeEpDataPathConfig()), device="cpu")


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("source", list(MoeEpFc1WeightLayout))
@pytest.mark.parametrize("target", list(MoeEpFc1WeightLayout))
def test_w4a8_checkpoint_portability(source, target, tmp_path):
    """The gate and up strips have distinct row numbers in the checkpoint."""
    canonical = MoeEpFc1WeightLayout.GATE_THEN_UP
    rows = torch.arange(512, dtype=torch.float32).reshape(1, 512, 1).expand(1, 512, 128).contiguous()

    def model(layout):
        return torch.nn.ModuleDict({"experts": MoeEpW4A8(_config(1, 128, 256, layout), device="cpu", dtype=torch.float32)})

    def expected(layout):
        if layout is canonical:
            return rows
        return torch.cat([rows[:, start : start + 32] for j in range(0, 256, 32) for start in (j, 256 + j)], dim=1)

    src, dst = model(source), model(target)
    with torch.no_grad():
        src.experts.fc1_weight.copy_(expected(source))
    path = tmp_path / "state.pt"
    torch.save(src.state_dict(), path)
    state = torch.load(path, weights_only=True)
    assert set(state) == {"experts.fc1_weight", "experts.fc2_weight"}
    assert torch.equal(state["experts.fc1_weight"], rows)
    dst.load_state_dict(state)
    assert torch.equal(dst.experts.fc1_weight, expected(target))
    assert torch.equal(dst.experts.fc2_weight, src.experts.fc2_weight)
    assert torch.equal(state["experts.fc1_weight"], rows)
    slot = MoeEpW4A8.convert_fc1_layout(expected(source), source=source, target=target)
    assert torch.equal(slot, expected(target))
    with pytest.raises(ValueError, match="v1"):
        MoeEpW4A8.upgrade_legacy_state_dict(state, fc1_layout=source, prefix="experts.")
    state._metadata["experts"]["version"] = 10
    with pytest.raises(RuntimeError, match="unsupported checkpoint"):
        dst.load_state_dict(state)
    state._metadata["experts"]["version"] = 1
    state["experts.fc1_weight"] = expected(source)
    for legacy in (state, dict(state)):
        with pytest.raises(RuntimeError, match="layout is ambiguous"):
            dst.load_state_dict(legacy, strict=False)
        upgraded = MoeEpW4A8.upgrade_legacy_state_dict(legacy, fc1_layout=source, prefix="experts.")
        dst.load_state_dict(upgraded)
        assert torch.equal(dst.experts.fc1_weight, expected(target))
        assert torch.equal(legacy["experts.fc1_weight"], expected(source))


def _mock_ep_group(monkeypatch, world):
    import torch.distributed as dist

    group = Mock(spec=dist.ProcessGroup)
    # Use the last rank of a non-contiguous subgroup. No CUDA allocation or collectives.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda g: world if g is group else 2 * world)
    monkeypatch.setattr(dist, "get_rank", lambda g=None: world - 1 if g is group else 2 * world - 1)
    monkeypatch.setattr(dist, "get_global_rank", lambda g, rank: 2 * rank + 1)
    return group


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("world,experts", [(8, 256), (12, 192), (16, 256), (24, 192), (32, 256), (48, 192), (64, 256)])
def test_w4a8_capacity_policy(monkeypatch, world, experts):
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    group = _mock_ep_group(monkeypatch, world)
    model = MoeEpModelConfig(num_experts=experts, top_k=8, hidden_size=7168, intermediate_size=2048)

    def build(factor):
        return MoeEpW4A8.from_model(model, max_tokens_per_rank=4096, ep_group=group, capacity_factor=factor, device="meta")

    local = experts // world
    raw_routes = world * 4096 * model.top_k
    for factor in (None, world, world + 0.5, 2.0, 1.25):
        with build(factor) as layer:
            routes = 4096 * model.top_k * min(world, factor or world)
            blocks = local + (int(routes) - local) // 128
            expected_capacity = min(raw_routes, (blocks - local + 1) * 128 + local - 1)
            assert layer.physical_recv_pool_rows == blocks * 128
            assert layer.receive_capacity == expected_capacity
            assert layer.fc1_weight.shape == (local, 4096, 7168)
            assert layer.fc2_weight.shape == (local, 7168, 2048)
            assert layer.config.validation_mode == "async"
            full = factor is None or factor >= world
            assert layer.config.training_backward_tuning.dgrad_optimization == ("rank_dedup" if full else "rolling")
            resolved = layer._op._execution_state.resolved_config
            assert resolved.topology.ep_rank == world - 1 and resolved.topology.ep_global_ranks[-1] == 2 * world - 1
            for build_config in (Mxfp8KernelConfig.for_training_forward, Mxfp8KernelConfig.for_training_backward):
                config = build_config(resolved, launch_cluster_count=74)
                assert (config.world_size, config.num_experts) == (world, local)
                assert config.max_recv_size_per_rank == raw_routes
                assert config.physical_recv_pool_size == blocks * 128
                other = replace(resolved, topology=replace(resolved.topology, ep_rank=0))
                assert config == build_config(other, launch_cluster_count=74)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_capacity_and_route_field_limits(monkeypatch):
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    group = _mock_ep_group(monkeypatch, 64)
    model = MoeEpModelConfig(num_experts=256, top_k=8, hidden_size=7168, intermediate_size=2048)

    def config(tokens, model=model, **kw):
        return MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=tokens, ep_group=group, **kw)

    for bad in (True, 0.5, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError, match="capacity_factor"):
            config(4096, capacity_factor=bad)
    with pytest.raises(ValueError, match="divisible"):
        config(4096, replace(model, num_experts=255))
    with pytest.raises(ValueError, match="mutually exclusive"):
        config(4096, capacity_factor=2, physical_recv_pool_rows=65536)
    assert config(4096, physical_recv_pool_rows=65536).training_backward_tuning.dgrad_optimization == "rolling"
    assert config(4096, replace(model, intermediate_size=4096)).training_backward_tuning.dgrad_optimization == "baseline"
    # Raw routes fit at 8192 tokens, but row+1 cannot fit after per-expert padding.
    assert config(8192).training_backward_tuning.dgrad_optimization == "rolling"
    assert config(8191).training_backward_tuning.dgrad_optimization == "rank_dedup"
    # Equivalent storage and compilation for the historical preset name.
    new = config(4096)
    legacy = replace(new, training_backward_tuning=replace(new.training_backward_tuning, dgrad_optimization="ds3_ep4_pattern"))
    build = Mxfp8KernelConfig.for_training_backward
    assert build(resolve_moe_ep_config(new), launch_cluster_count=74) == build(resolve_moe_ep_config(legacy), launch_cluster_count=74)
    rounded = config(1, capacity_factor=63)
    assert rounded.training_backward_tuning.dgrad_optimization == "rank_dedup"


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "world,tokens,factor,dedup",
    [(8, 4096, None, "rank"), (16, 4096, 2, "off"), (32, 4096, None, "rank"), (64, 4096, 2, "off"), (64, 8191, None, "rank"), (64, 8192, None, "off")],
)
def test_w4a8_kernel_topology(monkeypatch, world, tokens, factor, dedup):
    """Build real kernel descriptors for a synthetic EP group, without allocating its buffers."""
    from cudnn.moe_ep._megamoe_backend._comm import PeerMapping
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import prepare_backward_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import prepare_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl
    from cudnn.moe_ep._megamoe_backend.mxfp8._wgrad_compile import prepare_wgrad

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    group = _mock_ep_group(monkeypatch, world)
    model = MoeEpModelConfig(num_experts=256, top_k=8, hidden_size=7168, intermediate_size=2048)
    public = MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=tokens, ep_group=group, capacity_factor=factor)
    resolved = resolve_moe_ep_config(public)
    device = torch.device("cuda", 0)
    rows = resolved.receive_capacity.physical_recv_pool_rows
    for build, prepare in ((Mxfp8KernelConfig.for_training_forward, prepare_kernel), (Mxfp8KernelConfig.for_training_backward, prepare_backward_kernel)):
        cfg = build(resolved, launch_cluster_count=74)
        plan = prepare(resolved, cfg, device, architecture=(10, 3))
        assert plan.kernel.world_size == world
        assert plan.kernel.token_comm.input_dedup_mode == dedup
        assert plan.pool_token_capacity == rows
    wgrad = prepare_wgrad(resolved, pool_rows=rows, token_padding=128, sf_padding=128, device=device, architecture=(10, 3))
    assert (wgrad.experts, wgrad.pool_rows) == (model.num_experts // world, rows)
    rank = resolved.topology.ep_rank
    offsets = tuple((peer - rank) * (1 << 34) for peer in range(world))
    mapping = PeerMapping(base_address=1 << 48, offsets=offsets, rank=rank).to_sym_buffer_host()
    assert mapping.rank == world - 1 and mapping.max_ranks == world and mapping.offsets == offsets


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_accumulation_guards():
    with MoeEpW4A8(_config(1, 128, 256), device="cpu") as layer:
        w1, w2 = layer.parameters()
        with pytest.raises(ValueError, match="alias"), layer.accumulate_gradients(out=(w1.detach(), torch.empty_like(w2))):
            pass
        with pytest.raises(ValueError, match="initialized"), layer.accumulate_gradients(accumulate=True):
            pass
        with pytest.raises(TypeError, match="dtype"), layer.accumulate_gradients(out=(torch.empty_like(w1), torch.empty_like(w2).float())):
            pass
        with pytest.raises(ValueError, match="detached"), layer.accumulate_gradients(out=(w1, w2)):
            pass
        w1.grad = torch.zeros_like(w1)
        with pytest.raises(RuntimeError, match="clear existing"), layer.accumulate_gradients():
            pass
    with MoeEpW4A8(_config(1, 128, 256, MoeEpFc1WeightLayout.GATE_THEN_UP), device="cpu") as layer:
        with pytest.raises(ValueError, match="interleaved"), layer.accumulate_gradients():
            pass


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_fused_accumulation_and_capture(monkeypatch):
    from determinism_utils import assert_bitwise, assert_replays

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.manual_seed(2309)
    with torch.cuda.stream(stream), MoeEpW4A8.from_model(_config(8).model, max_tokens_per_rank=256, device=device) as layer:
        x = torch.randn(137, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        idx = torch.rand(137, 7, device=device).argsort(1)[:, :2].int().contiguous()
        p = torch.rand(137, 2, device=device, requires_grad=True)
        layer.prepare()
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
            layer(x, idx, p)
        with pytest.raises(RuntimeError, match="warm up"):
            layer.capture_step(lambda: layer(x, idx, p))
        masters = tuple(layer.parameters())
        single = torch.autograd.grad(layer(x, idx, p), (x, p, *masters), dy)
        with layer.accumulate_gradients():
            pending = layer(x, idx, p)
            with pytest.raises(RuntimeError, match="nested"), layer.accumulate_gradients():
                pass
            with pytest.raises(RuntimeError, match="during capture or gradient"):
                layer.close()
        with pytest.raises(RuntimeError, match="same accumulation"):
            pending.backward(dy)
        assert all(w.grad is None for w in masters)
        with pytest.raises(RuntimeError, match="changed during gradient accumulation"), layer.accumulate_gradients(), torch.no_grad():
            layer.fc1_weight.add_(0)
        main_grads = tuple(torch.ones_like(w, dtype=torch.float32) for w in masters)
        with layer.accumulate_gradients(out=main_grads):
            layer(x, idx, p).backward(dy)
        for value, ref in zip(main_grads, single[2:]):
            torch.testing.assert_close(value.bfloat16(), ref, atol=0, rtol=0)
        initial = tuple(t.clone() for t in main_grads)
        with layer.accumulate_gradients(out=main_grads, accumulate=True):
            layer(x, idx, p).backward(dy)
        for value, ref in zip(main_grads, initial):
            torch.testing.assert_close(value, 2 * ref, atol=0, rtol=0)
        assert all(w.grad is None for w in masters)

        def step():
            layer.zero_grad(set_to_none=True)
            x.grad = p.grad = None
            with layer.accumulate_gradients() as buffers:
                a, b = layer(x, idx, p), layer(x, idx, p)
                b.backward(dy)
                a.backward(dy)
            assert all(g is w.grad for g, w in zip(buffers, masters))
            return a.detach(), x.grad, p.grad, *buffers

        expected = step()
        for value, ref in zip(expected[1:], single):
            torch.testing.assert_close(value, 2 * ref, atol=0, rtol=0)
        quantize = Mock(wraps=layer._op.quantize_weights)
        monkeypatch.setattr(layer._op, "quantize_weights", quantize)
        mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            step()
        finally:
            torch.cuda.set_sync_debug_mode(mode)
        replay = layer.capture_step(step)
        try:
            assert quantize.call_count == 1
            names = ("y", "dx", "dprob", "dw1", "dw2")
            assert_bitwise(assert_replays(lambda: dict(zip(names, replay(), strict=True))), dict(zip(names, expected, strict=True)))
            with torch.no_grad():
                layer.fc1_weight.mul_(0.5)
                idx.copy_(idx.roll(1, 0))
            replayed = replay()
            with pytest.raises(RuntimeError, match="stale"):
                layer(x, idx, p, is_first_microbatch=False)
            for got, ref in zip(replayed, step()):
                torch.testing.assert_close(got, ref, atol=0, rtol=0)
            layer.fc1_weight = torch.nn.Parameter(layer.fc1_weight.detach().clone())
            with pytest.raises(RuntimeError, match="storage changed"):
                replay()
        finally:
            replay.reset()
    layer.close()
    with pytest.raises(RuntimeError, match="closed"):
        replay()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_capture_tracks_independent_layers():
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    options = dict(model=_config(1, 128, 256).model, max_tokens_per_rank=1, device=device)
    with torch.cuda.stream(stream), torch.no_grad(), MoeEpW4A8.from_model(**options) as a, MoeEpW4A8.from_model(**options) as b:
        x = torch.ones(1, 128, dtype=torch.bfloat16, device=device)
        batch = x, torch.zeros(1, 1, dtype=torch.int32, device=device), torch.ones(1, 1, device=device)
        a(*batch)
        b(*batch)

        def step():
            a(*batch)
            b(*batch)
            b.fc2_weight.zero_()

        replay = a.capture_step(step)
        assert b(*batch).count_nonzero() > 0
        replay()
        assert b(*batch).count_nonzero() == 0
        b.close()
        with pytest.raises(RuntimeError, match="reset"):
            replay()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("world", [8, 12, 16, 24, 32, 48, 64])
def test_w4a8_lossless_window_planning(monkeypatch, world):
    group = _mock_ep_group(monkeypatch, world)
    model = MoeEpModelConfig(num_experts=world * 4, top_k=8, hidden_size=7168, intermediate_size=2048)
    options = dict(max_tokens_per_rank=4096, ep_group=group, device="meta", recompute_fc1=True)
    with MoeEpW4A8.from_model(model, **options) as layer:
        assert layer.receive_capacity == world * 4096 * model.top_k
        assert 40960 <= layer.route_window_size < 40960 + 128
        assert layer.physical_recv_pool_rows == 41344
        assert layer._op.training_backward_tuning.dgrad_optimization == "rolling"
    with MoeEpW4A8.from_model(model, **options, route_window_size=0) as layer:
        assert layer.route_window_size == layer.receive_capacity
    for invalid in (-1, True, 1.5, world * model.top_k - 1):
        with pytest.raises(ValueError, match="route_window_size"):
            MoeEpW4A8.from_model(model, **options, route_window_size=invalid)
    for invalid in (-1, False, 1.5):
        with pytest.raises(ValueError, match="fc1_ring_slots"):
            MoeEpW4A8.from_model(model, **options, fc1_ring_slots=invalid)
    with pytest.raises(ValueError, match="mutually exclusive"):
        MoeEpW4A8.from_model(model, **options, route_window_size=8192, capacity_factor=2)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_route_window_partition(monkeypatch):
    """Every chunk fits. A full destination switches windows for all ranks together."""
    from cudnn.moe_ep._w4a8_windows import RouteWindows

    world, tokens, k = 8, 137, 2
    group = _mock_ep_group(monkeypatch, world)
    model = MoeEpModelConfig(num_experts=4 * world, top_k=k, hidden_size=512, intermediate_size=512)
    config = MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=tokens, ep_group=group)
    windows = RouteWindows(config, 256, torch.device("cpu"))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda counts, group: counts.mul_(world))
    for live in (0, 1, 15, 16, 17, 137):
        ids = torch.full((tokens, k), -1, dtype=torch.int32)
        ids[:live] = torch.tensor([2, 3])
        windows.schedule(ids)
        windows.routes.copy_(ids)
        windows.stop.zero_()
        visited = torch.zeros(tokens, dtype=torch.int32)
        for _ in range(windows.chunks):
            start = int(windows.stop)
            windows.advance(ids)
            assert int(windows.stop) > start
            assert (ids >= 0).sum() * world <= windows.capacity
            visited.add_(windows.active[:, 0])
            if not windows.more.item():
                break
        assert torch.all(visited == 1)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_checkpoint_expert_scan():
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_stage import Mxfp8TrainingStager

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stager = Mxfp8TrainingStager(512, 2)
    for experts in (1, 4, 8, 16, 32, 33, 64):
        snapshot = torch.tensor([0, 1, 127, 128, 129, 1024, 4097], device=device, dtype=torch.int32).repeat(10)[:experts]
        counts = torch.empty_like(snapshot)
        ends = torch.empty_like(snapshot)
        scan = stager.bind_expert_scan(snapshot, counts, ends, 128)
        scan()
        torch.testing.assert_close(counts, snapshot)
        torch.testing.assert_close(ends, ((snapshot + 127) // 128 * 128).cumsum(0, dtype=torch.int32))


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_inline_wgrad_requires_preparation():
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    with MoeEp(_config(8)) as op:
        op.prepare_training(device=device)
        with pytest.raises(RuntimeError, match="enable_inline_wgrad=True"):
            op.training_backward_with_wgrad(
                None,
                None,
                None,
                weights=None,
                fc1_preact=None,
                fc1_a=None,
                fc1_sfa=None,
                valid_route_counts=None,
                expert_offsets=None,
                out=None,
                wgrad_out=None,
            )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_checkpoint_replay_and_compile_cache(monkeypatch):
    """Vary live rows without recompiling, then replay a different number of windows."""
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _compile

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    model = _config(8).model
    torch.manual_seed(829)
    compile_kernel = Mock(wraps=_compile._compile_kernel)
    monkeypatch.setattr(_compile, "_compile_kernel", compile_kernel)
    monkeypatch.setattr(_compile, "_COMPILE_CACHE", {})
    with torch.cuda.stream(stream), MoeEpW4A8.from_model(model, max_tokens_per_rank=513, device=device, recompute_fc1=True, route_window_size=256) as layer:
        x = torch.randn(513, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        p = torch.rand(513, 2, device=device, requires_grad=True)
        ids = torch.arange(513 * 2, dtype=torch.int32, device=device).view(-1, 2) % 8

        def step(rows):
            y = layer(x[:rows], ids[:rows], p[:rows])
            return y.detach(), *torch.autograd.grad(y, (x, p, *layer.parameters()), dy[:rows])

        for n in (1, 127, 128, 129, 255, 513):
            result = step(n)
            assert all(torch.isfinite(t).all() for t in result)
        assert compile_kernel.call_count == 2  # checkpoint and producer-only replay
        # Free cached allocator blocks before reusing either conditional
        # graph. Child nodes must reference only storage owned by the plan.
        torch.cuda.empty_cache()
        for actual, expected in zip(step(513), result, strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        with torch.no_grad():
            ids.copy_(ids.roll(3, 0))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                previous = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    output = step(513)
                finally:
                    torch.cuda.set_sync_debug_mode(previous)
            for _ in range(3):
                with torch.no_grad():
                    x.neg_()
                    ids.copy_(ids.roll(1, 0))
                    for value in output:
                        value.fill_(float("nan"))
                graph.replay()
                expected = step(513)
                for value, reference in zip(output, expected, strict=True):
                    torch.testing.assert_close(value, reference, atol=1e-6, rtol=1e-5)
            assert compile_kernel.call_count == 2
        finally:
            graph.reset()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_single_token_partial_cluster():
    """One 128-row pool leaves the second CTA without a valid routing score."""
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    with MoeEpW4A8.from_model(_config(1, 128, 256).model, max_tokens_per_rank=1, device=device) as layer:
        assert layer.physical_recv_pool_rows == 128
        x = torch.ones(1, 128, dtype=torch.bfloat16, device=device)
        ids = torch.zeros(1, 1, dtype=torch.int32, device=device)
        p = torch.ones(1, 1, device=device)
        y = layer(x, ids, p)
        assert torch.isfinite(y).all()
        torch.testing.assert_close(layer(x, ids, p.zero_()), torch.zeros_like(y), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("checkpoint", [False, True], ids=["saved", "checkpoint-stress"])
def test_w4a8_ring_wrap_matches_unbounded(checkpoint):
    """Cross multiple ring boundaries inside an expert with a ragged last tile."""
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.manual_seed(827)
    model = _config(4, 1024, 1024).model
    tokens = 18433
    with torch.cuda.stream(stream):
        x = torch.randn(tokens, 1024, device=device, dtype=torch.bfloat16)
        ids = torch.tensor([[1, 2]], dtype=torch.int32, device=device).expand(tokens, -1).contiguous()
        scores = torch.rand(tokens, 2, device=device)
        with MoeEpW4A8.from_model(model, max_tokens_per_rank=tokens, device=device, fc1_ring_slots=0) as full:
            weights = full.state_dict()
            with torch.no_grad():
                expected = full(x, ids, scores)
            size = full._op._training_state.forward_prepared.kernel.get_workspace_sizes()[0]
        with MoeEpW4A8.from_model(model, max_tokens_per_rank=tokens, device=device, fc1_ring_slots=1, recompute_fc1=checkpoint) as ring:
            ring.load_state_dict(weights)
            ring.prepare()
            kernel = ring._op._training_state.forward_prepared.kernel
            assert 0 < kernel.ring_slots * kernel.mma_tiler[0] < tokens
            assert kernel.get_workspace_sizes()[0] < size
            with torch.no_grad():
                for _ in range(3):
                    torch.testing.assert_close(ring(x, ids, scores), expected, atol=0, rtol=0)
            if checkpoint:
                from warm_stress import StressCase, assert_warm_stress

                # Replay the staged checkpoint kernel alone. Its only public
                # output is the symmetric buffer, before the module clones it.
                plan = ring._executor
                scratch = plan.execution.scratch
                rows = kernel.ring_slots * kernel.mma_tiler[0]
                assert_warm_stress(
                    StressCase(
                        name="W4A8 checkpoint FC1 ring",
                        launch=lambda: plan._run_forward(ring._weights.forward),
                        outputs={"y": scratch.forward_output, "overflow": scratch.forward_overflow},
                        reference={"y": expected, "overflow": torch.zeros_like(scratch.forward_overflow)},
                        thread_blocks=kernel.launch_cluster_count * kernel.cluster_shape_mn[0] * kernel.cluster_shape_mn[1],
                        refills_per_launch=(tokens - 1) // rows,
                    )
                )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("ep", [8, 16, 32, 64])
def test_w4a8_memory_plan(monkeypatch, ep):
    from cudnn import MoeEpW4A8MemoryPlan, MoeEpW4A8MemoryPolicy

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    group = _mock_ep_group(monkeypatch, ep)
    model = MoeEpModelConfig(num_experts=256, top_k=8, hidden_size=7168, intermediate_size=2048)
    options = dict(ep_group=group, device="meta", max_tokens_per_rank=4096)
    with MoeEpW4A8.from_model(model, **options, memory_policy="balanced") as layer:
        before = torch.cuda.memory_allocated(device)
        plan = layer.memory_plan(device=device)
        assert torch.cuda.memory_allocated(device) == before
        assert isinstance(plan, MoeEpW4A8MemoryPlan)
        assert plan.ep_size == ep and plan.experts_per_rank == 256 // ep
        assert plan.receive_capacity == ep * 4096 * 8
        assert plan.max_windows > 1 and plan.fc1_ring_slots > 0
        assert plan.overflow_policy == "window" and plan.dgrad_optimization == "rolling"
        assert plan.gradient_bytes == sum(p.nbytes for p in layer.parameters())
        assert dict(plan.buffers)["weight_scales"] == plan.gradient_bytes // 32
        assert layer._device is None
    with MoeEpW4A8.from_model(model, **options, memory_policy="compact") as compact:
        reduced = compact.memory_plan(device=device)
        assert reduced.dgrad_ring_slots > 0 and reduced.recycled_wgrad_bytes > 0
        assert reduced.resident_bytes + reduced.recycled_wgrad_bytes < plan.resident_bytes
        assert reduced.shared_resident_bytes(3) == 3 * reduced.resident_bytes - 2 * reduced.workspace_bytes
        assert reduced.max_windows == plan.max_windows
        assert reduced.receive_capacity == plan.receive_capacity
        assert compact._device is None
    with MoeEpW4A8.from_model(model, **options, memory_policy="pipelined", combine_reduction="rank_bf16", symmetric_backend="torch") as pipelined:
        double = pipelined.memory_plan(device=device)
        assert double.wgrad_ring_slots == 2 and double.max_windows == reduced.max_windows
        assert double.wgrad_slot_bytes == reduced.wgrad_slot_bytes > 0
        assert double.recycled_wgrad_bytes == 2 * reduced.recycled_wgrad_bytes
        assert double.symmetric_backend == "torch" and reduced.symmetric_backend == "nvshmem"
        extra = double.wgrad_slot_bytes + dict(double.buffers)["window.slot_schedule"]
        assert double.shared_resident_bytes(3) == reduced.shared_resident_bytes(3) + extra
    with MoeEpW4A8.from_model(model, **options, memory_policy="full") as full:
        other = full.memory_plan(device=device)
        assert other.max_windows == 1 and other.overflow_policy == "full"
        assert other.resident_bytes > plan.resident_bytes
        assert other.saved_per_forward_bytes > plan.saved_per_forward_bytes
    with pytest.raises(ValueError, match="fixed receive cap"):
        MoeEpW4A8.from_model(model, **options, memory_policy="balanced", capacity_factor=2.0)
    with pytest.raises(ValueError, match="individual"):
        MoeEpW4A8.from_model(model, **options, memory_policy=MoeEpW4A8MemoryPolicy(), route_window_size=0)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_checkpoint_rejects_duplicate_parameter():
    with MoeEpW4A8(_config(1, 128, 128), device="cpu") as layer:
        opt = torch.optim.SGD(layer.parameters(), lr=0.01)
        opt.param_groups[0]["params"].append(layer.fc1_weight)
        with pytest.raises(ValueError, match="fc1_weight exactly once"):
            layer.training_state_dict(opt)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("src_ep,dst_ep", [(8, 64), (64, 8), (16, 32), (32, 16), (8, 8)])
def test_w4a8_optimizer_reshard(monkeypatch, src_ep, dst_ep):
    import torch.distributed as dist

    # Exercise the last contiguous expert range on non-contiguous EP groups.
    model = MoeEpModelConfig(num_experts=64, hidden_size=128, intermediate_size=128, top_k=2)
    dst_group = _mock_ep_group(monkeypatch, dst_ep)
    target = MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=32, ep_group=dst_group)
    target = replace(target, data_path=replace(target.data_path, fc1_weight_layout=MoeEpFc1WeightLayout.GATE_THEN_UP))
    with MoeEpW4A8(target, device="cpu", dtype=torch.float32) as dst:
        opt = torch.optim.AdamW(dst.parameters(), lr=0.001)
        n = 64 // dst_ep
        shards = []
        for rank in range((64 - n) // (64 // src_ep), src_ep):
            group = _mock_ep_group(monkeypatch, src_ep)
            monkeypatch.setattr(dist, "get_rank", lambda g=None: rank if g is group else rank * 2 + 1)
            with MoeEpW4A8.from_model(model, max_tokens_per_rank=32, ep_group=group, device="cpu", dtype=torch.float32) as src:
                src_opt = torch.optim.AdamW(src.parameters(), lr=0.001)
                for p in src.parameters():
                    p.grad = torch.arange(p.numel(), dtype=p.dtype).view_as(p).remainder(29) + 1
                src_opt.step()
                shards.append(src.training_state_dict(src_opt))
                for p in src.parameters():
                    p.grad = torch.ones_like(p)
                src_opt.step()
                shards[-1]["expected_next"] = src.training_state_dict(src_opt)
        if len(shards) > 1:
            original = dst.fc1_weight.detach().clone()
            with pytest.raises(ValueError, match="missing source"):
                dst.load_training_state_dict(opt, shards[1:])
            with pytest.raises(ValueError, match="duplicate"):
                dst.load_training_state_dict(opt, [*shards, shards[-1]])
            shards[-1]["state"]["fc1_weight"]["step"].add_(1)
            with pytest.raises(ValueError, match="inconsistent scalar"):
                dst.load_training_state_dict(opt, shards)
            shards[-1]["state"]["fc1_weight"]["step"].sub_(1)
            assert torch.equal(original, dst.fc1_weight) and not opt.state
        dst.load_training_state_dict(opt, reversed(shards))
        for name, p in dst.named_parameters():
            tensors = [shard["weights"][name] for shard in shards]
            assert torch.equal(p, torch.cat(tensors)[-n:])
            p.grad = torch.ones_like(p)
        opt.step()
        for name, p in dst.named_parameters():
            ref = torch.cat([s["expected_next"]["weights"][name] for s in shards])[-n:]
            torch.testing.assert_close(p, ref, rtol=0, atol=0)
            for slot in ("exp_avg", "exp_avg_sq"):
                expected = torch.cat([s["expected_next"]["state"][name][slot] for s in shards])[-n:]
                torch.testing.assert_close(opt.state[p][slot], expected, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_recompute_shared_inputs():
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    with MoeEpW4A8.from_model(_config(1).model, max_tokens_per_rank=8, device=device, memory_policy="balanced") as layer:
        x = torch.rand(8, 512, device=device)
        ids = torch.zeros(8, 1, device=device, dtype=torch.int32)
        p = x.flatten()[:8, None]
        layer(x, ids, p.clone()).sum().backward()
        # A singleton expert axis may have zero stride in a contiguous buffer.
        out = tuple(torch.empty_like(w).as_strided(w.shape, (0, *w.stride()[1:])) for w in layer.parameters())
        with layer.accumulate_gradients(out=out):
            layer(x, ids, p).sum().backward()
        for result, w in zip(out, layer.parameters()):
            torch.testing.assert_close(result, w.grad, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_grouped_backward_checks_later_inputs_before_writes():
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    with MoeEpW4A8.from_model(_config().model, max_tokens_per_rank=8, device=device) as layer:
        x = torch.rand(8, 512, device=device)
        ids = torch.arange(2, dtype=torch.int32, device=device).repeat(8, 1)
        out = tuple(torch.ones_like(w, dtype=torch.float32) for w in layer.parameters())
        p = out[0].flatten()[:16].view(8, 2)
        with layer.accumulate_gradients(out=out):
            a, b = layer.forward_microbatches([(x, ids, p.clone()), (x, ids, p)])
            with pytest.raises(ValueError, match="alias"):
                (a + b).sum().backward()
        assert all((g == 1).all() for g in out)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("policy,precision", [("balanced", "fp32"), ("full", "fp32"), ("balanced", "bf16")])
def test_w4a8_grouped_autograd(monkeypatch, policy, precision):
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        MoeEpW4A8.from_model(_config(8).model, max_tokens_per_rank=256, device=device, memory_policy=policy, swiglu_io_precision=precision) as layer,
    ):
        batches = []
        torch.manual_seed(529)
        for n in (31, 129):
            batches.append(
                (
                    torch.randn(n, 512, device=device, dtype=torch.bfloat16, requires_grad=True),
                    torch.randint(0, 4, (n, 2), device=device, dtype=torch.int32) * 2 + torch.arange(2, device=device, dtype=torch.int32),
                    torch.rand(n, 2, device=device, requires_grad=True),
                )
            )
        grad = [torch.randn_like(b[0]) for b in batches]
        parameters = tuple(layer.parameters())
        inputs = parameters + tuple(t for b in batches for t in (b[0], b[2]))
        with layer.accumulate_gradients():
            for b, dy in zip(batches, grad):
                layer(*b).backward(dy)
        ref = [t.grad for t in inputs]
        for t in inputs:
            t.grad = None
        hooks = [Mock(return_value=None) for _ in parameters]
        handles = [param.register_hook(hook) for param, hook in zip(parameters, hooks)]
        result = layer.forward_microbatches(batches)
        torch.autograd.backward(result, grad)
        for handle, hook in zip(handles, hooks):
            handle.remove()
            hook.assert_called_once()
        for t, want in zip(inputs, ref):
            torch.testing.assert_close(t.grad, want, atol=1e-6, rtol=1e-5)
        for t in inputs:
            t.grad = None
        reducer = Mock()
        with layer.accumulate_gradients(reducer=reducer):
            pass
        reducer.assert_not_called()
        with pytest.raises(RuntimeError, match="aborted"), layer.accumulate_gradients(reducer=reducer):
            layer(*batches[0]).backward(grad[0])
            raise RuntimeError("aborted")
        reducer.assert_not_called()
        assert all(p.grad is None for p in parameters)
        external = tuple(torch.empty_like(p, dtype=torch.float32) for p in parameters)
        with layer.accumulate_gradients(reducer=reducer, out=external):
            for b, dy in zip(batches, grad):
                layer(*b).backward(dy)
        reducer.assert_called_once()
        assert reducer.call_args.args[0] is external and all(p.grad is None for p in parameters)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_swiglu_io_precision():
    """Choose a weighted SwiGLU just above an E4M3 tie that BF16 rounds to the tie."""
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    model = _config(4).model
    options = dict(max_tokens_per_rank=256, device=device)
    with pytest.raises(ValueError, match="swiglu_io_precision"):
        MoeEpW4A8.from_model(model, **options, swiglu_io_precision="invalid")
    with pytest.raises(ValueError, match="W4A8"):
        MoeEpDataPathConfig(swiglu_io_precision="bf16")
    # With identity projections and constant inputs the exact activation
    # is sigmoid(1) * 0.729. BF16 rounds this to 0.53125 before MXFP8.
    x = torch.ones(128, 512, dtype=torch.bfloat16, device=device)
    ids = torch.tensor([0, 1], dtype=torch.int32, device=device).repeat(128, 1)
    probs = torch.tensor([0.729, 0.0], dtype=torch.float32, device=device).repeat(128, 1)
    eye = torch.eye(512, dtype=x.dtype, device=device)
    for precision, expected in (("fp32", 0.5625), ("bf16", 0.5)):
        with MoeEpW4A8.from_model(model, **options, swiglu_io_precision=precision) as layer, torch.no_grad():
            layer.fc1_weight.copy_(torch.cat([eye, eye]).reshape(2, -1, 32, 512).transpose(0, 1).reshape(1024, 512))
            layer.fc2_weight.copy_(eye)
            torch.testing.assert_close(layer(x, ids, probs), torch.full_like(x, expected), atol=0, rtol=0)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_compact_policy_validation():
    from cudnn import MoeEpW4A8MemoryPolicy

    with pytest.raises(ValueError, match="recompute"):
        MoeEpW4A8MemoryPolicy(recompute_fc1=False, recycle_wgrad=True)
    for value in (-1, True, 0.25):
        with pytest.raises(ValueError, match="dgrad_ring_slots"):
            MoeEpW4A8MemoryPolicy(dgrad_ring_slots=value)
    for value in (0, -1, None, True, 0.25):
        with pytest.raises(ValueError, match="wgrad_ring_slots"):
            MoeEpW4A8MemoryPolicy(wgrad_ring_slots=value)
    for kwargs in (dict(recompute_fc1=False), dict(route_window_size=0)):
        with pytest.raises(ValueError, match="WGrad pipeline"):
            MoeEpW4A8MemoryPolicy(wgrad_ring_slots=2, **kwargs)
    for name in ("symmetric_backend", "combine_reduction"):
        with pytest.raises(ValueError, match=name):
            MoeEpW4A8.from_model(_config(4).model, max_tokens_per_rank=256, device="meta", **{name: "invalid"})
    with pytest.raises(ValueError, match="nonempty"):
        MoeEpW4A8.prepare_shared([])


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_dgrad_ring_wrap(monkeypatch):
    """Wrap inside a single expert and cross a ragged expert boundary."""
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _backward_compile

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(153)
        tokens = 18433
        cfg = MoeEpConfig.for_w4a8_training(_config(4, 1024, 2048).model, max_tokens_per_rank=tokens)
        cfg = replace(cfg, training_backward_tuning=replace(cfg.training_backward_tuning, dgrad_optimization="rolling", input_dedup_mode="off"))
        x = torch.randn(tokens, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        ids = torch.tensor([[1, 2]], device=device, dtype=torch.int32).expand(tokens, -1).contiguous()
        p = torch.rand(tokens, 2, device=device, requires_grad=True)

        def run(layer, n):
            y = layer(x[:n], ids[:n], p[:n])
            return (y.detach(), *torch.autograd.grad(y, (x, p, *layer.parameters()), dy[:n]))

        compile_kernel = Mock(wraps=_backward_compile._compile_kernel)
        monkeypatch.setattr(_backward_compile, "_COMPILE_CACHE", {})
        monkeypatch.setattr(_backward_compile, "_compile_kernel", compile_kernel)
        with MoeEpW4A8(cfg, device=device, memory_policy="balanced") as ref, MoeEpW4A8(cfg, device=device, memory_policy="compact") as ring:
            ring.load_state_dict(ref.state_dict())
            assert 0 < ring.memory_plan().dgrad_ring_slots * 256 < tokens
            for n in (tokens, 257, 1, tokens - 1):
                expected = run(ref, n)
                actual = run(ring, n)
                assert compile_kernel.call_count == 2
                for j, (a, b) in enumerate(zip(actual, expected)):
                    torch.testing.assert_close(a, b, atol=1e-4 if j == 2 else 0, rtol=1e-5 if j == 2 else 0)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_w4a8_shared_workspaces(monkeypatch, depth):
    from cudnn import MoeEpW4A8MemoryPolicy
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _wgrad_compile

    cache = {}
    monkeypatch.setattr(_wgrad_compile, "_COMPILE_CACHE", cache)

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(387)
        model = _config(4, 512, 512).model
        options = dict(max_tokens_per_rank=513, device=device)
        policy = MoeEpW4A8MemoryPolicy(route_window_size=256, recycle_wgrad=True, wgrad_ring_slots=depth)
        with (
            MoeEpW4A8.from_model(model, **options, memory_policy=policy) as a,
            MoeEpW4A8.from_model(model, **options, memory_policy=policy) as b,
            MoeEpW4A8.from_model(model, **options, recompute_fc1=True, route_window_size=256) as ref,
        ):
            with pytest.raises(ValueError, match="distinct"):
                MoeEpW4A8.prepare_shared([a, a])
            with pytest.raises(ValueError, match="match"):
                MoeEpW4A8.prepare_shared([a, ref])
            MoeEpW4A8.prepare_shared([a, b])
            assert a.memory_plan().wgrad_ring_slots == depth
            assert a._executor.ring is b._executor.ring
            if depth > 1:
                assert a._executor.concurrent_replay.launch_cluster_count == a._executor.replay_plan.launch_cluster_count // 2
                assert a._executor.concurrent_backward.launch_cluster_count == a._executor.state.backward_prepared.launch_cluster_count // 2
                slots = a._executor.ring.slots
                operands = {name: t for name, t in vars(slots[0].operands()).items() if isinstance(t, torch.Tensor)}
                for name in operands:
                    assert len({getattr(slot.operands(), name).data_ptr() for slot in slots}) == depth
                assert a.memory_plan().wgrad_slot_bytes == sum(
                    {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in operands.values()}.values()
                )
            assert a._executor.state is b._executor.state
            assert a._executor.graphs is not b._executor.graphs
            assert a._executor.record.fc1_preact.data_ptr() == b._executor.out.fc2_b.data_ptr()
            assert a._executor.record.fc1_a.data_ptr() == b._executor.record.fc1_a.data_ptr()
            x = torch.randn(513, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn_like(x)
            p = torch.rand(513, 2, device=device, requires_grad=True)
            ids = torch.rand(513, 4, device=device).argsort(1)[:, :2].int().contiguous()

            def run(layer):
                y = layer(x, ids, p)
                return y.detach(), *torch.autograd.grad(y, (x, p, *layer.parameters()), dy)

            def check(got, expected):
                for j, (u, v) in enumerate(zip(got, expected)):
                    torch.testing.assert_close(u, v, atol=1e-5 if j == 2 else 0, rtol=1e-5 if j == 2 else 0)

            pending = (a(x, ids, p), b(x, ids, p))
            for layer, y in zip((b, a), reversed(pending)):
                ref.load_state_dict(layer.state_dict())
                check((y.detach(), *torch.autograd.grad(y, (x, p, *layer.parameters()), dy)), run(ref))

            def step():
                return run(a), run(b)

            if depth > 1:
                # The reference contributes two dense specializations and
                # shares the two discrete accumulation variants with the ring.
                assert len(cache) == 10
                assert sum(key[1].storage == "discrete" for key in cache) == 8
                assert sum(key[1].concurrent for key in cache) == 4
            warmed = set(cache)
            step()
            replay = a.capture_step(step)
            try:
                for _ in range(2):
                    with torch.no_grad():
                        x.normal_()
                        ids.copy_(ids.roll(1, 0))
                        b.fc1_weight.mul_(0.75)
                        for slot in a._executor.ring.slots if depth > 1 else (a._executor.primary,):
                            slot.record.fc1_preact.fill_(float("nan"))
                    for layer, result in zip((a, b), replay()):
                        ref.load_state_dict(layer.state_dict())
                        check(result, run(ref))
                assert set(cache) == warmed
                if depth > 1:
                    # Rebind the same captured pipeline to fresh output tables.
                    # Leave gradients live across calls and accumulate into FP32.
                    def accumulate(layer):
                        out = tuple(torch.full_like(w, 0.5, dtype=torch.float32) for w in layer.parameters())
                        with layer.accumulate_gradients(out=out, accumulate=True):
                            for n in (len(x), 1):
                                layer(x[:n], ids[:n], p[:n]).backward(dy[:n])
                        return out

                    for _ in range(2):
                        check(accumulate(b), accumulate(ref))
                a.close()
                check(run(b), run(ref))
                with pytest.raises(RuntimeError, match="closed"):
                    replay()
            finally:
                replay.reset()


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_ring_defaults():
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    def slots(config):
        return Mxfp8KernelConfig.for_training_forward(resolve_moe_ep_config(config), launch_cluster_count=8).fc1_ring_slots

    mxfp8 = replace(
        _config(), data_path=MoeEpDataPathConfig(operand_format=MoeFormat.MXFP8), training_forward_tuning=MoeEpTuningConfig(scheduling="phase_interleave")
    )
    assert slots(mxfp8) == 0
    assert slots(_config()) is None


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_read_only_checkpoint():
    with MoeEpW4A8(_config(1, 128, 256), device="cpu", dtype=torch.float32) as layer:
        kept = layer.state_dict(keep_vars=True)
        assert kept["fc1_weight"].grad_fn is None
        frozen = MappingProxyType(layer.state_dict())
        missing, unexpected, errors = [], [], []
        layer._load_from_state_dict(frozen, "", {"version": 2}, True, missing, unexpected, errors)
        assert not missing and not unexpected and not errors
        bad = layer.state_dict()
        bad["fc1_weight"] = torch.empty(1, 16, 16)
        with pytest.raises(RuntimeError, match="size mismatch"):
            layer.load_state_dict(bad)


@pytest.mark.parametrize("mode,expected", [("baseline", "baseline"), ("ds3_ep4_pattern", "rolling")])
@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_window_disables_rank_dedup(mode, expected):
    from cudnn.moe_ep.w4a8 import _training_plan

    tuning = MoeEpTuningConfig(dgrad_optimization=mode, input_dedup_mode="rank")
    config = replace(_config(e=8), training_forward_tuning=MoeEpTuningConfig(scheduling="phase_interleave"), training_backward_tuning=tuning)
    planned, _ = _training_plan(config, recompute=True, window=16)
    assert planned.training_backward_tuning.dgrad_optimization == expected
    assert planned.training_backward_tuning._effective_input_dedup_mode == "off"


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_oversized_physical_pool():
    from cudnn.moe_ep._megamoe_backend._capability import validate_training_config

    big_model = MoeEpModelConfig(num_experts=8, hidden_size=512, intermediate_size=512, top_k=2)
    big_cfg = MoeEpConfig.for_w4a8_training(big_model, max_tokens_per_rank=128, physical_recv_pool_rows=1 << 22)
    assert big_cfg.training_backward_tuning.dgrad_optimization == "rolling"
    bad_rank_cfg = replace(big_cfg, training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"))
    with pytest.raises(NotImplementedError, match="2\\*\\*22"):
        validate_training_config(resolve_moe_ep_config(bad_rank_cfg))


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_quantize_grid_uses_128_row_tiles():
    # FC1 has 2I rows. Check the last legal even tile count without allocating masters.
    with MoeEp(_config(1, 128, 65534 * 64)) as op, pytest.raises(TypeError, match="fc1 must be BF16"):
        op.quantize_weights(None, None)
    with MoeEp(_config(1, 128, 65536 * 64)) as op, pytest.raises(ValueError, match="grid limits"):
        op.quantize_weights(None, None)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_quantize_after_close():
    op = MoeEp(_config())
    op.close()
    with pytest.raises(RuntimeError, match="closed"):
        op.quantize_weights(torch.empty(4, 1024, 512), torch.empty(4, 512, 512))


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_lazy_negative_views():
    from cudnn.moe_ep._validation import validate_training_input, validate_training_wgrad_outputs

    resolved = resolve_moe_ep_config(_config())
    x = torch.randn(4, 512, dtype=torch.bfloat16)
    idx = torch.zeros(4, 2, dtype=torch.int32)
    probs = torch.full((4, 2), 0.5, dtype=torch.float32)
    assert validate_training_input(resolved, "activation", torch._neg_view(x), idx, probs, device=torch.device("cpu")) == 4
    bs_data = torch.zeros(4, 512, dtype=torch.float8_e4m3fn)
    bs_scale = torch.full((4, 16), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    neg_bs = BlockScaledTensor(torch._neg_view(bs_data), bs_scale, MoeFormat.MXFP8, (4, 512), axis=1)
    with pytest.raises(ValueError, match="negative view"):
        validate_training_input(resolved, "activation", neg_bs, idx, probs, device=torch.device("cpu"))
    dw1 = torch.empty(4, 512, 1024, dtype=torch.bfloat16)
    dw2 = torch.empty(4, 512, 512, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="negative view"):
        validate_training_wgrad_outputs(resolved, MoeEpTrainingWgradOutputs(torch._neg_view(dw1), dw2), device=torch.device("cpu"))


@pytest.mark.parametrize("flag", ["enable_combine_wgrad", "enable_shared_expert"])
@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_prepare_checks_flag_type_before_compatibility(flag):
    with MoeEp(_config()) as op, pytest.raises(TypeError, match=f"{flag} must be a bool"):
        op.prepare_training(device="cpu", enable_inline_wgrad=True, **{flag: "yes"})


@pytest.fixture
def async_config():
    parallel = MoeEpParallelConfig(max_tokens_per_rank=64, drop_on_overflow=True)
    return resolve_moe_ep_config(replace(_config(), parallel=parallel, validation_mode="async"))


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_async_drop_requires_device_assert(monkeypatch, async_config):
    from cudnn.moe_ep.api import _validate_training_assert_capability

    monkeypatch.setattr(torch, "_assert_async", None)
    with pytest.raises(RuntimeError, match="_assert_async"):
        _validate_training_assert_capability(async_config)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_async_checks_metadata_before_expert_ids(monkeypatch, async_config):
    from cudnn.moe_ep import _validation

    monkeypatch.setattr(_validation, "_validate_expert_ids", Mock(side_effect=AssertionError("unexpected expert-ID check")))
    x = torch.empty(4, 512, dtype=torch.bfloat16)
    idx = torch.zeros(4, 2, dtype=torch.int32)
    probs = torch.full((4, 2), 0.5)
    validate = _validation.validate_training_input
    with pytest.raises(TypeError, match="contiguous torch.int32"):
        validate(async_config, "activation", x, idx.long(), probs, device=x.device)
    with pytest.raises(ValueError, match="must be on cuda:0"):
        validate(async_config, "activation", x, idx, probs, device=torch.device("cuda", 0))
    assert validate(async_config, "activation", x, idx, probs, device=x.device, defer_async_expert_ids=True) == 4


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_w4a8_launch_rejects_bad_bindings_before_writes(monkeypatch, async_config, direction):
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_execute as execute

    for name in ("validate_training_expert_ids", "_stage_input"):
        monkeypatch.setattr(execute, name, Mock(side_effect=AssertionError(f"unexpected {name}")))
    config = SimpleNamespace(max_tokens_per_rank=64, fc1_pass="save", operand_format=MoeFormat.MXFP4_MXFP8, hidden=512, batch_invariant=False)
    prepared = SimpleNamespace(config=config, col_quant_sf_elements=16)
    state = SimpleNamespace(resolved_config=async_config, weight_storage_mode="contiguous", forward_prepared=prepared, backward_prepared=prepared)
    x = torch.empty((4, 512), dtype=torch.bfloat16)
    idx = torch.zeros(4, 2, dtype=torch.int32)
    probs = torch.full((4, 2), 0.5)
    dprob = torch.full_like(probs, 7.0)
    out = torch.empty_like(x)
    scratch = SimpleNamespace(forward_output=out, backward_output=out, dprob=dprob, backward_overflow=torch.ones(1, dtype=torch.int32))
    args = (state, SimpleNamespace(scratch=scratch), x, idx, probs)
    stub = torch.empty(1)
    saved = MoeEpTrainingSavedState(stub, stub, torch.empty(16, dtype=torch.uint8), stub, stub)
    if direction == "forward":
        wrong = MoeEpTrainingForwardOutputs(output=torch.empty_like(out), **saved._asdict())
        with pytest.raises(ValueError, match="symmetric output buffer"):
            execute.launch_training_forward(*args, weights=None, out=wrong)
    else:
        backward = MoeEpTrainingBackwardOutputs(grad_activation=out, dprob=dprob, fc1_b=stub, fc1_sfb=stub, fc2_a=stub, fc2_sfa=stub, fc2_b=stub, fc2_sfb=stub)
        with pytest.raises(TypeError, match="MoeEpNativeBackwardWeights"):
            execute.launch_training_backward(*args, weights=None, out=backward, caller_tensors=None, **saved._asdict())
        assert torch.all(dprob == 7.0)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_quantize_nan_propagation_and_stage_tiny_values():
    """Verify NaN propagation in W4A8 weight quantization and sub-1e-30 precision in activation staging."""
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_stage import Mxfp8TrainingStager

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    with MoeEp(_config(1, 256, 128)) as op:
        for dtype in (torch.bfloat16, torch.float32):
            w1 = torch.ones(1, 256, 256, device=device, dtype=dtype)
            w2 = torch.ones(1, 256, 128, device=device, dtype=dtype)
            w1[0, 0, 0] = float("nan")
            pair = op.quantize_weights(w1, w2)
            # Row 0, k-block 0 must record E8M0 NaN (0xFF) rather than a finite scale
            assert (pair.forward.fc1.scale.view(torch.uint8) == 0xFF).any().item()
            assert (pair.backward.w1_transpose.scale.view(torch.uint8) == 0xFF).any().item()

    # Sub-1e-30 BF16 activations (above FP32 subnormal floor) must not collapse to zero
    stager = Mxfp8TrainingStager(256, 2)
    x = torch.full((4, 256), 1e-34, device=device, dtype=torch.bfloat16)
    idx = torch.zeros(4, 2, device=device, dtype=torch.int32)
    probs = torch.full((4, 2), 0.5, device=device, dtype=torch.float32)
    data = torch.empty(128, 256, device=device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(128, 8, device=device, dtype=torch.float8_e8m0fnu)
    out_idx = torch.empty(128, 2, device=device, dtype=torch.int32)
    out_probs = torch.empty(128, 2, device=device, dtype=torch.float32)
    stager.stage(x, idx, probs, data, scale, out_idx, out_probs)
    recon = BlockScaledTensor(data[:4], scale[:4], MoeFormat.MXFP8, (4, 256), axis=1).dequantize(torch.float32)
    torch.testing.assert_close(recon, x.float(), rtol=0.15, atol=0.0)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_edge_cases_zero_tokens_frozen_none_grad_and_capture_reset():
    """Cover T==0, eval/no_grad, frozen weights, None grad_outputs rejection, and capture_step.reset()."""
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    model = _config(4, 512, 512).model
    with torch.cuda.stream(stream), MoeEpW4A8.from_model(model, max_tokens_per_rank=128, device=device) as layer:
        # First use in inference mode must leave a reusable training workspace.
        x0 = torch.empty(0, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        idx0 = torch.empty(0, 2, device=device, dtype=torch.int32)
        p0 = torch.empty(0, 2, device=device, dtype=torch.float32, requires_grad=True)
        with torch.inference_mode():
            assert layer(x0, idx0, p0).shape == (0, 512)
        y0 = layer(x0, idx0, p0)
        assert y0.shape == (0, 512)
        y0.backward(torch.empty_like(y0))
        assert layer.fc1_weight.grad.abs().max().item() == 0.0
        assert layer.fc2_weight.grad.abs().max().item() == 0.0

        # eval() / torch.no_grad() and frozen weights
        x = torch.randn(32, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.randint(0, 4, (32, 2), device=device, dtype=torch.int32)
        p = torch.rand(32, 2, device=device, requires_grad=True)
        layer.eval()
        with torch.no_grad():
            y_eval = layer(x, idx, p)
            assert y_eval.shape == (32, 512) and torch.isfinite(y_eval).all()
        layer.train()
        layer.requires_grad_(False)
        y_frozen = layer(x, idx, p)
        dx_f, dp_f = torch.autograd.grad(y_frozen, (x, p), torch.ones_like(y_frozen))
        assert torch.isfinite(dx_f).all() and torch.isfinite(dp_f).all()
        layer.requires_grad_(True)

        # Missing gradients must be rejected for grouped outputs.
        y_a, _y_b = layer.forward_microbatches([(x, idx, p), (x, idx, p)])
        with pytest.raises(ValueError, match="require a gradient"):
            y_a.backward(torch.ones_like(y_a))

        # Explicit reset invalidates the replay.
        def step():
            return layer(x, idx, p)

        step()
        replay = layer.capture_step(step)
        assert replay().shape == (32, 512)
        replay.reset()
        with pytest.raises(RuntimeError, match="reset"):
            replay()
