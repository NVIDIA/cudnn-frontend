# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public graph and kernel coverage for FROST unit-stride 3D convolution dgrad."""

import builtins
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import cudnn
from cutlass import utils as cutlass_utils

from cudnn.conv.frost import dgrad_engine as engine
from cudnn.conv.frost.utils import _channels_last_3d_stride
from cudnn.conv.frost.dgrad_engine import FrostConvDgradEngine, fixed_knobs
from cudnn.engines.base import ExecutionContext
from cudnn.engines.engine_ids import FROST_CONV_DGRAD_ID_BASE
from cudnn.engines.heuristics import BACKEND, rank
from cudnn.engines.manifest import engine_for_id, engines_for, family_for, resolve_analyzer, resolve_heuristics
from cudnn.frost import buffers

from dataclasses import dataclass
from collections.abc import Callable
from epilogue_cases import EPILOGUE_CASES
from utils import make_input, requires_dense_cutedsl
from warm_stress import StressCase, assert_release_dependence, assert_warm_stress, stress_validation

pytestmark = pytest.mark.L0
requires_dgrad_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)), reason="requires SM100 or SM103"
)


DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2)
FE_DTYPES = dict(zip(DTYPES, (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2)))


@dataclass(frozen=True)
class BackwardEpilogueCase:
    """A binary activation-backward graph builder and its FP32 PyTorch reference."""

    name: str
    mode: str
    graph_fn: Callable
    reference_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _graph_binary_bwd(mode: str, **kwargs) -> Callable:
    def apply(graph, loss, aux):
        return getattr(graph, mode)(loss=loss, input=aux, name=mode, **kwargs)

    return apply


def _relu_bwd_reference(
    dy: torch.Tensor,
    x: torch.Tensor,
    *,
    negative_slope: float | None = None,
    lower_clip: float | None = None,
    upper_clip: float | None = None,
) -> torch.Tensor:
    if not negative_slope and (lower_clip is None or lower_clip == 0.0) and upper_clip is None:
        return torch.where(x <= 0.0, torch.zeros_like(dy), dy)
    lower = 0.0 if lower_clip is None else lower_clip
    below = x <= lower
    mask = torch.where(below, torch.zeros_like(x), torch.ones_like(x))
    if upper_clip is not None:
        mask = torch.where(x >= upper_clip, torch.zeros_like(x), mask)
    if negative_slope is not None:
        mask = torch.where(below, torch.full_like(x, negative_slope), mask)
    return dy * mask


BACKWARD_EPILOGUE_CASES = (
    BackwardEpilogueCase(
        "elu_backward",
        "elu_backward",
        _graph_binary_bwd("elu_backward"),
        lambda dy, x: dy * torch.where(x > 0.0, torch.ones_like(x), torch.exp(torch.clamp_max(x, 0.0))),
    ),
    BackwardEpilogueCase(
        "gelu_backward",
        "gelu_backward",
        _graph_binary_bwd("gelu_backward"),
        lambda dy, x: dy * (0.5 * (1.0 + torch.erf(x * 0.7071067811865476)) + x * 0.3989422804014327 * torch.exp(-0.5 * x * x)),
    ),
    BackwardEpilogueCase(
        "gelu_approx_tanh_backward",
        "gelu_approx_tanh_backward",
        _graph_binary_bwd("gelu_approx_tanh_backward"),
        lambda dy, x: (
            dy
            * (
                0.5 * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
                + 0.5 * x * (1.0 - torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)) ** 2) * 0.7978845608028654 * (1.0 + 0.134145 * x * x)
            )
        ),
    ),
    BackwardEpilogueCase(
        "sigmoid_backward",
        "sigmoid_backward",
        _graph_binary_bwd("sigmoid_backward"),
        lambda dy, x: dy * torch.sigmoid(x) * (1.0 - torch.sigmoid(x)),
    ),
    BackwardEpilogueCase(
        "softplus_backward",
        "softplus_backward",
        _graph_binary_bwd("softplus_backward"),
        lambda dy, x: dy * torch.sigmoid(x),
    ),
    BackwardEpilogueCase(
        "tanh_backward",
        "tanh_backward",
        _graph_binary_bwd("tanh_backward"),
        lambda dy, x: dy * (1.0 - torch.tanh(x) ** 2),
    ),
    BackwardEpilogueCase(
        "relu_backward",
        "relu_backward",
        _graph_binary_bwd("relu_backward"),
        _relu_bwd_reference,
    ),
    BackwardEpilogueCase(
        "relu_backward-clipped",
        "relu_backward",
        _graph_binary_bwd("relu_backward", lower_clip=-0.05, upper_clip=0.10),
        lambda dy, x: _relu_bwd_reference(dy, x, lower_clip=-0.05, upper_clip=0.10),
    ),
    BackwardEpilogueCase(
        "relu_backward-leaky-clipped",
        "relu_backward",
        _graph_binary_bwd("relu_backward", negative_slope=0.2, lower_clip=-0.05, upper_clip=0.10),
        lambda dy, x: _relu_bwd_reference(dy, x, negative_slope=0.2, lower_clip=-0.05, upper_clip=0.10),
    ),
    BackwardEpilogueCase(
        "leaky_relu_backward",
        "leaky_relu_backward",
        _graph_binary_bwd("leaky_relu_backward", negative_slope=0.2),
        lambda dy, x: _relu_bwd_reference(dy, x, negative_slope=0.2),
    ),
    BackwardEpilogueCase(
        "swish_backward",
        "swish_backward",
        _graph_binary_bwd("swish_backward"),
        lambda dy, x: dy * (torch.sigmoid(x) + x * torch.sigmoid(x) * (1.0 - torch.sigmoid(x))),
    ),
    BackwardEpilogueCase(
        "swish_backward-beta",
        "swish_backward",
        _graph_binary_bwd("swish_backward", swish_beta=2.0),
        lambda dy, x: dy * (torch.sigmoid(2.0 * x) + 2.0 * x * torch.sigmoid(2.0 * x) * (1.0 - torch.sigmoid(2.0 * x))),
    ),
)


def declaration(
    xshape,
    wshape,
    *,
    dtype=cudnn.data_type.BFLOAT16,
    padding=(0, 0, 0),
    stride=(1, 1, 1),
    dilation=(1, 1, 1),
    handle=None,
    output_dtype=None,
    aux_dtype=None,
    post_padding=None,
    epilogue=None,
    symmetric_padding=False,
):
    effective_post = padding if post_padding is None else post_padding
    yshape = (
        xshape[0],
        wshape[0],
        *((xshape[i + 2] + padding[i] + effective_post[i] - (wshape[i + 2] - 1) * dilation[i] - 1) // stride[i] + 1 for i in range(3)),
    )
    g = cudnn.pygraph(handle=handle, io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    dy = g.tensor(dim=yshape, stride=_channels_last_3d_stride(yshape), data_type=dtype)
    w = g.tensor(dim=wshape, stride=_channels_last_3d_stride(wshape), data_type=dtype)
    if symmetric_padding:
        dx = g.conv_dgrad(dy, w, padding=padding, stride=stride, dilation=dilation)
    else:
        dx = g.conv_dgrad(dy, w, pre_padding=padding, post_padding=effective_post, stride=stride, dilation=dilation)
    dx.set_dim(xshape).set_stride(_channels_last_3d_stride(xshape))
    aux = None
    if epilogue is not None:
        dx.set_data_type(cudnn.data_type.FLOAT)
        if isinstance(epilogue, BackwardEpilogueCase):
            aux = g.tensor(dim=xshape, stride=_channels_last_3d_stride(xshape), data_type=aux_dtype or dtype)
            dx = epilogue.graph_fn(g, dx, aux)
        else:
            dx = epilogue.graph_fn(g, dx)
    dx.set_output(True).set_data_type(output_dtype or dtype).set_dim(xshape).set_stride(_channels_last_3d_stride(xshape))
    return g, (dy, w, dx) if aux is None else (dy, w, dx, aux)


def reference(dy, w, xshape, *, padding=(0, 0, 0), dilation=(1, 1, 1), output_dtype=torch.bfloat16, epilogue=None, aux=None):
    # Independent explicit filter-position contraction in FP64, no conv backend.
    _, _, d, h, w_out = xshape
    result = torch.zeros(xshape, device=dy.device, dtype=torch.float64)
    dy_f64 = dy.double()
    w_f64 = w.double()
    for t in range(w.shape[2]):
        for r in range(w.shape[3]):
            for s in range(w.shape[4]):
                coords = [torch.arange(size, device=dy.device) + pad - f * dil for size, pad, f, dil in zip((d, h, w_out), padding, (t, r, s), dilation)]
                valid = [(idx >= 0) & (idx < dy.shape[i + 2]) for i, idx in enumerate(coords)]
                indices = [idx.clamp(0, dy.shape[i + 2] - 1) for i, idx in enumerate(coords)]
                # Convert before advanced indexing: Torch has no FP8 indexing kernel.
                patch = dy_f64[:, :, indices[0][:, None, None], indices[1][None, :, None], indices[2][None, None, :]]
                patch = patch * (valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :])
                result.add_(torch.einsum("nkdhw,kc->ncdhw", patch, w_f64[:, :, t, r, s]))
    result = result.float()
    if epilogue is not None:
        if aux is not None:
            result = epilogue.reference_fn(result, aux.float())
        else:
            result = epilogue.reference_fn(result)
    return result.to(output_dtype)


def prepare(monkeypatch, xshape, wshape, *, handle=None, seed=3, dtype=torch.bfloat16, output_dtype=None, aux_dtype=None, knobs=None, **geometry):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    output_dtype = output_dtype or dtype
    aux_torch_dtype = aux_dtype or dtype
    g, gtensors = declaration(
        xshape,
        wshape,
        handle=handle,
        dtype=FE_DTYPES[dtype],
        output_dtype=FE_DTYPES[output_dtype],
        aux_dtype=FE_DTYPES[aux_torch_dtype],
        **geometry,
    )
    gdy, gw, gdx = gtensors[:3]
    dy, w = make_input(tuple(gdy.dim), dtype, seed), make_input(wshape, dtype, seed + 1)
    dx = torch.empty(xshape, dtype=output_dtype, device="cuda", memory_format=torch.channels_last_3d)
    pack = {gdy: dy, gw: w, gdx: dx}
    tensors = (dy, w, dx)
    if len(gtensors) == 4:
        aux = make_input(xshape, aux_torch_dtype, seed + 2)
        pack[gtensors[3]] = aux
        tensors = (dy, w, dx, aux)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plan(FROST_CONV_DGRAD_ID_BASE, knobs or fixed_knobs())
    g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    assert g.get_workspace_size() == 0
    workspace = torch.empty(0, dtype=torch.uint8, device="cuda")
    return g, pack, workspace, tensors


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize(
    "xshape,wshape",
    [
        ((1, 128, 1, 8, 8), (128, 128, 1, 1, 1)),
        ((2, 256, 3, 6, 10), (256, 256, 2, 3, 3)),
        ((1, 128, 17, 1, 64), (128, 128, 17, 1, 1)),
        ((1, 128, 1, 17, 64), (128, 128, 1, 17, 1)),
        ((1, 128, 1, 4, 32), (256, 128, 1, 1, 17)),
        ((2, 128, 4, 7, 10), (128, 128, 1, 4, 3)),
    ],
)
def test_frost_dgrad_numerics(monkeypatch, xshape, wshape):
    g, pack, ws, (dy, w, dx) = prepare(monkeypatch, xshape, wshape)
    g.execute(pack, ws)
    want = reference(dy, w, xshape)
    torch.testing.assert_close(dx, want, atol=0, rtol=0)
    # Quantized random values above give exact sums; retain a general rounding case.
    dy.normal_(std=0.1)
    w.normal_(std=0.1)
    g.execute(pack, ws)
    assert torch.isfinite(dx).all()
    torch.testing.assert_close(dx, reference(dy, w, xshape), atol=0.001, rtol=0.008)


@requires_dense_cutedsl
@requires_dgrad_gpu
def test_frost_dgrad_symmetric_padding_overload(monkeypatch):
    g, pack, ws, (dy, w, dx) = prepare(
        monkeypatch,
        (2, 128, 4, 6, 8),
        (128, 128, 3, 3, 3),
        padding=(1, 1, 1),
        symmetric_padding=True,
    )
    g.execute(pack, ws)
    torch.testing.assert_close(dx, reference(dy, w, dx.shape, padding=(1, 1, 1)), atol=0, rtol=0)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"dtype": cudnn.data_type.INT8}, "matching"),
        ({"padding": (16, 0, 0)}, "corners"),
        ({"post_padding": (17, 0, 0)}, "corners"),
        ({"stride": (1, 2, 1)}, "unit spatial stride"),
        ({"dilation": (1, 1, 0)}, "positive"),
        ({"xshape": (1, 65, 1, 8, 8), "wshape": (128, 65, 1, 1, 1)}, "aligned"),
        ({"wshape": (65, 128, 1, 1, 1)}, "aligned"),
        ({"xshape": (1, 128, 18, 1, 64), "wshape": (128, 128, 18, 1, 1)}, "corners"),
    ],
)
def test_frost_dgrad_rejections(monkeypatch, change, match):
    monkeypatch.setattr(engine, "_check_sm100", lambda: None)
    monkeypatch.setattr(engine, "_check_cutedsl", lambda *a: None)
    args = dict(xshape=(1, 128, 1, 8, 8), wshape=(128, 128, 1, 1, 1)) | change
    graph, _ = declaration(**args)
    with pytest.raises(NotImplementedError, match=match):
        engine.FrostConvDgradEngine().check_support(graph)


@pytest.mark.parametrize("axis", range(3), ids=("D", "H", "W"))
@pytest.mark.parametrize("filter_extent,value", ((1, 64), (2, 31), (2, 32), (3, 15), (3, 16), (4, 11)))
def test_frost_dgrad_filter_offset_limit(monkeypatch, axis, filter_extent, value):
    monkeypatch.setattr(engine, "_check_sm100", lambda: None)
    monkeypatch.setattr(engine, "_check_cutedsl", lambda *a: None)
    dilation = tuple(value if i == axis else 1 for i in range(3))
    filter_shape = tuple(filter_extent if i == axis else 1 for i in range(3))
    # Keep corners and output dimensions legal so only the offset gate can
    # reject this graph. Unit filters have zero offset regardless of dilation.
    padding = tuple((extent - 1) * dil for extent, dil in zip(filter_shape, dilation))
    graph, _ = declaration((1, 16, 3, 3, 3), (16, 16, *filter_shape), dilation=dilation, padding=padding, post_padding=(0, 0, 0))
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert not name.endswith("templates.sm100_conv_dgrad"), "filter-offset rejection must precede kernel import"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    candidate = FrostConvDgradEngine()
    if (filter_extent - 1) * value <= 31:
        candidate.check_support(graph)
    else:
        for call in (lambda: candidate.check_support(graph), lambda: candidate.build_plan(graph, SimpleNamespace(knobs={}))):
            with pytest.raises(NotImplementedError, match="dilated filter offsets .* at most 31"):
                call()


@requires_dense_cutedsl
@requires_dgrad_gpu
def test_frost_dgrad_dynamic_replay(monkeypatch):
    from cudnn.conv.frost.templates import sm100_conv_dgrad as module

    module._compile_cached.cache_clear()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    handle = cudnn.create_handle()
    cudnn.set_stream(handle, stream.cuda_stream)
    retained = []
    try:
        with torch.cuda.stream(stream):
            for i, (xs, ws) in enumerate(
                [
                    ((1, 128, 1, 8, 8), (128, 128, 1, 1, 1)),
                    ((2, 256, 3, 6, 10), (256, 256, 2, 3, 3)),
                    ((1, 128, 17, 1, 64), (128, 128, 17, 1, 1)),
                ]
            ):
                g, pack, scratch, (dy, w, dx) = prepare(monkeypatch, xs, ws, handle=handle)
                index = next(j for j in range(len(g.plans)) if g.get_plan_name_at_index(j).split("[")[0] == "frost_conv_dgrad")
                eid, knobs = g.get_engine_and_knobs_at_index(index)
                assert eid == FROST_CONV_DGRAD_ID_BASE
                assert knobs == fixed_knobs()
                g.create_execution_plan(eid, knobs)
                g.select_plan(len(g.plans) - 1)
                g.build_plans()
                if i == 0:
                    artifact = module.compile()
                    monkeypatch.setattr(module.cute, "compile", lambda *a, **k: pytest.fail("shape change compiled another artifact"))
                assert module.compile() is artifact
                g.execute(pack, scratch)
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                old_mode = torch.cuda.get_sync_debug_mode()
                try:
                    torch.cuda.set_sync_debug_mode("error")
                    for _ in range(3):
                        g.execute(pack, scratch)
                finally:
                    torch.cuda.set_sync_debug_mode(old_mode)
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
                capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(capture, stream=stream):
                    g.execute(pack, scratch)
                dy.mul_(0.5)
                capture.replay()
                torch.testing.assert_close(dx, reference(dy, w, xs), atol=0, rtol=0)
                retained.append((g, pack, scratch, capture))
            for g, pack, scratch, capture in retained:
                dy, w, dx = pack.values()
                capture.replay()
                torch.testing.assert_close(dx, reference(dy, w, dx.shape), atol=0, rtol=0)
        stream.synchronize()
    finally:
        for _, _, _, capture in retained:
            capture.reset()
        torch.cuda.current_stream().wait_stream(stream)
        cudnn.destroy_handle(handle)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: "in-" + str(dt).removeprefix("torch."))
@pytest.mark.parametrize("group", (1, 2))
def test_frost_dgrad_warm_refill(monkeypatch, dtype, group):
    # M=2*9*24*24=10368 (81 M tiles of 128), C=384 (3 N tiles of 128) -> 243 work items
    # so every SM has active persistent work. Reduction T*R*S=8 with K=256 and 64-byte
    # stage wraps the 3-stage operand ring many times per tile.
    g, pack, ws, (dy, w, dx) = prepare(
        monkeypatch,
        (2, 384, 9, 24, 24),
        (256, 384, 2, 2, 2),
        dtype=dtype,
        knobs={cudnn.knob_type.CTA_GROUP: group, cudnn.knob_type.TILEK: 64, cudnn.knob_type.STAGES: 3},
    )
    out = dx.permute(0, 2, 3, 4, 1)
    want = reference(dy, w, dx.shape, output_dtype=dtype).permute(0, 2, 3, 4, 1).contiguous()
    assert_warm_stress(
        StressCase(
            f"frost_conv_dgrad_{dtype}_group{group}",
            lambda: g.execute(pack, ws),
            {"dx": out},
            min(243 if group == 1 else 123, cutlass_utils.HardwareInfo().get_max_active_clusters(group)) * group,
            8 * (256 // (64 // dtype.itemsize)) - 3,
            {"dx": want},
        ),
        validation=stress_validation(cluster=group),
    )


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("layout", "channels-last"),
        ("rank", "rank-5"),
        ("in_channels", "channels differ"),
        ("out_channels", "output channels differ"),
        ("loss", "dY shape"),
        ("compute", "FP32"),
        ("mode", "convolution mode"),
        ("epilogue", "virtual intermediate"),
        ("extent", "positive"),
    ],
)
def test_frost_dgrad_graph_rejections(monkeypatch, mutation, match):
    monkeypatch.setattr(engine, "_check_sm100", lambda: None)
    monkeypatch.setattr(engine, "_check_cutedsl", lambda *a: None)
    graph, (dy, w, dx) = declaration((1, 128, 1, 8, 8), (128, 128, 1, 1, 1))
    if mutation == "layout":
        dx.set_stride((8192, 64, 64, 8, 1))
    elif mutation == "rank":
        dx.set_dim((1, 128, 8, 8))
    elif mutation == "in_channels":
        dx.set_dim((1, 256, 1, 8, 8)).set_stride((16384, 1, 16384, 2048, 256))
    elif mutation == "out_channels":
        dy.set_dim((1, 256, 1, 8, 8)).set_stride((16384, 1, 16384, 2048, 256))
    elif mutation == "loss":
        dy.set_dim((1, 128, 1, 4, 16)).set_stride((8192, 1, 8192, 2048, 128))
    elif mutation == "compute":
        graph.nodes[0].compute_data_type = cudnn.data_type.HALF
    elif mutation == "mode":
        graph.nodes[0].params["convolution_mode"] = cudnn._pybind_module.convolution_mode.CONVOLUTION
    elif mutation == "epilogue":
        graph.relu(dx).set_output(True)
    else:
        dx.set_dim((0, 128, 1, 8, 8))
    with pytest.raises(NotImplementedError, match=match):
        engine.FrostConvDgradEngine().check_support(graph)


@pytest.mark.parametrize("version", ["4.8.0", "4.8.2"])
def test_frost_dgrad_dependency_gate(monkeypatch, version):
    graph, _ = declaration((1, 128, 1, 8, 8), (128, 128, 1, 1, 1))
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", version)))
    with pytest.raises(NotImplementedError, match=r">= 4.9"):
        engine.FrostConvDgradEngine().check_support(graph)


def test_frost_dgrad_knob_rejection():
    candidate = FrostConvDgradEngine()
    assert candidate.knobs_to_public(candidate.knobs_from_public(fixed_knobs())) == fixed_knobs()
    for tile_k in (64, 128):
        assert candidate.knobs_from_public({cudnn.knob_type.TILEK: tile_k})[cudnn.knob_type.TILEK] == tile_k
    with pytest.raises(ValueError, match="configuration"):
        candidate.knobs_from_public({cudnn.knob_type.TILEK: 256})
    for stages in range(2, 7):
        assert candidate.knobs_from_public({cudnn.knob_type.STAGES: stages})[cudnn.knob_type.STAGES] == stages
    for stages in (1, 7):
        with pytest.raises(ValueError, match="configuration"):
            candidate.knobs_from_public({cudnn.knob_type.STAGES: stages})
    for key in fixed_knobs():
        with pytest.raises(ValueError, match="configuration"):
            candidate.knobs_from_public(fixed_knobs() | {key: 99})
    with pytest.raises(ValueError):
        candidate.knobs_from_public({cudnn.knob_type.SPLIT_K_SLC: 2})
    for value in (True, 1.0):
        with pytest.raises(ValueError):
            candidate.knobs_from_public({cudnn.knob_type.CTA_GROUP: value})


@pytest.mark.parametrize("role", [0, 1, 2])
@pytest.mark.parametrize("field", ["shape", "stride", "dtype", "alignment", "stream", "device"])
def test_frost_dgrad_binding_rejection(monkeypatch, role, field):
    graph, tensors = declaration((1, 128, 1, 8, 8), (128, 128, 1, 1, 1))
    analysis = engine.analyze_dgrad(graph)
    calls = []
    monkeypatch.setattr(engine, "current_device", lambda: 1 if field == "device" else 0)
    plan = engine._DgradPlan(lambda *a: calls.append(a), analysis, 0)
    operands = []
    for i, tensor in enumerate(tensors):
        stride = tuple(tensor.stride)
        v = SimpleNamespace(shape=tuple(tensor.dim), stride=lambda stride=stride: stride, dtype="bfloat16", data_ptr=lambda: 16, permute=lambda *a: None)
        if i == role:
            if field == "shape":
                v.shape = (1,)
            elif field == "stride":
                v.stride = lambda: (1,) * 5
            elif field == "dtype":
                v.dtype = "float16"
            elif field == "alignment":
                v.data_ptr = lambda: 17
        operands.append(v)
    indices = {t.uid: i for i, t in enumerate(tensors)}
    pack = SimpleNamespace(index_of=lambda uid: indices[uid], operands=lambda i: operands)
    with pytest.raises(ValueError):
        plan.execute(graph, pack, ExecutionContext(stream=None if field == "stream" else 0))
    assert not calls


@requires_dense_cutedsl
@requires_dgrad_gpu
def test_frost_dgrad_release_rendering(tmp_path):
    # Compile in a fresh process so the dump options precede the DSL import.
    source = "import cudnn\n" f"assert cudnn.__file__ == {cudnn.__file__!r}\n" "from cudnn.conv.frost.templates.sm100_conv_dgrad import compile\n" "compile()\n"
    env = dict(os.environ, CUTE_DSL_KEEP="ptx,cubin", CUTE_DSL_DUMP_DIR=str(tmp_path), CUTE_DSL_CACHE_DIR=str(tmp_path / "cache"))
    result = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    renders = list(Path(tmp_path).glob("*.ptx"))
    assert len(renders) == 1
    ptx = renders[0].read_text()
    assert_release_dependence(ptx, sites=1, words=64)
    assert "setmaxnreg.dec.sync.aligned.u32" in ptx
    assert "setmaxnreg.inc.sync.aligned.u32" in ptx
    assert "tcgen05.ld.sync.aligned.32x32b.x64.b32" in ptx
    # Epilogue barrier 2 is used only once (at kernel exit before TMEM dealloc), never inside the subtile loop.
    assert ptx.count("barrier.sync \t2, 128;") == 1


def test_frost_dgrad_slot_and_ranking(monkeypatch):
    graph, _ = declaration((1, 128, 1, 8, 8), (128, 128, 1, 1, 1))
    family = family_for(graph)
    assert family.name == "frost_conv_dgrad"
    assert family.engine_id == FROST_CONV_DGRAD_ID_BASE
    assert set(family.slots) == {"frost_conv_dgrad"}
    assert family.slots["frost_conv_dgrad"].slot == 0
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    assert engines_for(graph) == []
    assert engine_for_id(FROST_CONV_DGRAD_ID_BASE) is None
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    engines = engines_for(graph)
    assert [(e.name, e.engine_id) for e in engines] == [("frost_conv_dgrad", FROST_CONV_DGRAD_ID_BASE)]
    assert engine_for_id(FROST_CONV_DGRAD_ID_BASE) is engines[0]
    facts = resolve_analyzer(family)(graph)
    candidates = resolve_heuristics(family)("A", facts, family.offered_ids())
    assert candidates[0] is BACKEND
    assert candidates[1].engine_id == FROST_CONV_DGRAD_ID_BASE
    monkeypatch.setattr(engine, "_check_sm100", lambda: None)
    monkeypatch.setattr(engine, "_check_cutedsl", lambda *a: None)
    assert [p.engine_id for p in rank(graph, engines, [])] == [FROST_CONV_DGRAD_ID_BASE]
    strided_graph, _ = declaration((1, 128, 1, 8, 8), (128, 128, 1, 1, 1), stride=(1, 2, 1))
    assert rank(strided_graph, engines, []) == []


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: "in-" + str(dt).removeprefix("torch."))
@pytest.mark.parametrize("output_dtype", DTYPES, ids=lambda dt: "out-" + str(dt).removeprefix("torch."))
@pytest.mark.parametrize("minimal", (False, True), ids=("tail", "minimum-pitch"))
def test_frost_dgrad_all_dtypes(monkeypatch, dtype, output_dtype, minimal):
    # Every axis has a partial tile; K=144 and C=80 exercise hardware zero-fill on partial tiles.
    c = max(16 // dtype.itemsize, 16 // output_dtype.itemsize) if minimal else 80
    k = 16 // dtype.itemsize if minimal else 144
    g, pack, ws, (dy, w, dx) = prepare(monkeypatch, (1, c, 3, 5, 7), (k, c, 2, 2, 2), dtype=dtype, output_dtype=output_dtype, padding=(1, 1, 1))
    g.execute(pack, ws)
    torch.testing.assert_close(dx.float(), reference(dy, w, dx.shape, padding=(1, 1, 1), output_dtype=output_dtype).float(), atol=0, rtol=0)


# All geometric knob combinations, including dtype-dependent epilogue refusals.
CONFIGS = [(m, n, red, group) for m in (64, 128) for n in range(32, 257, 32) for red in (64, 128) for group in (1, 2)]


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("config", CONFIGS, ids=lambda cfg: "M%d-N%d-R%d-G%d" % cfg)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: "in-" + str(dt).removeprefix("torch."))
def test_frost_dgrad_configuration_sweep(monkeypatch, config, dtype):
    m, n, red, group = config
    k = cudnn.knob_type
    knobs = {k.TILE_M: m, k.TILE_N: n, k.TILEK: red, k.CTA_GROUP: group}
    # Explicit independent legality oracle for the implemented TMEM/store paths.
    legal = not (m == 64 and ((group == 2 and n % 64) or (group == 1 and dtype in DTYPES[3:] and n % 64)))
    if not legal:
        with pytest.raises(ValueError, match="epilogue datapath"):
            prepare(monkeypatch, (1, 80, 1, 3, 37), (144, 80, 1, 1, 1), dtype=dtype, output_dtype=dtype, knobs=knobs)
        return
    g, pack, ws, (dy, w, dx) = prepare(monkeypatch, (1, 80, 1, 3, 37), (144, 80, 1, 1, 1), dtype=dtype, output_dtype=dtype, knobs=knobs)
    g.execute(pack, ws)
    torch.testing.assert_close(dx.float(), reference(dy, w, dx.shape, output_dtype=dtype).float(), atol=0, rtol=0)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize(
    "geometry",
    [
        dict(padding=(1, 2, 0), post_padding=(0, 1, 2), dilation=(2, 1, 2)),
        dict(padding=(16, 15, 0), post_padding=(16, 0, 16), dilation=(1, 1, 1)),
        dict(padding=(16, 0, 0), post_padding=(0, 0, 0), dilation=(16, 2, 1)),
    ],
)
def test_frost_dgrad_geometry(monkeypatch, geometry):
    g, pack, ws, (dy, w, dx) = prepare(monkeypatch, (2, 80, 19, 11, 7), (144, 80, 2, 2, 2), **geometry)
    g.execute(pack, ws)
    ref_args = {key: value for key, value in geometry.items() if key != "post_padding"}
    torch.testing.assert_close(dx, reference(dy, w, dx.shape, **ref_args), atol=0, rtol=0)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("epilogue", EPILOGUE_CASES, ids=lambda case: case.name)
def test_frost_dgrad_epilogues(monkeypatch, epilogue):
    g, pack, ws, (dy, w, dx) = prepare(monkeypatch, (1, 80, 1, 3, 71), (144, 80, 1, 1, 1), output_dtype=torch.float32, epilogue=epilogue)
    if epilogue.input_profile == "positive":
        dy.abs_().add_(0.25)
        w.abs_().add_(0.25)
    else:
        dy.mul_(0.25)
        w.mul_(0.25)
    g.execute(pack, ws)
    torch.testing.assert_close(dx, reference(dy, w, dx.shape, output_dtype=torch.float32, epilogue=epilogue), atol=3e-6, rtol=3e-5)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: "in-" + str(dt).removeprefix("torch."))
def test_frost_dgrad_geometry_artifact_reuse(monkeypatch, cudnn_handle, dtype):
    from cudnn.conv.frost.templates import sm100_conv_dgrad as module

    module._compile_cached.cache_clear()
    cases = [
        ((1, 80, 3, 5, 7), (144, 80, 1, 1, 1), {}),
        ((2, 48, 7, 5, 9), (80, 48, 2, 3, 2), dict(padding=(1, 2, 1), post_padding=(0, 1, 2), dilation=(2, 1, 2))),
        ((1, 16, 35, 3, 7), (32, 16, 2, 1, 1), dict(padding=(31, 0, 0), post_padding=(0, 0, 0), dilation=(31, 1, 1))),
    ]
    retained = []
    saved_stream = cudnn.get_stream(cudnn_handle)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cudnn.set_stream(cudnn_handle, stream.cuda_stream)
    try:
        with torch.cuda.stream(stream):
            for i, (xs, ws, geometry) in enumerate(cases):
                g, pack, scratch, (dy, w, dx) = prepare(
                    monkeypatch, xs, ws, dtype=dtype, output_dtype=torch.float32, knobs={cudnn.knob_type.CTA_GROUP: 2}, handle=cudnn_handle, **geometry
                )
                if i == 0:
                    monkeypatch.setattr(module.cute, "compile", lambda *a, **kw: pytest.fail("shape/geometry change compiled a new artifact"))
                g.execute(pack, scratch)
                capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(capture, stream=stream):
                    g.execute(pack, scratch)
                dy.copy_(-dy.float())
                capture.replay()
                ref_args = {key: value for key, value in geometry.items() if key != "post_padding"}
                torch.testing.assert_close(dx, reference(dy, w, dx.shape, output_dtype=torch.float32, **ref_args), atol=0, rtol=0)
                retained.append((capture, pack, geometry))
            for capture, pack, geometry in retained:
                dy, w, dx = pack.values()
                capture.replay()
                ref_args = {key: value for key, value in geometry.items() if key != "post_padding"}
                torch.testing.assert_close(dx, reference(dy, w, dx.shape, output_dtype=torch.float32, **ref_args), atol=0, rtol=0)
        stream.synchronize()
    finally:
        for capture, _, _ in retained:
            capture.reset()
        torch.cuda.current_stream().wait_stream(stream)
        cudnn.set_stream(cudnn_handle, saved_stream)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: "in-" + str(dt).removeprefix("torch."))
def test_frost_dgrad_rounding(monkeypatch, dtype):
    g, pack, ws, (dy, w, dx) = prepare(monkeypatch, (2, 80, 3, 7, 19), (144, 80, 2, 2, 2), dtype=dtype, output_dtype=torch.float32)
    generator = torch.Generator(device="cuda").manual_seed(17)
    dy.copy_(torch.randn(dy.shape, device="cuda", generator=generator) * 0.1)
    w.copy_(torch.randn(w.shape, device="cuda", generator=generator) * 0.1)
    g.execute(pack, ws)
    want = reference(dy, w, dx.shape, output_dtype=torch.float32)
    # TF32 multiplies rounded/truncated mantissas; other input formats are
    # exactly represented by the independent FP64 reference's multiplicands.
    torch.testing.assert_close(dx, want, atol=0.002 if dtype == torch.float32 else 2e-6, rtol=0.002 if dtype == torch.float32 else 2e-5)


@requires_dense_cutedsl
def test_frost_dgrad_stage_selection():
    from cudnn.conv.frost.templates.sm100_conv_dgrad import _DgradKernel, check_config
    from cudnn.conv.frost.tile_config import ConvTileConfig
    import cutlass

    with pytest.raises(ValueError, match="64- or 128-byte"):
        check_config(ConvTileConfig(128, 128, 256, 1), cutlass.BFloat16)
    smem_cap = 227 * 1024
    assert _DgradKernel(ConvTileConfig(128, 128, 128, 1), cutlass.BFloat16, cutlass.BFloat16, "identity", (), smem_cap).ab_stages == 6
    assert _DgradKernel(ConvTileConfig(128, 256, 128, 2), cutlass.BFloat16, cutlass.BFloat16, "identity", (), smem_cap).ab_stages == 6
    assert _DgradKernel(ConvTileConfig(128, 256, 128, 1), cutlass.BFloat16, cutlass.BFloat16, "identity", (), smem_cap).ab_stages == 4
    assert _DgradKernel(ConvTileConfig(128, 256, 128, 2), cutlass.BFloat16, cutlass.BFloat16, "identity", (), smem_cap, stages=3).ab_stages == 3


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("input_dtype", "matching"),
        ("output_pitch", "aligned"),
        ("intermediate", "FP32 intermediate"),
        ("epilogue_compute", "FP32 epilogue"),
        ("extra_operand", "one input"),
        ("attribute", "Unsupported attributes"),
    ],
)
def test_frost_dgrad_extended_rejections(monkeypatch, mutation, match):
    monkeypatch.setattr(engine, "_check_sm100", lambda: None)
    monkeypatch.setattr(engine, "_check_cutedsl", lambda *a: None)
    g, (dy, w, dx) = declaration((1, 8, 1, 3, 7), (16, 8, 1, 1, 1), epilogue=EPILOGUE_CASES[0])
    if mutation == "input_dtype":
        dy.set_data_type(cudnn.data_type.HALF)
    elif mutation == "output_pitch":
        dx.set_data_type(cudnn.data_type.FP8_E4M3)
    elif mutation == "intermediate":
        g.nodes[0].outputs["DX"].set_data_type(cudnn.data_type.BFLOAT16)
    elif mutation == "epilogue_compute":
        g.nodes[1].compute_data_type = cudnn.data_type.HALF
    elif mutation == "extra_operand":
        g.nodes[1].inputs["extra"] = dy
    else:
        g.nodes[1].params["unsupported_scalar"] = 1
    with pytest.raises((NotImplementedError, RuntimeError), match=match):
        FrostConvDgradEngine().check_support(g)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("group", (1, 2))
@pytest.mark.parametrize(
    "dilation,filter_shape",
    (((31, 1, 1), (2, 2, 2)), ((1, 31, 1), (2, 2, 2)), ((1, 1, 31), (2, 2, 2)), ((15, 15, 15), (3, 3, 3))),
)
def test_frost_dgrad_filter_offset_boundary(monkeypatch, cudnn_handle, dtype, group, dilation, filter_shape):
    # Exercise the five-bit im2col limit independently on each spatial axis
    # and offsets near the limit with wider filters.
    padding = tuple((extent - 1) * dil for extent, dil in zip(filter_shape, dilation))
    geometry = dict(padding=padding, post_padding=(1, 0, 2), dilation=dilation)
    g, pack, ws, (dy, w, dx) = prepare(
        monkeypatch,
        (2, 80, 35, 3, 37),
        (144, 80, *filter_shape),
        dtype=dtype,
        output_dtype=torch.float32,
        knobs={cudnn.knob_type.CTA_GROUP: group},
        handle=cudnn_handle,
        **geometry,
    )
    g.execute(pack, ws)
    torch.testing.assert_close(dx, reference(dy, w, dx.shape, output_dtype=torch.float32, padding=padding, dilation=dilation), atol=0, rtol=0)

    from determinism_utils import assert_replays

    def run():
        g.execute(pack, ws)
        return {"dx": dx}

    assert_replays(run)
    saved_stream = cudnn.get_stream(cudnn_handle)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cudnn.set_stream(cudnn_handle, stream.cuda_stream)
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture, stream=stream):
            g.execute(pack, ws)
        dy.copy_(-dy.float())
        capture.replay()
        stream.synchronize()
        torch.testing.assert_close(dx, reference(dy, w, dx.shape, output_dtype=torch.float32, padding=padding, dilation=dilation), atol=0, rtol=0)
    finally:
        capture.reset()
        torch.cuda.current_stream().wait_stream(stream)
        cudnn.set_stream(cudnn_handle, saved_stream)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize("epilogue", BACKWARD_EPILOGUE_CASES, ids=lambda case: case.name)
def test_frost_dgrad_backward_epilogues(monkeypatch, epilogue):
    g, pack, ws, (dy, w, dx, aux) = prepare(
        monkeypatch,
        (1, 80, 1, 3, 71),
        (144, 80, 1, 1, 1),
        output_dtype=torch.float32,
        epilogue=epilogue,
    )
    dy.mul_(0.25)
    w.mul_(0.25)
    g.execute(pack, ws)
    torch.testing.assert_close(dx, reference(dy, w, dx.shape, output_dtype=torch.float32, epilogue=epilogue, aux=aux), atol=3e-6, rtol=3e-5)


@requires_dense_cutedsl
@requires_dgrad_gpu
@pytest.mark.parametrize(
    "m,n,group,out_dtype",
    [
        (128, 128, 1, torch.bfloat16),  # swizzled 32x32b (subtile_n=64)
        (128, 96, 1, torch.float32),  # swizzled 32x32b (subtile_n=32)
        (64, 128, 2, torch.bfloat16),  # cfgC (2, 2) warp split
        (64, 64, 1, torch.bfloat16),  # stmatrix 16x256b
        (64, 64, 1, torch.float32),  # stmatrix 16x128b
        (64, 64, 1, torch.float8_e4m3fn),  # fp8_simt 16x32bx2
    ],
)
@pytest.mark.parametrize("aux_dtype", DTYPES, ids=lambda dt: "aux-" + str(dt).removeprefix("torch."))
def test_frost_dgrad_backward_epilogue_datapaths_and_dtypes(monkeypatch, m, n, group, out_dtype, aux_dtype):
    k = cudnn.knob_type
    knobs = {k.TILE_M: m, k.TILE_N: n, k.TILEK: 128, k.CTA_GROUP: group}
    epilogue = next(c for c in BACKWARD_EPILOGUE_CASES if c.name == "swish_backward")
    # Unaligned M=2*3*13=78 and C=80 exercise partial M and C tiles across every datapath.
    g, pack, ws, (dy, w, dx, aux) = prepare(
        monkeypatch,
        (2, 80, 1, 3, 13),
        (144, 80, 1, 1, 1),
        dtype=torch.bfloat16,
        output_dtype=out_dtype,
        aux_dtype=aux_dtype,
        knobs=knobs,
        epilogue=epilogue,
    )
    g.execute(pack, ws)
    want = reference(dy, w, dx.shape, output_dtype=out_dtype, epilogue=epilogue, aux=aux)
    atol = 0.08 if out_dtype in DTYPES[3:] else (0.01 if out_dtype in DTYPES[:2] else 3e-6)
    rtol = 0.08 if out_dtype in DTYPES[3:] else (0.01 if out_dtype in DTYPES[:2] else 3e-5)
    torch.testing.assert_close(dx.float(), want.float(), atol=atol, rtol=rtol)


@requires_dense_cutedsl
@requires_dgrad_gpu
def test_frost_dgrad_relu_backward_dead_unit_masks_nonfinite(monkeypatch):
    # Default unclipped relu_backward uses threshold select (x <= 0 -> +0.0 even when dy is NaN/Inf).
    epilogue = next(c for c in BACKWARD_EPILOGUE_CASES if c.name == "relu_backward")
    g, pack, ws, (dy, w, dx, aux) = prepare(
        monkeypatch,
        (1, 32, 1, 4, 8),
        (32, 32, 1, 1, 1),
        dtype=torch.float32,
        output_dtype=torch.float32,
        aux_dtype=torch.float32,
        epilogue=epilogue,
    )
    dy.fill_(float("nan"))
    w.fill_(1.0)
    aux.fill_(-1.0)
    g.execute(pack, ws)
    assert torch.equal(dx, torch.zeros_like(dx))


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("virtual_aux", "materialized pre-activation"),
        ("swapped_ports", "IN_0"),
        ("aux_shape", "aux shape"),
        ("aux_stride", "channels-last"),
        ("aux_dtype", "supported dX/aux dtype"),
        ("aux_pitch", "aligned"),
        ("unsupported_attr", "Unsupported attributes"),
    ],
)
def test_frost_dgrad_backward_epilogue_rejections(monkeypatch, mutation, match):
    monkeypatch.setattr(engine, "_check_sm100", lambda: None)
    monkeypatch.setattr(engine, "_check_cutedsl", lambda *a: None)
    epilogue = next(c for c in BACKWARD_EPILOGUE_CASES if c.name == "relu_backward")
    g, (dy, w, dx, aux) = declaration((1, 8, 1, 3, 7), (16, 8, 1, 1, 1), epilogue=epilogue)
    if mutation == "virtual_aux":
        aux.set_is_virtual(True)
    elif mutation == "swapped_ports":
        epi_node = g.nodes[1]
        epi_node.inputs["IN_0"], epi_node.inputs["IN_1"] = epi_node.inputs["IN_1"], epi_node.inputs["IN_0"]
    elif mutation == "aux_shape":
        aux.set_dim((1, 8, 1, 3, 8)).set_stride(_channels_last_3d_stride((1, 8, 1, 3, 8)))
    elif mutation == "aux_stride":
        aux.set_stride((168, 21, 21, 7, 1))
    elif mutation == "aux_dtype":
        aux.set_data_type(cudnn.data_type.INT8)
    elif mutation == "aux_pitch":
        aux.set_data_type(cudnn.data_type.FP8_E4M3)
    else:
        g.nodes[1].params["unsupported_scalar"] = 1
    with pytest.raises((NotImplementedError, RuntimeError), match=match):
        FrostConvDgradEngine().check_support(g)


@pytest.mark.parametrize("field", ["shape", "stride", "dtype", "alignment"])
def test_frost_dgrad_aux_binding_rejection(monkeypatch, field):
    epilogue = next(c for c in BACKWARD_EPILOGUE_CASES if c.name == "relu_backward")
    graph, tensors = declaration((1, 128, 1, 8, 8), (128, 128, 1, 1, 1), epilogue=epilogue)
    analysis = engine.analyze_dgrad(graph)
    calls = []
    monkeypatch.setattr(engine, "current_device", lambda: 0)
    plan = engine._DgradPlan(lambda *a: calls.append(a), analysis, 0)
    operands = []
    for i, tensor in enumerate(tensors):
        stride = tuple(tensor.stride)
        v = SimpleNamespace(shape=tuple(tensor.dim), stride=lambda stride=stride: stride, dtype="bfloat16", data_ptr=lambda: 16, permute=lambda *a: None)
        if i == 3:
            if field == "shape":
                v.shape = (1,)
            elif field == "stride":
                v.stride = lambda: (1,) * 5
            elif field == "dtype":
                v.dtype = "float16"
            elif field == "alignment":
                v.data_ptr = lambda: 17
        operands.append(v)
    indices = {t.uid: i for i, t in enumerate(tensors)}
    pack = SimpleNamespace(index_of=lambda uid: indices[uid], operands=lambda i: operands)
    with pytest.raises(ValueError, match="aux"):
        plan.execute(graph, pack, ExecutionContext(stream=0))
    assert not calls
