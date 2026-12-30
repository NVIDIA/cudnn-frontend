# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only dense plan admission tests for FROST forward convolution."""

from __future__ import annotations

from contextlib import nullcontext

import cudnn
import pytest

from cudnn.conv.frost import fprop_engine
from cudnn.conv.frost.fprop_engine import FrostConvFpropEngine, _Sm100FrostBlockScaleConvFpropPlan
from cudnn.conv.frost.graph_analyzer import AlphaScaleData, BlockScaleData, FpropGraph
from cudnn.conv.frost.utils import _channels_last_3d_stride
from cudnn.engines.base import PlanConfig
from cudnn.frost import buffers
from utils import requires_dense_cutedsl

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_X_SHAPE = (1, 64, 2, 7, 9)
_W_SHAPE = (64, 64, 1, 3, 3)
_Y_SHAPE = (1, 64, 2, 7, 9)


@pytest.fixture(autouse=True)
def _sm100_dense_env(monkeypatch):
    """Pin DSL version and SM100 target for host-only admission checks."""
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.9.0")))
    monkeypatch.setattr(buffers, "current_sm", lambda: 100)


def _dense_graph(
    *,
    io_dtype=cudnn.data_type.BFLOAT16,
    intermediate_dtype=cudnn.data_type.FLOAT,
    compute_dtype=cudnn.data_type.FLOAT,
    x_shape=_X_SHAPE,
    w_shape=_W_SHAPE,
    y_shape=_Y_SHAPE,
    pre_padding=(0, 1, 1),
    post_padding=(0, 1, 1),
    stride=(1, 1, 1),
    dilation=(1, 1, 1),
    output_dtype=None,
):
    out_dtype = io_dtype if output_dtype is None else output_dtype
    graph = cudnn.pygraph(
        io_data_type=io_dtype,
        intermediate_data_type=intermediate_dtype,
        compute_data_type=compute_dtype,
    )
    x = graph.tensor(dim=x_shape, stride=_channels_last_3d_stride(x_shape), data_type=io_dtype, name="X")
    w = graph.tensor(dim=w_shape, stride=_channels_last_3d_stride(w_shape), data_type=io_dtype, name="W")
    acc = graph.conv_fprop(
        x,
        w,
        pre_padding=pre_padding,
        post_padding=post_padding,
        stride=stride,
        dilation=dilation,
        name="conv",
    )
    return graph, x, w, acc, out_dtype, y_shape


def _infer(graph):
    """Run pure-Python property inference without requiring a CUDA device."""
    for node in graph.nodes:
        node.infer_properties(graph.context)


def _finalize_output(tensor, *, shape=_Y_SHAPE, dtype=cudnn.data_type.BFLOAT16):
    return tensor.set_output(True).set_data_type(dtype).set_dim(shape).set_stride(_channels_last_3d_stride(shape))


def _make_scalar(graph, form: str, *, rank: int = 4, value: float = 1.5, dtype=cudnn.data_type.FLOAT, set_dtype: bool = True):
    if form == "explicit":
        dims = (1,) * rank
        return graph.tensor(dim=dims, stride=dims, data_type=dtype, is_pass_by_value=True)
    kind = cudnn.scalar_type.RUNTIME_PARAM if form == "runtime_param" else cudnn.scalar_type.COMPILE_TIME_CONST
    scalar = graph.tensor_scalar(value, kind)
    if set_dtype:
        scalar.set_data_type(dtype)
    return scalar


def _build_scale_residual_graph(
    *,
    alpha_op: str | None = "mul",
    residual_op: str | None = "mul",
    reverse: bool = False,
    unary: str | None = None,
    unary_kwargs: dict | None = None,
    alpha_form: str = "runtime_param",
    beta_form: str = "runtime_param",
    share_scalar: bool = False,
    io_dtype=cudnn.data_type.BFLOAT16,
    output_dtype=None,
    x_shape=_X_SHAPE,
    w_shape=_W_SHAPE,
    y_shape=_Y_SHAPE,
    pre_padding=(0, 1, 1),
    post_padding=(0, 1, 1),
):
    graph, x, w, acc, out_dtype, y_shape = _dense_graph(
        io_dtype=io_dtype,
        output_dtype=output_dtype,
        x_shape=x_shape,
        w_shape=w_shape,
        y_shape=y_shape,
        pre_padding=pre_padding,
        post_padding=post_padding,
    )

    def binary(mode, left, right):
        return getattr(graph, mode)(right, left) if reverse else getattr(graph, mode)(left, right)

    alpha = beta = residual = scaled_acc = scaled_c = blended = None
    current = acc
    if alpha_op is not None:
        alpha = _make_scalar(graph, alpha_form)
        scaled_acc = binary(alpha_op, acc, alpha)
        current = scaled_acc
    if residual_op is not None:
        residual = graph.tensor(dim=y_shape, stride=_channels_last_3d_stride(y_shape), data_type=out_dtype, name="C")
        source = residual
        if residual_op != "direct":
            beta = alpha if share_scalar and alpha is not None else _make_scalar(graph, beta_form)
            scaled_c = binary(residual_op, residual, beta)
            source = scaled_c
        blended = binary("add", current, source)
        current = blended
    if unary is not None:
        current = getattr(graph, unary)(current, **(unary_kwargs or {}))
    y = _finalize_output(current, shape=y_shape, dtype=out_dtype)
    return graph, dict(x=x, w=w, y=y, acc=acc, alpha=alpha, beta=beta, residual=residual, scaled_acc=scaled_acc, scaled_c=scaled_c, blended=blended)


@pytest.mark.parametrize(
    "alpha_op,residual_op,reverse,unary",
    [
        (None, None, False, None),
        ("mul", None, False, None),
        ("scale", None, True, "relu"),
        (None, "direct", False, None),
        (None, "direct", True, "relu"),
        (None, "mul", False, None),
        (None, "scale", True, "swish"),
        ("mul", "direct", False, None),
        ("scale", "direct", True, "relu"),
        ("mul", "mul", False, None),
        ("scale", "scale", True, "relu"),
    ],
)
def test_dense_admits_all_supported_scale_residual_expressions(alpha_op, residual_op, reverse, unary):
    unary_kwargs = {"swish_beta": 1.25} if unary == "swish" else ({"negative_slope": 0.1} if unary == "relu" else None)
    graph, _ = _build_scale_residual_graph(alpha_op=alpha_op, residual_op=residual_op, reverse=reverse, unary=unary, unary_kwargs=unary_kwargs)
    _infer(graph)
    FrostConvFpropEngine().check_support(graph)


@pytest.mark.parametrize("form", ["explicit", "runtime_param", "compile_time_const"])
@pytest.mark.parametrize("share_scalar", [False, True])
def test_dense_admits_all_three_fp32_scalar_forms(form, share_scalar):
    graph, _ = _build_scale_residual_graph(alpha_form=form, beta_form=form, share_scalar=share_scalar)
    _infer(graph)
    FrostConvFpropEngine().check_support(graph)


@pytest.mark.parametrize("rank", [1, 2, 3, 4, 5])
def test_dense_admits_explicit_fp32_scalars_of_rank_1_to_5(rank):
    graph, _, _, acc, out_dtype, y_shape = _dense_graph()
    alpha = _make_scalar(graph, "explicit", rank=rank)
    y = _finalize_output(graph.mul(acc, alpha), shape=y_shape, dtype=out_dtype)
    assert y.is_virtual is False
    _infer(graph)
    FrostConvFpropEngine().check_support(graph)


def test_dense_admits_unannotated_tensor_scalar_when_graph_io_is_float():
    graph, _, _, acc, out_dtype, y_shape = _dense_graph(io_dtype=cudnn.data_type.FLOAT)
    alpha = _make_scalar(graph, "runtime_param", set_dtype=False)
    _finalize_output(graph.mul(acc, alpha), shape=y_shape, dtype=out_dtype)
    _infer(graph)
    FrostConvFpropEngine().check_support(graph)


@pytest.mark.parametrize(
    "case,match",
    [
        ("bf16_explicit", "FP32"),
        ("bf16_unannotated_runtime", "FP32"),
        ("bf16_unannotated_const", "FP32"),
        ("int_runtime", "float embedded"),
        ("int_const", "float embedded"),
        ("bool_runtime", "float embedded"),
        ("rank6", "rank 1..5"),
        ("ragged", "ragged"),
        ("reordered", "reordered"),
    ],
)
@pytest.mark.parametrize("role", ["alpha", "beta"])
def test_dense_declines_invalid_scalars(case, match, role):
    graph, _, _, acc, out_dtype, y_shape = _dense_graph(io_dtype=cudnn.data_type.BFLOAT16)
    if case == "bf16_explicit":
        bad = _make_scalar(graph, "explicit", dtype=cudnn.data_type.BFLOAT16)
    elif case == "bf16_unannotated_runtime":
        bad = _make_scalar(graph, "runtime_param", set_dtype=False)
    elif case == "bf16_unannotated_const":
        bad = _make_scalar(graph, "compile_time_const", set_dtype=False)
    elif case == "int_runtime":
        bad = _make_scalar(graph, "runtime_param", value=1)
    elif case == "int_const":
        bad = _make_scalar(graph, "compile_time_const", value=2)
    elif case == "bool_runtime":
        bad = _make_scalar(graph, "runtime_param", value=True)
    elif case == "rank6":
        bad = _make_scalar(graph, "explicit", rank=6)
    elif case == "ragged":
        bad = _make_scalar(graph, "explicit")
        bad.set_ragged_offset(graph.tensor(dim=(1,), stride=(1,), data_type=cudnn.data_type.INT32))
    else:
        bad = _make_scalar(graph, "explicit")
        bad.set_reordering_type(cudnn.tensor_reordering.F8_128x4)

    if role == "alpha":
        out = graph.mul(acc, bad)
    else:
        residual = graph.tensor(dim=y_shape, stride=_channels_last_3d_stride(y_shape), data_type=out_dtype, name="C")
        out = graph.add(acc, graph.mul(residual, bad))
    _finalize_output(out, shape=y_shape, dtype=out_dtype)
    _infer(graph)
    with pytest.raises(NotImplementedError, match=match):
        FrostConvFpropEngine().check_support(graph)


@pytest.mark.parametrize(
    "case,match",
    [
        ("wrong_shape", "C shape"),
        ("rank4", "rank-5"),
        ("wrong_dtype", "match output Y dtype"),
        ("wrong_stride", "channels-last"),
        ("ragged", "ragged"),
        ("reordered", "reordered"),
    ],
)
def test_dense_declines_invalid_residual(case, match):
    graph, _, _, acc, out_dtype, y_shape = _dense_graph()
    if case == "wrong_shape":
        dim = (1, 64, 1, 7, 9)
        residual = graph.tensor(dim=dim, stride=_channels_last_3d_stride(dim), data_type=out_dtype)
    elif case == "rank4":
        dim = (1, 64, 7, 9)
        residual = graph.tensor(dim=dim, stride=(64 * 63, 1, 64 * 9, 64), data_type=out_dtype)
    elif case == "wrong_dtype":
        residual = graph.tensor(dim=y_shape, stride=_channels_last_3d_stride(y_shape), data_type=cudnn.data_type.HALF)
    elif case == "wrong_stride":
        n, c, d, h, w = y_shape
        residual = graph.tensor(dim=y_shape, stride=(c * d * h * w, d * h * w, h * w, w, 1), data_type=out_dtype)
    elif case == "ragged":
        residual = graph.tensor(dim=y_shape, stride=_channels_last_3d_stride(y_shape), data_type=out_dtype)
        residual.set_ragged_offset(graph.tensor(dim=(1,), stride=(1,), data_type=cudnn.data_type.INT32))
    else:
        residual = graph.tensor(dim=y_shape, stride=_channels_last_3d_stride(y_shape), data_type=out_dtype)
        residual.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    _finalize_output(graph.add(acc, residual), shape=y_shape, dtype=out_dtype)
    _infer(graph)
    with pytest.raises(NotImplementedError, match=match):
        FrostConvFpropEngine().check_support(graph)


@pytest.mark.parametrize("target", ["acc", "scaled_acc", "scaled_c", "blended"])
@pytest.mark.parametrize("defect,match", [("narrow_dtype", "FLOAT convolution intermediate"), ("ragged", "ragged"), ("reordered", "reordered")])
def test_dense_declines_invalid_virtual_intermediates(target, defect, match):
    graph, refs = _build_scale_residual_graph(unary="relu")
    tensor = refs[target]
    if defect == "narrow_dtype":
        tensor.set_data_type(cudnn.data_type.BFLOAT16)
    elif defect == "ragged":
        tensor.set_ragged_offset(graph.tensor(dim=(1,), stride=(1,), data_type=cudnn.data_type.INT32))
    else:
        tensor.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    _infer(graph)
    with pytest.raises(NotImplementedError, match=match):
        FrostConvFpropEngine().check_support(graph)


@pytest.mark.parametrize(
    "node_index,match", [(1, "FP32 pointwise compute"), (2, "FP32 pointwise compute"), (3, "FP32 pointwise compute"), (4, "FP32 unary epilogue compute")]
)
def test_dense_declines_non_fp32_pointwise_compute(node_index, match):
    graph, _ = _build_scale_residual_graph(unary="relu")
    graph.nodes[node_index].compute_data_type = cudnn.data_type.BFLOAT16
    _infer(graph)
    with pytest.raises(NotImplementedError, match=match):
        FrostConvFpropEngine().check_support(graph)


@pytest.mark.parametrize("role", ["x", "w", "y"])
@pytest.mark.parametrize("defect,match", [("ragged", "ragged"), ("reordered", "reordered")])
def test_dense_declines_ragged_or_reordered_device_operands(role, defect, match):
    graph, refs = _build_scale_residual_graph()
    tensor = refs[role]
    if defect == "ragged":
        tensor.set_ragged_offset(graph.tensor(dim=(1,), stride=(1,), data_type=cudnn.data_type.INT32))
    else:
        tensor.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    _infer(graph)
    with pytest.raises(NotImplementedError, match=match):
        FrostConvFpropEngine().check_support(graph)


def test_dense_validates_unary_epilogue_attributes_in_check_support():
    graph, refs = _build_scale_residual_graph(alpha_op=None, residual_op=None, unary="relu")
    refs["acc"].set_dim(_Y_SHAPE).set_data_type(cudnn.data_type.FLOAT)
    graph.nodes[-1].params["swish_beta"] = 2.0
    with pytest.raises(NotImplementedError, match="Unsupported attributes"):
        FrostConvFpropEngine().check_support(graph)

    missing_attr_graph, refs = _build_scale_residual_graph(alpha_op=None, residual_op=None, unary="relu")
    refs["acc"].set_dim(_Y_SHAPE).set_data_type(cudnn.data_type.FLOAT)
    missing_attr_graph.nodes[-1].params["mode"] = "leaky_relu"
    with pytest.raises(NotImplementedError, match="negative_slope"):
        FrostConvFpropEngine().check_support(missing_attr_graph)


@pytest.mark.parametrize("sm", [100, 103])
@pytest.mark.parametrize("k", [96, 192])
@pytest.mark.parametrize("unary", [None, "relu"])
def test_c96_scaling_and_residual_admission(monkeypatch, sm, k, unary):
    monkeypatch.setattr(buffers, "current_sm", lambda: sm)
    graph, _ = _build_scale_residual_graph(
        x_shape=(1, 96, 1, 7, 9),
        w_shape=(k, 96, 3, 3, 3),
        y_shape=(1, k, 1, 7, 9),
        pre_padding=(2, 1, 1),
        post_padding=(0, 1, 1),
        unary=unary,
    )
    _infer(graph)
    if unary is not None:
        with pytest.raises(NotImplementedError, match="no epilogue"):
            FrostConvFpropEngine().check_support(graph)
    elif sm == 103:
        with pytest.raises(NotImplementedError, match="qualified only on SM100"):
            FrostConvFpropEngine().check_support(graph)
    else:
        FrostConvFpropEngine().check_support(graph)


def test_block_scale_and_terminal_quantize_reject_scale_residual():
    graph, _, _, acc, _, y_shape = _dense_graph(
        x_shape=(1, 128, 1, 8, 8), w_shape=(128, 128, 3, 3, 3), y_shape=(1, 128, 1, 8, 8), pre_padding=(1, 1, 1), post_padding=(1, 1, 1)
    )
    alpha = _make_scalar(graph, "runtime_param")
    scaled = graph.mul(acc, alpha)
    scaled.set_dim(y_shape).set_stride(_channels_last_3d_stride(y_shape)).set_data_type(cudnn.data_type.FLOAT)
    y, scale = graph.block_scale_quantize(input=scaled, block_size=16, axis=1)
    _finalize_output(y, shape=y_shape, dtype=cudnn.data_type.FP8_E4M3)
    scale_shape = (y_shape[0], y_shape[1] // 16, *y_shape[2:])
    _finalize_output(scale, shape=scale_shape, dtype=cudnn.data_type.FP8_E4M3)
    _infer(graph)
    with pytest.raises(NotImplementedError, match="block-scale quantization"):
        FrostConvFpropEngine().check_support(graph)

    # Defensive plan-level check on block-scale plan metadata.
    plain_graph, refs = _build_scale_residual_graph(alpha_op=None, residual_op=None)
    _infer(plain_graph)
    synthetic = FpropGraph(
        context=plain_graph.context,
        conv_node=plain_graph.nodes[0],
        image=refs["x"],
        weight=refs["w"],
        output=refs["y"],
        block_scale_data=BlockScaleData(
            sfa=refs["x"],
            sfb=refs["w"],
            image_dequant_node=plain_graph.nodes[0],
            weight_dequant_node=plain_graph.nodes[0],
            dequantized_image=refs["x"],
            dequantized_weight=refs["w"],
        ),
        alpha_scale=AlphaScaleData(alpha=refs["x"], scale_node=plain_graph.nodes[0]),
    )
    with pytest.raises(NotImplementedError, match="block-scale convolution does not support scaling or residual"):
        _Sm100FrostBlockScaleConvFpropPlan._check_graph_support(synthetic)


@requires_dense_cutedsl
def test_explicit_build_plan_enforces_same_eligibility_checks_before_compile(monkeypatch):
    from cudnn.conv.frost.templates import sm100_conv_fprop

    monkeypatch.setattr(sm100_conv_fprop.cute, "compile", lambda *args, **kwargs: pytest.fail("must not compile declined graph"))
    engine = FrostConvFpropEngine()

    # Invalid scalar on pinned/replayed build_plan declines cleanly without compiling.
    bad_scalar_graph, _, _, acc, out_dtype, y_shape = _dense_graph()
    bad_alpha = _make_scalar(bad_scalar_graph, "runtime_param", value=1)
    _finalize_output(bad_scalar_graph.mul(acc, bad_alpha), shape=y_shape, dtype=out_dtype)
    _infer(bad_scalar_graph)
    with pytest.raises(NotImplementedError, match="float embedded"):
        engine.build_plan(bad_scalar_graph, PlanConfig(engine.engine_id or 0))

    # SM103 C96 on pinned/replayed build_plan declines cleanly without compiling.
    monkeypatch.setattr(buffers, "current_sm", lambda: 103)
    c96_graph, _ = _build_scale_residual_graph(
        alpha_op=None,
        residual_op=None,
        x_shape=(1, 96, 1, 7, 9),
        w_shape=(96, 96, 3, 3, 3),
        y_shape=(1, 96, 1, 7, 9),
        pre_padding=(2, 1, 1),
        post_padding=(0, 1, 1),
    )
    _infer(c96_graph)
    with pytest.raises(NotImplementedError, match="qualified only on SM100"):
        engine.build_plan(c96_graph, PlanConfig(engine.engine_id or 0))


@requires_dense_cutedsl
def test_build_plan_connects_four_coefficient_variants_and_reuses_cache(monkeypatch):
    import cutlass
    from cudnn.conv.frost.templates import sm100_conv_fprop

    calls = []
    monkeypatch.setattr(fprop_engine, "current_device", lambda: 0)
    monkeypatch.setattr(sm100_conv_fprop, "build_target", lambda: (0, "sm_100a"))
    monkeypatch.setattr(sm100_conv_fprop, "device_context", lambda device: nullcontext())
    monkeypatch.setattr(sm100_conv_fprop.utils, "HardwareInfo", lambda: type("HardwareInfo", (), {"get_max_active_clusters": lambda self, size: 64})())
    monkeypatch.setattr(cutlass.memory, "get_smem_capacity_in_bytes", lambda *args, **kwargs: 232448)

    def compile_spy(*args, **kwargs):
        artifact = object()
        calls.append((args, artifact))
        return artifact

    monkeypatch.setattr(sm100_conv_fprop.cute, "compile", compile_spy)
    sm100_conv_fprop._compile_cached.cache_clear()
    engine = FrostConvFpropEngine()
    try:
        # 1) Plain conv: (has_alpha=False, has_beta=False) -> 11 args (no extra args).
        plain_g, _ = _build_scale_residual_graph(alpha_op=None, residual_op=None)
        _infer(plain_g)
        plain_plan = engine.build_plan(plain_g, PlanConfig(0))
        assert len(calls) == 1
        assert len(calls[-1][0]) == 11
        assert not plain_plan._has_alpha and not plain_plan._has_beta
        assert plain_plan._alpha_spec is None and plain_plan._beta_spec is None
        assert plain_plan._roles == ("image", "weight", "Y")
        assert len(plain_plan._tensors) == 3

        # 2) Alpha only: (has_alpha=True, has_beta=False).
        alpha_g, alpha_refs = _build_scale_residual_graph(alpha_op="mul", residual_op=None, alpha_form="runtime_param")
        _infer(alpha_g)
        alpha_plan = engine.build_plan(alpha_g, PlanConfig(0))
        assert len(calls) == 2
        assert alpha_plan._compiled is not plain_plan._compiled
        assert alpha_plan._has_alpha and not alpha_plan._has_beta
        assert alpha_plan._alpha_spec == fprop_engine._HostScalarDescriptor("alpha", alpha_refs["alpha"].uid, cudnn.scalar_type.RUNTIME_PARAM, 1.5)
        assert alpha_plan._beta_spec is None
        assert alpha_plan._roles == ("image", "weight", "Y")
        assert len(alpha_plan._tensors) == 3

        # Reuses artifact across scalar declaration form, UID, and scalar value changes.
        alpha_const_g, alpha_const_refs = _build_scale_residual_graph(alpha_op="scale", residual_op=None, alpha_form="compile_time_const")
        alpha_const_refs["alpha"].pass_by_value = 3.25
        _infer(alpha_const_g)
        alpha_const_plan = engine.build_plan(alpha_const_g, PlanConfig(0))
        assert alpha_const_plan._compiled is alpha_plan._compiled
        assert len(calls) == 2
        assert alpha_const_plan._alpha_spec == fprop_engine._HostScalarDescriptor(
            "alpha", alpha_const_refs["alpha"].uid, cudnn.scalar_type.COMPILE_TIME_CONST, 3.25
        )

        # 3) Residual with implicit beta=1.0: (has_alpha=False, has_beta=True).
        res_direct_g, _ = _build_scale_residual_graph(alpha_op=None, residual_op="direct")
        _infer(res_direct_g)
        res_direct_plan = engine.build_plan(res_direct_g, PlanConfig(0))
        assert len(calls) == 3
        assert res_direct_plan._compiled not in (plain_plan._compiled, alpha_plan._compiled)
        assert not res_direct_plan._has_alpha and res_direct_plan._has_beta
        assert res_direct_plan._alpha_spec is None
        assert res_direct_plan._beta_spec == fprop_engine._HostScalarDescriptor("beta", None, None, 1.0)
        assert res_direct_plan._roles == ("image", "weight", "Y", "C")
        assert len(res_direct_plan._tensors) == 4

        # Explicit beta shares the implicit-beta artifact.
        res_beta_g, res_beta_refs = _build_scale_residual_graph(alpha_op=None, residual_op="mul", beta_form="explicit")
        _infer(res_beta_g)
        res_beta_plan = engine.build_plan(res_beta_g, PlanConfig(0))
        assert res_beta_plan._compiled is res_direct_plan._compiled
        assert len(calls) == 3
        assert res_beta_plan._beta_spec == fprop_engine._HostScalarDescriptor("beta", res_beta_refs["beta"].uid, None, None)

        # 4) Alpha + residual: (has_alpha=True, has_beta=True).
        both_direct_g, _ = _build_scale_residual_graph(alpha_op="mul", residual_op="direct")
        _infer(both_direct_g)
        both_direct_plan = engine.build_plan(both_direct_g, PlanConfig(0))
        assert len(calls) == 4
        assert both_direct_plan._compiled not in (plain_plan._compiled, alpha_plan._compiled, res_direct_plan._compiled)
        assert both_direct_plan._has_alpha and both_direct_plan._has_beta
        assert both_direct_plan._beta_spec == fprop_engine._HostScalarDescriptor("beta", None, None, 1.0)

        # Alpha + explicit beta + compatible dynamic geometry reuses the same artifact.
        both_explicit_g, _ = _build_scale_residual_graph(
            alpha_op="scale",
            residual_op="mul",
            alpha_form="explicit",
            beta_form="compile_time_const",
            x_shape=(1, 64, 2, 5, 11),
            w_shape=(64, 64, 1, 3, 3),
            y_shape=(1, 64, 2, 5, 11),
        )
        _infer(both_explicit_g)
        both_explicit_plan = engine.build_plan(both_explicit_g, PlanConfig(0))
        assert both_explicit_plan._compiled is both_direct_plan._compiled
        assert len(calls) == 4

        # C96 single-frame padded-plane scan with alpha and beta retains its workspace.
        c96_g, _ = _build_scale_residual_graph(
            alpha_op="mul",
            residual_op="mul",
            x_shape=(1, 96, 1, 7, 9),
            w_shape=(96, 96, 3, 3, 3),
            y_shape=(1, 96, 1, 7, 9),
            pre_padding=(2, 1, 1),
            post_padding=(0, 1, 1),
        )
        _infer(c96_g)
        c96_plan = engine.build_plan(c96_g, PlanConfig(0))
        assert isinstance(c96_plan._compiled, sm100_conv_fprop._PaddedFrameConv)
        assert c96_plan.get_workspace_size() == 384
        assert len(calls) == 5
    finally:
        sm100_conv_fprop._compile_cached.cache_clear()


def _make_native_pack(uids, entries):
    """Build a real VariantPack over VariantPackNative for host-only scalar tests."""
    from cudnn.engines.base import VariantPack

    native = cudnn._pybind_module.VariantPackNative(len(uids))
    for slot, entry in entries.items():
        ptr, code, bits, observed_bytes, dev_type, dev_id = entry
        native.set_operand(slot, ptr, (1,), (1,), code, bits, 1, observed_bytes, dev_type, dev_id)
    return VariantPack(tuple(uids), native)


def test_host_scalar_reader_precedence_and_validation(monkeypatch):
    import ctypes
    import cutlass
    from cudnn.conv.frost import utils as conv_utils

    read_scalar = conv_utils._read_host_fp32_scalar
    desc = conv_utils._HostScalarDescriptor

    # 1) Implicit beta=1.0 (uid=None) returns Float32(1.0) without inspecting pack.
    empty_pack = _make_native_pack((), {})
    implicit = read_scalar(empty_pack, desc("beta", None, None, 1.0))
    assert isinstance(implicit, cutlass.Float32) and float(implicit) == 1.0

    # 2) COMPILE_TIME_CONST ignores caller overrides (even invalid/different bindings).
    override_buf = ctypes.c_float(99.0)
    const_pack = _make_native_pack((7,), {0: (ctypes.addressof(override_buf), 2, 32, 4, 1, 0)})
    const_val = read_scalar(const_pack, desc("alpha", 7, cudnn.scalar_type.COMPILE_TIME_CONST, -0.75))
    assert isinstance(const_val, cutlass.Float32) and float(const_val) == -0.75

    # 3) RUNTIME_PARAM uses declared default only when slot is absent or unfilled.
    rt_spec = desc("alpha", 7, cudnn.scalar_type.RUNTIME_PARAM, 2.25)
    assert float(read_scalar(_make_native_pack((), {}), rt_spec)) == 2.25
    assert float(read_scalar(_make_native_pack((7,), {}), rt_spec)) == 2.25

    # Explicit binding overrides RUNTIME_PARAM (pageable kDLCPU=1 and pinned kDLCUDAHost=3).
    val_buf = ctypes.c_float(-3.5)
    for dev_type in (1, 3):
        pack = _make_native_pack((7,), {0: (ctypes.addressof(val_buf), 2, 32, 4, dev_type, 0)})
        got = read_scalar(pack, rt_spec)
        assert isinstance(got, cutlass.Float32) and float(got) == -3.5

    # Unknown device (-1) classifies raw pointer via pointer_device: host (-1) passes, device/managed (>=0) rejects.
    raw_pack = _make_native_pack((7,), {0: (ctypes.addressof(val_buf), 2, 32, -1, -1, -1)})
    monkeypatch.setattr(conv_utils, "pointer_device", lambda ptr: -1)
    assert float(read_scalar(raw_pack, rt_spec)) == -3.5
    monkeypatch.setattr(conv_utils, "pointer_device", lambda ptr: 0)
    with pytest.raises(ValueError, match="host memory"):
        read_scalar(raw_pack, rt_spec)
    monkeypatch.setattr(conv_utils, "pointer_device", lambda ptr: (_ for _ in ()).throw(RuntimeError("unclassifiable")))
    with pytest.raises(ValueError, match="could not be verified"):
        read_scalar(raw_pack, rt_spec)

    # 4) Explicit pass-by-value tensor requires a filled binding.
    exp_spec = desc("beta", 9, None, None)
    with pytest.raises(ValueError, match="missing host FP32 scalar"):
        read_scalar(_make_native_pack((9,), {}), exp_spec)
    with pytest.raises(ValueError, match="missing host FP32 scalar"):
        read_scalar(_make_native_pack((), {}), exp_spec)

    # 5) Invalid filled bindings are rejected with ValueError and never substitute defaults.
    for spec in (rt_spec, exp_spec):
        uid = spec.uid
        bad_cases = [
            ((0, 2, 32, 4, 1, 0), "non-null"),  # null pointer
            ((ctypes.addressof(val_buf), 2, 32, 0, 1, 0), "at least 4 bytes"),  # empty buffer (non-null slice)
            ((0, 2, 32, 0, 1, 0), "non-null"),  # empty buffer (null ptr)
            ((ctypes.addressof(val_buf), 2, 32, 2, 1, 0), "at least 4 bytes"),  # undersized (<4B)
            ((ctypes.addressof(val_buf), 2, 32, 4, 2, 0), "host memory"),  # kDLCUDA device tensor
            ((ctypes.addressof(val_buf), 2, 32, 4, 13, 0), "host memory"),  # kDLCUDAManaged
            ((ctypes.addressof(val_buf), 2, 16, 4, 1, 0), "FP32 dtype"),  # FP16 DLPack dtype
            ((ctypes.addressof(val_buf), 2, 64, 8, 1, 0), "FP32 dtype"),  # FP64 DLPack dtype
            ((ctypes.addressof(val_buf), 0, 32, 4, 1, 0), "FP32 dtype"),  # INT32 DLPack dtype
        ]
        for entry, match in bad_cases:
            bad_pack = _make_native_pack((uid,), {0: entry})
            with pytest.raises(ValueError, match=match):
                read_scalar(bad_pack, spec)


def test_host_scalar_binding_through_pygraph_mapping_and_ordered_normalization():
    import struct
    import torch

    # Graph with RUNTIME_PARAM alpha (default 1.5) and COMPILE_TIME_CONST beta (0.25).
    graph, refs = _build_scale_residual_graph(alpha_form="runtime_param", beta_form="compile_time_const")
    refs["beta"].pass_by_value = 0.25
    _infer(graph)

    analysis = fprop_engine.analyze_fprop(graph)
    plan = fprop_engine._Sm100FrostConvFpropPlan(
        lambda *a: None,
        (refs["x"], refs["w"], refs["y"]),
        0,
        ((0, 1, 1), (0, 1, 1), (1, 1, 1), (1, 1, 1)),
        alpha_scale=analysis.alpha_scale,
        beta_residual=analysis.beta_residual,
        context=graph.context,
    )

    x_ptr, w_ptr, y_ptr, c_ptr = 0x10000, 0x20000, 0x30000, 0x40000
    base_map = {refs["x"].uid: x_ptr, refs["w"].uid: w_ptr, refs["y"].uid: y_ptr, refs["residual"].uid: c_ptr}
    base_uids = [refs["x"].uid, refs["w"].uid, refs["y"].uid, refs["residual"].uid]
    base_bufs = [x_ptr, w_ptr, y_ptr, c_ptr]

    # Unlowered path (no schema default slot): unfilled RUNTIME_PARAM falls back to declared default.
    pack_unlowered = graph._normalize(base_map, None)
    assert not pack_unlowered.native.is_filled(pack_unlowered.index_of_uid[refs["alpha"].uid])
    alpha_val, beta_val = plan._resolve_scalars(pack_unlowered)
    assert float(alpha_val) == 1.5 and float(beta_val) == 0.25

    # Install a CPU-only OrderedBindingSchema carrying the graph-owned RUNTIME_PARAM default.
    order = graph._variant_pack_uids()
    graph._ordered_binding_uids = tuple(order)
    graph._ordered_binding_schema = cudnn._pybind_module._OrderedBindingSchema(
        order, graph._declared_layout(order), False, {refs["alpha"].uid: (2, 32, struct.pack("<f", 1.5))}
    )
    graph._unrecorded_scalar_uids = frozenset()

    # Mapping: omitted RUNTIME_PARAM reads graph-owned default; COMPILE_TIME_CONST reads 0.25.
    pack_default = graph._normalize(base_map, None)
    assert pack_default.native.is_filled(pack_default.index_of_uid[refs["alpha"].uid])
    alpha_val, beta_val = plan._resolve_scalars(pack_default)
    assert float(alpha_val) == 1.5 and float(beta_val) == 0.25

    # Mapping: override RUNTIME_PARAM, then restore default on subsequent call.
    alpha_override = torch.tensor([-2.5], dtype=torch.float32)
    pack_override = graph._normalize({**base_map, refs["alpha"].uid: alpha_override, refs["beta"].uid: torch.tensor([88.0], dtype=torch.float32)}, None)
    alpha_val, beta_val = plan._resolve_scalars(pack_override)
    assert float(alpha_val) == -2.5 and float(beta_val) == 0.25

    pack_restored = graph._normalize(base_map, None)
    alpha_val, beta_val = plan._resolve_scalars(pack_restored)
    assert float(alpha_val) == 1.5 and float(beta_val) == 0.25

    # Mapping: explicitly supplied empty CPU buffers reject instead of falling back to default.
    for empty_buf in (torch.empty(0, dtype=torch.float32), torch.ones(1, dtype=torch.float32)[:0]):
        pack_empty = graph._normalize({**base_map, refs["alpha"].uid: empty_buf}, None)
        with pytest.raises(ValueError, match="non-null|at least 4 bytes"):
            plan._resolve_scalars(pack_empty)

    # Ordered execution: omitted RUNTIME_PARAM default and explicit override both work.
    pack_ord_default = graph._normalize_ordered(base_bufs, base_uids, None)
    alpha_val, beta_val = plan._resolve_scalars(pack_ord_default)
    assert float(alpha_val) == 1.5 and float(beta_val) == 0.25

    alpha_ord = torch.tensor(0.125, dtype=torch.float32)
    pack_ord_override = graph._normalize_ordered([*base_bufs, alpha_ord], [*base_uids, refs["alpha"].uid], None)
    alpha_val, beta_val = plan._resolve_scalars(pack_ord_override)
    assert float(alpha_val) == 0.125 and float(beta_val) == 0.25


def _make_dense_validation_plan(monkeypatch, *, workspace_bytes: int = 0):
    from cudnn.frost import device as frost_device

    monkeypatch.setattr(fprop_engine, "current_device", lambda: 0)
    monkeypatch.setattr(frost_device, "current_device", lambda: 0)

    graph, refs = _build_scale_residual_graph(alpha_form="explicit", beta_form="explicit")
    _infer(graph)
    analysis = fprop_engine.analyze_fprop(graph)
    launches = []

    class _Recorder:
        def __init__(self, ws_bytes: int):
            self.workspace_bytes = ws_bytes

        def __call__(self, *args):
            launches.append(args)

    plan = fprop_engine._Sm100FrostConvFpropPlan(
        _Recorder(workspace_bytes),
        (refs["x"], refs["w"], refs["y"]),
        0,
        ((0, 1, 1), (0, 1, 1), (1, 1, 1), (1, 1, 1)),
        alpha_scale=analysis.alpha_scale,
        beta_residual=analysis.beta_residual,
        context=graph.context,
    )
    return plan, refs, launches


def _make_dense_validation_pack(
    plan,
    refs,
    *,
    alpha_buf,
    beta_buf,
    ptrs=(0x100000, 0x200000, 0x300000, 0x400000),
    devices=((2, 0),) * 4,
    observed_bytes=None,
    shapes=None,
    strides=None,
    dtypes=((4, 16),) * 4,  # kDLBfloat=4, 16 bits
    unfilled=(),
    overridden=(),
    workspace_ptr=0x500000,
    workspace_bytes=384,
    alpha_entry=None,
):
    import ctypes
    from cudnn.engines.base import VariantPack

    uids = tuple(t.uid for t in plan._tensors) + (refs["alpha"].uid, refs["beta"].uid)
    native = cudnn._pybind_module.VariantPackNative(len(uids))
    shapes = plan._shapes if shapes is None else shapes
    strides = plan._strides if strides is None else strides
    observed_bytes = plan._nbytes if observed_bytes is None else observed_bytes
    for i in range(4):
        if i in unfilled:
            continue
        code, bits = dtypes[i]
        dev_type, dev_id = devices[i]
        native.set_operand(i, ptrs[i], shapes[i], strides[i], code, bits, 1, observed_bytes[i], dev_type, dev_id)
    a_ptr, a_code, a_bits, a_bytes, a_dev_type, a_dev_id = (ctypes.addressof(alpha_buf), 2, 32, 4, 1, 0) if alpha_entry is None else alpha_entry
    native.set_operand(4, a_ptr, (1,), (1,), a_code, a_bits, 1, a_bytes, a_dev_type, a_dev_id)
    native.set_operand(5, ctypes.addressof(beta_buf), (1,), (1,), 2, 32, 1, 4, 1, 0)
    return VariantPack(uids, native, workspace_ptr=workspace_ptr, workspace_bytes=workspace_bytes, overridden=overridden)


def test_dense_plan_validates_device_overrides_and_operands_before_view_construction(monkeypatch):
    import ctypes
    from cudnn.engines.base import ExecutionContext

    plan, refs, launches = _make_dense_validation_plan(monkeypatch)
    alpha_buf, beta_buf = ctypes.c_float(1.5), ctypes.c_float(-0.5)
    ws_obj = type("Ws", (), {"__dlpack_device__": lambda self: (2, 0)})()
    ctx = ExecutionContext(stream=0, workspace=ws_obj)

    # Valid baseline succeeds through execute().
    valid_pack = _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf)
    plan.execute(None, valid_pack, ctx)
    assert len(launches) == 1
    flags_arg, alpha_arg, beta_arg, c_in_arg = launches.pop()[8:]
    assert flags_arg is None and float(alpha_arg) == 1.5 and float(beta_arg) == -0.5 and c_in_arg is not None

    # Launch device mismatch, execution context, and explicit shape/stride overrides reject first.
    monkeypatch.setattr(fprop_engine, "current_device", lambda: 1)
    with pytest.raises(ValueError, match="built for cuda:0"):
        plan.execute(None, valid_pack, ctx)
    assert not launches
    monkeypatch.setattr(fprop_engine, "current_device", lambda: 0)

    with pytest.raises(ValueError, match="takes no execution context"):
        plan.execute(None, valid_pack, ExecutionContext(stream=0, context=object()))
    assert not launches

    override_pack = _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, overridden=(0,))
    with pytest.raises(ValueError, match="overrides are not supported"):
        plan.execute(None, override_pack, ctx)
    assert not launches

    # Pre-view operand checks (missing, null, alignment, capacity, device) fire before pack.operands().
    from cudnn.engines.base import VariantPack

    with monkeypatch.context() as patch:
        patch.setattr(VariantPack, "operands", lambda self, _idx: pytest.fail("operands() must not run on invalid storage"))
        for role_idx in range(4):
            pre_view_cases = [
                (dict(unfilled=(role_idx,)), "missing device buffer"),
                (dict(ptrs=tuple(0 if i == role_idx else p for i, p in enumerate((0x100000, 0x200000, 0x300000, 0x400000)))), "non-null"),
                (dict(ptrs=tuple(p + 8 if i == role_idx else p for i, p in enumerate((0x100000, 0x200000, 0x300000, 0x400000)))), "16-byte aligned"),
                (dict(observed_bytes=tuple(b - 1 if i == role_idx else b for i, b in enumerate(plan._nbytes))), "bytes of device storage"),
                (dict(devices=tuple((1, 0) if i == role_idx else (2, 0) for i in range(4))), "must reside on cuda:0"),
                (dict(devices=tuple((2, 1) if i == role_idx else (2, 0) for i in range(4))), "must reside on cuda:0"),
            ]
            for kwargs, match in pre_view_cases:
                bad_pack = _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, **kwargs)
                with pytest.raises(ValueError, match=match):
                    plan.execute(None, bad_pack, ctx)
                assert not launches

    # Unknown device (-1) classifies raw device pointer via pointer_device.
    raw_pack = _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, devices=((-1, -1), (2, 0), (2, 0), (2, 0)))
    monkeypatch.setattr(fprop_engine, "pointer_device", lambda ptr: -1)
    with pytest.raises(ValueError, match="must reside on cuda:0"):
        plan.execute(None, raw_pack, ctx)
    assert not launches
    monkeypatch.setattr(fprop_engine, "pointer_device", lambda ptr: 0)
    plan.execute(None, raw_pack, ctx)
    assert len(launches) == 1
    launches.clear()

    # Normalized shape, stride, and dtype mismatches on residual C are rejected.
    bad_shape = (*plan._shapes[:3], (1, 64, 1, 7, 9))
    with pytest.raises(ValueError, match="C must have shape"):
        plan.execute(None, _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, shapes=bad_shape), ctx)
    bad_stride = (*plan._strides[:3], (1, 1, 1, 1, 1))
    with pytest.raises(ValueError, match="compact channels-last stride"):
        plan.execute(None, _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, strides=bad_stride), ctx)
    bad_dtype = ((4, 16), (4, 16), (4, 16), (2, 16))  # FP16 instead of BF16 for C
    with pytest.raises(ValueError, match="C must have dtype bfloat16"):
        plan.execute(None, _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, dtypes=bad_dtype), ctx)
    assert not launches


def test_dense_plan_overlap_workspace_and_scalar_validation(monkeypatch):
    import ctypes
    from cudnn.engines.base import ExecutionContext

    plan, refs, launches = _make_dense_validation_plan(monkeypatch, workspace_bytes=384)
    alpha_buf, beta_buf = ctypes.c_float(1.0), ctypes.c_float(2.0)
    ws_obj = type("Ws", (), {"__dlpack_device__": lambda self: (2, 0)})()
    ctx = ExecutionContext(stream=0, workspace=ws_obj)

    x_bytes, w_bytes, y_bytes, c_bytes = plan._nbytes
    # 1) Disjoint views of one contiguous allocation (adjacent intervals) are allowed.
    base = 0x1000000
    x_ptr = base
    w_ptr = x_ptr + x_bytes
    y_ptr = w_ptr + w_bytes
    c_ptr = y_ptr + y_bytes
    ws_ptr = ((c_ptr + c_bytes + 127) // 128) * 128
    pack = _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, y_ptr, c_ptr), workspace_ptr=ws_ptr)
    plan.execute(None, pack, ctx)
    assert len(launches) == 1 and launches.pop()[8] is not None

    # 2) Exact C == Y aliasing is allowed.
    plan.execute(
        None,
        _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, y_ptr, y_ptr), workspace_ptr=ws_ptr),
        ctx,
    )
    assert len(launches) == 1
    launches.clear()

    # 3) Read-only operands sharing storage (X == C, X == W) are allowed.
    plan.execute(
        None,
        _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, y_ptr, x_ptr), workspace_ptr=ws_ptr),
        ctx,
    )
    plan.execute(
        None,
        _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, x_ptr, y_ptr, c_ptr), workspace_ptr=ws_ptr),
        ctx,
    )
    assert len(launches) == 2
    launches.clear()

    # 4) C and Y partially overlapping is rejected in both directions.
    for bad_c in (y_ptr + 16, y_ptr - 16):
        with pytest.raises(ValueError, match="partially overlap residual C"):
            plan.execute(
                None,
                _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, y_ptr, bad_c), workspace_ptr=ws_ptr),
                ctx,
            )

    # 5) Y overlapping X or W (exact or partial) is rejected.
    with pytest.raises(ValueError, match="output Y must not overlap image"):
        plan.execute(
            None,
            _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, x_ptr, c_ptr), workspace_ptr=ws_ptr),
            ctx,
        )
    with pytest.raises(ValueError, match="output Y must not overlap weight"):
        plan.execute(
            None,
            _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, w_ptr + 16, c_ptr), workspace_ptr=ws_ptr),
            ctx,
        )

    # 6) Used workspace overlapping any device operand (including C) is rejected.
    for role, op_ptr in zip(plan._roles, (x_ptr, w_ptr, y_ptr, c_ptr)):
        aligned_overlap = ((op_ptr + 127) // 128) * 128
        with pytest.raises(ValueError, match=f"workspace must not overlap {role}"):
            plan.execute(
                None,
                _make_dense_validation_pack(
                    plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, y_ptr, c_ptr), workspace_ptr=aligned_overlap
                ),
                ctx,
            )

    # 7) Workspace placement, capacity, and alignment checks.
    cpu_ws = type("Ws", (), {"__dlpack_device__": lambda self: (1, 0)})()
    with pytest.raises(ValueError, match="workspace must be on CUDA device"):
        plan.execute(None, pack, ExecutionContext(stream=0, workspace=cpu_ws))
    with pytest.raises(ValueError, match="384-byte workspace"):
        plan.execute(
            None,
            _make_dense_validation_pack(
                plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, y_ptr, c_ptr), workspace_ptr=ws_ptr, workspace_bytes=128
            ),
            ctx,
        )
    with pytest.raises(ValueError, match="128-byte aligned"):
        plan.execute(
            None,
            _make_dense_validation_pack(plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(x_ptr, w_ptr, y_ptr, c_ptr), workspace_ptr=ws_ptr + 16),
            ctx,
        )

    # 8) Invalid host scalar rejects before any launch even when workspace/scan is active.
    bad_scalar_pack = _make_dense_validation_pack(
        plan,
        refs,
        alpha_buf=alpha_buf,
        beta_buf=beta_buf,
        ptrs=(x_ptr, w_ptr, y_ptr, c_ptr),
        workspace_ptr=ws_ptr,
        alpha_entry=(ctypes.addressof(alpha_buf), 2, 32, 4, 2, 0),  # CUDA device scalar
    )
    with pytest.raises(ValueError, match="host memory"):
        plan.execute(None, bad_scalar_pack, ctx)
    assert not launches


@requires_dense_cutedsl
@pytest.mark.parametrize("has_alpha", [False, True])
@pytest.mark.parametrize("residual_mode", [None, "direct", "mul"])
@pytest.mark.parametrize("padded_scan", [False, True])
@pytest.mark.parametrize("stream_handle", [0, 0x1234])
def test_dense_plan_launch_abi_matches_compile_factory_across_all_variants(monkeypatch, has_alpha, residual_mode, padded_scan, stream_handle):
    import ctypes
    import cutlass
    from cudnn.conv.frost.templates import sm100_conv_fprop
    from cudnn.engines.base import ExecutionContext, VariantPack
    from cudnn.frost import device as frost_device

    compiled_calls = []
    launched_calls = []
    monkeypatch.setattr(fprop_engine, "current_device", lambda: 0)
    monkeypatch.setattr(frost_device, "current_device", lambda: 0)
    monkeypatch.setattr(sm100_conv_fprop, "build_target", lambda: (0, "sm_100a"))
    monkeypatch.setattr(sm100_conv_fprop, "device_context", lambda device: nullcontext())
    monkeypatch.setattr(sm100_conv_fprop.utils, "HardwareInfo", lambda: type("HardwareInfo", (), {"get_max_active_clusters": lambda self, size: 64})())
    monkeypatch.setattr(cutlass.memory, "get_smem_capacity_in_bytes", lambda *args, **kwargs: 232448)

    def compile_spy(*args, **kwargs):
        compiled_calls.append(args)
        return lambda *launch_args: launched_calls.append(launch_args)

    monkeypatch.setattr(sm100_conv_fprop.cute, "compile", compile_spy)
    sm100_conv_fprop._compile_cached.cache_clear()
    try:
        if padded_scan:
            x_shape, w_shape, y_shape = (1, 96, 1, 7, 9), (96, 96, 3, 3, 3), (1, 96, 1, 7, 9)
            pre_pad, post_pad = (2, 1, 1), (0, 1, 1)
        else:
            x_shape, w_shape, y_shape = _X_SHAPE, _W_SHAPE, _Y_SHAPE
            pre_pad, post_pad = (0, 1, 1), (0, 1, 1)

        graph, refs = _build_scale_residual_graph(
            alpha_op="mul" if has_alpha else None,
            residual_op=residual_mode,
            alpha_form="explicit",
            beta_form="explicit",
            x_shape=x_shape,
            w_shape=w_shape,
            y_shape=y_shape,
            pre_padding=pre_pad,
            post_padding=post_pad,
        )
        _infer(graph)
        plan = FrostConvFpropEngine().build_plan(graph, PlanConfig(0))
        assert len(compiled_calls) == 1
        assert plan.get_workspace_size() == (384 if padded_scan else 0)

        has_beta = residual_mode is not None
        alpha_buf, beta_buf = ctypes.c_float(2.25), ctypes.c_float(-0.75)
        uids = list(t.uid for t in plan._tensors)
        if has_alpha:
            uids.append(refs["alpha"].uid)
        if residual_mode == "mul":
            uids.append(refs["beta"].uid)

        native = cudnn._pybind_module.VariantPackNative(len(uids))
        ptrs = (0x100000, 0x200000, 0x300000, 0x400000)
        for i in range(len(plan._tensors)):
            native.set_operand(i, ptrs[i], plan._shapes[i], plan._strides[i], 4, 16, 1, plan._nbytes[i], 2, 0)
        slot = len(plan._tensors)
        if has_alpha:
            native.set_operand(slot, ctypes.addressof(alpha_buf), (1,), (1,), 2, 32, 1, 4, 1, 0)
            slot += 1
        if residual_mode == "mul":
            native.set_operand(slot, ctypes.addressof(beta_buf), (1,), (1,), 2, 32, 1, 4, 1, 0)

        ws_ptr = 0x500000 if padded_scan else 0
        ws_bytes = 384 if padded_scan else 0
        ws_obj = type("Ws", (), {"__dlpack_device__": lambda self: (2, 0)})() if padded_scan else None
        pack = VariantPack(tuple(uids), native, workspace_ptr=ws_ptr, workspace_bytes=ws_bytes)
        plan.execute(graph, pack, ExecutionContext(stream=stream_handle, workspace=ws_obj))

        assert len(launched_calls) == 1
        launch_args = launched_calls[0]
        # Leading 8 runtime args: (image, weight, output, stream, upper_pad, lower_pad, stride, dilation).
        # Compile-side has 3 extra constexpr prefix args (kernel, max_active_clusters, epilogue_op) -> 11 leading args.
        compile_trailing = compiled_calls[0][11:]
        launch_trailing = launch_args[8:]
        assert len(launch_trailing) == len(compile_trailing)
        assert int(launch_args[3]) == stream_handle

        if has_beta:
            assert len(launch_trailing) == 4
            flags_arg, alpha_arg, beta_arg, c_in_arg = launch_trailing
            assert (flags_arg is not None) is padded_scan
            if has_alpha:
                assert isinstance(alpha_arg, cutlass.Float32) and float(alpha_arg) == 2.25
            else:
                assert alpha_arg is None
            expected_beta = 1.0 if residual_mode == "direct" else -0.75
            assert isinstance(beta_arg, cutlass.Float32) and float(beta_arg) == expected_beta
            # Zero-copy NDHWC permutation matching output view.
            expected_ndhwc = (y_shape[0], y_shape[2], y_shape[3], y_shape[4], y_shape[1])
            assert tuple(c_in_arg.shape) == expected_ndhwc == tuple(launch_args[2].shape)
            assert int(c_in_arg.data_ptr()) == ptrs[3]
        elif has_alpha:
            assert len(launch_trailing) == 2
            flags_arg, alpha_arg = launch_trailing
            assert (flags_arg is not None) is padded_scan
            assert isinstance(alpha_arg, cutlass.Float32) and float(alpha_arg) == 2.25
        elif padded_scan:
            assert len(launch_trailing) == 1 and launch_trailing[0] is not None
        else:
            assert launch_trailing == ()
    finally:
        sm100_conv_fprop._compile_cached.cache_clear()


@pytest.mark.parametrize("with_scale_residual", [False, True], ids=["plain", "scale-residual"])
def test_dense_declines_override_enabled_graphs_at_support_and_build(monkeypatch, with_scale_residual):
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=True,
    )
    x = graph.tensor(dim=_X_SHAPE, stride=_channels_last_3d_stride(_X_SHAPE), data_type=cudnn.data_type.BFLOAT16, name="X")
    w = graph.tensor(dim=_W_SHAPE, stride=_channels_last_3d_stride(_W_SHAPE), data_type=cudnn.data_type.BFLOAT16, name="W")
    current = graph.conv_fprop(x, w, pre_padding=(0, 1, 1), post_padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1), name="conv")
    if with_scale_residual:
        alpha = _make_scalar(graph, "runtime_param")
        beta = _make_scalar(graph, "runtime_param")
        c = graph.tensor(dim=_Y_SHAPE, stride=_channels_last_3d_stride(_Y_SHAPE), data_type=cudnn.data_type.BFLOAT16, name="C")
        current = graph.add(graph.mul(current, alpha), graph.mul(c, beta))
    _finalize_output(current, shape=_Y_SHAPE, dtype=cudnn.data_type.BFLOAT16)
    _infer(graph)

    engine = FrostConvFpropEngine()
    with pytest.raises(NotImplementedError, match="override"):
        engine.check_support(graph)
    with pytest.raises(NotImplementedError, match="override"):
        engine.build_plan(graph, PlanConfig(0))


@pytest.mark.parametrize("with_scale_residual", [False, True], ids=["plain", "scale-residual"])
def test_dense_enforces_im2col_filter_offset_limit(with_scale_residual):
    # X=(1,64,1,5,37), W=(64,64,1,1,33), pad=(0,0,16)/(0,0,16): filter-window corners are (-16, -16)
    # (legal for _check_3d_conv_geometry), but final tap offset (33 - 1) * 1 = 32 exceeds 5-bit im2col limit 31.
    alpha_op = "mul" if with_scale_residual else None
    residual_op = "mul" if with_scale_residual else None
    bad_graph, _ = _build_scale_residual_graph(
        alpha_op=alpha_op,
        residual_op=residual_op,
        x_shape=(1, 64, 1, 5, 37),
        w_shape=(64, 64, 1, 1, 33),
        y_shape=(1, 64, 1, 5, 37),
        pre_padding=(0, 0, 16),
        post_padding=(0, 0, 16),
    )
    _infer(bad_graph)
    with pytest.raises(NotImplementedError, match="dilated filter offsets"):
        FrostConvFpropEngine().check_support(bad_graph)

    # Dilated filter tap exceeding 31 also declines: (17 - 1) * 2 = 32.
    dil_graph, _, _, acc, out_dtype, y_shape = _dense_graph(
        x_shape=(1, 64, 1, 5, 37),
        w_shape=(64, 64, 1, 1, 17),
        y_shape=(1, 64, 1, 5, 37),
        pre_padding=(0, 0, 16),
        post_padding=(0, 0, 16),
        dilation=(1, 1, 2),
    )
    _finalize_output(acc, shape=y_shape, dtype=out_dtype)
    _infer(dil_graph)
    with pytest.raises(NotImplementedError, match="dilated filter offsets"):
        FrostConvFpropEngine().check_support(dil_graph)

    # Exact 5-bit boundary (32 - 1) * 1 = 31 with legal corners (-16, -16) is admitted.
    ok_graph, _ = _build_scale_residual_graph(
        alpha_op=alpha_op,
        residual_op=residual_op,
        x_shape=(1, 64, 1, 5, 37),
        w_shape=(64, 64, 1, 1, 32),
        y_shape=(1, 64, 1, 5, 37),
        pre_padding=(0, 0, 16),
        post_padding=(0, 0, 15),
    )
    _infer(ok_graph)
    FrostConvFpropEngine().check_support(ok_graph)


def test_torch_dtype_declaration_matches_raw_pointer_bindings(monkeypatch):
    import ctypes
    import torch
    from cudnn.conv.frost.fprop_engine import _Sm100FrostConvFpropPlan
    from cudnn.conv.frost.graph_analyzer import analyze_fprop
    from cudnn.engines.base import ExecutionContext

    graph, refs = _build_scale_residual_graph(alpha_form="explicit", beta_form="explicit")
    refs["residual"].set_data_type(torch.bfloat16)
    _infer(graph)
    FrostConvFpropEngine().check_support(graph)

    analysis = analyze_fprop(graph)
    launches = []
    plan = _Sm100FrostConvFpropPlan(
        compiled=lambda *args: launches.append(args),
        tensors=(analysis.image, analysis.weight, analysis.output),
        device=0,
        conv_params=((0, 1, 1), (0, 1, 1), (1, 1, 1), (1, 1, 1)),
        alpha_scale=analysis.alpha_scale,
        beta_residual=analysis.beta_residual,
        context=analysis.context,
    )
    monkeypatch.setattr(fprop_engine, "current_device", lambda: 0)
    monkeypatch.setattr(fprop_engine, "pointer_device", lambda ptr: 0)
    monkeypatch.setattr(cudnn.frost.device, "current_device", lambda: 0)

    alpha_cpu = torch.tensor([1.25], dtype=torch.float32)
    beta_cpu = torch.tensor([-0.5], dtype=torch.float32)
    x_ptr, w_ptr, y_ptr, c_ptr = 0x1000000, 0x2000000, 0x3000000, 0x4000000
    uid_map = {
        refs["x"].uid: x_ptr,
        refs["w"].uid: w_ptr,
        refs["y"].uid: y_ptr,
        refs["residual"].uid: c_ptr,
        refs["alpha"].uid: alpha_cpu,
        refs["beta"].uid: beta_cpu,
    }
    ctx = ExecutionContext(stream=0)

    # Mapping normalization with raw integer device address for torch-dtype-declared residual C.
    pack_map = graph._normalize(uid_map, None)
    assert pack_map is not None
    c_op = pack_map.operand(pack_map.index_of(refs["residual"].uid))
    assert c_op.dtype == "bfloat16"
    plan.execute(None, pack_map, ctx)
    _, alpha_v, beta_v, c_view = launches.pop()[8:]
    assert c_view.dtype == "bfloat16" and float(alpha_v) == 1.25 and float(beta_v) == -0.5

    # Ordered normalization with raw integer device address for torch-dtype-declared residual C.
    uids = [refs["x"].uid, refs["w"].uid, refs["y"].uid, refs["residual"].uid, refs["alpha"].uid, refs["beta"].uid]
    bufs = [x_ptr, w_ptr, y_ptr, c_ptr, alpha_cpu, beta_cpu]
    pack_ord = graph._normalize_ordered(bufs, uids, None)
    plan.execute(None, pack_ord, ctx)
    _, alpha_ord, beta_ord, c_view_ord = launches.pop()[8:]
    assert c_view_ord.dtype == "bfloat16" and float(alpha_ord) == 1.25 and float(beta_ord) == -0.5
    assert ctypes.c_float(float(beta_ord)).value == -0.5


def test_dense_plan_prepares_slot_indices_per_uid_order_and_reuses_checked_pointers(monkeypatch):
    import ctypes
    from cudnn.engines.base import ExecutionContext, VariantPack

    plan, refs, launches = _make_dense_validation_plan(monkeypatch, workspace_bytes=384)
    alpha_buf, beta_buf = ctypes.c_float(1.5), ctypes.c_float(-0.25)
    ws_obj = type("Ws", (), {"__dlpack_device__": lambda self: (2, 0)})()
    ctx = ExecutionContext(stream=0, workspace=ws_obj)

    # Two fresh packs with the same UID ordering prepare slot indices once without building VariantPack._index_of.
    pack1 = _make_dense_validation_pack(
        plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(0x1000000, 0x2000000, 0x3000000, 0x4000000), workspace_ptr=0x5000000
    )
    pack2 = _make_dense_validation_pack(
        plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(0x1100000, 0x2100000, 0x3100000, 0x4100000), workspace_ptr=0x5100000
    )
    plan.execute(None, pack1, ctx)
    first_prepared = plan._prepared_slots
    assert pack1._index_of is None
    assert first_prepared is not None

    plan.execute(None, pack2, ctx)
    assert pack2._index_of is None
    assert plan._prepared_slots is first_prepared

    # A pack with a different UID ordering refreshes prepared slot indices cleanly.
    rev_uids = tuple(reversed(pack1.uids))
    rev_native = cudnn._pybind_module.VariantPackNative(len(rev_uids))
    alpha_buf2, beta_buf2 = ctypes.c_float(3.25), ctypes.c_float(0.75)
    rev_native.set_operand(0, ctypes.addressof(beta_buf2), (1,), (1,), 2, 32, 1, 4, 1, 0)
    rev_native.set_operand(1, ctypes.addressof(alpha_buf2), (1,), (1,), 2, 32, 1, 4, 1, 0)
    rev_ptrs = (0x4200000, 0x3200000, 0x2200000, 0x1200000)  # C, Y, W, X in reversed order
    for rev_i, orig_i in enumerate((3, 2, 1, 0)):
        rev_native.set_operand(2 + rev_i, rev_ptrs[rev_i], plan._shapes[orig_i], plan._strides[orig_i], 4, 16, 1, plan._nbytes[orig_i], 2, 0)
    rev_pack = VariantPack(rev_uids, rev_native, workspace_ptr=0x5200000, workspace_bytes=384)
    plan.execute(None, rev_pack, ctx)
    _, alpha_v, beta_v, _ = launches.pop()[8:]
    assert rev_pack._index_of is None
    assert plan._prepared_slots is not first_prepared
    assert float(alpha_v) == 3.25 and float(beta_v) == 0.75

    # Overlap and workspace checks reuse native.pointer() from the first loop instead of re-fetching operand.data_ptr().
    orig_operands = VariantPack.operands

    class _NoDataPtrView:
        def __init__(self, inner):
            self.shape = inner.shape
            self.dtype = inner.dtype
            self._inner = inner

        def stride(self):
            return self._inner.stride()

        def permute(self, *axes):
            return self._inner.permute(*axes)

        def data_ptr(self):
            raise AssertionError("operand.data_ptr() must not be re-fetched when native is present")

    monkeypatch.setattr(VariantPack, "operands", lambda self, idx: [_NoDataPtrView(op) for op in orig_operands(self, idx)])
    pack3 = _make_dense_validation_pack(
        plan, refs, alpha_buf=alpha_buf, beta_buf=beta_buf, ptrs=(0x1000000, 0x2000000, 0x3000000, 0x4000000), workspace_ptr=0x5000000
    )
    plan.execute(None, pack3, ctx)
