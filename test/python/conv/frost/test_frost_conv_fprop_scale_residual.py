# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end graph API coverage for FROST dense forward convolution scaling and residual fusion."""

from __future__ import annotations

import cudnn
import pytest
import torch

from utils import FE_DTYPES, _active_sm, make_input, requires_dense_cutedsl, requires_frost_conv_sm, select_and_build_frost_plan

pytestmark = [requires_frost_conv_sm, requires_dense_cutedsl]

_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2)


@pytest.fixture(autouse=True)
def _enable_frost(monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")


def _compact(tensor: torch.Tensor) -> torch.Tensor:
    out = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device, memory_format=torch.channels_last_3d)
    return out.copy_(tensor)


def _reference_fp64(
    image: torch.Tensor,
    weight: torch.Tensor,
    *,
    pre_padding=(0, 1, 1),
    post_padding=(0, 1, 1),
    stride=(1, 1, 1),
    dilation=(1, 1, 1),
    alpha: float | None = None,
    beta: float | None = None,
    residual: torch.Tensor | None = None,
    epilogue: str = "identity",
    epilogue_kwargs: dict | None = None,
) -> torch.Tensor:
    """Independent FP64 reference matching conv -> [alpha*] -> [+ [beta*] C] -> [unary]."""
    pad_3d = (pre_padding[2], post_padding[2], pre_padding[1], post_padding[1], pre_padding[0], post_padding[0])
    padded = torch.nn.functional.pad(image.double(), pad_3d)
    # Use IEEE FP64 conv3d on CPU to avoid any TF32 or backend coupling.
    acc = torch.nn.functional.conv3d(padded.cpu(), weight.double().cpu(), stride=stride, dilation=dilation)
    if alpha is not None:
        acc = acc * float(alpha)
    if residual is not None:
        b = 1.0 if beta is None else float(beta)
        acc = acc + b * residual.double().cpu()
    kw = epilogue_kwargs or {}
    if epilogue == "relu":
        neg = kw.get("negative_slope")
        lo = kw.get("lower_clip")
        hi = kw.get("upper_clip")
        if neg is None:
            acc = acc.clamp_min(0.0 if lo is None else float(lo))
        else:
            acc = torch.where(acc >= 0.0, acc, acc * float(neg))
            if lo is not None:
                acc = acc.clamp_min(float(lo))
        if hi is not None:
            acc = acc.clamp_max(float(hi))
    elif epilogue == "swish":
        swish_beta = float(kw.get("swish_beta", 1.0))
        acc = acc * torch.sigmoid(acc * swish_beta)
    return acc.to(image.device)


def _assert_close_to_ref(actual: torch.Tensor, expected_fp64: torch.Tensor, *, input_dtype: torch.dtype, nonexact: bool = False) -> None:
    expected = expected_fp64.to(actual.dtype).float()
    got = actual.float()
    if actual.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        # FP8 spacing scales with magnitude; allow one ULP/step tolerance.
        eps = float(torch.finfo(actual.dtype).eps)
        scale = max(float(expected.abs().max().item()) if expected.numel() else 1.0, 1.0)
        tol = (2.0 if nonexact else 1.5) * eps * scale
        torch.testing.assert_close(got, expected, atol=tol, rtol=2.0 * eps)
    elif input_dtype == torch.float32 and nonexact:
        # Blackwell runs FP32 MMA as TF32 (10-bit mantissa).
        scale = max(float(expected.abs().max().item()) if expected.numel() else 1.0, 1.0)
        torch.testing.assert_close(got, expected, atol=2e-2 * scale, rtol=2e-2)
    else:
        eps = float(torch.finfo(actual.dtype).eps)
        mult = 4.0 if nonexact else 2.0
        scale = max(float(expected.abs().max().item()) if expected.numel() else 1.0, 1.0)
        torch.testing.assert_close(got, expected, atol=mult * eps * scale, rtol=mult * eps)


def _make_graph(
    image: torch.Tensor,
    weight: torch.Tensor,
    output_shape: tuple[int, ...],
    output_dtype: torch.dtype,
    *,
    pre_padding=(0, 1, 1),
    post_padding=(0, 1, 1),
    stride=(1, 1, 1),
    dilation=(1, 1, 1),
    alpha_op: str | None = "mul",
    residual_op: str | None = "mul",
    alpha_form: str = "runtime_param",
    beta_form: str = "runtime_param",
    alpha_default: float = 1.0,
    beta_default: float = 1.0,
    reverse: bool = False,
    epilogue: str | None = None,
    epilogue_kwargs: dict | None = None,
    handle=None,
):
    fe_io = FE_DTYPES[image.dtype]
    fe_out = FE_DTYPES[output_dtype]
    kwargs = dict(io_data_type=fe_io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    if handle is not None:
        kwargs["handle"] = handle
    graph = cudnn.pygraph(**kwargs)
    x = graph.tensor_like(image, name="X")
    w = graph.tensor_like(weight, name="W")
    acc = graph.conv_fprop(x, w, pre_padding=pre_padding, post_padding=post_padding, stride=stride, dilation=dilation, name="conv")

    def make_scalar(form: str, default: float, name: str):
        if form == "explicit":
            return graph.tensor(dim=(1, 1, 1, 1, 1), stride=(1, 1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True, name=name)
        kind = cudnn.scalar_type.RUNTIME_PARAM if form == "runtime_param" else cudnn.scalar_type.COMPILE_TIME_CONST
        return graph.tensor_scalar(float(default), kind, name=name).set_data_type(cudnn.data_type.FLOAT)

    def binary(mode: str, left, right):
        return getattr(graph, mode)(right, left) if reverse else getattr(graph, mode)(left, right)

    alpha = beta = c = None
    current = acc
    if alpha_op is not None:
        alpha = make_scalar(alpha_form, alpha_default, "alpha")
        current = binary(alpha_op, acc, alpha)
    if residual_op is not None:
        c_dummy = torch.empty(output_shape, dtype=output_dtype, device=image.device, memory_format=torch.channels_last_3d)
        c = graph.tensor_like(c_dummy, name="C")
        source = c
        if residual_op != "direct":
            beta = make_scalar(beta_form, beta_default, "beta")
            source = binary(residual_op, c, beta)
        current = binary("add", current, source)
    if epilogue is not None:
        current = getattr(graph, epilogue)(current, **(epilogue_kwargs or {}))
    y_dummy = torch.empty(output_shape, dtype=output_dtype, device=image.device, memory_format=torch.channels_last_3d)
    y = current.set_output(True).set_data_type(fe_out).set_dim(y_dummy.shape).set_stride(y_dummy.stride())
    return graph, dict(x=x, w=w, c=c, y=y, alpha=alpha, beta=beta)


# ---------------------------------------------------------------------------
# B. Numerical correctness
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda dt: str(dt).removeprefix("torch."))
@pytest.mark.parametrize("in_place", [False, True], ids=["separate", "in-place"])
def test_dense_scale_residual_dtypes_and_aliasing(dtype: torch.dtype, in_place: bool):
    channels = 128 if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 64
    k = 80 if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 72
    image = make_input((2, channels, 3, 5, 7), dtype, seed=1001)
    weight = make_input((k, channels, 3, 3, 3), dtype, seed=1002)
    out_shape = (2, k, 3, 5, 7)
    source = make_input(out_shape, dtype, seed=1003)

    graph, t = _make_graph(image, weight, out_shape, dtype, pre_padding=(1, 1, 1), post_padding=(1, 1, 1), epilogue="relu")
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    for alpha_v, beta_v in ((1.5, -0.5), (-0.5, 0.25), (0.0, 1.0)):
        if in_place:
            y = _compact(source)
            c_buf = y
        else:
            c_buf = source
            y = torch.full(out_shape, float("nan"), dtype=dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        a_cpu = torch.tensor([alpha_v], dtype=torch.float32)
        b_cpu = torch.tensor([beta_v], dtype=torch.float32)
        graph.execute({t["x"]: image, t["w"]: weight, t["c"]: c_buf, t["alpha"]: a_cpu, t["beta"]: b_cpu, t["y"]: y}, workspace)
        torch.cuda.synchronize()
        ref = _reference_fp64(image, weight, pre_padding=(1, 1, 1), post_padding=(1, 1, 1), alpha=alpha_v, beta=beta_v, residual=source, epilogue="relu")
        _assert_close_to_ref(y, ref, input_dtype=dtype)


@pytest.mark.L0
@pytest.mark.parametrize(
    "in_dtype,out_dtype",
    [(torch.bfloat16, torch.float32), (torch.float8_e4m3fn, torch.bfloat16)],
    ids=["bf16-to-fp32", "fp8e4m3-to-bf16"],
)
def test_dense_scale_residual_mixed_dtypes_and_parameterized_epilogue(in_dtype: torch.dtype, out_dtype: torch.dtype):
    channels = 128 if in_dtype == torch.float8_e4m3fn else 64
    k = 72
    image = make_input((2, channels, 2, 7, 9), in_dtype, seed=1101)
    weight = make_input((k, channels, 1, 3, 3), in_dtype, seed=1102)
    out_shape = (2, k, 2, 7, 9)
    source = make_input(out_shape, out_dtype, seed=1103)
    y = torch.full(out_shape, float("nan"), dtype=out_dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)

    epi_kwargs = {"negative_slope": 0.25, "lower_clip": -0.5, "upper_clip": 2.0}
    graph, t = _make_graph(image, weight, out_shape, out_dtype, epilogue="relu", epilogue_kwargs=epi_kwargs)
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    a_cpu = torch.tensor([0.3], dtype=torch.float32)
    b_cpu = torch.tensor([-0.7], dtype=torch.float32)
    graph.execute({t["x"]: image, t["w"]: weight, t["c"]: source, t["alpha"]: a_cpu, t["beta"]: b_cpu, t["y"]: y}, workspace)
    torch.cuda.synchronize()
    ref = _reference_fp64(image, weight, alpha=0.3, beta=-0.7, residual=source, epilogue="relu", epilogue_kwargs=epi_kwargs)
    _assert_close_to_ref(y, ref, input_dtype=in_dtype, nonexact=True)


@pytest.mark.L0
def test_dense_non_power_of_two_and_cancellation_sensitive_inputs():
    """Verify FP32 precision with non-power-of-two coefficients and cancelling residual."""
    image = _compact(torch.randn((2, 64, 3, 9, 11), device="cuda", dtype=torch.bfloat16, generator=torch.Generator("cuda").manual_seed(1201)) * 0.5)
    weight = _compact(torch.randn((80, 64, 1, 3, 3), device="cuda", dtype=torch.bfloat16, generator=torch.Generator("cuda").manual_seed(1202)) * 0.25)
    out_shape = (2, 80, 3, 9, 11)
    # Construct C near -alpha/beta * conv(X, W) to amplify cancellation errors if narrowed early.
    conv_ref = _reference_fp64(image, weight)
    alpha_v, beta_v = 0.3, -0.7
    source = _compact((-(alpha_v / beta_v) * conv_ref + 0.05).to(torch.bfloat16))
    y = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)

    graph, t = _make_graph(image, weight, out_shape, torch.bfloat16, epilogue="swish", epilogue_kwargs={"swish_beta": 1.5})
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    graph.execute(
        {
            t["x"]: image,
            t["w"]: weight,
            t["c"]: source,
            t["alpha"]: torch.tensor([alpha_v], dtype=torch.float32),
            t["beta"]: torch.tensor([beta_v], dtype=torch.float32),
            t["y"]: y,
        },
        workspace,
    )
    torch.cuda.synchronize()
    ref = _reference_fp64(image, weight, alpha=alpha_v, beta=beta_v, residual=source, epilogue="swish", epilogue_kwargs={"swish_beta": 1.5})
    _assert_close_to_ref(y, ref, input_dtype=torch.bfloat16, nonexact=True)


@pytest.mark.L0
def test_dense_zero_beta_and_omitted_residual_semantics():
    """Explicit beta=0 multiplies C (0*NaN=NaN, 0*Inf=NaN); omitting C never reads Y."""
    image = make_input((2, 64, 2, 5, 7), torch.bfloat16, seed=1301)
    weight = make_input((72, 64, 1, 3, 3), torch.bfloat16, seed=1302)
    out_shape = (2, 72, 2, 5, 7)

    # 1) Explicit beta=0 with finite, NaN, and Inf residuals.
    graph_beta, tb = _make_graph(image, weight, out_shape, torch.bfloat16, alpha_op="mul", residual_op="mul")
    select_and_build_frost_plan(graph_beta, "frost_conv_fprop")
    ws_b = torch.empty(max(graph_beta.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    a_cpu = torch.tensor([1.5], dtype=torch.float32)
    zero_cpu = torch.tensor([0.0], dtype=torch.float32)

    finite_c = make_input(out_shape, torch.bfloat16, seed=1303)
    y_finite = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
    graph_beta.execute({tb["x"]: image, tb["w"]: weight, tb["c"]: finite_c, tb["alpha"]: a_cpu, tb["beta"]: zero_cpu, tb["y"]: y_finite}, ws_b)
    torch.cuda.synchronize()
    ref_no_c = _reference_fp64(image, weight, alpha=1.5)
    _assert_close_to_ref(y_finite, ref_no_c, input_dtype=torch.bfloat16)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_c = _compact(finite_c)
        bad_c[0, 3, 1, 2, 4] = bad_val
        y_bad = torch.zeros(out_shape, dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        graph_beta.execute({tb["x"]: image, tb["w"]: weight, tb["c"]: bad_c, tb["alpha"]: a_cpu, tb["beta"]: zero_cpu, tb["y"]: y_bad}, ws_b)
        torch.cuda.synchronize()
        assert torch.isnan(y_bad[0, 3, 1, 2, 4].float()).item()
        mask = torch.ones_like(y_bad, dtype=torch.bool)
        mask[0, 3, 1, 2, 4] = False
        assert torch.equal(y_bad[mask], y_finite[mask])

    # 2) Omitting residual entirely leaves output independent of Y's prior NaN contents.
    graph_no_c, tn = _make_graph(image, weight, out_shape, torch.bfloat16, alpha_op="mul", residual_op=None)
    select_and_build_frost_plan(graph_no_c, "frost_conv_fprop")
    ws_n = torch.empty(max(graph_no_c.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    y_no_c = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
    graph_no_c.execute({tn["x"]: image, tn["w"]: weight, tn["alpha"]: a_cpu, tn["y"]: y_no_c}, ws_n)
    torch.cuda.synchronize()
    assert torch.isfinite(y_no_c.float()).all()
    assert torch.equal(y_no_c, y_finite)


@pytest.mark.L0
@pytest.mark.skipif(_active_sm() != 100, reason="BF16 C96 causal convolution is qualified only on SM100")
@pytest.mark.parametrize(
    "depth,k",
    [(1, 96), (5, 96), (3, 192)],
    ids=["c96-k96-single-frame-scan", "c96-k96-multi-frame-4out", "c96-k192-partial-channel"],
)
@pytest.mark.parametrize("in_place", [False, True], ids=["separate", "in-place"])
def test_c96_schedules_with_alpha_and_beta(depth: int, k: int, in_place: bool):
    ncdhw = (2, 96, depth, 7, 9)
    out_shape = (2, k, depth, 7, 9)
    image = make_input(ncdhw, torch.bfloat16, seed=1401 + depth + k)
    weight = make_input((k, 96, 3, 3, 3), torch.bfloat16, seed=1402 + depth + k)
    source = make_input(out_shape, torch.bfloat16, seed=1403 + depth + k)

    graph, t = _make_graph(image, weight, out_shape, torch.bfloat16, pre_padding=(2, 1, 1), post_padding=(0, 1, 1))
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    if in_place:
        y = _compact(source)
        c_buf = y
    else:
        c_buf = source
        y = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)

    graph.execute(
        {
            t["x"]: image,
            t["w"]: weight,
            t["c"]: c_buf,
            t["alpha"]: torch.tensor([1.5], dtype=torch.float32),
            t["beta"]: torch.tensor([-0.5], dtype=torch.float32),
            t["y"]: y,
        },
        workspace,
    )
    torch.cuda.synchronize()
    ref = _reference_fp64(image, weight, pre_padding=(2, 1, 1), post_padding=(0, 1, 1), alpha=1.5, beta=-0.5, residual=source)
    _assert_close_to_ref(y, ref, input_dtype=torch.bfloat16)


@pytest.mark.L1
@pytest.mark.parametrize(
    "alpha_op,residual_op,reverse,epilogue",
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
def test_dense_all_six_expressions_and_operand_orders(alpha_op, residual_op, reverse, epilogue):
    image = make_input((2, 64, 2, 7, 9), torch.bfloat16, seed=1501)
    weight = make_input((72, 64, 1, 3, 3), torch.bfloat16, seed=1502)
    out_shape = (2, 72, 2, 7, 9)
    source = make_input(out_shape, torch.bfloat16, seed=1503)
    y = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)

    graph, t = _make_graph(
        image,
        weight,
        out_shape,
        torch.bfloat16,
        alpha_op=alpha_op,
        residual_op=residual_op,
        reverse=reverse,
        epilogue=epilogue,
    )
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    pack = {t["x"]: image, t["w"]: weight, t["y"]: y}
    alpha_v = None
    beta_v = None
    if alpha_op is not None:
        alpha_v = -1.25
        pack[t["alpha"]] = torch.tensor([alpha_v], dtype=torch.float32)
    if residual_op is not None:
        pack[t["c"]] = source
        if residual_op != "direct":
            beta_v = 0.75
            pack[t["beta"]] = torch.tensor([beta_v], dtype=torch.float32)

    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    ref = _reference_fp64(
        image,
        weight,
        alpha=alpha_v,
        beta=beta_v,
        residual=source if residual_op is not None else None,
        epilogue=epilogue or "identity",
    )
    _assert_close_to_ref(y, ref, input_dtype=torch.bfloat16, nonexact=epilogue == "swish")


# ---------------------------------------------------------------------------
# C. Runtime binding, ordered execution, cache reuse, and plan replay
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_runtime_binding_defaults_overrides_ordered_and_cache_reuse(monkeypatch):
    from cudnn.conv.frost.templates import sm100_conv_fprop

    image = make_input((2, 64, 2, 7, 9), torch.bfloat16, seed=1601)
    weight = make_input((72, 64, 1, 3, 3), torch.bfloat16, seed=1602)
    out_shape = (2, 72, 2, 7, 9)
    source = make_input(out_shape, torch.bfloat16, seed=1603)

    sm100_conv_fprop._compile_cached.cache_clear()
    compile_count = 0
    original_compile = sm100_conv_fprop.cute.compile

    def counting_compile(*args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return original_compile(*args, **kwargs)

    monkeypatch.setattr(sm100_conv_fprop.cute, "compile", counting_compile)
    try:
        # 1) RUNTIME_PARAM alpha (default 1.5) and COMPILE_TIME_CONST beta (-0.5).
        graph, t = _make_graph(
            image,
            weight,
            out_shape,
            torch.bfloat16,
            alpha_form="runtime_param",
            beta_form="compile_time_const",
            alpha_default=1.5,
            beta_default=-0.5,
        )
        select_and_build_frost_plan(graph, "frost_conv_fprop")
        assert compile_count == 1
        ws = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

        # Default RUNTIME_PARAM + COMPILE_TIME_CONST via mapping.
        y = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        graph.execute({t["x"]: image, t["w"]: weight, t["c"]: source, t["y"]: y}, ws)
        torch.cuda.synchronize()
        _assert_close_to_ref(y, _reference_fp64(image, weight, alpha=1.5, beta=-0.5, residual=source), input_dtype=torch.bfloat16)

        # Override RUNTIME_PARAM; COMPILE_TIME_CONST ignores caller override; zero recompile.
        for alpha_v in (-0.75, 2.0, 0.0):
            y.fill_(float("nan"))
            graph.execute(
                {
                    t["x"]: image,
                    t["w"]: weight,
                    t["c"]: source,
                    t["alpha"]: torch.tensor([alpha_v], dtype=torch.float32),
                    t["beta"]: torch.tensor([99.0], dtype=torch.float32),
                    t["y"]: y,
                },
                ws,
            )
            torch.cuda.synchronize()
            _assert_close_to_ref(y, _reference_fp64(image, weight, alpha=alpha_v, beta=-0.5, residual=source), input_dtype=torch.bfloat16)

        # Restore default when omitted again.
        y.fill_(float("nan"))
        graph.execute({t["x"]: image, t["w"]: weight, t["c"]: source, t["y"]: y}, ws)
        torch.cuda.synchronize()
        _assert_close_to_ref(y, _reference_fp64(image, weight, alpha=1.5, beta=-0.5, residual=source), input_dtype=torch.bfloat16)

        # Ordered execution: omitted default and explicit override.
        uids_base = [t["x"].uid, t["w"].uid, t["c"].uid, t["y"].uid]
        y.fill_(float("nan"))
        graph.execute([image, weight, source, y], ws, tensor_uids=uids_base)
        torch.cuda.synchronize()
        _assert_close_to_ref(y, _reference_fp64(image, weight, alpha=1.5, beta=-0.5, residual=source), input_dtype=torch.bfloat16)

        y.fill_(float("nan"))
        graph.execute([image, weight, source, torch.tensor([-2.0], dtype=torch.float32), y], ws, tensor_uids=[*uids_base[:-1], t["alpha"].uid, t["y"].uid])
        torch.cuda.synchronize()
        _assert_close_to_ref(y, _reference_fp64(image, weight, alpha=-2.0, beta=-0.5, residual=source), input_dtype=torch.bfloat16)

        # In-place aliasing with the same graph causes zero recompilation.
        y_ip = _compact(source)
        graph.execute({t["x"]: image, t["w"]: weight, t["c"]: y_ip, t["alpha"]: torch.tensor([0.5], dtype=torch.float32), t["y"]: y_ip}, ws)
        torch.cuda.synchronize()
        _assert_close_to_ref(y_ip, _reference_fp64(image, weight, alpha=0.5, beta=-0.5, residual=source), input_dtype=torch.bfloat16)
        assert compile_count == 1

        # 2) Implicit beta=1.0 (alpha * conv + C) + different dynamic spatial shape shares the exact artifact!
        img2 = make_input((2, 64, 3, 5, 11), torch.bfloat16, seed=1604)
        out2_shape = (2, 72, 3, 5, 11)
        src2 = make_input(out2_shape, torch.bfloat16, seed=1605)
        y2 = torch.full(out2_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        graph2, t2 = _make_graph(img2, weight, out2_shape, torch.bfloat16, alpha_op="mul", residual_op="direct", alpha_form="explicit")
        select_and_build_frost_plan(graph2, "frost_conv_fprop")
        assert compile_count == 1
        graph2.execute({t2["x"]: img2, t2["w"]: weight, t2["c"]: src2, t2["alpha"]: torch.tensor([0.5], dtype=torch.float32), t2["y"]: y2}, ws)
        torch.cuda.synchronize()
        _assert_close_to_ref(y2, _reference_fp64(img2, weight, alpha=0.5, beta=1.0, residual=src2), input_dtype=torch.bfloat16)

        # 3) Explicit engine/knob replay via create_execution_plan.
        engine_id, knobs = graph2.get_engine_and_knobs_at_index(graph2._plan_index)
        replay_g, tr = _make_graph(img2, weight, out2_shape, torch.bfloat16, alpha_op="mul", residual_op="direct", alpha_form="explicit")
        replay_g.validate()
        replay_g.build_operation_graph()
        replay_g.create_execution_plan(engine_id, knobs)
        replay_g.check_support()
        replay_g.build_plans()
        assert compile_count == 1
        y_rep = torch.full(out2_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        replay_g.execute({tr["x"]: img2, tr["w"]: weight, tr["c"]: src2, tr["alpha"]: torch.tensor([-1.5], dtype=torch.float32), tr["y"]: y_rep}, ws)
        torch.cuda.synchronize()
        _assert_close_to_ref(y_rep, _reference_fp64(img2, weight, alpha=-1.5, beta=1.0, residual=src2), input_dtype=torch.bfloat16)
    finally:
        sm100_conv_fprop._compile_cached.cache_clear()


# ---------------------------------------------------------------------------
# D. Execution safety and CUDA Graph capture
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_execution_safety_rejects_bad_bindings_and_aliases_before_output_write():
    image = make_input((2, 64, 2, 5, 7), torch.bfloat16, seed=1701)
    weight = make_input((72, 64, 1, 3, 3), torch.bfloat16, seed=1702)
    out_shape = (2, 72, 2, 5, 7)
    source = make_input(out_shape, torch.bfloat16, seed=1703)
    output = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)

    graph, t = _make_graph(image, weight, out_shape, torch.bfloat16, alpha_form="explicit", beta_form="explicit")
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    ws = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    a_cpu = torch.tensor([1.0], dtype=torch.float32)
    b_cpu = torch.tensor([0.5], dtype=torch.float32)
    base = {t["x"]: image, t["w"]: weight, t["c"]: source, t["alpha"]: a_cpu, t["beta"]: b_cpu, t["y"]: output}

    # 1) GPU-resident scalar tensor and bare CUDA pointer for alpha/beta.
    gpu_scalar = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    for key in (t["alpha"], t["beta"]):
        for bad_scalar in (gpu_scalar, gpu_scalar.data_ptr(), torch.empty(0, dtype=torch.float32), 0):
            output.fill_(float("nan"))
            with pytest.raises(ValueError):
                graph.execute({**base, key: bad_scalar}, ws)
            assert output.isnan().all()

    # 2) CPU-resident, null, undersized, and misaligned device operands (including C).
    cpu_c = source.cpu()
    n_bytes = source.numel() * source.element_size()
    arena = torch.empty(n_bytes + 64, dtype=torch.uint8, device="cuda")
    # Misaligned view starting 2 bytes after a 16-byte aligned base.
    align_off = (-arena.data_ptr()) % 16
    misaligned_c = arena[align_off + 2 : align_off + 2 + n_bytes].view(torch.bfloat16).view(2, 2, 5, 7, 72).permute(0, 4, 1, 2, 3)
    short_c = torch.empty((2, 72, 1, 5, 7), dtype=torch.bfloat16, device="cuda", memory_format=torch.channels_last_3d)
    for bad_c in (cpu_c, 0, misaligned_c, short_c):
        output.fill_(float("nan"))
        with pytest.raises(ValueError):
            graph.execute({**base, t["c"]: bad_c}, ws)
        assert output.isnan().all()

    # 3) Partial C/Y overlap rejected before modifying Y.
    big = torch.full((n_bytes + 32,), 0, dtype=torch.uint8, device="cuda")
    y_view = big[:n_bytes].view(torch.bfloat16).view(2, 2, 5, 7, 72).permute(0, 4, 1, 2, 3)
    c_partial = big[16 : 16 + n_bytes].view(torch.bfloat16).view(2, 2, 5, 7, 72).permute(0, 4, 1, 2, 3)
    y_view.fill_(float("nan"))
    with pytest.raises(ValueError, match="partially overlap residual C"):
        graph.execute({**base, t["c"]: c_partial, t["y"]: y_view}, ws)
    assert y_view.isnan().all()

    # 4) C96 workspace overlapping C is rejected before launching scan or conv.
    if _active_sm() == 100:
        c96_shape = (1, 96, 1, 5, 7)
        c96_x = make_input(c96_shape, torch.bfloat16, seed=1711)
        c96_w = make_input((96, 96, 3, 3, 3), torch.bfloat16, seed=1712)
        c96_c = make_input(c96_shape, torch.bfloat16, seed=1713)
        c96_y = torch.full(c96_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        c96_g, tc = _make_graph(c96_x, c96_w, c96_shape, torch.bfloat16, pre_padding=(2, 1, 1), post_padding=(0, 1, 1))
        select_and_build_frost_plan(c96_g, "frost_conv_fprop")
        req = c96_g.get_workspace_size()
        assert req == 384
        bad_ws = c96_c.permute(0, 2, 3, 4, 1).view(-1).view(torch.uint8)[:req]
        with pytest.raises(ValueError, match="workspace must not overlap C"):
            c96_g.execute({tc["x"]: c96_x, tc["w"]: c96_w, tc["c"]: c96_c, tc["alpha"]: a_cpu, tc["beta"]: b_cpu, tc["y"]: c96_y}, bad_ws)
        assert c96_y.isnan().all()


@pytest.mark.L0
def test_warm_execute_no_sync_no_alloc_and_cuda_graph_capture(cudnn_handle):
    image = make_input((2, 64, 2, 7, 9), torch.bfloat16, seed=1801)
    weight = make_input((72, 64, 1, 3, 3), torch.bfloat16, seed=1802)
    out_shape = (2, 72, 2, 7, 9)
    source = make_input(out_shape, torch.bfloat16, seed=1803)
    output = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)

    graph, t = _make_graph(image, weight, out_shape, torch.bfloat16, handle=cudnn_handle)
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    ws = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    alpha_cpu = torch.tensor([1.5], dtype=torch.float32)
    beta_cpu = torch.tensor([-0.5], dtype=torch.float32)
    pack = {t["x"]: image, t["w"]: weight, t["c"]: source, t["alpha"]: alpha_cpu, t["beta"]: beta_cpu, t["y"]: output}

    stream = torch.cuda.Stream()
    original_stream = cudnn.get_stream(cudnn_handle)
    captured = torch.cuda.CUDAGraph()
    try:
        # Warmup on explicit non-default stream.
        stream.wait_stream(torch.cuda.current_stream())
        cudnn.set_stream(cudnn_handle, stream.cuda_stream)
        with torch.cuda.stream(stream):
            graph.execute(pack, ws, handle=cudnn_handle)
        stream.synchronize()

        # Verify warm execute does zero allocations and zero syncs across 3 calls.
        before_allocs = torch.cuda.memory_stats()["allocation.all.allocated"]
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    graph.execute(pack, ws, handle=cudnn_handle)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before_allocs
        stream.synchronize()

        # Capture on explicit non-default stream with sync-debug scoped inside capture.
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(captured, stream=stream):
            prev_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                graph.execute(pack, ws, handle=cudnn_handle)
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)

        # Mutate device inputs AND host scalars: replay observes new device inputs
        # while retaining the captured host scalars (1.5, -0.5).
        image.mul_(0.5)
        source.neg_()
        alpha_cpu[0] = -2.0
        beta_cpu[0] = 0.25
        output.fill_(float("nan"))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            captured.replay()
        stream.synchronize()
        ref_captured = _reference_fp64(image, weight, alpha=1.5, beta=-0.5, residual=source)
        _assert_close_to_ref(output, ref_captured, input_dtype=torch.bfloat16)

        # Ordinary eager execution observes the updated host scalar values (-2.0, 0.25).
        output.fill_(float("nan"))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.execute(pack, ws, handle=cudnn_handle)
        stream.synchronize()
        ref_eager = _reference_fp64(image, weight, alpha=-2.0, beta=0.25, residual=source)
        _assert_close_to_ref(output, ref_eager, input_dtype=torch.bfloat16)
    finally:
        captured.reset()
        cudnn.set_stream(cudnn_handle, original_stream)


# ---------------------------------------------------------------------------
# E. Provider parity (backend vs FROST on identical graph & execution code)
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("in_place", [False, True], ids=["separate", "in-place"])
def test_provider_parity_backend_and_frost(dtype: torch.dtype, in_place: bool):
    image = make_input((2, 64, 2, 7, 9), dtype, seed=1901)
    weight = make_input((64, 64, 1, 3, 3), dtype, seed=1902)
    out_shape = (2, 64, 2, 7, 9)
    source = make_input(out_shape, dtype, seed=1903)

    def build_provider_graph(provider: str):
        g, t = _make_graph(image, weight, out_shape, dtype, alpha_form="runtime_param", beta_form="runtime_param", epilogue="relu")
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
        if provider == "frost":
            if "frost_conv_fprop" not in names:
                pytest.fail(f"frost_conv_fprop missing from plans: {names}")
            g.select_plan(names.index("frost_conv_fprop"))
            g.check_support()
            g.build_plans()
            return g, t
        backend_indices = [i for i, n in enumerate(names) if n != "frost_conv_fprop"]
        for idx in backend_indices:
            try:
                g.select_plan(idx)
                g.check_support()
                g.build_plans()
                return g, t
            except (cudnn.cudnnGraphNotSupportedError, NotImplementedError, RuntimeError):
                continue
        return None, None

    frost_g, tf = build_provider_graph("frost")
    backend_g, tb = build_provider_graph("backend")

    frost_ws = torch.empty(max(frost_g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    backend_ws = None if backend_g is None else torch.empty(max(backend_g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    for alpha_v, beta_v in ((1.5, -0.5), (0.5, 0.0)):
        a_cpu = torch.tensor([alpha_v], dtype=torch.float32)
        b_cpu = torch.tensor([beta_v], dtype=torch.float32)
        ref = _reference_fp64(image, weight, alpha=alpha_v, beta=beta_v, residual=source, epilogue="relu")

        y_frost = (
            _compact(source) if in_place else torch.full(out_shape, float("nan"), dtype=dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        )
        c_frost = y_frost if in_place else source
        frost_g.execute({tf["x"]: image, tf["w"]: weight, tf["c"]: c_frost, tf["alpha"]: a_cpu, tf["beta"]: b_cpu, tf["y"]: y_frost}, frost_ws)
        torch.cuda.synchronize()
        _assert_close_to_ref(y_frost, ref, input_dtype=dtype)

        if backend_g is not None:
            y_be = (
                _compact(source)
                if in_place
                else torch.full(out_shape, float("nan"), dtype=dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)
            )
            c_be = y_be if in_place else source
            backend_g.execute({tb["x"]: image, tb["w"]: weight, tb["c"]: c_be, tb["alpha"]: a_cpu, tb["beta"]: b_cpu, tb["y"]: y_be}, backend_ws)
            torch.cuda.synchronize()
            _assert_close_to_ref(y_be, ref, input_dtype=dtype)
