# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-expert MXFP8 clamped SwiGLU training without routing probabilities."""

import pytest
import torch

from determinism_utils import assert_bitwise

pytestmark = pytest.mark.L0
FP8 = torch.float8_e4m3fn
SF = torch.float8_e8m0fnu


@pytest.fixture(autouse=True)
def require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MXFP8 clamped dGLU column activation requires SM100/103")


def unit_scales(x):
    return torch.full((x.numel() // 32,), 127, dtype=torch.uint8, device=x.device).view(SF)


def unpack(x, sf, *, column=False):
    """Independent decoder for a single expert in the F8_128x4 scale layout."""
    values = x.float().T if column else x.float()
    m, k = values.shape
    scales = sf.float().reshape(m // 128, k // 128, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(m, k // 32)
    restored = values * scales.repeat_interleave(32, dim=1)
    return restored.T if column else restored


def make_inputs(rows=512, ffn=256):
    # Unit-scale, exactly representable matrices make the two accumulators known.
    hidden = 2 * ffn
    gen = torch.Generator(device="cuda").manual_seed(120)
    levels = torch.tensor([-14, -10, -4, -0.5, 0.25, 2, 10, 12], device="cuda")
    x = levels[torch.randint(len(levels), (rows, hidden), generator=gen, device="cuda")].to(FP8)
    dy = (torch.randint(-3, 4, (rows, hidden), generator=gen, device="cuda") / 4).to(FP8)
    w1 = torch.eye(hidden, device="cuda").to(FP8).unsqueeze(0)
    w2 = torch.eye(ffn, device="cuda").repeat(2, 1).to(FP8).unsqueeze(0)
    return x, dy, w1, w2


def gemm_args(a, b, sfa=None):
    return dict(
        a_tensor=a,
        b_tensor=b,
        sfa_tensor=unit_scales(a) if sfa is None else sfa.reshape(-1),
        sfb_tensor=unit_scales(b),
        padded_offsets=torch.tensor([a.shape[0]], device="cuda", dtype=torch.int32),
        alpha_tensor=torch.ones(1, device="cuda"),
        norm_const_tensor=torch.ones(1, device="cuda"),
        prob_tensor=None,
        sf_vec_size=32,
        use_dynamic_sched=True,
    )


CLAMP = dict(glu_layout="gate_then_up", geglu_alpha=1.0, glu_clamp_min=-10.0, glu_clamp_max=10.0, linear_offset=0.0)


def dglu_args(dy, w2, saved):
    return dict(
        **gemm_args(dy, w2.transpose(1, 2).contiguous()),
        **CLAMP,
        act_func="dgeglu",
        beta_tensor=torch.ones(1, device="cuda"),
        c_tensor=saved,
        d_dtype=FP8,
        dprob_tensor=None,
        deterministic=True,
    )


def wgrad(dy, x, sf_dy, sf_x):
    import cudnn

    return cudnn.grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=dy.T,
        b_tensor=x,
        sfa_tensor=sf_dy.reshape(dy.shape[1], -1),
        sfb_tensor=sf_x.reshape(x.shape[1], -1),
        offsets_tensor=torch.tensor([x.shape[0]], dtype=torch.int32, device=x.device),
        sf_vec_size=32,
        wgrad_dtype=torch.float32,
    )["wgrad_tensor"][0]


def test_shared_mxfp8_training():
    """Use the actual FC1, FC2, dGLU, dX and both weight-gradient kernels on one expert."""
    import cudnn

    x, dy, w1, w2 = make_inputs()
    fc1 = cudnn.grouped_gemm_glu_wrapper_sm100(**gemm_args(x, w1), **CLAMP, act_func="geglu", generate_c=True, c_dtype=torch.bfloat16, d_dtype=FP8)
    gate, up = x.float().chunk(2, dim=1)
    y = cudnn.grouped_gemm_quant_wrapper_sm100(**gemm_args(fc1["d_tensor"], w2, fc1["sfd_row_tensor"]), d_dtype=torch.bfloat16)["d_tensor"]
    torch.testing.assert_close(fc1["c_tensor"].float(), x.float(), rtol=0, atol=0)
    act = unpack(fc1["d_tensor"], fc1["sfd_row_tensor"])
    torch.testing.assert_close(y.float(), act.repeat(1, 2), rtol=0, atol=0)
    bwd = cudnn.grouped_gemm_dglu_wrapper_sm100(**dglu_args(dy, w2, fc1["c_tensor"]), generate_h=True)
    assert bwd["dprob_tensor"] is None
    h = unpack(bwd["h_tensor"], bwd["sfh_col_tensor"], column=True)
    a, b = gate.clamp(max=10), up.clamp(-10, 10)
    sigmoid = a.sigmoid()
    activation_ref = a * sigmoid * b
    for value in (h, act):
        torch.testing.assert_close(value, activation_ref, atol=0.001, rtol=0.063)
    dx = cudnn.grouped_gemm_quant_wrapper_sm100(**gemm_args(bwd["d_row_tensor"], w1, bwd["sfd_row_tensor"]), d_dtype=torch.bfloat16)["d_tensor"]
    dh = unpack(bwd["d_col_tensor"], bwd["sfd_col_tensor"], column=True)
    dactivation = sum(dy.float().chunk(2, dim=1))
    dgate = dactivation * b * sigmoid * (1 + a * (1 - sigmoid)) * (gate <= 10)
    dup = dactivation * a * sigmoid * (up.abs() <= 10)
    for value in (dh, dx.float()):
        torch.testing.assert_close(value, torch.cat((dgate, dup), dim=1), atol=0.001, rtol=0.063)
    dw1 = wgrad(bwd["d_col_tensor"], x, bwd["sfd_col_tensor"], unit_scales(x))
    dw2 = wgrad(dy, bwd["h_tensor"], unit_scales(dy), bwd["sfh_col_tensor"])
    for actual, left, right in ((dw1, dh, x), (dw2, dy, h)):
        ref = left.double().T @ right.double()
        # Opposite signs can cancel completely. Measure FP32 summation error relative to the
        # absolute dot product, using a bound of one unit roundoff per 32-token MMA.
        abs_dot = left.double().abs().T @ right.double().abs()
        bound = torch.finfo(torch.float32).eps * (x.shape[0] // 32)
        assert torch.all((actual.double() - ref).abs() <= bound * abs_dot)


@pytest.mark.parametrize("col", [False, True])
def test_shared_optional_outputs(col):
    """Omitting routing and dP preserves the result with unit probabilities, with or without dGateUp columns."""
    import cudnn

    x, dy, _, w2 = make_inputs()
    args = dglu_args(dy, w2, x.bfloat16())
    args.update(generate_d_col=col)
    routed = {**args, "prob_tensor": torch.ones(len(x), device="cuda"), "dprob_tensor": torch.zeros(len(x), device="cuda")}
    expected = cudnn.grouped_gemm_dglu_wrapper_sm100(**routed, generate_h=True)
    for h in (False, True, False):
        actual = cudnn.grouped_gemm_dglu_wrapper_sm100(**args, generate_h=h)
        assert actual["dprob_tensor"] is None
        keys = ["d_row_tensor", "sfd_row_tensor"]
        if col:
            keys += ["d_col_tensor", "sfd_col_tensor"]
        if h:
            keys += ["h_tensor", "sfh_col_tensor"]
        assert_bitwise({k: actual[k] for k in keys}, {k: expected[k] for k in keys})


def exact_column_case(name):
    """Compare all E4M3 codes and E8M0 scale bytes with an independent FP64 fixture."""
    import cudnn

    x, dy, _, w2 = make_inputs()
    rows, ffn = len(x), w2.shape[-1]
    values = torch.tensor([-12, -3, -1, 0.25, 1, 2, 6, 11], device="cuda", dtype=torch.float64)
    gate = values.repeat(rows, ffn // 8)
    up = values.flip(0).repeat(rows, ffn // 8)
    p = torch.tensor([0.0, 0.375, 0.73, 1.0], device="cuda").repeat(rows // 4)
    args = dglu_args(dy, w2, torch.cat((gate, up), dim=1).bfloat16())
    args.update(act_func=name, prob_tensor=p, generate_h=True)
    if name == "dgeglu":
        a = gate.clamp(max=10) * gate.clamp(max=10).sigmoid() * up.clamp(-10, 10)
    else:
        a = 4 * (gate / 4).tanh() * gate.sigmoid() * (25 * (up / 25).tanh())
    output = cudnn.grouped_gemm_dglu_wrapper_sm100(**args)
    h = a * p[:, None].double()
    scale = 2.0 ** torch.ceil(torch.log2(h.T.reshape(ffn, -1, 32).abs().amax(2) / 448))
    codes = (h / scale.repeat_interleave(32, 1).T).float().to(FP8)
    packed = (scale.log2() + 127).byte().reshape(ffn // 128, 4, 32, rows // 128, 4).permute(0, 3, 2, 1, 4)
    assert torch.equal(output["sfh_col_tensor"].view(torch.uint8).flatten(), packed.flatten())
    assert torch.equal(output["h_tensor"].view(torch.uint8), codes.view(torch.uint8))

    return args, output


@pytest.mark.parametrize("name", ["dgeglu", "dsituglu"])
def test_exact_mxfp8_h_and_sfh(name):
    exact_column_case(name)


@pytest.mark.parametrize("name", ["dgeglu", "dsituglu"])
def test_mxfp8_h_golden(name):
    from determinism_utils import assert_golden
    import cudnn

    args, output = exact_column_case(name)

    def payload(result):
        return {"h": result["h_tensor"], "sfh": result["sfh_col_tensor"].view(torch.uint8)}

    expected = payload(output)
    assert_bitwise(payload(cudnn.grouped_gemm_dglu_wrapper_sm100(**args)), expected)
    assert_golden("grouped_mxfp8_h_" + name, {"gate_up": args["c_tensor"], "prob": args["prob_tensor"]}, expected)
