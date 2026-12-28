# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``assert_lp_grad``: each layer rejects an error the others admit, and none rejects code flips."""

import pytest
import torch

from sdpa.fp8 import assert_lp_grad

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def _triple(seed=0, shape=(2, 4, 64, 128)):
    """(exact, emulation): the emulation sits about 4 % (rel-L2) from the exact result, like an E4M3 intermediate."""
    g = torch.Generator().manual_seed(seed)
    exact = torch.randn(shape, generator=g)
    emulation = exact * (1 + 0.04 * torch.randn(shape, generator=g))
    return exact, emulation


def _check(actual, emulation, exact, atol=0.05):
    assert_lp_grad(actual, emulation, exact, atol, 0.05, tag="dQ", keys=actual.shape[-2], element_cap=4 * atol)


def test_emulation_and_flips_pass():
    exact, emulation = _triple()
    _check(emulation.clone(), emulation, exact)
    actual = emulation.clone()
    actual[0, 0, 3] += 0.125 * torch.sign(actual[0, 0, 3])  # one d-row moved by one code step: a flip
    _check(actual, emulation, exact)


def _heavy_row(exact, emulation, row=(0, 0, 9), weight=300.0):
    """Scale one row of both tensors (a key every query attends to): it then carries most of the plain norm."""
    exact, emulation = exact.clone(), emulation.clone()
    exact[row] *= weight
    emulation[row] *= weight
    return exact, emulation


def test_one_heavy_row_flip_passes():
    exact, emulation = _heavy_row(*_triple())
    actual = emulation.clone()
    actual[0, 0, 9] *= 1.01  # one dS flip against a large Q row shifts the whole heavy dK row
    _check(actual, emulation, exact)


def test_dropped_rows_fail_beside_a_heavy_row():
    exact, emulation = _heavy_row(*_triple())
    actual = emulation.clone()
    actual[1, 3, :64] = 0.0  # one tile of ordinary rows, a sliver of the plain norm, inside a loose elementwise cap
    with pytest.raises(AssertionError, match="systematic"):
        _check(actual, emulation, exact, atol=1.0)


def test_flip_in_a_few_term_row_is_left_to_the_elementwise_layer():
    exact, emulation = _triple()
    exact[0, 0, 0] *= 0.01  # a window edge: a row summing a couple of terms
    emulation[0, 0, 0] *= 0.01
    actual = emulation.clone()
    actual[0, 0, 0] += 0.5 * exact[0, 0, 0].square().mean().sqrt()  # one flip is large next to such a row, tiny in absolute terms
    _check(actual, emulation, exact)
    with pytest.raises(AssertionError, match="systematic"):
        assert_lp_grad(actual, emulation, exact, None, None, tag="dK")  # no elementwise layer: nothing trims it


@pytest.mark.parametrize("cap", [False, True])
def test_outlier_is_trimmed_only_under_an_element_cap(cap):
    exact, emulation = _triple()
    actual = emulation.clone()
    actual[0, 1, 3, 5] += 20.0  # one outlier: an element-count budget admits it, only a cap bounds it
    if cap:
        with pytest.raises(AssertionError, match="cap"):
            _check(actual, emulation, exact)
    else:
        with pytest.raises(AssertionError, match="systematic"):
            assert_lp_grad(actual, emulation, exact, 0.05, 0.05, tag="dQ", keys=actual.shape[-2])


def _padded(live=256, rows=1024):
    """(exact, emulation) whose rows past ``live`` are zero on every side: padding or a masked tail."""
    exact, emulation = _triple(shape=(1, 1, rows, 64))
    exact[..., live:, :] = 0.0
    emulation[..., live:, :] = 0.0
    return exact, emulation


def test_flip_beside_padding_passes():
    exact, emulation = _padded()
    actual = emulation.clone()
    actual[0, 0, 7] *= 1.01
    _check(actual, emulation, exact)


def test_padding_does_not_widen_the_trim():
    exact, emulation = _padded()
    actual = emulation.clone()
    actual[0, 0, 10:13] = 0.0  # three live rows lost: a budget counted over all 1024 rows would trim all three
    with pytest.raises(AssertionError, match="systematic"):
        _check(actual, emulation, exact, atol=1.0)


def test_written_padding_is_never_trimmed():
    exact, emulation = _padded()
    actual = emulation.clone()
    actual[0, 0, 900] = 0.01  # a row that must stay zero
    with pytest.raises(AssertionError, match="systematic"):
        _check(actual, emulation, exact)


def test_wrong_scale_fails_though_the_cosine_is_one():
    exact, emulation = _triple()
    actual = emulation * 1.02  # inside atol + rtol |ref| almost everywhere, and the cosine is exactly 1
    assert torch.nn.functional.cosine_similarity(actual.flatten(), emulation.flatten(), dim=0).item() > 0.99999
    with pytest.raises(AssertionError, match="systematic"):
        _check(actual, emulation, exact)


def test_independent_noise_beyond_the_slack_fails():
    exact, emulation = _triple()
    actual = emulation + 0.02 * torch.randn(emulation.shape, generator=torch.Generator().manual_seed(1))  # half the emulation's error
    with pytest.raises(AssertionError, match="systematic"):
        _check(actual, emulation, exact, atol=1.0)


def _fp8_outputs(perturb, seed=0, shape=(2, 4, 256, 64)):
    """(actual, emulation, exact, out_code) for gradients stored in E4M3: heavy-tailed magnitudes, so the largest
    elements carry the plain norm; ``actual`` re-rounds the emulation's pre-rounding values times ``perturb``."""
    g = torch.Generator().manual_seed(seed)
    exact = torch.randn(shape, generator=g) * torch.exp(torch.randn(shape, generator=g))
    pre = exact * (1 + 0.04 * torch.randn(shape, generator=g))
    scale = 448.0 / pre.abs().max().item()
    q = lambda x: (x * scale).to(torch.float8_e4m3fn).float() / scale  # noqa: E731
    return q(pre * perturb), q(pre), exact, (torch.float8_e4m3fn, scale)


def test_fp8_output_code_flips_pass_in_code_units():
    # 1e-3 noise before the output rounding: about 1 % of outputs land one code from the emulation's
    actual, emulation, exact, code = _fp8_outputs(1 + 1e-3 * torch.randn(2, 4, 256, 64, generator=torch.Generator().manual_seed(1)))
    assert 0.002 < (actual != emulation).float().mean().item() < 0.05
    assert_lp_grad(actual, emulation, exact, None, None, tag="dV", out_code=code)


def test_fp8_output_wrong_scale_fails_in_code_units():
    actual, emulation, exact, code = _fp8_outputs(1.02)
    with pytest.raises(AssertionError, match="systematic"):
        assert_lp_grad(actual, emulation, exact, None, None, tag="dV", out_code=code)


def test_one_large_element_fails_the_cap_not_the_norm():
    exact, emulation = _triple()
    actual = emulation.clone()
    actual[1, 2, 5, 7] += 1.0  # invisible in the norm of 65k elements, 20x atol
    with pytest.raises(AssertionError, match="cap"):
        _check(actual, emulation, exact)


@pytest.mark.parametrize("nonzero", [False, True])
def test_zero_reference(nonzero):
    zero = torch.zeros(1, 2, 32, 64)
    actual = zero.clone()
    actual[0, 0, 0, 0] = 1e-3 if nonzero else 0.0
    if nonzero:
        with pytest.raises(AssertionError, match="systematic"):
            assert_lp_grad(actual, zero, zero, None, None, tag="dQ")
    else:
        assert_lp_grad(actual, zero, zero, None, None, tag="dQ")


def test_non_finite_fails():
    exact, emulation = _triple()
    actual = emulation.clone()
    actual[0, 0, 0, 0] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        _check(actual, emulation, exact)


@pytest.mark.parametrize("spread", [0, 4])
def test_v_scale_axis_error(spread):
    """A dP that reads V's along-S scales instead of its along-D ones (dQ / dK wrong, dV right) is invisible under one
    scale per tensor and caught by the norm layer once the block scales differ."""
    from sdpa.mxfp8_quant import quantize_to_mxfp8
    from sdpa.mxfp8_ref import compute_ref_backward

    torch.manual_seed(0)
    b, h, s, d = 1, 2, 128, 64
    q, k, do = (torch.randn(b, h, s, d) for _ in range(3))
    v = torch.randn(b, h, s, d).clamp(-1.7, 1.7)
    v = torch.where(torch.arange(s)[:, None] % 32 == torch.arange(d)[None, :] % 32, torch.full_like(v, 1.7), v)  # one scale per tensor
    if spread:
        e = torch.randint(-spread, spread + 1, (b, h, s, d // 32)).float()  # per (token, 32-wide D block): the two axes' scales differ
        v = v * torch.pow(2.0, e).repeat_interleave(32, 3)
    Q, K, V, DO = (quantize_to_mxfp8(x, b, h, s, d) for x in (q, k, v, do))
    o = torch.randn(b, h, s, d).to(torch.bfloat16)

    def ref(sf_v, **hooks):
        return compute_ref_backward(Q[0], Q[3], K[0], K[3], V[0], o, do.to(torch.bfloat16), DO[0], DO[3], d**-0.5, Q[1], Q[4], K[1], K[4], sf_v,
                                    DO[1], DO[4], **hooks)[:3]  # fmt: skip

    emulation, exact = ref(V[1]), ref(V[1], quantize_ds=False, quantize_p=False)
    wrong_axis = ref(V[4])
    for name, x, e, xx in zip(("dQ", "dK", "dV"), wrong_axis, emulation, exact):
        if spread and name != "dV":
            with pytest.raises(AssertionError, match="systematic"):
                assert_lp_grad(x, e, xx, None, None, tag=name)
        else:
            assert_lp_grad(x, e, xx, None, None, tag=name)
