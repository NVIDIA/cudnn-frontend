# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 canonical dGLU with atomic and deterministic dprob."""

import pytest
import torch

from gemm.cutedsl import test_grouped_gemm_dglu_gate_then_up as shared

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_rubin():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 canonical dGLU qualification")


def compare_outputs(actual, expected, precision, cfg, *, canonicalize=False, discrete_col=False):
    convert = shared.unpair if canonicalize else lambda x, **kwargs: x
    shared.assert_bytes(actual["d_row_tensor"], convert(expected["d_row_tensor"]))
    # Atomic dprob is not a deterministic contract. This is the existing atomic
    # versus deterministic reference bound, not a relaxed payload tolerance.
    torch.testing.assert_close(actual["dprob_tensor"], expected["dprob_tensor"], rtol=1e-5, atol=1e-5)
    if precision == "mxfp8":
        m, n = sum(cfg["group_m_list"]), 2 * cfg["n"]
        shared.assert_bytes(
            shared.logical_scales(actual["sfd_row_tensor"], m, n),
            convert(shared.logical_scales(expected["sfd_row_tensor"], m, n), block=1),
        )
        if actual["d_col_tensor"] is None:
            assert actual["sfd_col_tensor"] is None
            assert expected["d_col_tensor"] is None and expected["sfd_col_tensor"] is None
        else:
            shared.assert_bytes(actual["d_col_tensor"], convert(expected["d_col_tensor"]))
            shared.assert_bytes(
                shared.column_scales(actual["sfd_col_tensor"], n, cfg["group_m_list"], discrete_col),
                convert(shared.column_scales(expected["sfd_col_tensor"], n, cfg["group_m_list"], discrete_col), axis=0),
            )
    else:
        shared.assert_bytes(actual["amax_tensor"], expected["amax_tensor"])


@pytest.mark.parametrize("precision,b_major", [("mxfp8", "k"), ("mxfp8", "n"), ("nvfp4", "k"), ("nvfp4_ue5m3", "k")])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("n", [128, 256])
def test_rubin_dglu_reference_and_replay(precision, discrete, b_major, n):
    torch.manual_seed(401)
    cfg, inputs = shared.problem(n=n, group_m=(256, 512), precision=precision, b_major=b_major)
    legacy = shared.run(cfg, inputs, canonical=False, discrete=discrete, deterministic=False)
    shared.check_ref_grouped_gemm_dswiglu(inputs, legacy, {**cfg, "discrete_col_sfd": False})
    natural = {**inputs, "c_tensor": shared.unpair(inputs["c_tensor"]).squeeze(-1).contiguous()}
    actual = shared.run(cfg, natural, canonical=True, discrete=discrete, deterministic=False)
    compare_outputs(actual, legacy, precision, cfg, canonicalize=True)
    saved = {key: value.clone() if value is not None else None for key, value in actual.items()}
    for _ in range(3):
        actual = shared.run(cfg, natural, canonical=True, discrete=discrete, deterministic=False)
        compare_outputs(actual, saved, precision, cfg)


@pytest.mark.parametrize("precision", ["mxfp8", "nvfp4", "nvfp4_ue5m3"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_rubin_empty_expert(precision, deterministic):
    cfg, inputs = shared.problem(precision=precision)
    legacy = shared.run(cfg, inputs, canonical=False, deterministic=deterministic)
    natural = {**inputs, "c_tensor": shared.unpair(inputs["c_tensor"]).squeeze(-1).contiguous()}
    actual = shared.run(cfg, natural, canonical=True, deterministic=deterministic)
    compare_outputs(actual, legacy, precision, cfg, canonicalize=True)
    if deterministic:
        shared.assert_bytes(actual["dprob_tensor"], legacy["dprob_tensor"])
    if precision.startswith("nvfp4"):
        # An expert with no tiles retains the reduction identity.
        assert torch.isneginf(actual["amax_tensor"][1]).all().item()


@pytest.mark.parametrize("discrete", [False, True])
def test_rubin_expert_column_scales(discrete):
    cfg, inputs = shared.problem()
    legacy = shared.run(cfg, inputs, canonical=False, discrete=discrete, discrete_col_sfd=True, deterministic=False)
    shared.check_ref_grouped_gemm_dswiglu(inputs, legacy, {**cfg, "discrete_col_sfd": True})
    natural = {**inputs, "c_tensor": shared.unpair(inputs["c_tensor"]).squeeze(-1).contiguous()}
    actual = shared.run(cfg, natural, canonical=True, discrete=discrete, discrete_col_sfd=True, deterministic=False)
    compare_outputs(actual, legacy, "mxfp8", cfg, canonicalize=True, discrete_col=True)


@pytest.mark.parametrize("canonical", [False, True], ids=["interleaved_32", "gate_then_up"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("discrete_col_sfd", [False, True], ids=["global_col_scales", "expert_col_scales"])
@pytest.mark.parametrize("n", [128, 256])
def test_rubin_optional_column_outputs(canonical, discrete, discrete_col_sfd, n):
    torch.manual_seed(401)
    cfg, inputs = shared.problem(n=n)
    options = dict(discrete=discrete, discrete_col_sfd=discrete_col_sfd, deterministic=False)
    legacy = shared.run(cfg, inputs, canonical=False, **options)
    shared.check_ref_grouped_gemm_dswiglu(inputs, legacy, {**cfg, "discrete_col_sfd": discrete_col_sfd})
    if canonical:
        inputs = {**inputs, "c_tensor": shared.unpair(inputs["c_tensor"]).squeeze(-1).contiguous()}
    full = shared.run(cfg, inputs, canonical=canonical, **options)
    compare_outputs(full, legacy, "mxfp8", cfg, canonicalize=canonical, discrete_col=discrete_col_sfd)
    full = {key: value.clone() if value is not None else None for key, value in full.items()}
    expected = {**full, "d_col_tensor": None, "sfd_col_tensor": None}
    for _ in range(2):
        row_only = shared.run(cfg, inputs, canonical=canonical, generate_d_col=False, **options)
        compare_outputs(row_only, expected, "mxfp8", cfg)
    # Switching back must retain the column layout after the row-only plan.
    restored = shared.run(cfg, inputs, canonical=canonical, **options)
    compare_outputs(restored, full, "mxfp8", cfg, discrete_col=discrete_col_sfd)


@pytest.mark.parametrize("precision,generate_d_col", [("mxfp8", True), ("mxfp8", False), ("nvfp4", True), ("nvfp4_ue5m3", True)])
@pytest.mark.parametrize("deterministic", [False, True])
def test_rubin_changed_input_graph(precision, generate_d_col, deterministic):
    cfg, inputs = shared.problem(n=384 if deterministic else 128, group_m=(256,), precision=precision)
    inputs["c_tensor"] = shared.unpair(inputs["c_tensor"]).squeeze(-1).contiguous()
    dprob = torch.zeros_like(inputs["prob_tensor"], dtype=torch.float32)
    options = dict(canonical=True, deterministic=deterministic, generate_d_col=generate_d_col)
    shared.run(cfg, inputs, dprob=dprob, **options)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dprob.zero_()
        captured = shared.run(cfg, inputs, dprob=dprob, **options)
    for value in (0.5, -0.25, 0.5):
        inputs["c_tensor"].fill_(value)
        graph.replay()
        saved = {key: tensor.clone() if tensor is not None else None for key, tensor in captured.items()}
        expected = shared.run(cfg, inputs, **options)
        compare_outputs(saved, expected, precision, cfg)
        if deterministic:
            shared.assert_bytes(saved["dprob_tensor"], expected["dprob_tensor"])


@pytest.mark.parametrize("n", [128, 256])
def test_rubin_dbias(n):
    shared.test_gate_then_up_dglu_dbias(n)


def test_rubin_h():
    shared.test_gate_then_up_dglu_h()


@pytest.mark.parametrize("activation", shared.WEIGHTED_H_CASES)
def test_rubin_weighted_dglu_h(activation):
    shared.test_weighted_dglu_h(activation)


@pytest.mark.parametrize("activation,discrete", [("clamped_swiglu", True), ("situ_default", False), ("situ_custom", True)])
def test_rubin_mxfp8_activations(activation, discrete):
    shared.test_gate_then_up_blockscaled_activations("mxfp8", activation, discrete, discrete_col_sfd=discrete)


@pytest.mark.parametrize("activation,discrete", [("clamped_swiglu", False), ("situ_default", True), ("situ_custom", False)])
def test_rubin_bf16_activations(activation, discrete):
    shared.test_gate_then_up_bf16_activations(activation, discrete, b_major="k", dbias=False, rounded=False)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("b_major", ["k", "n"])
@pytest.mark.parametrize("dbias", [False, True])
def test_rubin_bf16(discrete, b_major, dbias):
    shared.test_gate_then_up_bf16_dglu(discrete, b_major, dbias)


@pytest.mark.parametrize("precision", ["mxfp8", "nvfp4", "nvfp4_ue5m3"])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("n", [128, 384], ids=["single_n_tile", "multiple_n_tiles_with_tail"])
@pytest.mark.parametrize("use_dynamic_sched", [False, True], ids=["static_sched", "dynamic_sched"])
def test_rubin_deterministic_dprob(precision, discrete, n, use_dynamic_sched):
    torch.manual_seed(401)
    cfg, inputs = shared.problem(n=n, precision=precision)
    options = dict(discrete=discrete, deterministic=True, use_dynamic_sched=use_dynamic_sched)
    legacy = shared.run(cfg, inputs, canonical=False, **options)
    shared.check_ref_grouped_gemm_dswiglu(inputs, legacy, {**cfg, "discrete_col_sfd": False})
    natural = {**inputs, "c_tensor": shared.unpair(inputs["c_tensor"]).squeeze(-1).contiguous()}
    actual = shared.run(cfg, natural, canonical=True, **options)
    compare_outputs(actual, legacy, precision, cfg, canonicalize=True)
    shared.assert_bytes(actual["dprob_tensor"], legacy["dprob_tensor"])
    saved = {key: value.clone() if value is not None else None for key, value in actual.items()}
    for _ in range(3):
        actual = shared.run(cfg, natural, canonical=True, **options)
        compare_outputs(actual, saved, precision, cfg)
        shared.assert_bytes(actual["dprob_tensor"], saved["dprob_tensor"])


@pytest.mark.parametrize("canonical", [False, True], ids=["interleaved_32", "gate_then_up"])
def test_rubin_deterministic_dbias_rejected(canonical):
    cfg, inputs = shared.problem()
    if canonical:
        inputs = {**inputs, "c_tensor": shared.unpair(inputs["c_tensor"]).squeeze(-1).contiguous()}
    with pytest.raises(NotImplementedError, match="without dbias"):
        shared.run(cfg, inputs, canonical=canonical, dbias=True, deterministic=True)
