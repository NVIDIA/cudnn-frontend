# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""L0 raw-byte replay, batch invariance, and warm-refill determinism tests for FROST forward
convolution with optional FP32 scaling and residual addition.

Backward scaling integration (conv_dgrad / conv_wgrad with alpha/beta) is outside this
forward-only change.
"""

from __future__ import annotations

import cudnn
import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from test_frost_conv_fprop_scale_residual import _assert_close_to_ref, _compact, _make_graph, _reference_fp64
from utils import _active_sm, make_input, requires_dense_cutedsl, requires_frost_conv_sm, select_and_build_frost_plan

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2)


@pytest.fixture(autouse=True)
def _enable_frost(monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")


def _build_pinned(image, weight, out_shape, dtype, *, pre_padding=(0, 1, 1), post_padding=(0, 1, 1), epilogue="relu"):
    graph, t = _make_graph(
        image,
        weight,
        out_shape,
        dtype,
        pre_padding=pre_padding,
        post_padding=post_padding,
        alpha_op="mul",
        residual_op="mul",
        alpha_form="runtime_param",
        beta_form="runtime_param",
        epilogue=epilogue,
    )
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    ws = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    return graph, t, ws


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda dt: f"fprop-{str(dt).removeprefix('torch.')}")
@pytest.mark.parametrize("in_place", [False, True], ids=["separate", "in-place"])
def test_frost_fprop_scale_residual_replay(dtype: torch.dtype, in_place: bool):
    """Bitwise replay with fresh allocations and concurrent GPU work across all five storage dtypes."""
    channels = 128 if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 64
    k = 80 if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 72
    # Shape crosses multiple persistent M tiles and partial N tiles.
    x = make_input((4, channels, 4, 9, 11), dtype, seed=2101)
    w = make_input((k, channels, 1, 3, 3), dtype, seed=2102)
    out_shape = (4, k, 4, 9, 11)
    c = make_input(out_shape, dtype, seed=2103)

    graph, t, ws = _build_pinned(x, w, out_shape, dtype, epilogue="relu")
    alpha_cpu = torch.tensor([1.5], dtype=torch.float32)
    beta_cpu = torch.tensor([-0.5], dtype=torch.float32)
    ref = _reference_fp64(x, w, alpha=1.5, beta=-0.5, residual=c, epilogue="relu")
    saved_inputs = snapshot({"x": x, "w": w, "c": c})

    def run():
        if in_place:
            # Restore original residual bytes before each in-place invocation.
            y = _compact(c)
            c_buf = y
        else:
            c_buf = c
            y = torch.full(out_shape, float("nan"), dtype=dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        graph.execute({t["x"]: x, t["w"]: w, t["c"]: c_buf, t["alpha"]: alpha_cpu, t["beta"]: beta_cpu, t["y"]: y}, ws)
        torch.cuda.synchronize()
        return {"y": y}

    result = assert_replays(run)
    # Keep independent numerical correctness separate from raw-byte equality.
    _assert_close_to_ref(result["y"], ref, input_dtype=dtype)
    assert_bitwise(snapshot({"x": x, "w": w, "c": c}), saved_inputs, "inputs must stay unmodified")


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda dt: f"fprop-{str(dt).removeprefix('torch.')}")
@pytest.mark.parametrize("in_place", [False, True], ids=["separate", "in-place"])
def test_frost_fprop_scale_residual_batch_invariance(dtype: torch.dtype, in_place: bool):
    """Target sample bytes are invariant to batch splitting, removal, reordering, duplication, and neighbor changes."""
    channels = 128 if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 64
    k = 80 if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 72
    # Each sample has 4*17*19 = 1292 rows (> 256 -> 2-CTA persistent schedule even at batch=1).
    x_full = make_input((4, channels, 4, 17, 19), dtype, seed=2201)
    w = make_input((k, channels, 1, 3, 3), dtype, seed=2202)
    c_full = make_input((4, k, 4, 17, 19), dtype, seed=2203)
    alpha_cpu = torch.tensor([1.5], dtype=torch.float32)
    beta_cpu = torch.tensor([-0.5], dtype=torch.float32)

    def run_batch(x_b: torch.Tensor, c_b: torch.Tensor) -> torch.Tensor:
        out_shape = (x_b.shape[0], k, *x_b.shape[2:])
        g, t, ws = _build_pinned(x_b, w, out_shape, dtype, epilogue="relu")
        if in_place:
            y = _compact(c_b)
            c_in = y
        else:
            c_in = c_b
            y = torch.full(out_shape, float("nan"), dtype=dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        g.execute({t["x"]: x_b, t["w"]: w, t["c"]: c_in, t["alpha"]: alpha_cpu, t["beta"]: beta_cpu, t["y"]: y}, ws)
        torch.cuda.synchronize()
        return y

    y_full = run_batch(x_full, c_full)
    ref_full = _reference_fp64(x_full, w, alpha=1.5, beta=-0.5, residual=c_full, epilogue="relu")
    _assert_close_to_ref(y_full, ref_full, input_dtype=dtype)

    target = 1
    want = snapshot({"sample": y_full[target : target + 1]})

    # 1) Split: run target sample alone (batch=1).
    y_single = run_batch(_compact(x_full[target : target + 1]), _compact(c_full[target : target + 1]))
    assert_bitwise(snapshot({"sample": y_single}), want, "batch split")

    # 2) Removal: keep samples [1, 3] (batch=2).
    y_removed = run_batch(_compact(x_full[[1, 3]]), _compact(c_full[[1, 3]]))
    assert_bitwise(snapshot({"sample": y_removed[0:1]}), want, "batch removal")

    # 3) Reordering: reverse batch [3, 2, 1, 0].
    y_rev = run_batch(_compact(x_full[[3, 2, 1, 0]]), _compact(c_full[[3, 2, 1, 0]]))
    assert_bitwise(snapshot({"sample": y_rev[2:3]}), want, "batch reorder")

    # 4) Duplication: repeat target sample [1, 1, 1, 1].
    y_dup = run_batch(_compact(x_full[[1, 1, 1, 1]]), _compact(c_full[[1, 1, 1, 1]]))
    for idx in range(4):
        assert_bitwise(snapshot({"sample": y_dup[idx : idx + 1]}), want, f"batch duplicate slot {idx}")

    # 5) Neighbor perturbation: modify non-target samples in X and C.
    x_pert = _compact(x_full)
    c_pert = _compact(c_full)
    for idx in (0, 2, 3):
        x_pert[idx].copy_(x_full[3 - idx])
        c_pert[idx].copy_(c_full[3 - idx])
    y_pert = run_batch(x_pert, c_pert)
    assert_bitwise(snapshot({"sample": y_pert[target : target + 1]}), want, "neighbor perturbation")


@pytest.mark.skipif(_active_sm() != 100, reason="BF16 C96 causal convolution is qualified only on SM100")
@pytest.mark.parametrize(
    "depth,k",
    [(1, 96), (5, 96), (3, 192)],
    ids=["fprop-bf16-c96-k96-d1", "fprop-bf16-c96-k96-d5", "fprop-bf16-c96-k192-d3"],
)
@pytest.mark.parametrize("in_place", [False, True], ids=["separate", "in-place"])
def test_frost_fprop_c96_scale_residual_determinism(depth: int, k: int, in_place: bool):
    """Bitwise replay and batch invariance for SM100 BF16 C96 schedules with alpha and beta."""
    # Spatial 16x17 gives 272 rows/frame so both single-frame and multi-frame exceed 1 CTA.
    x_full = make_input((3, 96, depth, 16, 17), torch.bfloat16, seed=2301 + depth + k)
    w = make_input((k, 96, 3, 3, 3), torch.bfloat16, seed=2302 + depth + k)
    c_full = make_input((3, k, depth, 16, 17), torch.bfloat16, seed=2303 + depth + k)
    alpha_cpu = torch.tensor([1.5], dtype=torch.float32)
    beta_cpu = torch.tensor([-0.5], dtype=torch.float32)

    g_full, t_full, ws_full = _build_pinned(x_full, w, c_full.shape, torch.bfloat16, pre_padding=(2, 1, 1), post_padding=(0, 1, 1), epilogue=None)

    def run_full():
        if in_place:
            y = _compact(c_full)
            c_in = y
        else:
            c_in = c_full
            y = torch.full(c_full.shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        g_full.execute({t_full["x"]: x_full, t_full["w"]: w, t_full["c"]: c_in, t_full["alpha"]: alpha_cpu, t_full["beta"]: beta_cpu, t_full["y"]: y}, ws_full)
        torch.cuda.synchronize()
        return {"y": y}

    replayed = assert_replays(run_full)
    ref = _reference_fp64(x_full, w, pre_padding=(2, 1, 1), post_padding=(0, 1, 1), alpha=1.5, beta=-0.5, residual=c_full)
    _assert_close_to_ref(replayed["y"], ref, input_dtype=torch.bfloat16)

    # Batch split and reorder invariance for target sample 1.
    want = snapshot({"sample": replayed["y"][1:2]})
    x_one, c_one = _compact(x_full[1:2]), _compact(c_full[1:2])
    g_one, t_one, ws_one = _build_pinned(x_one, w, c_one.shape, torch.bfloat16, pre_padding=(2, 1, 1), post_padding=(0, 1, 1), epilogue=None)
    y_one = (
        _compact(c_one)
        if in_place
        else torch.full(c_one.shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
    )
    g_one.execute(
        {t_one["x"]: x_one, t_one["w"]: w, t_one["c"]: y_one if in_place else c_one, t_one["alpha"]: alpha_cpu, t_one["beta"]: beta_cpu, t_one["y"]: y_one},
        ws_one,
    )
    torch.cuda.synchronize()
    assert_bitwise(snapshot({"sample": y_one}), want, "c96 batch split")

    x_rev, c_rev = _compact(x_full[[2, 1, 0]]), _compact(c_full[[2, 1, 0]])
    y_rev = (
        _compact(c_rev)
        if in_place
        else torch.full(c_rev.shape, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
    )
    g_full.execute(
        {
            t_full["x"]: x_rev,
            t_full["w"]: w,
            t_full["c"]: y_rev if in_place else c_rev,
            t_full["alpha"]: alpha_cpu,
            t_full["beta"]: beta_cpu,
            t_full["y"]: y_rev,
        },
        ws_full,
    )
    torch.cuda.synchronize()
    assert_bitwise(snapshot({"sample": y_rev[1:2]}), want, "c96 batch reorder")


@pytest.mark.gpu_exclusive
def test_frost_fprop_scale_residual_graph_warm_refill():
    """Exercise the graph API source-stage warm refill (Rule 11) under persistent multi-wave launches."""
    import cutlass.utils as cutlass_utils
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    ncdhw = (4, 64, 24, 32, 32)
    out_shape = (4, 128, 24, 32, 32)
    image = make_input(ncdhw, torch.bfloat16, seed=2401)
    weight = make_input((128, 64, 1, 3, 3), torch.bfloat16, seed=2402)
    source = make_input(out_shape, torch.bfloat16, seed=2403)
    output = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda", memory_format=torch.channels_last_3d)

    graph, t, ws = _build_pinned(image, weight, out_shape, torch.bfloat16, epilogue=None)
    alpha_cpu = torch.tensor([2.0], dtype=torch.float32)
    beta_cpu = torch.tensor([-0.5], dtype=torch.float32)
    pack = {t["x"]: image, t["w"]: weight, t["c"]: source, t["alpha"]: alpha_cpu, t["beta"]: beta_cpu, t["y"]: output}

    with torch.backends.cudnn.flags(allow_tf32=False):
        padded = torch.nn.functional.pad(image.float(), (1, 1, 1, 1, 0, 0))
        acc = torch.nn.functional.conv3d(padded, weight.float())
        want = (2.0 * acc - 0.5 * source.float()).to(torch.bfloat16).permute(0, 2, 3, 4, 1).contiguous()

    max_clusters = cutlass_utils.HardwareInfo().get_max_active_clusters(2)
    work_items = (ncdhw[0] * ncdhw[2] * ncdhw[3] * ncdhw[4]) // (128 * 2)
    refills = max(1, work_items // max_clusters - 2)

    assert_warm_stress(
        StressCase(
            "frost_conv_fprop_graph_alpha_beta_source",
            lambda: graph.execute(pack, ws),
            {"y": output.permute(0, 2, 3, 4, 1)},
            min(work_items, max_clusters) * 2,
            refills,
            {"y": want},
        ),
        validation=stress_validation(cluster=2),
    )
