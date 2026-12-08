# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-tolerance, bit-exact tests for fused CuTe DSL NVFP4 QDQ and amax operations."""

from __future__ import annotations

from pathlib import Path
import inspect
import subprocess
import sys

import pytest
import torch

import cudnn
from cudnn.frost.buffers import cutedsl_requirement_error

from nvfp4_qdq_reference import (
    ALL_QDQ_CONFIGS,
    CORE_QDQ_CONFIGS,
    assert_bit_exact_f32,
    assert_bit_exact_half,
    config_id,
    make_test_tensor,
    nvfp4_qdq_reference,
    te_nvfp4_qdq_reference,
)

_dsl_error = cutedsl_requirement_error("NVFP4 QDQ", floor=(4, 8, 0), require_installed=True)
if _dsl_error is not None:
    pytest.skip(_dsl_error, allow_module_level=True)


def _active_cc() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability())


_CC = _active_cc()
requires_sm10x = pytest.mark.skipif(
    _CC not in ((10, 0), (10, 3), (10, 7)),
    reason="NVFP4 QDQ requires SM100, SM103, or SM107; found " + ("no CUDA" if _CC is None else f"SM{_CC[0]}{_CC[1]}"),
)


@pytest.mark.L0
def test_nvfp4_qdq_exposed_through_semantic_ops_namespace():
    expected = (
        "nvfp4_qdq_forward",
        "nvfp4_qdq_grouped_forward",
        "nvfp4_amax_forward",
        "nvfp4_amax_grouped_forward",
    )
    for name in expected:
        fn = getattr(cudnn.ops, name)
        assert inspect.isfunction(fn) and fn.__name__ == name
        assert name in cudnn.ops.__all__
    for forbidden in ("NVFP4QDQConfig", "NVFP4QDQErrorMode", "Nvfp4Qdq", "nvfp4_qdq_wrapper"):
        assert not hasattr(cudnn.ops, forbidden)


@pytest.mark.L0
@requires_sm10x
def test_nvfp4_qdq_declines_old_dsl_before_kernel_import():
    pkg_parent = str(Path(cudnn.__file__).resolve().parent.parent)
    probe = f"""
import sys
sys.path.insert(0, {pkg_parent!r})
import torch
from cudnn.frost import buffers
import cudnn.ops

buffers._DSL_STATE = (True, ("nvidia-cutlass-dsl", "4.6.2"))
x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
amax = torch.ones((), device="cuda", dtype=torch.float32)
for fn, args in (
    (cudnn.ops.nvfp4_qdq_forward, (x, amax)),
    (cudnn.ops.nvfp4_qdq_grouped_forward, ([x, x], [amax, amax])),
    (cudnn.ops.nvfp4_amax_forward, (x,)),
    (cudnn.ops.nvfp4_amax_grouped_forward, ([x, x],)),
):
    try:
        fn(*args)
    except ImportError as exc:
        assert "4.8.0" in str(exc) and "4.6.2" in str(exc), str(exc)
    else:
        raise AssertionError(f"{{fn.__name__}} accepted unsupported DSL 4.6.2")
assert "cudnn.quantize.nvfp4_qdq.kernels" not in sys.modules
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("shape", [(1, 16), (3, 48), (64, 128)], ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("mode", ["random", "boundary", "zeros", "maxes", "infs"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_bit_exact_core_L0(dtype, shape, mode, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor(shape, dtype, mode, device, seed=101)
    x_orig = x.clone()
    amax = cudnn.ops.nvfp4_amax_forward(x)
    ref_amax = torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32)
    assert_bit_exact_f32(amax, ref_amax, f"amax {dtype} {shape} {mode}")

    expected = nvfp4_qdq_reference(x, amax, **cfg)
    actual = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
    assert_bit_exact_half(actual, expected, f"qdq {dtype} {shape} {mode} {config_id(cfg)}")
    assert_bit_exact_half(x, x_orig, "input must not be mutated")


@requires_sm10x
@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("shape", [(1, 16), (17, 64), (128, 256), (64,), (2, 8, 64)], ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("mode", ["random", "boundary", "zeros", "maxes", "infs"])
@pytest.mark.parametrize("cfg", ALL_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_bit_exact_full_matrix_L1(dtype, shape, mode, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor(shape, dtype, mode, device, seed=202)
    amax = cudnn.ops.nvfp4_amax_forward(x)
    expected = nvfp4_qdq_reference(x, amax, **cfg)
    actual = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
    assert_bit_exact_half(actual, expected, f"full {dtype} {shape} {mode} {config_id(cfg)}")

    # Also verify auto-amax path (amax=None) produces identical bits.
    actual_auto = cudnn.ops.nvfp4_qdq_forward(x, **cfg)
    assert_bit_exact_half(actual_auto, expected, f"auto-amax {dtype} {shape} {mode} {config_id(cfg)}")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("mode", ["random", "boundary", "zeros", "maxes"])
@pytest.mark.parametrize("cfg", ALL_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_bit_exact_against_transformer_engine(dtype, mode, cfg):
    pytest.importorskip("transformer_engine.pytorch")
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor((35, 128), dtype, mode, device, seed=303)
    try:
        te_out, te_amax = te_nvfp4_qdq_reference(x, cfg)
    except TypeError as exc:
        pytest.skip(f"installed Transformer Engine lacks NVFP4 4over6 arguments: {exc}")

    amax = cudnn.ops.nvfp4_amax_forward(x)
    assert_bit_exact_f32(amax, te_amax, f"te amax {dtype} {mode} {config_id(cfg)}")

    actual = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
    ref = nvfp4_qdq_reference(x, amax, **cfg)
    assert_bit_exact_half(actual, te_out, f"cudnn vs TE {dtype} {mode} {config_id(cfg)}")
    assert_bit_exact_half(ref, te_out, f"torch ref vs TE {dtype} {mode} {config_id(cfg)}")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_preallocated_out_and_inplace(dtype, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor((32, 128), dtype, "boundary", device, seed=404)
    amax = cudnn.ops.nvfp4_amax_forward(x)
    expected = nvfp4_qdq_reference(x, amax, **cfg)

    disjoint = torch.full_like(x, float("nan"))
    ret = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg, out=disjoint)
    assert ret is disjoint
    assert_bit_exact_half(disjoint, expected, "disjoint out")

    # Exact in-place execution (out is input) is safe because each thread owns one 1x16 block.
    inplace = x.clone()
    ret_in = cudnn.ops.nvfp4_qdq_forward(inplace, amax, **cfg, out=inplace)
    assert ret_in is inplace
    assert_bit_exact_half(inplace, expected, "in-place out")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_16byte_aligned_fallback(dtype, cfg):
    """Exercise the 128-bit load/store fallback when pointers are 16-byte but not 32-byte aligned."""
    device = torch.device("cuda", torch.cuda.current_device())
    # Offset by 8 elements (16 bytes) so data_ptr() % 32 == 16.
    m, k = 16, 64
    storage = torch.empty(m * k + 8, dtype=dtype, device=device)
    x = storage[8:].view(m, k)
    x.copy_(make_test_tensor((m, k), dtype, "boundary", device, seed=505))
    assert x.is_contiguous() and x.data_ptr() % 16 == 0 and x.data_ptr() % 32 == 16

    amax = cudnn.ops.nvfp4_amax_forward(x)
    ref_amax = torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32)
    assert_bit_exact_f32(amax, ref_amax, "16B amax")

    expected = nvfp4_qdq_reference(x, amax, **cfg)
    actual = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
    assert_bit_exact_half(actual, expected, "16B single qdq")

    # Also test 16B-aligned output buffer and grouped paths.
    out_storage = torch.empty(m * k + 8, dtype=dtype, device=device)
    out_16 = out_storage[8:].view(m, k)
    assert out_16.data_ptr() % 32 == 16
    cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg, out=out_16)
    assert_bit_exact_half(out_16, expected, "16B out qdq")

    xs = [x, make_test_tensor((m, k), dtype, "random", device, seed=506)]
    amaxes = cudnn.ops.nvfp4_amax_grouped_forward(xs)
    grouped = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg)
    for idx, (got, w, a) in enumerate(zip(grouped, xs, amaxes, strict=True)):
        assert_bit_exact_half(got, nvfp4_qdq_reference(w, a, **cfg), f"16B grouped[{idx}]")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("num_experts", [0, 1, 2, 4, 8, 9, 12, 32])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_grouped_all_paths(dtype, num_experts, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    shape = (32, 128)
    modes = ("random", "boundary", "zeros", "maxes")
    xs = [make_test_tensor(shape, dtype, modes[i % len(modes)], device, seed=600 + i) for i in range(num_experts)]

    amaxes = cudnn.ops.nvfp4_amax_grouped_forward(xs)
    assert len(amaxes) == num_experts
    expected = [nvfp4_qdq_reference(w, a, **cfg) for w, a in zip(xs, amaxes, strict=True)]

    # 1. Default path (ptr_table=None): single / inline-8 / chunked inline-8.
    got_default = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg)
    assert len(got_default) == num_experts
    for idx, (got, want) in enumerate(zip(got_default, expected, strict=True)):
        assert_bit_exact_half(got, want, f"default E={num_experts}[{idx}]")

    # 2. Auto-amax path (amaxes=None, ptr_table=None).
    got_auto = cudnn.ops.nvfp4_qdq_grouped_forward(xs, **cfg)
    for idx, (got, want) in enumerate(zip(got_auto, expected, strict=True)):
        assert_bit_exact_half(got, want, f"auto-amax E={num_experts}[{idx}]")

    if num_experts > 0:
        # 3. Caller-owned pointer table path (single launch across all E experts).
        ptr_table = torch.tensor(
            [w.data_ptr() for w in xs] + [a.data_ptr() for a in amaxes],
            dtype=torch.int64,
            device=device,
        )
        got_meta = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, **cfg)
        for idx, (got, want) in enumerate(zip(got_meta, expected, strict=True)):
            assert_bit_exact_half(got, want, f"ptr_table E={num_experts}[{idx}]")

        # 4. Pointer table with amaxes=None (reads pre-populated amax addresses from ptr_table[E:2E]).
        got_meta_no_amaxes = cudnn.ops.nvfp4_qdq_grouped_forward(xs, None, ptr_table=ptr_table, **cfg)
        for idx, (got, want) in enumerate(zip(got_meta_no_amaxes, expected, strict=True)):
            assert_bit_exact_half(got, want, f"ptr_table(amaxes=None) E={num_experts}[{idx}]")

        # 5. Preallocated stacked out buffer and exact in-place stacked buffer.
        stacked_out = torch.full((num_experts, *shape), float("nan"), dtype=dtype, device=device)
        got_out = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, out=stacked_out, **cfg)
        for idx, (got, want) in enumerate(zip(got_out, expected, strict=True)):
            assert got.data_ptr() == stacked_out[idx].data_ptr()
            assert_bit_exact_half(got, want, f"stacked out E={num_experts}[{idx}]")

        inplace_stack = torch.stack(xs, dim=0).contiguous()
        inplace_views = list(inplace_stack.unbind(0))
        got_inplace = cudnn.ops.nvfp4_qdq_grouped_forward(inplace_views, amaxes, out=inplace_stack, **cfg)
        for idx, (got, want) in enumerate(zip(got_inplace, expected, strict=True)):
            assert_bit_exact_half(got, want, f"inplace stacked E={num_experts}[{idx}]")


@requires_sm10x
@pytest.mark.L0
@torch.inference_mode()
def test_nvfp4_qdq_grouped_heterogeneous_shapes():
    device = torch.device("cuda", torch.cuda.current_device())
    xs = [
        make_test_tensor((4, 32), torch.bfloat16, "random", device, seed=701),
        make_test_tensor((16, 64), torch.bfloat16, "boundary", device, seed=702),
        make_test_tensor((3, 48), torch.float16, "zeros", device, seed=703),
    ]
    amaxes = cudnn.ops.nvfp4_amax_grouped_forward(xs)
    for w, a in zip(xs, amaxes, strict=True):
        assert_bit_exact_f32(a, torch.linalg.vector_norm(w, ord=float("inf"), dtype=torch.float32))

    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}
    outputs = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg)
    for idx, (got, w, a) in enumerate(zip(outputs, xs, amaxes, strict=True)):
        assert_bit_exact_half(got, nvfp4_qdq_reference(w, a, **cfg), f"hetero[{idx}]")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@torch.inference_mode()
def test_nvfp4_amax_edge_values_bit_exact(dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    cases: list[tuple[str, torch.Tensor]] = []

    # All -0.0 -> must return +0.0 (0x00000000).
    neg_zeros = torch.full((4, 64), 0x8000, dtype=torch.uint16, device=device).view(dtype)
    cases.append(("neg_zeros", neg_zeros))

    # Smallest positive and negative subnormals (0x0001 and 0x8001).
    sub_pos = torch.zeros((4, 64), dtype=torch.uint16, device=device)
    sub_pos[2, 17] = 0x0001
    cases.append(("smallest_pos_subnormal", sub_pos.view(dtype)))

    sub_neg = torch.full((4, 64), 0x8000, dtype=torch.uint16, device=device)
    sub_neg[3, 63] = 0x8001
    cases.append(("smallest_neg_subnormal", sub_neg.view(dtype)))

    # Finite max, -inf, +inf, large shape (multi-CTA grid-stride).
    cases.append(("maxes", make_test_tensor((256, 512), dtype, "maxes", device, seed=801)))
    cases.append(("infs", make_test_tensor((64, 256), dtype, "infs", device, seed=802)))

    # Positive and negative NaN payloads must propagate as canonical quiet NaN 0x7FC00000.
    nan_pos = make_test_tensor((32, 128), dtype, "random", device, seed=803)
    nan_pos[19, 73] = float("nan")
    cases.append(("nan_pos", nan_pos))

    nan_neg = make_test_tensor((32, 128), dtype, "random", device, seed=804)
    nan_neg.view(torch.uint16)[7, 15] = 0xFFFF  # negative NaN payload
    cases.append(("nan_neg", nan_neg))

    nan_and_inf = make_test_tensor((32, 128), dtype, "infs", device, seed=805)
    nan_and_inf[12, 41] = float("nan")
    cases.append(("nan_and_inf", nan_and_inf))

    for name, x in cases:
        ref = torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32)
        got = cudnn.ops.nvfp4_amax_forward(x)
        assert_bit_exact_f32(got, ref, f"amax {dtype} {name}")

        # Preallocated out= poisoned with +inf before call must be overwritten cleanly.
        out = torch.full((), float("inf"), dtype=torch.float32, device=device)
        ret = cudnn.ops.nvfp4_amax_forward(x, out=out)
        assert ret is out
        assert_bit_exact_f32(out, ref, f"amax out= {dtype} {name}")

    # Grouped amax across 12 tensors (exercises multiple inline-8 chunks + preallocated out).
    group = [make_test_tensor((64, 128), dtype, "random", device, seed=810 + i) for i in range(12)]
    group[5][3, 7] = float("nan")
    group[9].view(torch.uint16).fill_(0x8000)
    out_buf = torch.full((12,), float("inf"), dtype=torch.float32, device=device)
    got_group = cudnn.ops.nvfp4_amax_grouped_forward(group, out=out_buf)
    for idx, (got, w) in enumerate(zip(got_group, group, strict=True)):
        ref = torch.linalg.vector_norm(w, ord=float("inf"), dtype=torch.float32)
        assert_bit_exact_f32(got, ref, f"grouped amax[{idx}] {dtype}")


@requires_sm10x
@pytest.mark.L0
@torch.inference_mode()
def test_nvfp4_qdq_runs_on_current_stream():
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}
    x = make_test_tensor((64, 1024), torch.bfloat16, "boundary", device, seed=901)
    expected = cudnn.ops.nvfp4_qdq_forward(x, **cfg)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        y = torch.zeros_like(x)
        torch.cuda._sleep(50_000_000)  # keep copy pending on side stream when QDQ enqueues
        y.copy_(x)
        got = cudnn.ops.nvfp4_qdq_forward(y, **cfg)
    torch.cuda.current_stream(device).wait_stream(side)
    side.synchronize()
    assert_bit_exact_half(got, expected, "side stream ordering")


@requires_sm10x
@pytest.mark.L0
@torch.inference_mode()
def test_nvfp4_qdq_cuda_graph_capture_and_replay():
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}

    def _capture_and_check(run_fn, inputs_to_mutate, new_values):
        # Warm up outside capture so all specializations are compiled and cached.
        warm = run_fn()
        torch.cuda.synchronize(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    captured_out = run_fn()
            torch.cuda.current_stream(device).wait_stream(stream)
            # Mutate input storage in place and replay the captured graph.
            for buf, val in zip(inputs_to_mutate, new_values, strict=True):
                buf.copy_(val)
            graph.replay()
            torch.cuda.synchronize(device)
            expected = run_fn()
            if isinstance(captured_out, torch.Tensor):
                assert_bit_exact_half(captured_out, expected, "graph replay single")
            else:
                for i, (g, e) in enumerate(zip(captured_out, expected, strict=True)):
                    assert_bit_exact_half(g, e, f"graph replay[{i}]")
        finally:
            graph.reset()
            del warm

    # 1. Single tensor (with auto-amax inside capture!).
    x1 = make_test_tensor((32, 128), torch.bfloat16, "random", device, seed=1001)
    x1_new = make_test_tensor((32, 128), torch.bfloat16, "boundary", device, seed=1002)
    _capture_and_check(lambda: cudnn.ops.nvfp4_qdq_forward(x1, **cfg), [x1], [x1_new])

    # 2. Grouped inline (E=4, ptr_table=None).
    xs4 = [make_test_tensor((32, 128), torch.bfloat16, "random", device, seed=1010 + i) for i in range(4)]
    xs4_new = [make_test_tensor((32, 128), torch.bfloat16, "boundary", device, seed=1020 + i) for i in range(4)]
    _capture_and_check(lambda: cudnn.ops.nvfp4_qdq_grouped_forward(xs4, **cfg), xs4, xs4_new)

    # 3. Grouped chunked (E=10, ptr_table=None, zero H2D copies).
    xs10 = [make_test_tensor((16, 128), torch.bfloat16, "random", device, seed=1030 + i) for i in range(10)]
    xs10_new = [make_test_tensor((16, 128), torch.bfloat16, "boundary", device, seed=1050 + i) for i in range(10)]
    _capture_and_check(lambda: cudnn.ops.nvfp4_qdq_grouped_forward(xs10, **cfg), xs10, xs10_new)

    # 4. Grouped ptr_table (E=10, single launch with preallocated amax buffer updated inside capture).
    amax_buf = torch.empty(10, dtype=torch.float32, device=device)
    amax_views = list(amax_buf.unbind(0))
    ptr_table = torch.tensor(
        [w.data_ptr() for w in xs10] + [a.data_ptr() for a in amax_views],
        dtype=torch.int64,
        device=device,
    )

    def _run_meta():
        cudnn.ops.nvfp4_amax_grouped_forward(xs10, out=amax_buf)
        return cudnn.ops.nvfp4_qdq_grouped_forward(xs10, None, ptr_table=ptr_table, **cfg)

    xs10_new2 = [make_test_tensor((16, 128), torch.bfloat16, "random", device, seed=1070 + i) for i in range(10)]
    _capture_and_check(_run_meta, xs10, xs10_new2)


@requires_sm10x
@pytest.mark.L0
def test_nvfp4_qdq_unwarmed_capture_raises():
    pkg_parent = str(Path(cudnn.__file__).resolve().parent.parent)
    probe = f"""
import sys
sys.path.insert(0, {pkg_parent!r})
import torch
import cudnn.ops

device = torch.device("cuda", torch.cuda.current_device())
x = torch.randn(16, 64, dtype=torch.bfloat16, device=device)
amax = torch.ones((), dtype=torch.float32, device=device)
stream = torch.cuda.Stream(device=device)
graph = torch.cuda.CUDAGraph()
try:
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            cudnn.ops.nvfp4_qdq_forward(x, amax)
except RuntimeError as exc:
    assert "Warm up" in str(exc), str(exc)
else:
    raise AssertionError("unwarmed CUDA graph capture unexpectedly succeeded")
finally:
    graph.reset()
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@requires_sm10x
@pytest.mark.L0
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires at least two CUDA devices")
@torch.inference_mode()
def test_nvfp4_qdq_non_current_device_restores_context():
    primary = torch.cuda.current_device()
    secondary = (primary + 1) % torch.cuda.device_count()
    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}

    with torch.cuda.device(primary):
        with torch.cuda.device(secondary):
            dev2 = torch.device("cuda", secondary)
            x = make_test_tensor((32, 128), torch.bfloat16, "boundary", dev2, seed=1101)
            xs = [make_test_tensor((32, 128), torch.bfloat16, "random", dev2, seed=1102 + i) for i in range(4)]

        assert torch.cuda.current_device() == primary
        amax = cudnn.ops.nvfp4_amax_forward(x)
        assert torch.cuda.current_device() == primary
        assert amax.device == dev2
        assert_bit_exact_f32(amax, torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32))

        out = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
        assert torch.cuda.current_device() == primary
        assert out.device == dev2
        assert_bit_exact_half(out, nvfp4_qdq_reference(x, amax, **cfg), "cross-device single")

        amaxes = cudnn.ops.nvfp4_amax_grouped_forward(xs)
        assert torch.cuda.current_device() == primary
        outs = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg)
        assert torch.cuda.current_device() == primary
        for idx, (got, w, a) in enumerate(zip(outs, xs, amaxes, strict=True)):
            assert got.device == dev2
            assert_bit_exact_half(got, nvfp4_qdq_reference(w, a, **cfg), f"cross-device grouped[{idx}]")


@requires_sm10x
@pytest.mark.L0
def test_nvfp4_qdq_validation_errors():
    device = torch.device("cuda", torch.cuda.current_device())
    good = torch.randn((4, 32), dtype=torch.bfloat16, device=device)
    amax = torch.ones((), dtype=torch.float32, device=device)

    # Device / dtype / rank / contiguity / alignment / shape checks.
    with pytest.raises(ValueError, match="CUDA"):
        cudnn.ops.nvfp4_qdq_forward(good.cpu(), amax.cpu())
    with pytest.raises(TypeError, match="BF16 and FP16"):
        cudnn.ops.nvfp4_qdq_forward(good.float(), amax)
    with pytest.raises(ValueError, match="rank >= 1"):
        cudnn.ops.nvfp4_qdq_forward(torch.tensor(1.0, dtype=torch.bfloat16, device=device), amax)
    with pytest.raises(ValueError, match="contiguous"):
        cudnn.ops.nvfp4_qdq_forward(good.transpose(0, 1), amax)
    with pytest.raises(ValueError, match="divisible by 16"):
        cudnn.ops.nvfp4_qdq_forward(torch.randn((4, 24), dtype=torch.bfloat16, device=device), amax)
    with pytest.raises(ValueError, match="empty"):
        cudnn.ops.nvfp4_qdq_forward(torch.empty((0, 32), dtype=torch.bfloat16, device=device), amax)

    misaligned = torch.randn(33, dtype=torch.bfloat16, device=device)[1:].view(2, 16)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte-aligned"):
        cudnn.ops.nvfp4_qdq_forward(misaligned, amax)
    with pytest.raises(ValueError, match="16-byte-aligned"):
        cudnn.ops.nvfp4_amax_forward(misaligned)

    # Amax checks.
    with pytest.raises(ValueError, match="CUDA device"):
        cudnn.ops.nvfp4_qdq_forward(good, amax.cpu())
    with pytest.raises(TypeError, match="1-element FP32"):
        cudnn.ops.nvfp4_qdq_forward(good, amax.to(torch.bfloat16))
    with pytest.raises(TypeError, match="1-element FP32"):
        cudnn.ops.nvfp4_qdq_forward(good, torch.ones((2,), dtype=torch.float32, device=device))

    # Config checks.
    with pytest.raises(ValueError, match="256 or 448"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=True, e4m3_max=128)
    with pytest.raises(ValueError, match="use_4over6=True"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=False, e4m3_max=256)
    with pytest.raises(ValueError, match="use_4over6=True"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=False, error_use_fast_math=True)
    with pytest.raises(ValueError, match="MAE.*MSE"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=True, error_mode="L2")

    # Partial overlap and cross-expert overlap checks for out=.
    buf = torch.randn((8, 32), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="overlaps"):
        cudnn.ops.nvfp4_qdq_forward(buf[0:4], amax, out=buf[2:6])

    stack = torch.randn((2, 4, 32), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="overlaps"):
        # Reversed slices alias the wrong expert slots -> cross-expert data race.
        cudnn.ops.nvfp4_qdq_grouped_forward([stack[1], stack[0]], [amax, amax], out=stack)

    # Grouped / ptr_table checks.
    with pytest.raises(TypeError, match="sequence of tensors"):
        cudnn.ops.nvfp4_qdq_grouped_forward(good)
    with pytest.raises(TypeError, match="sequence of tensors"):
        cudnn.ops.nvfp4_amax_grouped_forward(good)
    with pytest.raises(ValueError, match="equal counts"):
        cudnn.ops.nvfp4_qdq_grouped_forward([good, good], [amax])
    with pytest.raises(TypeError, match="int64"):
        cudnn.ops.nvfp4_qdq_grouped_forward([good, good], [amax, amax], ptr_table=torch.zeros(4, dtype=torch.int32, device=device))
    with pytest.raises(ValueError, match="4 int64 entries"):
        cudnn.ops.nvfp4_qdq_grouped_forward([good, good], [amax, amax], ptr_table=torch.zeros(2, dtype=torch.int64, device=device))
    with pytest.raises(ValueError, match="share device, dtype, and shape"):
        other = torch.randn((8, 32), dtype=torch.bfloat16, device=device)
        cudnn.ops.nvfp4_qdq_grouped_forward([good, other], [amax, amax], ptr_table=torch.zeros(4, dtype=torch.int64, device=device))
