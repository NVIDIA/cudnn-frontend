# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-tolerance, bit-exact tests for fused CuTe DSL NVFP4 QDQ operations."""

from __future__ import annotations

import inspect
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import cudnn
from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_requirement_error
from cudnn.quantize.nvfp4_qdq.api import (
    NVFP4_QDQ_ARCHS,
    _compute_amaxes_on_current_device,
    _cutedsl_support_error,
)
from determinism_utils import assert_bitwise, assert_replays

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


def _device_support_error(device_index: int) -> str | None:
    cc = tuple(torch.cuda.get_device_capability(device_index))
    if cc not in NVFP4_QDQ_ARCHS:
        names = ", ".join(f"SM{major}{minor}" for major, minor in NVFP4_QDQ_ARCHS)
        return f"NVFP4 QDQ requires one of {names}; found SM{cc[0]}{cc[1]}."
    return _cutedsl_support_error("NVFP4 QDQ", cc)


def _active_support_error() -> str | None:
    if not torch.cuda.is_available():
        return "NVFP4 QDQ requires CUDA"
    return _device_support_error(torch.cuda.current_device())


_RUNTIME_SUPPORT_ERROR = _active_support_error()
requires_sm10x = pytest.mark.skipif(
    _RUNTIME_SUPPORT_ERROR is not None,
    reason=_RUNTIME_SUPPORT_ERROR or "",
)


def _ref_amax(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32)


def _internal_amax(xs: list[torch.Tensor]) -> torch.Tensor:
    first = xs[0]
    ptrs = tuple(t.data_ptr() for t in xs)
    ptr_or = 0
    for ptr in ptrs:
        ptr_or |= ptr
    sm_count = torch.cuda.get_device_properties(first.device).multi_processor_count
    return _compute_amaxes_on_current_device(
        ptrs,
        device=first.device,
        device_index=first.device.index,
        sm_count=sm_count,
        is_bfloat16=first.dtype == torch.bfloat16,
        blocks_per_weight=first.numel() // 16,
        align32=(ptr_or & 31) == 0,
    )


@pytest.mark.host_only_test
@pytest.mark.L0
def test_nvfp4_qdq_exposed_through_semantic_ops_namespace():
    expected = ("nvfp4_qdq_forward", "nvfp4_qdq_grouped_forward")
    for name in expected:
        fn = getattr(cudnn.ops, name)
        assert inspect.isfunction(fn) and fn.__name__ == name
        assert name in cudnn.ops.__all__
    for forbidden in (
        "nvfp4_amax_forward",
        "nvfp4_amax_grouped_forward",
        "NVFP4QDQConfig",
        "NVFP4QDQErrorMode",
        "Nvfp4Qdq",
        "nvfp4_qdq_wrapper",
    ):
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
    (cudnn.ops.nvfp4_qdq_forward, (x,)),
    (cudnn.ops.nvfp4_qdq_grouped_forward, ([x, x], [amax, amax])),
    (cudnn.ops.nvfp4_qdq_grouped_forward, ([x, x],)),
):
    try:
        fn(*args)
    except ImportError as exc:
        assert "4.8.0" in str(exc) and "4.6.2" in str(exc), str(exc)
    else:
        raise AssertionError(f"{{fn.__name__}} accepted unsupported DSL 4.6.2")
assert "cudnn.quantize.nvfp4_qdq.cutedsl.kernels" not in sys.modules
assert "cudnn.quantize.nvfp4_qdq.cutedsl" not in sys.modules
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.L0
@requires_sm10x
def test_nvfp4_qdq_declines_sm107_below_cuda134_compiler_before_kernel_import():
    pkg_parent = str(Path(cudnn.__file__).resolve().parent.parent)
    probe = f"""
import sys
sys.path.insert(0, {pkg_parent!r})
import torch
import cudnn.ops
from cudnn.quantize.nvfp4_qdq import api

api._device_meta = lambda _idx: ((10, 7), 148)
api._dsl_compiler_version = lambda: (13, 3)
api.cutedsl_arch_requirement_error = lambda _cc: None
x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
amax = torch.ones((), device="cuda", dtype=torch.float32)
try:
    cudnn.ops.nvfp4_qdq_forward(x, amax)
except ImportError as exc:
    assert "SM107" in str(exc) and "13.4" in str(exc) and "13.3" in str(exc), str(exc)
else:
    raise AssertionError("nvfp4_qdq_forward accepted SM107 with CUDA 13.3 DSL compiler")
assert "cudnn.quantize.nvfp4_qdq.cutedsl.kernels" not in sys.modules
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
    amax = _ref_amax(x)

    expected = nvfp4_qdq_reference(x, amax, **cfg)
    (actual,) = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
    assert_bit_exact_half(actual, expected, f"qdq {dtype} {shape} {mode} {config_id(cfg)}")

    # Auto-amax path (amax=None) must produce bit-identical output via the internal amax kernel.
    (actual_auto,) = cudnn.ops.nvfp4_qdq_forward(x, **cfg)
    assert_bit_exact_half(actual_auto, expected, f"auto-amax {dtype} {shape} {mode} {config_id(cfg)}")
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
    amax = _ref_amax(x)
    expected = nvfp4_qdq_reference(x, amax, **cfg)
    (actual,) = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
    assert_bit_exact_half(actual, expected, f"full {dtype} {shape} {mode} {config_id(cfg)}")

    (actual_auto,) = cudnn.ops.nvfp4_qdq_forward(x, **cfg)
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
    else:
        internal_amax = _internal_amax([x]).squeeze(0)
        assert_bit_exact_f32(internal_amax, te_amax, f"te amax {dtype} {mode} {config_id(cfg)}")

        (actual,) = cudnn.ops.nvfp4_qdq_forward(x, internal_amax, **cfg)
        (actual_auto,) = cudnn.ops.nvfp4_qdq_forward(x, **cfg)
        ref = nvfp4_qdq_reference(x, internal_amax, **cfg)
        assert_bit_exact_half(actual, te_out, f"cudnn vs TE {dtype} {mode} {config_id(cfg)}")
        assert_bit_exact_half(actual_auto, te_out, f"cudnn(auto-amax) vs TE {dtype} {mode} {config_id(cfg)}")
        assert_bit_exact_half(ref, te_out, f"torch ref vs TE {dtype} {mode} {config_id(cfg)}")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_preallocated_out_and_inplace(dtype, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor((32, 128), dtype, "boundary", device, seed=404)
    amax = _ref_amax(x)
    expected = nvfp4_qdq_reference(x, amax, **cfg)

    disjoint = torch.full_like(x, float("nan"))
    ret = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg, out=disjoint)
    assert isinstance(ret, TupleDict) and ret["out"] is disjoint
    assert_bit_exact_half(disjoint, expected, "disjoint out")

    # Exact in-place execution (out is input) is safe because each thread owns one 1x16 block.
    inplace = x.clone()
    ret_in = cudnn.ops.nvfp4_qdq_forward(inplace, amax, **cfg, out=inplace)
    assert isinstance(ret_in, TupleDict) and ret_in["out"] is inplace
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

    amax = _ref_amax(x)
    assert_bit_exact_f32(_internal_amax([x]).squeeze(0), amax, "16B internal amax")

    expected = nvfp4_qdq_reference(x, amax, **cfg)
    (actual,) = cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)
    assert_bit_exact_half(actual, expected, "16B single qdq")
    assert_bit_exact_half(cudnn.ops.nvfp4_qdq_forward(x, **cfg)["out"], expected, "16B single qdq auto-amax")

    # Also test 16B-aligned output buffer and grouped paths.
    out_storage = torch.empty(m * k + 8, dtype=dtype, device=device)
    out_16 = out_storage[8:].view(m, k)
    assert out_16.data_ptr() % 32 == 16
    cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg, out=out_16)
    assert_bit_exact_half(out_16, expected, "16B out qdq")

    xs = [x, make_test_tensor((m, k), dtype, "random", device, seed=506)]
    (grouped,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs, **cfg)
    for idx, (got, w) in enumerate(zip(grouped, xs, strict=True)):
        assert_bit_exact_half(got, nvfp4_qdq_reference(w, _ref_amax(w), **cfg), f"16B grouped[{idx}]")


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

    amaxes = [_ref_amax(w) for w in xs]
    expected = [nvfp4_qdq_reference(w, a, **cfg) for w, a in zip(xs, amaxes, strict=True)]

    # 1. Default path (ptr_table=None): single / inline-8 / chunked inline-8.
    (got_default,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg)
    assert len(got_default) == num_experts
    for idx, (got, want) in enumerate(zip(got_default, expected, strict=True)):
        assert_bit_exact_half(got, want, f"default E={num_experts}[{idx}]")

    # 2. Auto-amax path (amaxes=None, ptr_table=None) using internal batched amax kernel.
    (got_auto,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs, **cfg)
    for idx, (got, want) in enumerate(zip(got_auto, expected, strict=True)):
        assert_bit_exact_half(got, want, f"auto-amax E={num_experts}[{idx}]")

    if num_experts > 0:
        # 3. Caller-owned pointer table path (single launch across all E experts).
        ptr_table = torch.tensor(
            [w.data_ptr() for w in xs] + [a.data_ptr() for a in amaxes],
            dtype=torch.int64,
            device=device,
        )
        (got_meta,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, **cfg)
        for idx, (got, want) in enumerate(zip(got_meta, expected, strict=True)):
            assert_bit_exact_half(got, want, f"ptr_table E={num_experts}[{idx}]")

        # 4. Pointer table with amaxes=None (reads pre-populated amax addresses from ptr_table[E:2E]).
        (got_meta_no_amaxes,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs, None, ptr_table=ptr_table, **cfg)
        for idx, (got, want) in enumerate(zip(got_meta_no_amaxes, expected, strict=True)):
            assert_bit_exact_half(got, want, f"ptr_table(amaxes=None) E={num_experts}[{idx}]")

        # 5. Preallocated stacked out buffer and exact in-place stacked buffer.
        stacked_out = torch.full((num_experts, *shape), float("nan"), dtype=dtype, device=device)
        (got_out,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, out=stacked_out, **cfg)
        for idx, (got, want) in enumerate(zip(got_out, expected, strict=True)):
            assert got.data_ptr() == stacked_out[idx].data_ptr()
            assert_bit_exact_half(got, want, f"stacked out E={num_experts}[{idx}]")

        inplace_stack = torch.stack(xs, dim=0).contiguous()
        inplace_views = list(inplace_stack.unbind(0))
        (got_inplace,) = cudnn.ops.nvfp4_qdq_grouped_forward(inplace_views, amaxes, out=inplace_stack, **cfg)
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
    amaxes = [_ref_amax(w) for w in xs]
    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}

    for got_list, label in (
        (cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg)["outputs"], "hetero explicit"),
        (cudnn.ops.nvfp4_qdq_grouped_forward(xs, **cfg)["outputs"], "hetero auto-amax"),
    ):
        for idx, (got, w, a) in enumerate(zip(got_list, xs, amaxes, strict=True)):
            assert_bit_exact_half(got, nvfp4_qdq_reference(w, a, **cfg), f"{label}[{idx}]")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@torch.inference_mode()
def test_internal_amax_edge_values_bit_exact(dtype):
    """Verify the private amax kernel used by ``amax=None`` across -0.0, subnormals, maxes, inf, and NaN."""
    device = torch.device("cuda", torch.cuda.current_device())
    cases: list[tuple[str, torch.Tensor]] = []

    neg_zeros = torch.full((4, 64), 0x8000, dtype=torch.uint16, device=device).view(dtype)
    cases.append(("neg_zeros", neg_zeros))

    sub_pos = torch.zeros((4, 64), dtype=torch.uint16, device=device)
    sub_pos[2, 17] = 0x0001
    cases.append(("smallest_pos_subnormal", sub_pos.view(dtype)))

    sub_neg = torch.full((4, 64), 0x8000, dtype=torch.uint16, device=device)
    sub_neg[3, 63] = 0x8001
    cases.append(("smallest_neg_subnormal", sub_neg.view(dtype)))

    cases.append(("maxes", make_test_tensor((256, 512), dtype, "maxes", device, seed=801)))
    cases.append(("infs", make_test_tensor((64, 256), dtype, "infs", device, seed=802)))

    nan_pos = make_test_tensor((32, 128), dtype, "random", device, seed=803)
    nan_pos[19, 73] = float("nan")
    cases.append(("nan_pos", nan_pos))

    nan_neg = make_test_tensor((32, 128), dtype, "random", device, seed=804)
    nan_neg.view(torch.uint16)[7, 15] = 0xFFFF
    cases.append(("nan_neg", nan_neg))

    nan_and_inf = make_test_tensor((32, 128), dtype, "infs", device, seed=805)
    nan_and_inf[12, 41] = float("nan")
    cases.append(("nan_and_inf", nan_and_inf))

    for name, x in cases:
        ref = _ref_amax(x)
        got = _internal_amax([x]).squeeze(0)
        assert_bit_exact_f32(got, ref, f"internal amax {dtype} {name}")

    # Batched internal amax across 12 tensors (multiple inline-8 chunks).
    group = [make_test_tensor((64, 128), dtype, "random", device, seed=810 + i) for i in range(12)]
    group[5][3, 7] = float("nan")
    group[9].view(torch.uint16).fill_(0x8000)
    got_group = _internal_amax(group).unbind(0)
    for idx, (got, w) in enumerate(zip(got_group, group, strict=True)):
        assert_bit_exact_f32(got, _ref_amax(w), f"internal batched amax[{idx}] {dtype}")


@requires_sm10x
@pytest.mark.L0
@torch.inference_mode()
def test_nvfp4_qdq_runs_on_current_stream():
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}
    x = make_test_tensor((64, 1024), torch.bfloat16, "boundary", device, seed=901)
    (expected,) = cudnn.ops.nvfp4_qdq_forward(x, **cfg)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        y = torch.zeros_like(x)
        torch.cuda._sleep(50_000_000)  # keep copy pending on side stream when QDQ enqueues
        y.copy_(x)
        (got,) = cudnn.ops.nvfp4_qdq_forward(y, **cfg)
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
        run_fn()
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

    # 1. Single tensor (with auto-amax inside capture!).
    x1 = make_test_tensor((32, 128), torch.bfloat16, "random", device, seed=1001)
    x1_new = make_test_tensor((32, 128), torch.bfloat16, "boundary", device, seed=1002)
    _capture_and_check(lambda: cudnn.ops.nvfp4_qdq_forward(x1, **cfg)["out"], [x1], [x1_new])

    # 2. Grouped inline (E=4, ptr_table=None).
    xs4 = [make_test_tensor((32, 128), torch.bfloat16, "random", device, seed=1010 + i) for i in range(4)]
    xs4_new = [make_test_tensor((32, 128), torch.bfloat16, "boundary", device, seed=1020 + i) for i in range(4)]
    _capture_and_check(lambda: cudnn.ops.nvfp4_qdq_grouped_forward(xs4, **cfg)["outputs"], xs4, xs4_new)

    # 3. Grouped chunked (E=10, ptr_table=None, zero H2D copies).
    xs10 = [make_test_tensor((16, 128), torch.bfloat16, "random", device, seed=1030 + i) for i in range(10)]
    xs10_new = [make_test_tensor((16, 128), torch.bfloat16, "boundary", device, seed=1050 + i) for i in range(10)]
    _capture_and_check(lambda: cudnn.ops.nvfp4_qdq_grouped_forward(xs10, **cfg)["outputs"], xs10, xs10_new)

    # 4. Grouped ptr_table (E=10, single launch with preallocated amaxes updated inside capture).
    amax_buf = torch.stack([_ref_amax(w) for w in xs10], dim=0).contiguous()
    amax_views = list(amax_buf.unbind(0))
    ptr_table = torch.tensor(
        [w.data_ptr() for w in xs10] + [a.data_ptr() for a in amax_views],
        dtype=torch.int64,
        device=device,
    )

    def _run_meta():
        for i, w in enumerate(xs10):
            amax_buf[i].copy_(torch.linalg.vector_norm(w, ord=float("inf"), dtype=torch.float32))
        return cudnn.ops.nvfp4_qdq_grouped_forward(xs10, None, ptr_table=ptr_table, **cfg)["outputs"]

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
    secondary = next(
        (idx for idx in range(torch.cuda.device_count()) if idx != primary and _device_support_error(idx) is None),
        None,
    )
    if secondary is None:
        pytest.skip("requires a second CUDA device that satisfies NVFP4 QDQ hardware and runtime requirements")
    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}

    with torch.cuda.device(primary):
        with torch.cuda.device(secondary):
            dev2 = torch.device("cuda", secondary)
            x = make_test_tensor((32, 128), torch.bfloat16, "boundary", dev2, seed=1101)
            xs = [make_test_tensor((32, 128), torch.bfloat16, "random", dev2, seed=1102 + i) for i in range(4)]

        assert torch.cuda.current_device() == primary
        (out,) = cudnn.ops.nvfp4_qdq_forward(x, **cfg)
        assert torch.cuda.current_device() == primary
        assert out.device == dev2
        assert_bit_exact_half(out, nvfp4_qdq_reference(x, _ref_amax(x), **cfg), "cross-device single")

        (outs,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs, **cfg)
        assert torch.cuda.current_device() == primary
        for idx, (got, w) in enumerate(zip(outs, xs, strict=True)):
            assert got.device == dev2
            assert_bit_exact_half(got, nvfp4_qdq_reference(w, _ref_amax(w), **cfg), f"cross-device grouped[{idx}]")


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

    # Amax checks.
    with pytest.raises(ValueError, match="CUDA device"):
        cudnn.ops.nvfp4_qdq_forward(good, amax.cpu())
    with pytest.raises(TypeError, match="1-element FP32"):
        cudnn.ops.nvfp4_qdq_forward(good, amax.to(torch.bfloat16))
    with pytest.raises(TypeError, match="1-element FP32"):
        cudnn.ops.nvfp4_qdq_forward(good, torch.ones((2,), dtype=torch.float32, device=device))

    # Config checks (including non-int / CUDA scalar tensor e4m3_max with zero D2H sync).
    with pytest.raises(ValueError, match="256 or 448"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=True, e4m3_max=128)
    with pytest.raises(TypeError, match="int"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=True, e4m3_max=True)
    cuda_scalar_e4m3 = torch.tensor(256, dtype=torch.int64, device=device)
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(TypeError, match="int"):
            cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=True, e4m3_max=cuda_scalar_e4m3)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    with pytest.raises(ValueError, match="use_4over6=True"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=False, e4m3_max=256)
    with pytest.raises(ValueError, match="use_4over6=True"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=False, error_use_fast_math=True)
    with pytest.raises(ValueError, match="MAE.*MSE"):
        cudnn.ops.nvfp4_qdq_forward(good, amax, use_4over6=True, error_mode="L2")

    # Partial overlap, cross-expert overlap, and amax/ptr_table overlap checks for out=.
    buf = torch.randn((8, 32), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="overlaps"):
        cudnn.ops.nvfp4_qdq_forward(buf[0:4], amax, out=buf[2:6])

    overlap_amax = buf[0, :2].view(torch.float32).reshape(())
    with pytest.raises(ValueError, match="overlaps amax"):
        cudnn.ops.nvfp4_qdq_forward(good, overlap_amax, out=buf[0:4])
    with pytest.raises(ValueError, match="overlaps amax"):
        cudnn.ops.nvfp4_qdq_forward(buf[0:4], overlap_amax, out=buf[0:4])

    stack = torch.randn((2, 4, 32), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="overlaps"):
        # Reversed slices alias the wrong expert slots -> cross-expert data race.
        cudnn.ops.nvfp4_qdq_grouped_forward([stack[1], stack[0]], [amax, amax], out=stack)

    overlap_group_amax = stack[1, 0, :2].view(torch.float32).reshape(())
    with pytest.raises(ValueError, match="overlaps amaxes"):
        cudnn.ops.nvfp4_qdq_grouped_forward([good, good], [amax, overlap_group_amax], out=stack)

    overlap_ptr_table = stack.view(torch.int64).reshape(-1)[:4]
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(ValueError, match="overlaps ptr_table"):
            cudnn.ops.nvfp4_qdq_grouped_forward([good, good], None, ptr_table=overlap_ptr_table, out=stack)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    # Grouped / ptr_table checks.
    with pytest.raises(TypeError, match="sequence of tensors"):
        cudnn.ops.nvfp4_qdq_grouped_forward(good)
    with pytest.raises(ValueError, match="equal counts"):
        cudnn.ops.nvfp4_qdq_grouped_forward([good, good], [amax])
    with pytest.raises(TypeError, match="int64"):
        cudnn.ops.nvfp4_qdq_grouped_forward([good, good], [amax, amax], ptr_table=torch.zeros(4, dtype=torch.int32, device=device))
    with pytest.raises(ValueError, match="4 int64 entries"):
        cudnn.ops.nvfp4_qdq_grouped_forward([good, good], [amax, amax], ptr_table=torch.zeros(2, dtype=torch.int64, device=device))
    with pytest.raises(ValueError, match="share device, dtype, and shape"):
        other = torch.randn((8, 32), dtype=torch.bfloat16, device=device)
        cudnn.ops.nvfp4_qdq_grouped_forward([good, other], [amax, amax], ptr_table=torch.zeros(4, dtype=torch.int64, device=device))

    # Lazy negative views (torch._neg_view) must be declined across all raw-pointer operands.
    fp16_pos = torch.full((2, 16), 2.0, dtype=torch.float16, device=device)
    neg_view = torch._neg_view(fp16_pos)
    assert neg_view.is_contiguous() and neg_view.is_neg()
    with pytest.raises(ValueError, match="negative.*view"):
        cudnn.ops.nvfp4_qdq_forward(neg_view, amax)
    with pytest.raises(ValueError, match="negative.*view"):
        cudnn.ops.nvfp4_qdq_forward(fp16_pos, torch._neg_view(amax))
    with pytest.raises(ValueError, match="negative.*view"):
        cudnn.ops.nvfp4_qdq_forward(fp16_pos, amax, out=torch._neg_view(torch.empty_like(fp16_pos)))
    with pytest.raises(ValueError, match="negative.*view"):
        cudnn.ops.nvfp4_qdq_grouped_forward([fp16_pos, neg_view], [amax, amax])
    neg_ptr_table = torch._neg_view(torch.tensor([fp16_pos.data_ptr()] * 2 + [amax.data_ptr()] * 2, dtype=torch.int64, device=device))
    with pytest.raises(ValueError, match="negative.*view"):
        cudnn.ops.nvfp4_qdq_grouped_forward([fp16_pos, fp16_pos], None, ptr_table=neg_ptr_table)
    (resolved_out,) = cudnn.ops.nvfp4_qdq_forward(neg_view.resolve_neg())
    assert_bit_exact_half(resolved_out, torch.full_like(fp16_pos, -2.0), "resolved negative view")


@requires_sm10x
@pytest.mark.L0
@torch.inference_mode()
def test_nvfp4_qdq_grouped_stacked_output_exceeds_int32_numel():
    """Grouped stacked outputs with >= 2^31 total elements (e.g. 128 x 4096 x 4096) succeed across 64-bit offsets."""
    device = torch.device("cuda", torch.cuda.current_device())
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 7 * 1024**3:
        pytest.skip(f"requires >= 7 GiB free GPU memory for 2^31-element stacked output boundary check; found {free_bytes / 1024**3:.1f} GiB")

    # Allocate one 4 GiB (2^31 BF16 elements) buffer reused across both ptr_table (E=128) and inline (E=8) paths.
    # Place distinct sentinel blocks at the first and last 1x16 blocks of each expert and compare against
    # single-block QDQ at fixed amax so peak PyTorch allocation stays ~5.0 GiB (well below the 7 GiB guard).
    flat_out = torch.empty(1 << 31, dtype=torch.bfloat16, device=device)
    amax = torch.tensor(6.0, dtype=torch.float32, device=device)
    head_a = make_test_tensor((1, 16), torch.bfloat16, "boundary", device, seed=1701).clamp(-6.0, 6.0)
    tail_a = make_test_tensor((1, 16), torch.bfloat16, "random", device, seed=1702).clamp(-6.0, 6.0)
    head_b = make_test_tensor((1, 16), torch.bfloat16, "random", device, seed=1703).clamp(-6.0, 6.0)
    tail_b = make_test_tensor((1, 16), torch.bfloat16, "boundary", device, seed=1704).clamp(-6.0, 6.0)
    (exp_head_a,) = cudnn.ops.nvfp4_qdq_forward(head_a, amax)
    (exp_tail_a,) = cudnn.ops.nvfp4_qdq_forward(tail_a, amax)
    (exp_head_b,) = cudnn.ops.nvfp4_qdq_forward(head_b, amax)
    (exp_tail_b,) = cudnn.ops.nvfp4_qdq_forward(tail_b, amax)

    def _make_expert(shape: tuple[int, int], fill: float, head: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        t = torch.full(shape, fill, dtype=torch.bfloat16, device=device)
        t[0, :16].copy_(head[0])
        t[-1, -16:].copy_(tail[0])
        return t

    def _check_expert(out_slice: torch.Tensor, exp_head: torch.Tensor, exp_tail: torch.Tensor, label: str) -> None:
        assert_bit_exact_half(out_slice[0, :16].contiguous(), exp_head[0], f"{label} first block")
        assert_bit_exact_half(out_slice[-1, -16:].contiguous(), exp_tail[0], f"{label} last block")

    try:
        # 1. Pointer-table single launch: E=128 experts of (4096, 4096) -> 2^31 total output elements.
        x128_a = _make_expert((4096, 4096), 1.5, head_a, tail_a)
        x128_b = _make_expert((4096, 4096), -2.0, head_b, tail_b)
        xs128 = [x128_a if i % 2 == 0 else x128_b for i in range(128)]
        amaxes128 = [amax] * 128
        ptr_table128 = torch.tensor([t.data_ptr() for t in xs128] + [amax.data_ptr()] * 128, dtype=torch.int64, device=device)
        stacked128 = flat_out.view(128, 4096, 4096)
        for idx in (0, 64, 127):
            stacked128[idx, 0, :16].fill_(float("nan"))
            stacked128[idx, -1, -16:].fill_(float("nan"))
        (outs128,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs128, amaxes128, ptr_table=ptr_table128, out=stacked128)
        assert len(outs128) == 128
        _check_expert(outs128[0], exp_head_a, exp_tail_a, "ptr_table 2^31 expert[0]")
        _check_expert(outs128[64], exp_head_a, exp_tail_a, "ptr_table 2^31 expert[64]")
        _check_expert(outs128[127], exp_head_b, exp_tail_b, "ptr_table 2^31 expert[127]")
        del x128_a, x128_b, xs128, amaxes128, ptr_table128, stacked128, outs128

        # 2. Inline-8 single launch: E=8 experts of (16384, 16384) -> 2^31 total output elements.
        x8_a = _make_expert((16384, 16384), 1.5, head_a, tail_a)
        x8_b = _make_expert((16384, 16384), -2.0, head_b, tail_b)
        xs8 = [x8_a if i % 2 == 0 else x8_b for i in range(8)]
        stacked8 = flat_out.view(8, 16384, 16384)
        for idx in (0, 4, 7):
            stacked8[idx, 0, :16].fill_(float("nan"))
            stacked8[idx, -1, -16:].fill_(float("nan"))
        (outs8,) = cudnn.ops.nvfp4_qdq_grouped_forward(xs8, [amax] * 8, out=stacked8)
        assert len(outs8) == 8
        _check_expert(outs8[0], exp_head_a, exp_tail_a, "inline-8 2^31 expert[0]")
        _check_expert(outs8[4], exp_head_a, exp_tail_a, "inline-8 2^31 expert[4]")
        _check_expert(outs8[7], exp_head_b, exp_tail_b, "inline-8 2^31 expert[7]")
    finally:
        del flat_out
        torch.cuda.empty_cache()


@requires_sm10x
@pytest.mark.L0
def test_nvfp4_qdq_out_increments_autograd_version():
    """Writing into a caller-provided out= buffer notifies PyTorch autograd version tracking."""
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor((16, 64), torch.bfloat16, "random", device, seed=1150).detach().requires_grad_(True)
    amax = _ref_amax(x.detach())

    # Single in-place write after saving x for backward must cause backward to detect the mutation.
    loss = x.square().sum()
    v_before = x._version
    cudnn.ops.nvfp4_qdq_forward(x, amax, out=x)
    assert x._version > v_before
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()

    # Grouped paths (single-expert, inline-4, chunked-10, and ptr_table) also increment out._version.
    for count, use_ptr_table in ((1, False), (4, False), (10, False), (10, True)):
        xs = [make_test_tensor((8, 64), torch.bfloat16, "random", device, seed=1160 + i) for i in range(count)]
        amaxes = [_ref_amax(t) for t in xs]
        stacked_out = torch.empty((count, 8, 64), dtype=torch.bfloat16, device=device)
        ptr_table = torch.tensor([t.data_ptr() for t in xs] + [a.data_ptr() for a in amaxes], dtype=torch.int64, device=device) if use_ptr_table else None
        v0 = stacked_out._version
        cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, out=stacked_out)
        assert stacked_out._version > v0, f"grouped out._version did not increment (E={count}, ptr_table={use_ptr_table})"


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_single_replay_and_row_invariance(dtype, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor((135, 256), dtype, "boundary", device, seed=1201)
    amax = _ref_amax(x)

    # Bitwise replay under concurrent GPU scheduling pressure (both explicit amax and auto-amax).
    full = assert_replays(lambda: cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg))["out"]
    full_auto = assert_replays(lambda: cudnn.ops.nvfp4_qdq_forward(x, **cfg))["out"]
    assert_bitwise({"y": full_auto}, {"y": full}, f"auto-amax vs explicit {dtype} {config_id(cfg)}")

    # With per-tensor amax held fixed, each row's QDQ bytes depend only on that row.
    rows = [129, 0, 129, 134, 17]
    assert_bitwise(
        {"y": cudnn.ops.nvfp4_qdq_forward(x[rows].contiguous(), amax, **cfg)["out"]},
        {"y": full[rows]},
        f"row reorder/duplicate {dtype} {config_id(cfg)}",
    )
    assert_bitwise(
        {"y": cudnn.ops.nvfp4_qdq_forward(x[129:130].contiguous(), amax, **cfg)["out"]},
        {"y": full[129:130]},
        f"single row {dtype} {config_id(cfg)}",
    )

    # Mutating neighbor rows while holding amax fixed must not change target rows.
    y = x.clone()
    y[:129] = make_test_tensor((129, 256), dtype, "random", device, seed=1202)
    (mutated,) = cudnn.ops.nvfp4_qdq_forward(y, amax, **cfg)
    assert_bitwise({"y": mutated[129:]}, {"y": full[129:]}, f"neighbor mutation {dtype} {config_id(cfg)}")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_grouped_replay_and_expert_invariance(dtype, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    num_experts = 12
    xs = [make_test_tensor((64, 256), dtype, "boundary" if i % 2 == 0 else "random", device, seed=1300 + i) for i in range(num_experts)]
    xs_orig = [x.clone() for x in xs]
    amaxes = [_ref_amax(x) for x in xs]
    ptr_table = torch.tensor(
        [w.data_ptr() for w in xs] + [a.data_ptr() for a in amaxes],
        dtype=torch.int64,
        device=device,
    )

    # Replay under scheduling pressure for chunked inline, auto-amax, and pointer-table paths.
    ref_chunked = assert_replays(lambda: {f"e{i}": t for i, t in enumerate(cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg)["outputs"])})
    ref_auto = assert_replays(lambda: {f"e{i}": t for i, t in enumerate(cudnn.ops.nvfp4_qdq_grouped_forward(xs, **cfg)["outputs"])})
    ref_meta = assert_replays(
        lambda: {f"e{i}": t for i, t in enumerate(cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, **cfg)["outputs"])}
    )
    assert_bitwise(ref_auto, ref_chunked, f"auto-amax vs chunked {dtype} {config_id(cfg)}")
    assert_bitwise(ref_meta, ref_chunked, f"meta vs chunked {dtype} {config_id(cfg)}")

    # Expert invariance: alone, inline-5 subset, reordered, duplicated, and with mutated/non-finite neighbors.
    order = [11, 0, 11, 7, 3]
    (reordered,) = cudnn.ops.nvfp4_qdq_grouped_forward([xs[i] for i in order], [amaxes[i] for i in order], **cfg)
    assert_bitwise(
        {f"r{pos}": out for pos, out in enumerate(reordered)},
        {f"r{pos}": ref_chunked[f"e{i}"] for pos, i in enumerate(order)},
        f"expert reorder/duplicate {dtype} {config_id(cfg)}",
    )
    assert_bitwise(
        {"alone": cudnn.ops.nvfp4_qdq_forward(xs[7], amaxes[7], **cfg)["out"]},
        {"alone": ref_chunked["e7"]},
        f"single vs grouped {dtype} {config_id(cfg)}",
    )

    # Replace neighbors with infs/zeros (using auto-amax); expert 7 must remain bit-exact.
    noisy = list(xs)
    noisy[0] = make_test_tensor((64, 256), dtype, "infs", device, seed=1399)
    noisy[6] = make_test_tensor((64, 256), dtype, "zeros", device, seed=1398)
    (noisy_outs,) = cudnn.ops.nvfp4_qdq_grouped_forward(noisy, **cfg)
    assert_bitwise({"e7": noisy_outs[7]}, {"e7": ref_chunked["e7"]}, f"noisy neighbor isolation {dtype} {config_id(cfg)}")

    # Inputs were not mutated.
    for orig, cur in zip(xs_orig, xs, strict=True):
        assert_bitwise({"x": cur}, {"x": orig}, "input non-mutation")


@requires_sm10x
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@torch.inference_mode()
def test_internal_amax_canonical_nan_replay(dtype):
    """Verify the internal amax kernel canonicalizes arbitrary NaN payloads deterministically."""
    device = torch.device("cuda", torch.cuda.current_device())
    nan_x = make_test_tensor((256, 512), dtype, "random", device, seed=1499)
    nan_u16 = nan_x.view(torch.uint16)
    nan_u16[1, 3] = 0x7FC1 if dtype == torch.bfloat16 else 0x7E01
    nan_u16[200, 500] = 0xFFFF
    first_bits = _internal_amax([nan_x]).squeeze(0).view(torch.int32).clone()
    assert int(first_bits.item()) == 0x7FC00000
    for _ in range(8):
        cur_bits = _internal_amax([nan_x]).squeeze(0).view(torch.int32)
        assert torch.equal(cur_bits, first_bits)


@requires_sm10x
@pytest.mark.L0
@torch.inference_mode()
def test_nvfp4_qdq_warm_out_allocates_nothing_and_never_syncs():
    """Warm preallocated single and grouped launches perform zero CUDA allocations and zero host syncs (Rule 8 R9)."""
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True}
    x = make_test_tensor((32, 128), torch.bfloat16, "random", device, seed=1601)
    amax = _ref_amax(x)
    out = torch.empty_like(x)

    xs = [make_test_tensor((16, 128), torch.bfloat16, "random", device, seed=1610 + i) for i in range(10)]
    amaxes = [_ref_amax(w) for w in xs]
    ptr_table = torch.tensor([w.data_ptr() for w in xs] + [a.data_ptr() for a in amaxes], dtype=torch.int64, device=device)
    stacked_out = torch.empty((10, 16, 128), dtype=torch.bfloat16, device=device)

    # Warm up both specializations before enabling allocation/sync checks.
    cudnn.ops.nvfp4_qdq_forward(x, amax, out=out, **cfg)
    cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, out=stacked_out, **cfg)
    torch.cuda.synchronize(device)

    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            cudnn.ops.nvfp4_qdq_forward(x, amax, out=out, **cfg)
            cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, out=stacked_out, **cfg)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
