# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public contract shared by the three batch-invariant quantizers: named results, inner-strided inputs, the CuTe DSL
gate that runs before any kernel is compiled, and the compile target bound to the input's device."""

import pytest
import torch

import cudnn
from cudnn._tupledict import TupleDict
from cudnn.quantize.batch_invariant.nvfp4_spec import Recipe
from determinism_utils import assert_bitwise
from quant_reference import make_input

pytestmark = pytest.mark.L0

FUNCTIONS = {
    "mxfp8": (lambda x, **kw: cudnn.ops.mxfp8_quantize_forward(x, "128x4", **kw), ("x_q", "sf")),
    "mxfp4": (lambda x, **kw: cudnn.ops.mxfp4_quantize_forward(x, "128x4", **kw), ("fp4", "sf")),
    "nvfp4": (lambda x, **kw: cudnn.ops.nvfp4_quantize_forward(x, 0.37, "128x4", **kw), ("fp4", "sf")),
    "nvfp4_per_token": (
        lambda x, **kw: cudnn.ops.nvfp4_quantize_forward(x, 1.0 / (448.0 * 6.0), "128x4", per_token=True, **kw),
        ("fp4", "sf", "per_token_scale"),
    ),
    "nvfp4_4over6": (
        lambda x, **kw: cudnn.ops.nvfp4_quantize_forward(x, 0.37, "128x4", nvfp4_4over6=Recipe("mae"), **kw),
        ("fp4", "sf"),
    ),
    "nvfp4_4over6_per_token": (
        lambda x, **kw: cudnn.ops.nvfp4_quantize_forward(x, 1.0 / (256.0 * 6.0), "128x4", per_token=True, nvfp4_4over6=Recipe("mse", 256), **kw),
        ("fp4", "sf", "per_token_scale"),
    ),
}


def _bytes(out):
    return {name: t.contiguous().view(torch.uint8).reshape(-1) for name, t in out.items()}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_results_are_named_and_unpack_in_order(quant_device, name):
    fn, keys = FUNCTIONS[name]
    for m in (0, 24):
        out = fn(make_input(quant_device, torch.bfloat16, m, 128, 91) if m else torch.empty(0, 128, device=quant_device, dtype=torch.bfloat16))
        assert isinstance(out, TupleDict), type(out)
        assert tuple(out.keys()) == keys
        assert all(a is b for a, b in zip(out, (out[k] for k in keys))), "unpacking order is the key order"


@pytest.mark.parametrize("name", FUNCTIONS)
def test_inner_strided_input_matches_its_contiguous_copy(quant_device, name):
    fn, _ = FUNCTIONS[name]
    wide = make_input(quant_device, torch.float32, 4, 128, 92)
    view = wide[:, ::2]  # logical (4, 64), strides (128, 2): no row view exists
    assert view.stride() == (128, 2)
    assert_bitwise(_bytes(fn(view)), _bytes(fn(view.contiguous())), "inner stride 2")


@pytest.mark.parametrize("name", FUNCTIONS)
def test_dsl_below_the_floor_is_declined_before_compilation(quant_device, name, monkeypatch):
    import cudnn.frost.buffers as buffers
    from cudnn.quantize.batch_invariant import mx_kernel, nvfp4_kernel

    def no_compile(*args, **kwargs):
        raise AssertionError("the kernel was compiled past the DSL gate")

    monkeypatch.setattr(mx_kernel, "get_compiled_kernel", no_compile)
    monkeypatch.setattr(nvfp4_kernel, "get_compiled_kernel", no_compile)
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.7.0")))
    fn, _ = FUNCTIONS[name]
    with pytest.raises(ImportError, match=r"4\.8\.0"):
        fn(torch.ones(4, 64, device=quant_device, dtype=torch.bfloat16))


def test_sm107_needs_a_dsl_bound_to_a_compiler_with_its_target(quant_device, monkeypatch):
    from cudnn.quantize.batch_invariant import api

    monkeypatch.setattr(api.torch.cuda, "get_device_capability", lambda device=None: (10, 7))
    monkeypatch.setattr(api, "cutedsl_arch_requirement_error", lambda cc: None)
    monkeypatch.setattr(api, "_dsl_compiler_version", lambda: (13, 3))
    with pytest.raises(ImportError, match=r"CUDA 13\.4"):
        cudnn.ops.mxfp8_quantize_forward(torch.ones(4, 64, device=quant_device, dtype=torch.bfloat16))


def test_compile_target_is_the_input_devices_arch(quant_device, monkeypatch):
    """A host whose device 0 is an SM89 part and whose device 3 is SM100: the kernel built for device 3 targets sm_100a,
    whichever device the DSL would auto-detect."""
    import cudnn.frost.device as frost_device
    from cudnn.quantize.batch_invariant import mx_kernel, nvfp4_kernel
    from cudnn.quantize.batch_invariant.blocks import compile_options
    from cudnn.quantize.batch_invariant.mx_schedule import default_config as mx_config
    from cudnn.quantize.batch_invariant.mx_spec import DEFAULT_RULE, MXFP8
    from cudnn.quantize.batch_invariant.nvfp4_schedule import default_config as nv_config
    from cudnn.quantize.batch_invariant.nvfp4_spec import PER_TENSOR

    monkeypatch.setattr(frost_device, "compute_capability", lambda device: {0: (8, 9), 3: (10, 0)}[device])
    assert compile_options(3) == "--enable-tvm-ffi --gpu-arch=sm_100a"
    assert compile_options(0) == "--enable-tvm-ffi --gpu-arch=sm_89a"

    seen = []

    def record(*args, **kwargs):
        seen.append(kwargs["options"])
        return None

    here = quant_device.index
    monkeypatch.setattr(frost_device, "compute_capability", lambda device: (10, 0) if device == here else (8, 9))
    monkeypatch.setattr(mx_kernel, "compile_cached", record)
    monkeypatch.setattr(nvfp4_kernel, "compile_cached", record)
    cfg = mx_config(128, 256, 2, 148, "128x4")
    mx_kernel._compile_bucket.__wrapped__("bf16", cfg.bucket(256), cfg, MXFP8, DEFAULT_RULE, "128x4", False, here)
    cfg = nv_config(256, 128, 2, False, 148)
    nvfp4_kernel._compile_bucket.__wrapped__("bf16", cfg.bucket(256), cfg, PER_TENSOR, False, "128x4", here)
    assert seen == ["--enable-tvm-ffi --gpu-arch=sm_100a"] * 2
