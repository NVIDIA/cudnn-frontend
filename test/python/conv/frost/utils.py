# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared architecture markers and helpers for FROST convolution tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import cudnn

from cudnn.conv.frost.checks import BLOCK_SCALE_CUTEDSL_MIN_VERSION, DENSE_CUTEDSL_MIN_VERSION, _sm107_dense_compiler_error
from cudnn.frost.buffers import cutedsl_requirement_error
from cudnn.frost.device import DENSE_FPROP_TARGETS

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2)
FE_DTYPES = dict(
    zip(
        DTYPES,
        (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2),
    )
)


def _active_sm() -> int | None:
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


_SM = _active_sm()

# Every e2e test in this suite JITs sm100-family templates, valid only on
# 100 <= SM < 120 (see kernel_registry.PIPELINE_ARCH_RANGES) — gate on arch, not just
# GPU presence, so wrong-arch machines skip instead of failing in the JIT.
requires_sm100 = pytest.mark.skipif(
    _SM is None or not (100 <= _SM < 120),
    reason="needs a Blackwell-family GPU (100 <= SM < 120), have " + ("none" if _SM is None else f"sm_{_SM}"),
)


requires_frost_conv_sm = pytest.mark.skipif(
    _SM not in (100, 103),
    reason="frost_conv requires SM100 or SM103, have " + ("no CUDA device" if _SM is None else f"sm_{_SM}"),
)


def _dense_fprop_skip_reason(sm):
    if sm is None or divmod(sm, 10) not in DENSE_FPROP_TARGETS:
        return "dense Frost Conv requires SM100, SM103, or SM107, have " + ("no CUDA device" if sm is None else f"sm_{sm}")
    if sm == 107:
        error = cutedsl_requirement_error("Frost dense convolution tests", DENSE_CUTEDSL_MIN_VERSION, require_installed=True)
        return error or _sm107_dense_compiler_error()
    return None


_dense_skip = _dense_fprop_skip_reason(_SM)
requires_dense_frost_conv_sm = pytest.mark.skipif(_dense_skip is not None, reason=_dense_skip or "supported dense Frost Conv device")
requires_sm107 = pytest.mark.skipif(_SM != 107 or _dense_skip is not None, reason=_dense_skip or "qualifies dense Frost Conv on SM107")


def _requires_cutedsl(what: str, minimum_version: tuple[int, int]):
    error = cutedsl_requirement_error(what, minimum_version, require_installed=True)
    return pytest.mark.skipif(error is not None, reason=error or "CuTeDSL version is supported")


requires_block_scale_cutedsl = _requires_cutedsl("Frost block-scale convolution tests", BLOCK_SCALE_CUTEDSL_MIN_VERSION)
requires_dense_cutedsl = _requires_cutedsl("Frost dense convolution tests", DENSE_CUTEDSL_MIN_VERSION)


def make_input(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    # Quarter-integer values are exactly representable by every tested dtype
    # and keep the unscaled FP8 output inside E4M3's finite range.
    values = torch.randint(-2, 3, shape, dtype=torch.int32, device="cuda", generator=generator).to(torch.float32) * 0.25
    # Allocate the destination with the requested memory format explicitly.
    # Calling contiguous(memory_format=...) can retain collapsed strides when
    # one or more spatial extents are one, while Frost requires the canonical
    # compact channels-last stride even for degenerate dimensions.
    output = torch.empty(shape, dtype=dtype, device="cuda", memory_format=torch.channels_last_3d)
    return output.copy_(values)


def select_and_build_frost_plan(graph: cudnn.pygraph, plan_name: str) -> None:
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    plan_names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
    if plan_name not in plan_names:
        pytest.fail(f"{plan_name} did not accept the graph; available plans: {plan_names}")
    graph.select_plan(plan_names.index(plan_name))
    graph.check_support()
    graph.build_plans()


def dump_compiled_ptx(dump_dir: Path, template_module: str, compile_call: str = "compile()") -> str:
    """Compile a template in a fresh subprocess so CUTE_DSL_KEEP precedes DSL import, and return its PTX."""
    source = "import cudnn\n" f"assert cudnn.__file__ == {cudnn.__file__!r}\n" f"from {template_module} import compile\n" f"{compile_call}\n"
    env = dict(os.environ, CUTE_DSL_KEEP="ptx,cubin", CUTE_DSL_DUMP_DIR=str(dump_dir), CUTE_DSL_CACHE_DIR=str(dump_dir / "cache"))
    result = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    renders = list(Path(dump_dir).glob("*.ptx"))
    assert len(renders) == 1
    return renders[0].read_text()


def make_fake_variant_pack(tensors, *, bad_role: int | None = None, bad_field: str | None = None, dtype: str = "bfloat16"):
    """Build a mock VariantPack and operand list for host-only plan-binding rejection tests."""
    operands = []
    for i, tensor in enumerate(tensors):
        stride = tuple(tensor.stride)
        v = SimpleNamespace(shape=tuple(tensor.dim), stride=lambda stride=stride: stride, dtype=dtype, data_ptr=lambda: 16, permute=lambda *a: None)
        if i == bad_role:
            if bad_field == "shape":
                v.shape = (1,)
            elif bad_field == "stride":
                v.stride = lambda: (1,) * len(tensor.dim)
            elif bad_field == "dtype":
                v.dtype = "float16" if dtype != "float16" else "bfloat16"
            elif bad_field == "alignment":
                v.data_ptr = lambda: 17
        operands.append(v)
    indices = {t.uid: i for i, t in enumerate(tensors)}
    pack = SimpleNamespace(index_of=lambda uid: indices[uid], operands=lambda i: operands)
    return pack, operands, indices
