# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/utils/batch_invariant_sampling_common.py (e9d1911de3dc).

"""Shared helpers of the batch-invariant draw suites (``test_batch_invariant_sampling_draw.py``,
``test_batch_invariant_sampling_draw_support.py``): the adversarial inputs, and the device-free compile with the PTX
admission check of the IR pins. The device tests take the directory's ``sampling_device`` fixture (``conftest.py``), the
gate of every batch-invariant sampling class."""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import pytest
import torch

#: The SM counts the dispatchers are exercised at: B200 / B300 (SM100 / SM103), Rubin (SM107) parts.
SM_COUNTS = [148, 152, 204, 224]
DS = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
#: The public entries follow the device (PDL on SM >= 9.0); the generic entries are called the same way in the suites.
PDL = True


def sm_split_cells(resolver: Callable, eb: int, ns, ms) -> List[Tuple[int, int]]:
    """The ``(N, M)`` cells of the grid ``ns`` x ``ms`` at which the SM counts of ``SM_COUNTS`` split the live dispatcher's
    pick (``resolver(N, M, eb, sm)``), the first row count per vocabulary; skips the test when no cell of the grid splits."""
    cells = []
    for N in ns:
        for M in ms:
            if len({resolver(N, M, eb, sm) for sm in SM_COUNTS}) > 1:
                cells.append((N, M))
                break
    if not cells:
        pytest.skip("no cell of the grid splits the dispatcher's pick by the SM count")
    return cells


def require_dsl(what: str = "batch-invariant sampling") -> None:
    """Skip a compile-only test when the CuTe DSL is absent or below the floor these kernels are qualified on."""
    from cudnn.frost.buffers import cutedsl_requirement_error
    from cudnn.quantize.batch_invariant.api import CUTEDSL_FLOOR

    error = cutedsl_requirement_error(what, floor=CUTEDSL_FLOOR, require_installed=True)
    if error is not None:
        pytest.skip(error)


def public_name(op: str) -> str:
    """The ``cudnn.ops.sampling`` function of FlashInfer's op ``op``: ``<op>_forward`` without the family's name
    (``top_k_sampling_from_probs`` -> ``top_k_from_probs_forward``; ``log_probs`` -> ``log_probs_forward``)."""
    return f"{op}_forward".replace("sampling_from_", "from_")


# ------------------------------------------------------------------------------------------------ inputs
def logits(M, N, dtype, seed=0, scale=2.0**-10):
    """Rows that make reduction-order differences visible (the row class's suite): magnitudes over ~40 binades with
    random signs, near-cancelling pairs, signed zeros, subnormals, outliers, scaled into a logits-like range; finite."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    exp_span = 20.0 if dtype != torch.float16 else 6.0
    e = (torch.rand(M, N, generator=g) * 2 - 1) * exp_span
    mant = torch.rand(M, N, generator=g) + 1.0
    sign = torch.where(torch.rand(M, N, generator=g) < 0.5, -1.0, 1.0)
    x = sign * mant * torch.exp2(e)
    pairs = torch.rand(M, N // 2, generator=g) < 0.15
    idx = torch.arange(0, N - 1, 2)
    x[:, idx + 1] = torch.where(
        pairs,
        -x[:, idx] * (1 + 1e-3 * torch.randn(M, N // 2, generator=g)),
        x[:, idx + 1],
    )
    r = torch.rand(M, N, generator=g)
    outlier = 2.0**12 if dtype != torch.float16 else 2.0**4
    x = torch.where(r < 0.01, x * outlier, x)
    x = torch.where((r >= 0.01) & (r < 0.02), torch.zeros_like(x), x)
    x = torch.where((r >= 0.02) & (r < 0.03), -torch.zeros_like(x), x)
    x = torch.where((r >= 0.03) & (r < 0.035), x * 2.0**-130, x)
    x = (x.to(dtype).float() * scale).to(dtype)
    assert torch.isfinite(x).all()
    return x.cuda()


def weights(M, N, dtype, seed=0):
    """Weight rows: random, the first half of row 0 zero, row 2 one-hot at the last element."""
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(M, N, generator=g).to(dtype)
    p[0, : N // 2] = 0
    if M > 2:
        p[2] = 0
        p[2, N - 1] = 1
    return p.cuda()


# ------------------------------------------------------------------------------------------------ the IR pins
#: The admitted PTX forms: the `.rn` arithmetic incl. the mixed-precision forms, the exact conversions and selects, the
#: two declared MUFU instructions, `max.f32`; integer forms are not fp-like.
PTX_FP_ALLOWED = re.compile(
    r"^(fma\.rn\.f32(\.bf16|\.f16)?|add\.rn\.f32(\.bf16|\.f16)?|sub\.rn\.f32(\.bf16|\.f16)?|mul\.rn\.f32|div\.rn\.f32"
    r"|cvt\.f32\.(bf16|f16)|cvt\.rn\.(bf16|f16)\.f32|cvt\.rn\.f32\.s32|cvt\.rn\.f32\.s64|cvt\.rn\.f32\.u32|cvt\.f32\.f16"
    r"|cvt\.rn\.f64\.u64|mul\.rn\.f64|cvt\.u32\.u64|cvt\.u64\.u32|cvt\.s64\.s32|cvt\.u64\.s32|cvt\.s32\.s64"
    r"|max\.(f32|bf16|f16)|min\.f32|abs\.f32|neg\.f32|mov\.(b32|f32)|selp\.f32|setp\.[a-z]+\.(f32|bf16|f16)"
    r"|ex2\.approx\.ftz\.f32|lg2\.approx\.ftz\.f32)$"
)
PTX_FP_LIKE = re.compile(r"^(fma|add|sub|mul|div|sqrt|rsqrt|rcp|ex2|lg2|cvt|max|min|abs|neg|selp|setp|fns|mad|sin|cos|tanh)\.")

#: The part the IR pins compile for (the tests are ``host_only(100)``): the SM100 target, whatever device is visible.
PTX_ARCH = "sm_100a"

# The child compiles one kernel through its module's ``get_compiled_kernel`` (the shipping compile path). The target is
# fixed before the DSL is imported: ``CUTE_DSL_ARCH`` names it, and every compute capability the frontend's compile path
# reads names the SM100 part, so ``compile_options(device)`` passes ``--gpu-arch=sm_100a`` whatever device is visible.
# ``compile_for_device`` passes the device ordinal to an entry that takes one. A faulthandler deadline (argv[1] seconds)
# dumps the child's stack before the parent's timeout.
_COMPILE_PRELUDE = """
import faulthandler
import inspect
import sys

import torch

import cudnn.frost.device as _frost_device

faulthandler.dump_traceback_later(float(sys.argv[1]), exit=True)
_frost_device.compute_capability = lambda device: (10, 0)


def compile_for_device(fn, *args, **kwargs):
    if "device" in inspect.signature(fn).parameters:
        kwargs.setdefault("device", torch.cuda.current_device())
    return fn(*args, **kwargs)

"""


def compile_device_free(tmp_path, code: str, timeout: int = 1200) -> Tuple[str, str]:
    """Run ``code`` (one kernel's compile, through ``compile_for_device``) in a fresh subprocess with the raw IR and the PTX
    kept in ``tmp_path`` (``CUTE_DSL_KEEP=ir-debug,ptx``, ``CUTE_DSL_DUMP_DIR``) and the frontend's compiled cache off, so
    the DSL compiles and the dumps exist; nothing is launched. Returns the MLIR and the PTX, after the generic checks: no
    ``arith`` float op or ``math`` dialect op, no fast-math, no approximate division or reciprocal anywhere. The child
    imports the same ``cudnn`` as this process (its package root first on ``PYTHONPATH``)."""
    import cudnn

    pkg_parent = str(Path(cudnn.__file__).resolve().parents[1])
    env = dict(
        os.environ,
        CUTE_DSL_ARCH=PTX_ARCH,
        CUTE_DSL_KEEP="ir-debug,ptx",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        PYTHONPATH=os.pathsep.join(p for p in (pkg_parent, os.environ.get("PYTHONPATH", "")) if p),
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", _COMPILE_PRELUDE + code, str(max(timeout - 60, 1))],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"the compile did not finish in {timeout} s\nstdout: {str(exc.stdout)[-2000:]}\nstderr: {str(exc.stderr)[-4000:]}")
    else:
        assert r.returncode == 0, r.stderr[-4000:]
    mlir = sorted(glob.glob(str(tmp_path / "*.mlir")))
    assert mlir, "no MLIR dumped"
    ir = Path(mlir[0]).read_text()
    assert not re.search(r"arith\.(addf|mulf|divf|subf|fmaf)\b", ir), "arith float op present"
    assert not re.search(r"\bmath\.", ir), "math-dialect op present"
    assert "fastmath<" not in ir and "rsqrt" not in ir and "div.approx" not in ir and "rcp.approx" not in ir
    ptxs = sorted(glob.glob(str(tmp_path / "*.ptx")))
    assert ptxs, "no PTX dumped"
    ptx = Path(ptxs[0]).read_text()
    assert not re.search(r"rcp\.|div\.approx|div\.full|sqrt\.", ptx)
    return ir, ptx


def ptx_fp_ops(ptx: str) -> set:
    """The floating-point-like PTX opcodes of a kernel (the instruction mnemonics, with their type suffixes)."""
    ops = set()
    for line in ptx.splitlines():
        tok = line.strip().split()
        if tok and tok[0].startswith("@"):
            tok = tok[1:]  # a predicated instruction: the opcode follows the predicate
        if not tok or tok[0].startswith(("//", ".", "{", "}", "bra", "ret")):
            continue
        if PTX_FP_LIKE.match(tok[0].rstrip(";")):
            ops.add(tok[0].rstrip(";"))
    return ops


#: What may stand between a PTX mnemonic and its result type: rounding and saturation modifiers, the multiply widths,
#: vector lanes, and the comparison operators of ``setp`` / ``set`` / ``slct``.
_PTX_MODIFIERS = frozenset(
    [
        "rn",
        "rz",
        "rm",
        "rp",
        "rni",
        "rzi",
        "rmi",
        "rpi",
        "sat",
        "ftz",
        "approx",
        "full",
        "lo",
        "hi",
        "wide",
    ]
    + ["x", "y", "z", "w"]
    + [
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "ls",
        "hs",
        "equ",
        "neu",
        "ltu",
        "leu",
        "gtu",
        "geu",
        "num",
        "nan",
    ]
)


def _int_result(op: str) -> bool:
    """Whether a PTX opcode's RESULT type is an integer (``cvt.rzi.s64.f32``, ``add.s32``, ``mul.wide.u32``): the first
    type suffix after the mnemonic and its modifiers. A conversion INTO a float (``cvt.rz.f32.s32``) is not exempt by
    its integer source."""
    for part in op.split(".")[1:]:
        if part in _PTX_MODIFIERS:
            continue
        return re.fullmatch(r"(b|u|s)(8|16|32|64)", part) is not None
    return False


def bad_ptx_ops(ptx: str, extra_allowed: Callable[[str], bool] = lambda o: False) -> List[str]:
    """The fp-like opcodes outside the admitted forms (integer-RESULT forms, ``cvt.rzi`` and wide / lo / hi multiplies
    are admitted everywhere; ``extra_allowed`` admits a suite's own declared forms)."""
    return sorted(
        o
        for o in ptx_fp_ops(ptx)
        if not PTX_FP_ALLOWED.match(o) and not _int_result(o) and not re.match(r"^(cvt\.rzi|mul\.(wide|lo|hi))", o) and not extra_allowed(o)
    )
