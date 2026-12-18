# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_lean_sources_have_no_unproved_placeholders():
    project = Path(__file__).with_name("lean")
    files = sorted(project.rglob("*.lean"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"/-.*?-/", " ", text, flags=re.DOTALL)
        text = re.sub(r"--[^\n]*", " ", text)
        assert not re.search(r"\b(sorry|admit|native_decide)\b", text), f"forbidden proof shortcut in {path.name}"


@pytest.mark.L1
def test_routed_moe_lean():
    lake = shutil.which("lake") or Path.home() / ".elan/bin/lake"
    if not Path(lake).is_file():
        pytest.skip("Lean toolchain (elan / lake) not installed")
    from cudnn.moe.batch_invariant import mterm, spec, spec_fp8, spec_nvfp4
    from cudnn.moe.batch_invariant.spec_w4a16 import W4A16_TOKEN_TILES, w4a16_knobs
    from cudnn.quantize.batch_invariant.qterm import TermAlgebra, sexpr

    project = Path(__file__).with_name("lean")
    subprocess.run([lake, "build"], cwd=project, check=True, timeout=3600)
    result = subprocess.run([lake, "env", "lean", "--run", "Conformance.lean"], cwd=project, check=True, capture_output=True, text=True, timeout=180)
    fp = TermAlgebra()
    x, s, m = (fp.sym(name) for name in ("acc", "scale", "multiplier"))
    rows, weights = (x, s, m), (m, x, s)
    fold = spec.combine_reduction(3, lambda algebra, r: algebra.mul(rows[r], weights[r]))
    terms = {
        "bf16": spec.act_elem(fp, x, "relu2"),
        "fp8_input": spec_fp8.x_quant_e4m3_elem(fp, x, m),
        "fp8_intermediate": spec_fp8.act_quant_e4m3_elem(fp, x, s, m),
        "nvfp4": spec_nvfp4.act_scaled_elem(fp, x, spec_nvfp4.w4a4_row_scale(fp, s, m)),
        "mx": spec.act_elem(fp, x, "relu2", hw=spec.hw_arith_applies("relu2", False)),
        "combine": fp.cvt_out(fold.canonical(fp), "bf16"),
    }
    expected = {name: sexpr(term) for name, term in terms.items()}

    # The W4A16 accumulator leaves already include the decoded expert weights.
    alg = mterm.TermAlgebra()
    g, u = alg.leaf("g", 0, 0), alg.leaf("u", 0, 0)
    w4a16 = {
        "gemm2": alg.cvt_out(alg.leaf("acc2", 0, 0), "bf16"),
        "gemm1_swiglu": spec.glu_elem(alg, g, u),
        "gemm1_gelu_tanh": spec.glu_elem(alg, g, u, "gelu_tanh"),
        "gemm1_situ_kimi": spec.glu_elem(alg, g, u, "situ", params=(4.0, 25.0, None)),
        "gemm1_relu2": spec.act_elem(alg, u, "relu2"),
        "gemm1_identity": spec.act_elem(alg, u, "identity"),
    }
    expected.update({f"w4a16_{name}": mterm.sexpr(term) for name, term in w4a16.items()})
    expected.update({f"w4a16_tile_{tn}": w4a16_knobs(tn).lean() for tn in W4A16_TOKEN_TILES})
    assert dict(line.split(" ", 1) for line in result.stdout.splitlines()) == expected
