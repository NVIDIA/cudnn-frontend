# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate sparse MLA row placement theorems and compare 128-key tile boundaries."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.L1
@pytest.mark.cpu_only_test
def test_sparse_mla_lean(tmp_path):
    lake = shutil.which("lake")
    if lake is None:
        pytest.skip("Lean 4 and lake are required to check the sparse MLA model")
    root = shutil.copytree(Path(__file__).with_name("lean"), tmp_path / "lean", ignore=shutil.ignore_patterns(".lake"))

    def run(*args):
        result = subprocess.run([lake, *args], cwd=root, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, (result.stdout + result.stderr)[-4000:]
        return result.stdout

    run("build", "mlasparseconformance", "axioms")
    run("exe", "axioms")
    lines = run("exe", "mlasparseconformance").splitlines()
    expected = []
    for length in (0, 1, 2, 127, 128, 129, 255, 256, 257, 300, 2047, 2048, 2049, 2050, 2051, 2052, 4096):
        tiles, tail = divmod(length, 128)
        expected.append(f"mlasparse {length} tiles {tiles+bool(tail)} last {tail or min(length,128)}")
    assert [line for line in lines if line.startswith("mlasparse ")] == expected
