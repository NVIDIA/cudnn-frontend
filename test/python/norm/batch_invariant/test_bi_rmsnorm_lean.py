# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Lean model of the batch-invariant RMSNorm (``lean/`` beside this file).

Device-free: the committed ``BIRmsNorm/Cases.lean`` is what ``rmsnorm_lean_cases.py`` emits from the current class and
knob space, so a change to the class rule or the admitted placements that was not propagated fails here without a
toolchain. With ``lake`` installed: ``lake build`` proves the placement theorems and decides ``PlanOK`` on every generated
placement, and ``lake exe axioms`` rejects any axiom beyond Lean's standard three. ``scripts/check_python_invariants.py``
rejects ``sorry`` / ``admit`` / ``native_decide`` in the sources.
"""

import os
import shutil
import subprocess

import pytest

import rmsnorm_lean_cases

LAKE = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_generated_cases_are_current():
    with open(rmsnorm_lean_cases.CASES_PATH) as f:
        committed = f.read()
    assert committed == rmsnorm_lean_cases.render(), "regenerate with: python norm/batch_invariant/rmsnorm_lean_cases.py (from test/python)"


@pytest.mark.L1
@pytest.mark.skipif(not os.path.exists(LAKE), reason="Lean toolchain (elan / lake) not installed")
def test_lean_model_builds_and_keeps_the_axiom_policy():
    for args, timeout in ((("build",), 3600), (("exe", "axioms"), 1800)):
        r = subprocess.run([LAKE, *args], cwd=rmsnorm_lean_cases.LEAN_DIR, capture_output=True, text=True, timeout=timeout)
        assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
