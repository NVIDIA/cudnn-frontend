# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Lean model of the batch-invariant GEMM (``lean/`` beside this file).

Device-free: the committed ``BIGemm/Cases.lean`` is what ``lean_cases.py`` emits from the current schedule, so a change to
the chunk rule, the instruction choice or the admitted records that was not propagated fails here without a toolchain.
With ``lake`` installed: ``lake build`` proves the kernel theorems and decides ``PlanOK`` on every generated record, and
``lake exe axioms`` rejects any axiom beyond Lean's standard three. ``scripts/check_python_invariants.py`` rejects
``sorry`` / ``admit`` / ``native_decide`` in the sources.
"""

import os
import shutil
import subprocess

import pytest

from . import lean_cases

LAKE = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_generated_cases_are_current():
    with open(lean_cases.CASES_PATH) as f:
        committed = f.read()
    assert committed == lean_cases.render(), "regenerate with: python gemm/batch_invariant/lean_cases.py (from test/python)"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_every_served_shape_has_a_plan_at_every_batch_size():
    assert lean_cases.partially_declined() == []


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_generated_cases_hold_every_pinned_widen():
    """An A_WIDEN knob pins where a BF16 activation is widened, so the plan of each mode it can pin, not only the placement's
    choice, is among the records the Lean model decides."""
    from cudnn.gemm.batch_invariant import _heuristic, _schedule
    from cudnn.gemm.batch_invariant.engine import _WIDENS

    cases = set(lean_cases.plans())
    missing = []
    for family in lean_cases.FAMILIES:
        part = _heuristic.PART_TABLE[family]
        for n in lean_cases.NS:
            for k in lean_cases.KS:
                for m in lean_cases.MS:
                    for widen in _WIDENS.values():
                        try:
                            g = _schedule._schedule_for_profile(m, n, k, "k", "tf32", 1, part, part.sm_count, part.l2_bytes, part.capacity, True, widen)
                        except NotImplementedError:
                            continue  # the pinned mode declines the shape
                        if lean_cases.case(n, k, "tf32", family, g, g.knobs) not in cases:
                            missing.append((family, n, k, m, widen))
    assert not missing, f"{len(missing)} pinned plans outside the generated cases, e.g. {missing[:5]}"


@pytest.mark.L1
@pytest.mark.skipif(not os.path.exists(LAKE), reason="Lean toolchain (elan / lake) not installed")
def test_lean_model_builds_and_keeps_the_axiom_policy():
    for args, timeout in ((("build",), 3600), (("exe", "axioms"), 1800)):
        r = subprocess.run([LAKE, *args], cwd=lean_cases.LEAN_DIR, capture_output=True, text=True, timeout=timeout)
        assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
