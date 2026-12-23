# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/batch_invariant/test_gdn_lean.py (2cc98cb7b792).

"""The Lean coupling of the GDN class ``gdn.bf16.c64`` (``lean/`` beside this file: ``Gdn.lean`` and the generated
``GdnCases.lean``).

Device-free (L0): the committed ``GdnCases.lean`` matches what the Python specification emits, and the specification's
arithmetic agrees with itself on the invariants the Lean file states (proof-shortcut source checks live in
``scripts/check_python_invariants.py``).
With ``lake`` installed (L1): ``lake build`` elaborates the model and the cases, ``lake exe axioms`` enforces the
standard-axioms-only policy, and ``lake exe gdnconformance`` prints the model's arithmetic, compared here with the
Python specification.
"""

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from cudnn.linear_attention.batch_invariant.gdn import spec

_CASES_SPEC = importlib.util.spec_from_file_location("gdn_lean_cases", Path(__file__).with_name("gdn_lean_cases.py"))
gdn_lean_cases = importlib.util.module_from_spec(_CASES_SPEC)
_CASES_SPEC.loader.exec_module(gdn_lean_cases)

LAKE = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
needs_lake = pytest.mark.skipif(not os.path.exists(LAKE), reason="Lean toolchain (elan / lake) not installed")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_generated_cases_are_current():
    with open(gdn_lean_cases.CASES_PATH, encoding="utf-8") as f:
        committed = f.read()
    assert committed == gdn_lean_cases.render(), "regenerate with: python linear_attention/batch_invariant/gdn/gdn_lean_cases.py (from test/python)"
    assert len(gdn_lean_cases.cases()) == len(gdn_lean_cases.POSITIONS)
    assert gdn_lean_cases.conformance_lines()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_spec_arithmetic_and_fingerprint():
    for p in range(0, 5000):
        assert spec.boundary(p) + spec.phase(p) == p
        assert spec.phase(p) < spec.CHUNK
        assert spec.commits(spec.phase(p)) == (spec.phase(p + 1) == 0)
        for n in (1, 15, 16, 64, 200):
            whole, tail = spec.extend_split(spec.phase(p), n)
            assert spec.boundary(p) + whole == spec.boundary(p + n)
            assert tail == spec.phase(p + n)
    for c in range(spec.CHUNK):
        assert spec.next_count(c) == (0 if spec.commits(c) else c + 1)
    assert spec.uses_step_kernel(spec.STEP_MAX_TOKENS - 1)
    assert not spec.uses_step_kernel(spec.STEP_MAX_TOKENS)
    fp = spec.spec_fingerprint()
    assert fp.startswith("gdn-bf16-c64-") and len(fp) == len("gdn-bf16-c64-") + 16


def _lake(*args, timeout):
    env = dict(
        os.environ,
        ELAN_NO_OVERRIDE_NOTICE="1",
        PATH=os.path.dirname(LAKE) + os.pathsep + os.environ["PATH"],
    )
    return subprocess.run(
        [LAKE, *args],
        cwd=gdn_lean_cases.LEAN_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.L1
@needs_lake
def test_lean_model_matches_python_spec():
    r = _lake("build", timeout=3600)
    assert r.returncode == 0, "Lean proofs failed:\n" + (r.stdout + r.stderr)[-4000:]
    r = _lake("exe", "axioms", timeout=1800)
    assert r.returncode == 0, "axiom policy violated:\n" + (r.stdout + r.stderr)[-4000:]
    r = _lake("build", "gdnconformance", timeout=1800)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    r = _lake("exe", "gdnconformance", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    lean = [line for line in r.stdout.splitlines() if line.startswith("gdn")]
    assert lean == gdn_lean_cases.conformance_lines()
