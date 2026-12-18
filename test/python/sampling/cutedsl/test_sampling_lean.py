# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/batch_invariant/test_sampling_lean.py (e9d1911de3dc).

"""The Lean coupling of the sampling class ``lse.row`` (``lean/`` beside this file: ``Sampling.lean`` and the
generated ``SamplingCases.lean``).

Device-free (L0): the committed ``SamplingCases.lean`` is byte for byte what the Python spec and engine emit, so a
change to the dataflow, the engine or a placement that was not propagated to the Lean cases fails here without a
toolchain, and no Lean source outside ``Axioms.lean`` uses ``sorry``, ``admit`` or ``native_decide``. With ``lake``
installed (L1): ``lake build`` elaborates the engine theorems, the class and the generated cases (kernel ``decide``
throughout), ``lake exe axioms`` enforces the standard-axioms-only policy, and ``lake exe samplingconformance`` prints
the Lean model's terms, compared here line by line with the Python S-expressions.
"""

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only_test

_CASES_SPEC = importlib.util.spec_from_file_location("sampling_lean_cases", Path(__file__).with_name("sampling_lean_cases.py"))
sampling_lean_cases = importlib.util.module_from_spec(_CASES_SPEC)
_CASES_SPEC.loader.exec_module(sampling_lean_cases)

LAKE = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
needs_lake = pytest.mark.skipif(not os.path.exists(LAKE), reason="Lean toolchain (elan / lake) not installed")


@pytest.mark.L0
def test_generated_cases_are_current():
    with open(sampling_lean_cases.CASES_PATH, encoding="utf-8") as f:
        committed = f.read()
    assert committed == sampling_lean_cases.render(), "regenerate with: python sampling/cutedsl/sampling_lean_cases.py (from test/python)"
    cases = sampling_lean_cases.lse_cases()
    assert len(cases) >= 10
    assert {c["C"] for c in cases} >= {1, 2, 4}  # single-CTA and cluster placements
    assert len(sampling_lean_cases.lse_out_cases()) == 2 * len(sampling_lean_cases.SUM_NS)
    assert "sorry" not in committed and "native_decide" not in committed


@pytest.mark.L0
def test_lean_sources_have_no_unproved_placeholders():
    # `Axioms.lean` is the policy itself (its report names `sorry` and `native_decide`); `lake exe axioms` enforces it
    project = Path(sampling_lean_cases.LEAN_DIR)
    files = sorted(p for p in project.rglob("*.lean") if ".lake" not in p.relative_to(project).parts and p.name != "Axioms.lean")
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"/-.*?-/", " ", text, flags=re.DOTALL)
        text = re.sub(r"--[^\n]*", " ", text)
        assert not re.search(r"\b(sorry|admit|native_decide)\b", text), f"forbidden proof shortcut in {path.name}"


def _lake(*args, timeout):
    env = dict(
        os.environ,
        ELAN_NO_OVERRIDE_NOTICE="1",
        PATH=os.path.dirname(LAKE) + os.pathsep + os.environ["PATH"],
    )
    return subprocess.run(
        [LAKE, *args],
        cwd=sampling_lean_cases.LEAN_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.L1
@needs_lake
def test_lean_model_matches_python_engine_and_spec():
    r = _lake("build", timeout=3600)
    assert r.returncode == 0, "Lean proofs failed:\n" + (r.stdout + r.stderr)[-4000:]
    r = _lake("exe", "axioms", timeout=1800)
    assert r.returncode == 0, "axiom policy violated:\n" + (r.stdout + r.stderr)[-4000:]
    r = _lake("build", "samplingconformance", timeout=1800)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    r = _lake("exe", "samplingconformance", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    lines = r.stdout.splitlines()
    lean = {}
    for line in lines:
        tag = line.split(" ", 1)[0]
        if tag == "lse":
            _, N, kb, name, kind, sx = line.split(" ", 5)
            lean[("lse", int(N), name, kind)] = sx
        elif tag == "lseout":
            _, N, temp, which, sx = line.split(" ", 4)
            lean[("lseout", int(N), temp == "true", which)] = sx
        else:
            raise AssertionError(f"unexpected conformance line: {line[:80]}")
    checked = 0
    expected = []
    for c in sampling_lean_cases.lse_cases():
        kinds = sampling_lean_cases.LSE_KINDS if c["with_sum"] else sampling_lean_cases.LSE_KINDS[:2]
        for kind in kinds:
            assert lean[("lse", c["N"], c["name"], kind)] == c[kind], (
                c["N"],
                c["name"],
                kind,
            )
            checked += 1
            expected.append(f"lse {c['N']} {c['kb']} {c['name']} {kind} {c[kind]}")
    for c in sampling_lean_cases.lse_out_cases():
        for which in sampling_lean_cases.LSE_OUT_WHICH:
            assert lean[("lseout", c["N"], c["temp"], which)] == c[which], (
                c["N"],
                c["temp"],
                which,
            )
            checked += 1
            expected.append(f"lseout {c['N']} {'true' if c['temp'] else 'false'} {which} {c[which]}")
    assert checked == len(lean) >= 60
    # the executable's whole output, line by line in its order, is the Python side's
    assert lines == expected
