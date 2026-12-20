# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/batch_invariant/test_kda_lean.py (2cc98cb7b).

"""Lean 4 conformance and specification tests for class ``kda.bf16.c16``."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from cudnn.linear_attention.batch_invariant.kda import spec

import kda_lean_cases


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


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_generated_cases_are_current():
    committed = kda_lean_cases.CASES_PATH.read_text(encoding="utf-8")
    assert committed == kda_lean_cases.render(), "regenerate with: python test/python/linear_attention/batch_invariant/kda_lean_cases.py"
    assert len(kda_lean_cases.cases()) == len(kda_lean_cases.POSITIONS)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_spec_and_split_arithmetic():
    for p in range(0, 5000):
        assert spec.boundary(p) + spec.history_len(p) == p
        assert spec.history_len(p) < spec.CHUNK
        assert spec.commits(spec.history_len(p)) == (spec.history_len(p + 1) == 0)
    for c in range(spec.CHUNK):
        assert spec.next_count(c) == (0 if spec.commits(c) else c + 1)
    for length in (0, 1, 15, 16, 17, 4096, 4097):
        b, tail = spec.prefill_split(length)
        assert b % spec.CHUNK == 0 and b + tail == length and tail < spec.CHUNK
    for count in range(spec.CHUNK):
        for n in range(0, 70):
            head, whole, tail = spec.append_split(count, n)
            assert head + whole + tail == n and min(head, whole, tail) >= 0
            assert whole % spec.CHUNK == 0 and tail < spec.CHUNK and head < spec.CHUNK
            if whole + tail:
                assert (count + head) % spec.CHUNK == 0
            else:
                assert count + head <= spec.CHUNK
    for count in range(spec.CHUNK):
        for n in range(1, spec.CHUNK + 1):
            after, saved = spec.verify_split(count, n)
            assert after == (count + n) % spec.CHUNK
            if count + n < spec.CHUNK:
                assert saved == -1
            else:
                assert saved == min(count, count + n - spec.CHUNK)
            for a in range(0, n + 1):
                assert spec.accepted_count(count, a) == (count + a) % spec.CHUNK
                assert spec.accepted_commits(count, a) == (count + a) // spec.CHUNK
    fp = spec.spec_fingerprint()
    assert fp.startswith("kda-bf16-c16-engine-")


@pytest.mark.L1
def test_recurrent_kda_lean():
    lake = shutil.which("lake") or Path.home() / ".elan/bin/lake"
    if not Path(lake).is_file():
        pytest.skip("Lean toolchain (elan / lake) not installed")
    env = dict(
        os.environ,
        ELAN_NO_OVERRIDE_NOTICE="1",
        PATH=str(Path(lake).parent) + os.pathsep + os.environ.get("PATH", ""),
    )
    project = Path(__file__).with_name("lean")
    subprocess.run([str(lake), "build"], cwd=project, env=env, check=True, timeout=3600)
    result = subprocess.run(
        [str(lake), "env", "lean", "--run", "Conformance.lean"],
        cwd=project,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert [ln for ln in result.stdout.splitlines() if ln.startswith("kda")] == kda_lean_cases.conformance_lines()
