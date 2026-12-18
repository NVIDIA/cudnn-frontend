# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The PDL PTX lint (``pdl_hazards``): each rule fires on its hazard and stays quiet on the safe order, on hand-written PTX and on a
real PDL launch that never waits."""

import pathlib

import pytest
import torch

from pdl_hazards import PtxDump, dump_ptx, pdl_lint, s1_violations, s3_violations

pytestmark = pytest.mark.L0


def _entry(body, name="k"):
    return f".version 8.8\n.target sm_100a\n.visible .entry {name}(\n\t.param .u64 p\n)\n{{\n{body}\n}}\n"


WAIT = "\tgriddepcontrol.wait;"
RELEASE = "\tgriddepcontrol.launch_dependents;"
LOAD = "\tld.global.u32 \t%r1, [%rd1];"
STORE = "\t@%p1 st.global.v4.b32 \t[%rd2], {%r1, %r2, %r3, %r4};"
BULK = "\tcp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r5], [%rd3, {%r6, %r7}], [%r8];"
CLC = "\tclusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r9], [%r10];"
SPIN = "$L__BB0_1:\n\tld.acquire.gpu.global.u32 \t%r3, [%rd4];\n\tsetp.lt.s32 \t%p2, %r3, %r4;\n\t@%p2 bra \t$L__BB0_1;"


@pytest.mark.host_only_test
@pytest.mark.parametrize("early", [LOAD, STORE, BULK, CLC], ids=["load", "predicated-store", "tma", "clc"])
def test_s1_flags_an_access_in_front_of_the_wait(early):
    assert s1_violations(_entry("\n".join([early, WAIT, LOAD]))) == [("k", early.strip())]
    assert s1_violations(_entry("\n".join([WAIT, early, LOAD]))) == []


@pytest.mark.host_only_test
def test_s1_ignores_a_function_without_a_wait():
    assert s1_violations(_entry("\n".join([LOAD, STORE]))) == []


@pytest.mark.host_only_test
def test_s1_checks_every_function_on_its_own():
    ptx = _entry("\n".join([WAIT, LOAD]), "a") + _entry("\n".join([LOAD, WAIT]), "b")
    assert [name for name, _ in s1_violations(ptx)] == ["b"]


L2_HINT = "\tprefetch.global.L2 \t[%rd1];"
TMA_L2_HINT = "\tcp.async.bulk.prefetch.tensor.2d.L2.global.tile [%rd11, {%r1, %r2}];"


@pytest.mark.host_only_test
@pytest.mark.parametrize("hint", [L2_HINT, TMA_L2_HINT], ids=["prefetch", "tensor-prefetch"])
def test_s1_flags_a_prefetch_and_ignores_the_descriptor_prefetch(hint):
    assert s1_violations(_entry("\n".join([hint, WAIT, LOAD]))) == [("k", hint.strip())]
    assert s1_violations(_entry("\n".join([WAIT, hint, LOAD]))) == []
    assert s1_violations(_entry("\n".join(["\tprefetch.tensormap \t[%rd8];", WAIT, LOAD]))) == []


@pytest.mark.host_only_test
def test_s3_flags_a_spin_behind_the_release():
    assert s3_violations(_entry("\n".join([RELEASE, SPIN]))) == [("k", "$L__BB0_1")]
    assert s3_violations(_entry("\n".join([SPIN, RELEASE]))) == []
    assert s3_violations(_entry(SPIN)) == []


@pytest.mark.host_only_test
def test_s3_ignores_a_loop_without_a_global_acquire():
    shared = SPIN.replace("ld.acquire.gpu.global", "ld.shared")
    forward = "\t@%p2 bra \t$L__BB0_9;\n\tld.acquire.gpu.global.u32 \t%r3, [%rd4];\n$L__BB0_9:"
    assert s3_violations(_entry("\n".join([RELEASE, shared, forward]))) == []


@pytest.mark.host_only_test
def test_a_pdl_launch_without_a_wait_is_a_finding():
    clean = _entry("\n".join([WAIT, LOAD]), "waits")
    silent = _entry(LOAD, "never_waits")
    assert pdl_lint(PtxDump({"a.ptx": clean, "b.ptx": silent}, {"waits": True, "never_waits": False})) == []
    assert pdl_lint(PtxDump({"a.ptx": clean, "b.ptx": silent}, {"waits": True, "never_waits": True})) == [
        "never_waits: launched with PDL, never executes griddepcontrol.wait (S2)"
    ]


@pytest.mark.host_only_test
def test_a_dump_the_lint_cannot_check_is_a_finding():
    clean = _entry("\n".join([WAIT, LOAD]), "waits")
    assert pdl_lint(PtxDump({"a.ptx": clean}, {"waits": False})) == ["no PDL launch recorded (launches: ['waits'])"]
    assert pdl_lint(PtxDump({"a.ptx": clean}, {"renamed": True}))[0].startswith("renamed: launched with PDL, no PTX body")


_UNWAITED_PROBE = """
import torch
from pdl_dependent_copy import DependentCopy

src = torch.arange(4096, dtype=torch.uint8, device="cuda")
dst = torch.empty_like(src)
DependentCopy(torch.device("cuda"), wait={wait})(src, dst)
torch.cuda.synchronize()
"""


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9, reason="PDL needs an SM90 or newer GPU")
@pytest.mark.parametrize("wait", [False, True], ids=["unwaited-red", "waited"])
def test_the_lint_sees_a_real_pdl_launch(tmp_path, wait):
    here = pathlib.Path(__file__).resolve().parents[2]
    findings = pdl_lint(dump_ptx(tmp_path, _UNWAITED_PROBE.format(wait=wait), paths=[here]))
    if wait:
        assert findings == []
    else:
        assert len(findings) == 1 and findings[0].endswith("never executes griddepcontrol.wait (S2)"), findings
