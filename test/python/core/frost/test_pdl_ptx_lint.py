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


@pytest.mark.parametrize("early", [LOAD, STORE, BULK, CLC], ids=["load", "predicated-store", "tma", "clc"])
def test_s1_flags_an_access_in_front_of_the_wait(early):
    assert s1_violations(_entry("\n".join([early, WAIT, LOAD]))) == [("k", early.strip())]
    assert s1_violations(_entry("\n".join([WAIT, early, LOAD]))) == []


def test_s1_ignores_a_function_without_a_wait():
    assert s1_violations(_entry("\n".join([LOAD, STORE]))) == []


def test_s1_checks_every_function_on_its_own():
    ptx = _entry("\n".join([WAIT, LOAD]), "a") + _entry("\n".join([LOAD, WAIT]), "b")
    assert [name for name, _ in s1_violations(ptx)] == ["b"]


_MAPS = "\t.param .align 64 .b8 k_param_0[128],\n\t.param .align 64 .b8 k_param_1[128]"
L2_HINT = "\tprefetch.global.L2 \t[%rd1];"


def _map_prefetch(param, reg="%rd11"):
    return f"\tmov.b64 \t%rd1, {param};\n\tcvta.param.u64 \t{reg}, %rd1;\n\tcp.async.bulk.prefetch.tensor.2d.L2.global.tile [{reg}, {{%r1, %r2}}];"


def _mapped_entry(body, name="k"):
    return f".version 8.8\n.target sm_100a\n.visible .entry {name}(\n{_MAPS}\n)\n{{\n{body}\n}}\n"


def test_s1_exempts_only_an_l2_prefetch_of_a_declared_read_only_map():
    weight = _mapped_entry("\n".join([_map_prefetch("k_param_1"), WAIT, LOAD]))
    assert s1_violations(weight, {"k": (1,)}) == []
    assert [name for name, _ in s1_violations(weight)] == ["k"]  # undeclared: a predecessor could have written it
    activation = _mapped_entry("\n".join([_map_prefetch("k_param_0"), WAIT, LOAD]))
    assert [name for name, _ in s1_violations(activation, {"k": (1,)})] == ["k"]
    assert [name for name, _ in s1_violations(weight, {"other_kernel": (1,)})] == ["k"]
    untraced = _mapped_entry("\n".join(["\tcp.async.bulk.prefetch.tensor.2d.L2.global.tile [%rd9, {%r1, %r2}];", WAIT, LOAD]))
    assert [name for name, _ in s1_violations(untraced, {"k": (0, 1)})] == ["k"]


def test_s1_flags_a_plain_prefetch_and_ignores_the_descriptor_prefetch():
    assert s1_violations(_entry("\n".join([L2_HINT, WAIT, LOAD]))) == [("k", L2_HINT.strip())]
    assert s1_violations(_entry("\n".join(["\tprefetch.tensormap \t[%rd8];", WAIT, LOAD]))) == []


def test_s3_flags_a_spin_behind_the_release():
    assert s3_violations(_entry("\n".join([RELEASE, SPIN]))) == [("k", "$L__BB0_1")]
    assert s3_violations(_entry("\n".join([SPIN, RELEASE]))) == []
    assert s3_violations(_entry(SPIN)) == []


def test_s3_ignores_a_loop_without_a_global_acquire():
    shared = SPIN.replace("ld.acquire.gpu.global", "ld.shared")
    forward = "\t@%p2 bra \t$L__BB0_9;\n\tld.acquire.gpu.global.u32 \t%r3, [%rd4];\n$L__BB0_9:"
    assert s3_violations(_entry("\n".join([RELEASE, shared, forward]))) == []


def test_a_pdl_launch_without_a_wait_is_a_finding():
    clean = _entry("\n".join([WAIT, LOAD]), "waits")
    silent = _entry(LOAD, "never_waits")
    assert pdl_lint(PtxDump({"a.ptx": clean, "b.ptx": silent}, {"waits": True, "never_waits": False})) == []
    assert pdl_lint(PtxDump({"a.ptx": clean, "b.ptx": silent}, {"waits": True, "never_waits": True})) == [
        "never_waits: launched with PDL, never executes griddepcontrol.wait (S2)"
    ]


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
