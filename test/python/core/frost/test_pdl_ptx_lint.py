# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The PDL PTX lint (``pdl_hazards``) on hand-written PTX: each rule fires on its hazard and stays quiet on the safe order."""

import pytest

from pdl_hazards import s1_violations, s3_violations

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


def test_s3_flags_a_spin_behind_the_release():
    assert s3_violations(_entry("\n".join([RELEASE, SPIN]))) == [("k", "$L__BB0_1")]
    assert s3_violations(_entry("\n".join([SPIN, RELEASE]))) == []
    assert s3_violations(_entry(SPIN)) == []


def test_s3_ignores_a_loop_without_a_global_acquire():
    shared = SPIN.replace("ld.acquire.gpu.global", "ld.shared")
    forward = "\t@%p2 bra \t$L__BB0_9;\n\tld.acquire.gpu.global.u32 \t%r3, [%rd4];\n$L__BB0_9:"
    assert s3_violations(_entry("\n".join([RELEASE, shared, forward]))) == []
