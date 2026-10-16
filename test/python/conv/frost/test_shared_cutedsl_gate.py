# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gate before importing a family kernel, including with real installed wheels."""

from contextlib import nullcontext
import sys

import pytest

from cudnn.frost import buffers
from shared_engine_utils import make_graph

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
@pytest.mark.parametrize("installed,version,reason", [(True, "4.6.2", r"4\.8\.0.*4\.6\.2"), (False, None, "not installed")])
def test_old_or_missing_dsl_declines_before_device_or_kernel_import(monkeypatch, entry, installed, version, reason):
    from shared_engine_utils import fixture_engine
    from cudnn.conv.frost import engine_base

    engine = fixture_engine()
    monkeypatch.setattr(buffers, "_DSL_STATE", (installed, ("nvidia-cutlass-dsl", version) if version else None))
    monkeypatch.setattr(engine_base, "current_device", lambda *a: pytest.fail("version gate queried a device"))
    monkeypatch.setattr(engine, "compile", lambda *a: pytest.fail("old DSL reached compiler"))
    with pytest.raises(NotImplementedError, match=reason):
        getattr(engine, entry)(make_graph(), None) if entry == "build_plan" else engine.check_support(make_graph())


def test_sm107_missing_target_declines_with_version_before_compiler(monkeypatch):
    from shared_engine_utils import fixture_engine
    from cudnn.conv.frost import engine_base

    engine = fixture_engine()
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    monkeypatch.setattr(engine_base, "current_device", lambda: 0)
    monkeypatch.setattr(engine_base, "compute_capability", lambda d: (10, 7))
    monkeypatch.setattr(engine, "compile", lambda *a: pytest.fail("missing target reached compiler"))
    with pytest.raises(NotImplementedError, match=r"SM107.*sm_107a.*4\.8\.0"):
        engine.check_support(make_graph())


def test_real_installed_wheel_sm107_boundary(monkeypatch):
    """Run on every wheel: supported wheels admit or explicitly decline the target."""
    from shared_engine_utils import fixture_engine
    from cudnn.conv.frost import engine_base

    if not buffers.cutedsl_state()[0]:
        pytest.skip("real DSL wheel is not installed")
    if buffers.cutedsl_too_old(buffers.cutedsl_state()[1]):
        pytest.skip("real installed DSL is below the shared runtime floor")
    engine = fixture_engine()
    monkeypatch.setattr(engine_base, "current_device", lambda: 0)
    monkeypatch.setattr(engine_base, "compute_capability", lambda d: (10, 7))
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
    if buffers.cutedsl_arch_requirement_error((10, 7)):
        with pytest.raises(NotImplementedError, match="sm_107a"):
            engine.check_support(graph)
    else:
        engine.check_support(graph)
