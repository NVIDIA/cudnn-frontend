# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.abc
import sys
import pytest
from depthwise_test_utils import graph_for

pytestmark = pytest.mark.L0


@pytest.mark.parametrize(
    "scenario,reason",
    [
        ("old", "4.6.2"),
        ("below_floor", "4.7.0"),
        ("missing", "not installed"),
        ("h100", "SM90"),
        ("unsupported", "SM110"),
        ("target", "sm_107a"),
        ("cu12", "CUDA 13"),
    ],
)
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_decline_before_import(monkeypatch, scenario, reason, entry):
    from cudnn.conv.frost import engine_base, depthwise_engine
    from cudnn.frost import buffers, device
    from cudnn.engines.base import PlanConfig
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE

    class NoKernel(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith("cudnn.conv.cutedsl.depthwise"):
                raise AssertionError("kernel imported before refusal: " + fullname)

    # Remove only module-cache entries, then restore them at fixture teardown.
    for name in list(sys.modules):
        if name.startswith("cudnn.conv.cutedsl.depthwise"):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [NoKernel(), *sys.meta_path])
    cc = (10, 0)
    if scenario in ("old", "below_floor"):
        monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.6.2" if scenario == "old" else "4.7.0")))
    elif scenario == "missing":
        monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    elif scenario == "h100":
        cc = (9, 0)
    elif scenario == "unsupported":
        cc = (11, 0)
    elif scenario == "target":
        cc = (10, 7)
        monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    else:
        monkeypatch.setattr(depthwise_engine, "compiler_major", lambda: 12)
    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: cc)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: cc)
    engine = depthwise_engine.ConvDepthwiseEngine()
    engine.engine_id = FROST_CONV_FPROP_ID_BASE + 1
    with pytest.raises(NotImplementedError, match=reason):
        if entry == "check_support":
            engine.check_support(graph_for())
        else:
            engine.build_plan(graph_for(), PlanConfig(engine.engine_id))


def test_depthwise_is_explicit_opt_in(monkeypatch):
    from cudnn.engines import manifest

    family = next(f for f in manifest.MANIFEST if f.name == "frost_conv_fprop")
    assert family.slots["conv_depthwise"].opt_in is True
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    assert "conv_depthwise" not in family.offered_ids()
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert "conv_depthwise" in family.offered_ids()
