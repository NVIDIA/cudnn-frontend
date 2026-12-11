# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.abc
import sys
from types import SimpleNamespace
import pytest
from small_dense_test_utils import graph_for

pytestmark = pytest.mark.L0


def test_small_dense_is_explicit_opt_in(monkeypatch):
    from cudnn.engines import manifest

    family = next(f for f in manifest.MANIFEST if f.name == "frost_conv_fprop")
    assert family.slots["conv_small_dense"].opt_in is True
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    assert "conv_small_dense" not in family.offered_ids()
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert "conv_small_dense" in family.offered_ids()


@pytest.mark.parametrize(
    "scenario,reason", [("old", "4.6.2"), ("missing", "not installed"), ("unsupported", "SM110"), ("target", "sm_107a"), ("cu12", "CUDA 13")]
)
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_decline_before_kernel_import(monkeypatch, scenario, reason, entry):
    from cudnn.conv.frost import engine_base, small_dense_engine
    from cudnn.frost import buffers, device
    from cudnn.engines.base import PlanConfig

    class NoKernel(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith("cudnn.conv.frost.small_dense."):
                raise AssertionError("kernel imported before refusal: " + fullname)

    for name in list(sys.modules):
        if name.startswith("cudnn.conv.frost.small_dense."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [NoKernel(), *sys.meta_path])
    cc = (10, 0)
    if scenario == "old":
        monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.6.2")))
    elif scenario == "missing":
        monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    elif scenario == "unsupported":
        cc = (11, 0)
    elif scenario == "target":
        cc = (10, 7)
        monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    else:
        monkeypatch.setattr(small_dense_engine, "dsl_compiler_version", lambda: (12, 9))
    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: cc)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: cc)
    engine = small_dense_engine.ConvSmallDenseEngine()
    engine.engine_id = 20802
    with pytest.raises(NotImplementedError, match=reason):
        if entry == "check_support":
            engine.check_support(graph_for())
        else:
            engine.build_plan(graph_for(), PlanConfig(engine.engine_id))


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("compiler", [(12, 9), (13, 0), (13, 3), (13, 4)])
def test_architecture_compiler_floor(monkeypatch, cc, compiler):
    from cutlass.base_dsl import version_info
    from cudnn.conv.frost.small_dense_engine import dsl_compiler_error

    monkeypatch.setattr(version_info, "CUDA_VERSION", SimpleNamespace(major=compiler[0], minor=compiler[1]))
    floor = (13, 4) if cc == (10, 7) else (13, 0)
    assert (dsl_compiler_error(cc) is None) == (compiler >= floor)
