# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``CUDNN_FRONTEND_DISABLE_PDL`` reaches the per-call decode entries, explicit knobs included. No GPU or DSL needed."""

from dataclasses import dataclass

import pytest

from cudnn.frost import pdl

pytestmark = [pytest.mark.L0, pytest.mark.host_only_test]


@dataclass(frozen=True)
class _Cfg:
    WIDTH: int = 8
    PDL: bool = False
    PDL_RELEASE: bool = False


@pytest.fixture
def opted_out(monkeypatch):
    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.setenv(pdl.ENV_DISABLE, "1")


def test_cleared_keeps_the_config_without_the_opt_out(monkeypatch):
    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv(pdl.ENV_DISABLE, raising=False)
    cfg = _Cfg(PDL=True, PDL_RELEASE=True)
    assert pdl.cleared(cfg) is cfg


def test_cleared_turns_every_launch_field_off(opted_out):
    assert pdl.cleared(_Cfg(PDL=True, PDL_RELEASE=True)) == _Cfg()
    plain = _Cfg()
    assert pdl.cleared(plain) is plain


@pytest.mark.parametrize("module", ["row_quantize_fp8_decode", "row_quantize_fp4_decode"])
def test_opt_out_overrides_an_explicit_knob(opted_out, module):
    import importlib

    entry = importlib.import_module(f"cudnn.row_quantize.frost.{module}")
    cfg = entry.make_cfg(entry.SERVED_WIDTH[0], pdl=True, pdl_release=True)
    assert (cfg.PDL, cfg.PDL_RELEASE) == (False, False)
    with pytest.raises(ValueError, match="pdl_release"):
        entry.make_cfg(entry.SERVED_WIDTH[0], pdl_release=True)
