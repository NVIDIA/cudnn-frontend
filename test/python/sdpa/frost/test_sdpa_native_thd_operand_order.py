# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone native THD callers hand ``execute_native_thd_tensors`` the ten-role prefix plus the quant / origin suffix;
every operand must reach the binder at its own role, with or without score outputs (host-only: the binder is recorded)."""

from types import SimpleNamespace

import pytest

from cudnn import _pybind_module
from cudnn.sdpa.fwd import prepared
from cudnn.sdpa.fwd.thd_origins import ROLES as ORIGIN_ROLES

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_PREFIX = ("q", "k", "v", "o", "q_lens", "kv_lens", "lse", "sinks", "block_table", "block_table_v")
_SCORES = ("score_max", "score_sum_exp")


def _launch(monkeypatch, buffers, *, quant=None, origins=False, scores=None):
    seen = {}

    def record(seq):
        seen["buffers"] = tuple(seq)
        return object(), ()

    monkeypatch.setattr(_pybind_module, "_read_buffer_sequence", record)
    monkeypatch.setattr(prepared, "_set_native_fact", lambda *a, **k: None)
    native = SimpleNamespace(execute=lambda pack, indices, *rest: seen.setdefault("indices", tuple(indices)))
    spec = SimpleNamespace(quant=quant, origin_specs=() if origins else None, native=native)
    extra = {} if scores is None else {"scores": scores}
    prepared.execute_native_thd_tensors(spec, buffers, 0, 0, 1.0, **extra)
    return seen["buffers"]


def _role_map(roles, got):
    return {role: value for role, value in zip(roles, got) if value is not None}


def test_half_without_scores_or_origins(monkeypatch):
    got = _launch(monkeypatch, tuple(f"t{i}" for i in range(10)))
    assert _role_map(prepared._NATIVE_THD_ROLES, got) == dict(zip(_PREFIX, (f"t{i}" for i in range(10))))


def test_half_with_physical_origins(monkeypatch):
    origins = tuple(f"o{i}" for i in range(5))
    got = _launch(monkeypatch, tuple(f"t{i}" for i in range(10)) + origins, origins=True)
    roles = prepared._NATIVE_THD_ROLES + ORIGIN_ROLES
    assert _role_map(roles, got) == {**dict(zip(_PREFIX, (f"t{i}" for i in range(10)))), **dict(zip(ORIGIN_ROLES, origins))}


def test_sm120_prefix_of_eight_with_origins(monkeypatch):
    origins = tuple(f"o{i}" for i in range(5))
    got = _launch(monkeypatch, tuple(f"t{i}" for i in range(8)) + (None, None) + origins, origins=True)
    roles = prepared._NATIVE_THD_ROLES + ORIGIN_ROLES
    assert _role_map(roles, got) == {**dict(zip(_PREFIX, (f"t{i}" for i in range(8)))), **dict(zip(ORIGIN_ROLES, origins))}


def test_per_tensor_quant_suffix_stays_after_the_prefix(monkeypatch):
    quant = SimpleNamespace(block_output=None, sf_sizes=())
    roles = prepared._NATIVE_THD_ROLES + prepared._native_quant_roles(quant)
    suffix = tuple(f"s{i}" for i in range(len(prepared._native_quant_roles(quant))))
    got = _launch(monkeypatch, tuple(f"t{i}" for i in range(10)) + suffix, quant=quant)
    mapped = _role_map(roles, got)
    assert not {mapped.get(r) for r in _SCORES} - {None}
    assert [mapped[r] for r in roles[len(prepared._NATIVE_THD_ROLES) :]] == list(suffix)


def test_scores_land_on_their_own_roles(monkeypatch):
    got = _launch(monkeypatch, tuple(f"t{i}" for i in range(10)), scores=("max", "sumexp"))
    mapped = _role_map(prepared._NATIVE_THD_ROLES, got)
    assert (mapped["score_max"], mapped["score_sum_exp"]) == ("max", "sumexp") and mapped["block_table_v"] == "t9"
