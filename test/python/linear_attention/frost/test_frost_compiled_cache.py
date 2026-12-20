# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observable device contract for FROST linear-attention plans."""

import inspect
from types import SimpleNamespace

import pytest

from cudnn.engines.base import ExecutionContext
from cudnn.linear_attention.frost import engine as frost_engine

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def setup_module():
    if "is current; build one plan per device" not in inspect.getsource(frost_engine.FrostLaPlan.execute):
        pytest.fail("the loaded FrostLaPlan has no device guard — a stale installed cudnn package is likely shadowing the source tree")


class _Compiled:
    tma_ports = frozenset()

    def __init__(self, device):
        self.device = device
        self.plan_name = "test FROST LA plan"
        self.workspace_size = 0
        self.calls = []

    def workspace_bytes(self):
        return 0

    def bind(self, names):
        self.names = names

    def run(self, views, workspace, stream):
        self.calls.append((views, workspace, stream))


class _VariantPack:
    def __init__(self, device):
        self._device = device

    @property
    def device(self):
        return self._device

    def all_dense_layout(self):
        return True, -1

    def all_tma_layout(self, indices):
        assert indices == []
        return True, -1

    def operands(self, indices):
        assert indices == []
        return ()


def _execution_context(device, stream=17):
    handle = SimpleNamespace(device=SimpleNamespace(ordinal=device))
    return ExecutionContext(handle=handle, stream=stream)


def _prepare_plan(monkeypatch, device):
    ports = SimpleNamespace(inputs={}, outputs={})
    monkeypatch.setattr(frost_engine, "bind_ports", lambda graph, variant_pack: {object(): ports})
    monkeypatch.setattr(frost_engine.Workspace, "over", lambda variant_pack, size, name: "workspace")
    compiled = _Compiled(device)
    return frost_engine.FrostLaPlan(compiled), compiled


def test_current_device_authorizes_matching_plan_even_when_the_handle_differs(monkeypatch):
    """The pack's device is the context actually bound for the launch; a
    disagreeing handle does not override it (frost gemm semantics)."""
    plan, compiled = _prepare_plan(monkeypatch, device=3)
    pack = _VariantPack(device=3)

    plan.execute(object(), pack, _execution_context(device=9))

    assert compiled.calls == [((), "workspace", 17)]


def test_rejects_plan_compiled_for_another_device_despite_a_matching_handle(monkeypatch):
    plan, compiled = _prepare_plan(monkeypatch, device=3)
    pack = _VariantPack(device=4)

    with pytest.raises(ValueError, match=r"plan was built for cuda:3, but cuda:4 is current"):
        plan.execute(object(), pack, _execution_context(device=3))

    assert compiled.calls == []


def test_handleless_execution_uses_the_variant_pack_device(monkeypatch):
    plan, compiled = _prepare_plan(monkeypatch, device=3)
    pack = _VariantPack(device=3)

    plan.execute(object(), pack, ExecutionContext(stream=23))

    assert compiled.calls == [((), "workspace", 23)]


class _Placeholder:
    def mark_layout_dynamic(self, *args, **kwargs):
        return self

    def mark_compact_shape_dynamic(self, *args, **kwargs):
        return self


def _fake_tensor(shape, dtype="bfloat16"):
    return SimpleNamespace(shape=shape, dtype=dtype)


def test_builder_shares_disk_key_across_devices_and_keeps_per_device_cache(monkeypatch):
    """Builders share a device-agnostic disk key across ordinals while keeping
    per-device in-process objects and preserving the compile_host bypass."""
    from cudnn.linear_attention.frost.kernel import kda_chain_forward_f16

    monkeypatch.setattr(kda_chain_forward_f16, "chain_summary_cache", {})
    monkeypatch.setattr(kda_chain_forward_f16, "from_dlpack", lambda *a, **kw: _Placeholder())
    monkeypatch.setattr(kda_chain_forward_f16, "cuda", SimpleNamespace(CUstream=lambda s: ("stream", s)))

    compile_calls = []

    def fake_compile_cached(*args, **kwargs):
        obj = object()
        compile_calls.append((kwargs["cache_key"], obj))
        return obj

    monkeypatch.setattr(kda_chain_forward_f16, "compile_cached", fake_compile_cached)

    def call_builder(*, device, num_sm, compile_host=None):
        return kda_chain_forward_f16.build_chain_summary(
            k=_fake_tensor((16, 4, 128), "bfloat16"),
            v=_fake_tensor((16, 4, 128), "bfloat16"),
            gate=_fake_tensor((16, 4, 128), "float32"),
            beta=_fake_tensor((16, 4), "float32"),
            a_log=None,
            dt_bias=None,
            cu_seqlens=_fake_tensor((2,), "int32"),
            cu_pieces=_fake_tensor((2,), "int32"),
            main_rows=_fake_tensor((4,), "int32"),
            summary_rows=_fake_tensor((4,), "int32"),
            main_count=_fake_tensor((1,), "int32"),
            summary_count=_fake_tensor((1,), "int32"),
            work_items=_fake_tensor((4, 4), "int32"),
            scheduler_all=_fake_tensor((1,), "int32"),
            scheduler_summary=_fake_tensor((1,), "int32"),
            summary_words=_fake_tensor((4,), "int32"),
            state_h=_fake_tensor((1, 4, 128, 128), "float32"),
            state_m=_fake_tensor((1, 4, 128, 128), "float32"),
            state_x=_fake_tensor((1, 4, 128, 128), "float32"),
            seed=None,
            final_state=_fake_tensor((1, 4, 128, 128), "float32"),
            transition=None,
            pieces=1,
            heads_out=4,
            num_seqs=1,
            unit_chunks=1,
            b_t=64,
            length_rule=False,
            log_gate=True,
            safe_gate=False,
            gate_lower_bound=-5.0,
            use_qk_l2norm=True,
            use_beta_sigmoid=False,
            allow_neg_eigval=False,
            chain_rows=4,
            device=device,
            num_sm=num_sm,
            stream=0,
            compile_host=compile_host,
        )

    dev0_first = call_builder(device=0, num_sm=148)
    dev1 = call_builder(device=1, num_sm=148)
    dev0_second = call_builder(device=0, num_sm=148)

    assert len(compile_calls) == 2
    assert compile_calls[0][0] == compile_calls[1][0]
    assert dev0_first is not dev1
    assert dev0_second is dev0_first

    sm132 = call_builder(device=0, num_sm=132)
    assert len(compile_calls) == 3
    assert compile_calls[2][0] != compile_calls[0][0]
    assert sm132 is not dev0_first

    # Passing compile_host bypasses the in-process cache hit and does not overwrite it.
    custom_calls = []

    def fake_compile_host(*args, **kwargs):
        obj = object()
        custom_calls.append((kwargs["cache_key"], obj))
        return obj

    custom_obj = call_builder(device=0, num_sm=148, compile_host=fake_compile_host)
    assert len(custom_calls) == 1
    assert custom_calls[0][0] == compile_calls[0][0]
    assert custom_obj is not dev0_first
    assert call_builder(device=0, num_sm=148) is dev0_first
    assert len(compile_calls) == 3
