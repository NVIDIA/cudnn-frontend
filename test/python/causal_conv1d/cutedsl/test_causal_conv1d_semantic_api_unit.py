# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks for the model-facing causal-conv facade."""

import ast
import asyncio
import functools
import importlib.util
import inspect
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


@functools.lru_cache(maxsize=1)
def _ops_module():
    source = Path(__file__).resolve().parents[4] / "python" / "cudnn" / "ops" / "causal_conv1d.py"
    spec = importlib.util.spec_from_file_location("_causal_conv1d_semantic_contract", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_signature_matches_consumed_semantics_and_hides_backend_lifecycle():
    signature = inspect.signature(_ops_module().causal_conv1d)

    assert tuple(signature.parameters) == (
        "x",
        "weight",
        "bias",
        "activation",
        "seq_idx",
        "cu_seqlens",
        "initial_states",
        "return_final_states",
        "final_states_out",
        "backend",
    )
    for name in (
        "seq_idx",
        "cu_seqlens",
        "initial_states",
        "return_final_states",
        "final_states_out",
        "backend",
    ):
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["backend"].default == "auto"
    for forbidden in (
        "wrapper",
        "sm100",
        "schedule",
        "workspace",
        "output",
        "current_stream",
        "plan",
        "compile",
    ):
        assert forbidden not in signature.parameters


def test_top_level_cudnn_does_not_export_experimental_backend_types():
    source = Path(__file__).resolve().parents[4] / "python" / "cudnn" / "__init__.py"
    tree = ast.parse(source.read_text())
    lazy_imports = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "_LAZY_OPTIONAL_IMPORTS" for target in node.targets)
    )
    for name in (
        "CausalConv1dBulkAutogradPrototype",
        "CausalConv1dBulkBwdPrototype",
        "CausalConv1dBulkFwdSm100",
        "compile_causal_conv1d_bulk_bwd_prototype",
        "causal_conv1d_bulk_fwd_wrapper_sm100",
    ):
        assert name not in lazy_imports


def test_ops_surface_adds_only_the_semantic_causal_conv_name():
    source = Path(__file__).resolve().parents[4] / "python" / "cudnn" / "ops" / "__init__.py"
    tree = ast.parse(source.read_text())
    lazy_exports = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "_LAZY_EXPORTS" for target in node.targets)
    )

    assert lazy_exports["causal_conv1d"] == (".causal_conv1d", "causal_conv1d")
    assert lazy_exports["causal_conv1d_is_supported"] == (".causal_conv1d", "causal_conv1d_is_supported")
    assert "_get_causal_conv1d_last_route" not in lazy_exports
    assert not any(token in name.lower() for name in lazy_exports for token in ("bulk", "wrapper", "sm100", "prototype"))


def test_primary_docs_do_not_promote_legacy_or_backend_api_names():
    docs = Path(__file__).resolve().parents[4] / "docs" / "operations" / "causal_conv1d" / "causal_conv1d.md"
    text = docs.read_text()

    assert "`cudnn.ops.causal_conv1d`" in text
    for forbidden in (
        "causal_conv1d_nwh",
        "causal_conv1d_bulk",
        "CausalConv1dBulk",
        "wrapper_sm100",
    ):
        assert forbidden not in text


def test_dense_native_route_is_bdt_public_and_btd_zero_copy(monkeypatch):
    module = _ops_module()
    backing = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    observed = {}

    monkeypatch.setattr(module, "_can_route_causal_conv1d_bulk", lambda *args: True)

    def run(x_btd, native_weight, bias, cu_seqlens, forward_output=None):
        observed.update(x_btd=x_btd, weight=native_weight, bias=bias)
        assert cu_seqlens is None
        assert forward_output is None  # inference runs native's own forward
        return torch.empty_like(x_btd)

    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", run)
    output = module.causal_conv1d(x, weight, activation="silu")

    assert output.shape == x.shape
    assert output.stride() == x.stride()
    assert observed["x_btd"].is_contiguous()
    assert observed["x_btd"].data_ptr() == x.data_ptr()
    assert observed["weight"] is weight
    assert module._get_causal_conv1d_last_route() == "native-inference"


def test_generic_backend_layout_adapter_preserves_channel_last_input_format():
    module = _ops_module()
    backing = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    public_x = backing.transpose(1, 2)
    contiguous_output = torch.randn_like(public_x.contiguous())

    output = module._match_causal_conv1d_output_layout(contiguous_output, public_x)

    assert output.shape == public_x.shape
    assert output.stride() == public_x.stride()
    torch.testing.assert_close(output, contiguous_output)


def test_mathematical_w_minus_one_state_returns_an_ordinary_tuple(monkeypatch):
    module = _ops_module()
    backing = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    initial_states = torch.randn(2, 8, 3, dtype=torch.bfloat16)
    final_states_out = torch.empty_like(initial_states)
    semantic_output = torch.empty_like(x)
    observed = {}

    def run(
        native_x,
        native_weight,
        bias,
        activation,
        seq_idx,
        cu_seqlens,
        native_initial,
        return_final,
        native_final,
    ):
        observed.update(
            x=native_x,
            weight=native_weight,
            bias=bias,
            activation=activation,
            seq_idx=seq_idx,
            cu_seqlens=cu_seqlens,
            initial_states=native_initial,
            return_final_states=return_final,
            final_states_out=native_final,
        )
        return semantic_output, native_final

    monkeypatch.setattr(module, "_run_causal_conv1d_sequence_backend", run)
    result = module.causal_conv1d(
        x,
        weight,
        initial_states=initial_states,
        return_final_states=True,
        final_states_out=final_states_out,
        activation="silu",
    )

    assert type(result) is tuple
    output, final_states = result
    assert output.shape == x.shape
    assert final_states is final_states_out
    assert observed["x"] is x
    assert observed["initial_states"] is initial_states


def test_full_width_state_adapter_uses_private_storage_and_preserves_gradient():
    module = _ops_module()
    initial_states = torch.randn(2, 8, 3, dtype=torch.bfloat16, requires_grad=True)

    full_width = module._to_causal_conv1d_full_width_state(initial_states)
    assert full_width.shape == (2, 8, 4)
    torch.testing.assert_close(full_width[..., 0], torch.zeros_like(full_width[..., 0]))
    torch.testing.assert_close(full_width[..., 1:], initial_states)

    public_final = module._from_causal_conv1d_full_width_state(full_width * 2, None)
    assert public_final.shape == initial_states.shape
    assert public_final.untyped_storage().nbytes() == public_final.numel() * public_final.element_size()
    assert public_final.data_ptr() != full_width.data_ptr()
    torch.testing.assert_close(public_final, initial_states * 2)

    public_final.float().sum().backward()
    torch.testing.assert_close(initial_states.grad, torch.full_like(initial_states, 2))


@pytest.mark.parametrize("packed", [False, True])
def test_sequence_backend_adapts_dense_and_packed_state_with_final_states_out_gradient(monkeypatch, packed):
    module = _ops_module()
    batch = 1 if packed else 2
    backing = torch.randn(batch, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32) if packed else None
    state_rows = 2
    initial_states = torch.randn(state_rows, 8, 3, dtype=torch.bfloat16, requires_grad=True)
    final_states_out = torch.empty(state_rows, 3, 8, dtype=torch.bfloat16).transpose(1, 2)
    observed = {}

    monkeypatch.setattr(module, "_can_route_causal_conv1d_bulk", lambda *args: True)

    def run(
        x_btd,
        native_weight,
        bias,
        native_cu_seqlens,
        *,
        initial_state,
        output_final_state,
    ):
        observed.update(
            x_btd=x_btd,
            weight=native_weight,
            cu_seqlens=native_cu_seqlens,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        return x_btd.clone(), initial_state * 2

    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", run)
    output, final_states = module.causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        initial_states=initial_states,
        return_final_states=True,
        final_states_out=final_states_out,
    )

    assert output.shape == x.shape
    assert output.stride() == x.stride()
    assert final_states is final_states_out
    assert observed["cu_seqlens"] is cu_seqlens
    assert observed["output_final_state"] is True
    assert observed["initial_state"].shape == (state_rows, 8, 4)
    torch.testing.assert_close(
        observed["initial_state"][..., 0],
        torch.zeros_like(observed["initial_state"][..., 0]),
    )
    torch.testing.assert_close(observed["initial_state"][..., 1:], initial_states)
    torch.testing.assert_close(final_states, initial_states * 2)

    final_states.float().sum().backward()
    torch.testing.assert_close(initial_states.grad, torch.full_like(initial_states, 2))
    assert module._get_causal_conv1d_last_route() == "native-autograd"


def test_bulk_backend_training_dispatch_includes_internal_state(monkeypatch):
    module = _ops_module()
    x_btd = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    initial_state = torch.randn(1, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    observed = {}

    class Backend:
        def __call__(self, x, native_weight, cu_seqlens, **kwargs):
            observed.update(x=x, weight=native_weight, cu_seqlens=cu_seqlens, **kwargs)
            return {
                "output_tensor": x.clone(),
                "final_state_tensor": kwargs["initial_state"].clone(),
            }

    def get_backend(x, native_weight, bias, cu_seqlens, native_initial, output_final_state, deterministic):
        observed.update(cache_initial=native_initial, cache_final=output_final_state, deterministic=deterministic)
        return Backend()

    monkeypatch.setattr(module, "_get_causal_conv1d_training_backend", get_backend)
    output, final_state = module._run_causal_conv1d_bulk_backend(
        x_btd,
        weight,
        None,
        None,
        initial_state=initial_state,
        output_final_state=True,
    )

    assert output.shape == x_btd.shape
    assert final_state.shape == initial_state.shape
    assert observed["cache_initial"] is initial_state
    assert observed["initial_state"] is initial_state
    assert observed["cache_final"] is True
    assert observed["output_final_state"] is True


def test_bulk_backend_inference_dispatch_includes_internal_state(monkeypatch):
    module = _ops_module()
    x_btd = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    initial_state = torch.randn(1, 8, 4, dtype=torch.bfloat16)
    observed = {}

    def forward(x, native_weight, **kwargs):
        observed.update(x=x, weight=native_weight, **kwargs)
        return {
            "output_tensor": x.clone(),
            "final_state_tensor": kwargs["initial_state_tensor"].clone(),
        }

    # The route imports ``autograd``, whose ``backward`` takes more from ``api`` than this stand-in has: load it first.
    importlib.import_module("cudnn.causal_conv1d_bulk_sm100.autograd")
    fake_api = SimpleNamespace(causal_conv1d_bulk_fwd_wrapper_sm100=forward)
    monkeypatch.setitem(sys.modules, "cudnn.causal_conv1d_bulk_sm100.api", fake_api)
    with torch.no_grad():
        output, final_state = module._run_causal_conv1d_bulk_backend(
            x_btd,
            weight,
            None,
            None,
            initial_state=initial_state,
            output_final_state=True,
        )

    assert output.shape == x_btd.shape
    assert final_state.shape == initial_state.shape
    assert observed["initial_state_tensor"] is initial_state
    assert observed["output_final_state"] is True


def test_full_width_backend_cache_is_not_accepted_as_public_state():
    module = _ops_module()
    backing = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    full_width_cache = torch.randn(1, 8, 4, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=r"initial_states must have shape \(1, 8, 3\)"):
        module.causal_conv1d(x, weight, initial_states=full_width_cache, activation="silu")


@pytest.mark.parametrize("with_seq_idx", [False, True])
def test_dense_and_seq_idx_states_use_batch_rows(with_seq_idx):
    module = _ops_module()
    backing = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    state = torch.randn(2, 8, 3, dtype=torch.bfloat16)
    seq_idx = torch.zeros(2, 5, dtype=torch.int32) if with_seq_idx else None

    result = module._validate_causal_conv1d_sequence_contract(
        x,
        weight,
        None,
        seq_idx,
        None,
        state,
        False,
        None,
    )

    assert result is None
    with pytest.raises(ValueError, match=r"initial_states must have shape \(2, 8, 3\)"):
        module._validate_causal_conv1d_sequence_contract(
            x,
            weight,
            None,
            seq_idx,
            None,
            torch.randn(1, 8, 3, dtype=torch.bfloat16),
            False,
            None,
        )


def test_packed_states_use_number_of_sequences_not_storage_batch():
    module = _ops_module()
    backing = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)
    initial_states = torch.randn(2, 8, 3, dtype=torch.bfloat16)
    final_states_out = torch.empty_like(initial_states)

    result = module._validate_causal_conv1d_sequence_contract(
        x,
        weight,
        None,
        None,
        cu_seqlens,
        initial_states,
        True,
        final_states_out,
    )

    assert result is None
    with pytest.raises(ValueError, match=r"initial_states must have shape \(2, 8, 3\)"):
        module._validate_causal_conv1d_sequence_contract(
            x,
            weight,
            None,
            None,
            cu_seqlens,
            torch.randn(1, 8, 3, dtype=torch.bfloat16),
            True,
            final_states_out,
        )


def test_exact_shape_training_backend_is_private_and_reused(monkeypatch):
    module = _ops_module()
    module._CAUSAL_CONV1D_TRAINING_CACHE.clear()
    x_btd = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    created = []
    backend = object()

    monkeypatch.setattr(module, "_causal_conv1d_training_key", lambda *args: ("same-shape",))
    monkeypatch.setattr(
        module,
        "_compile_causal_conv1d_training_backend",
        lambda *args: created.append(args) or backend,
    )

    assert module._get_causal_conv1d_training_backend(x_btd, weight, None, None) is backend
    assert module._get_causal_conv1d_training_backend(x_btd, weight, None, None) is backend
    assert len(created) == 1


def test_training_cache_keys_every_routed_plan_field_but_not_packed_values(monkeypatch):
    module = _ops_module()
    properties = SimpleNamespace(major=10, minor=0, multi_processor_count=148)
    monkeypatch.setattr(module.torch.cuda, "get_device_properties", lambda device: properties)

    x_btd = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    bias = torch.randn(8, dtype=torch.bfloat16)
    packed_a = torch.tensor([0, 2, 5], dtype=torch.int32)
    packed_b = torch.tensor([0, 1, 5], dtype=torch.int32)
    packed_more_sequences = torch.tensor([0, 1, 3, 5], dtype=torch.int32)
    initial_state = torch.randn(1, 8, 4, dtype=torch.bfloat16)

    dense_key = module._causal_conv1d_training_key(x_btd, weight, None, None)
    biased_key = module._causal_conv1d_training_key(x_btd, weight, bias, None)
    packed_a_key = module._causal_conv1d_training_key(x_btd, weight, None, packed_a)
    packed_b_key = module._causal_conv1d_training_key(x_btd, weight, None, packed_b)
    packed_more_sequences_key = module._causal_conv1d_training_key(x_btd, weight, None, packed_more_sequences)
    initial_state_key = module._causal_conv1d_training_key(x_btd, weight, None, None, initial_state, False)
    final_state_key = module._causal_conv1d_training_key(x_btd, weight, None, None, initial_state, True)
    strided_weight = torch.empty(4, 8, dtype=torch.bfloat16).transpose(0, 1)
    strided_weight_key = module._causal_conv1d_training_key(x_btd, strided_weight, None, None)

    assert dense_key != biased_key
    assert dense_key != packed_a_key
    assert packed_a_key == packed_b_key
    # Packed N is a runtime value: varying sequence counts share one plan.
    assert packed_a_key == packed_more_sequences_key
    packed_state_key = module._causal_conv1d_training_key(x_btd, weight, None, packed_a, torch.randn(2, 8, 4, dtype=torch.bfloat16))
    assert packed_state_key == module._causal_conv1d_training_key(x_btd, weight, None, packed_more_sequences, torch.randn(3, 8, 4, dtype=torch.bfloat16))
    assert packed_state_key != packed_a_key
    assert dense_key != initial_state_key
    assert initial_state_key != final_state_key
    assert dense_key != strided_weight_key


def test_unmapped_state_and_seq_idx_modes_decline_explicitly():
    module = _ops_module()
    backing = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    seq_idx = torch.zeros(1, 5, dtype=torch.int32)

    with pytest.raises(NotImplementedError, match="does not yet implement"):
        module.causal_conv1d(x, weight, seq_idx=seq_idx, activation="silu")


def test_cu_seqlens_packed_route_returns_a_tensor_and_is_mutually_exclusive(
    monkeypatch,
):
    module = _ops_module()
    backing = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)
    output_btd = torch.empty_like(backing)
    observed = {}

    monkeypatch.setattr(module, "_can_route_causal_conv1d_bulk", lambda *args: True)

    def run(x_btd, native_weight, bias, native_cu_seqlens, forward_output=None):
        observed.update(x_btd=x_btd, weight=native_weight, cu_seqlens=native_cu_seqlens)
        assert forward_output is None  # inference runs native's own forward
        return output_btd

    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", run)
    output = module.causal_conv1d(x, weight, None, "silu", cu_seqlens=cu_seqlens)

    assert type(output) is torch.Tensor
    assert output.shape == x.shape
    assert observed["x_btd"].data_ptr() == x.data_ptr()
    assert observed["cu_seqlens"] is cu_seqlens
    assert module._get_causal_conv1d_last_route() == "native-inference"

    with pytest.raises(ValueError, match="mutually exclusive"):
        module.causal_conv1d(
            x,
            weight,
            None,
            "silu",
            seq_idx=torch.zeros(1, 5, dtype=torch.int32),
            cu_seqlens=cu_seqlens,
        )


def test_generic_route_is_recorded_only_after_success(monkeypatch):
    module = _ops_module()
    x = torch.randn(2, 8, 5)
    weight = torch.randn(8, 3)
    expected = torch.empty_like(x)

    monkeypatch.setattr(module, "_can_route_causal_conv1d_bulk", lambda *args: False)
    monkeypatch.setattr(
        module.torch.ops.cudnn,
        "causal_conv1d_fwd_primitive",
        lambda *args: expected,
    )

    assert module.causal_conv1d(x, weight) is expected
    assert module._get_causal_conv1d_last_route() == "generic-cudnn"

    with pytest.raises(NotImplementedError, match="activation must"):
        module.causal_conv1d(x, weight, activation="relu")
    assert module._get_causal_conv1d_last_route() is None


@pytest.mark.parametrize("status", [3000, 3007, 3009])
def test_generic_route_declines_a_backend_not_supported_status(monkeypatch, status):
    module = _ops_module()
    x = torch.randn(2, 8, 5)
    weight = torch.randn(8, 3)

    def primitive(*args):
        raise RuntimeError(f"cudnnCausalConv1dForward failed with status {status}")

    monkeypatch.setattr(module, "_can_route_causal_conv1d_bulk", lambda *args: False)
    monkeypatch.setattr(module.torch.ops.cudnn, "causal_conv1d_fwd_primitive", primitive)
    monkeypatch.setattr(module.torch.cuda, "get_device_capability", lambda device=None: (10, 7))

    with pytest.raises(NotImplementedError) as declined:
        module.causal_conv1d(x, weight)
    text = str(declined.value)
    assert "does not support this causal_conv1d call on compute capability 10.7" in text
    assert f"cudnnCausalConv1dForward returned the not-supported status {status}" in text
    assert isinstance(declined.value.__cause__, RuntimeError)
    assert module._get_causal_conv1d_last_route() is None


@pytest.mark.parametrize(
    "message",
    [
        "cudnnCausalConv1dForward failed with status 2000",
        "cudnnCausalConv1dForward failed with status 4000",
        "cudnnCausalConv1dForward failed with status 5000",
        "CUDA error: an illegal memory access was encountered",
        "status 3009",
    ],
)
def test_generic_route_keeps_every_other_backend_error(monkeypatch, message):
    module = _ops_module()
    x = torch.randn(2, 8, 5)
    weight = torch.randn(8, 3)

    def primitive(*args):
        raise RuntimeError(message)

    monkeypatch.setattr(module, "_can_route_causal_conv1d_bulk", lambda *args: False)
    monkeypatch.setattr(module.torch.ops.cudnn, "causal_conv1d_fwd_primitive", primitive)
    monkeypatch.setattr(module.torch.cuda, "get_device_capability", lambda device=None: (10, 7))

    with pytest.raises(RuntimeError) as failed:
        module.causal_conv1d(x, weight)
    assert type(failed.value) is RuntimeError
    assert str(failed.value) == message
    assert module._get_causal_conv1d_last_route() is None


class _OnDevice(torch.Tensor):
    """A host tensor that reports a device placement, so the real route check reaches its target gate without a GPU."""

    is_cuda = True


def _native_layout_operands():
    x = torch.randn(1, 5, 8, dtype=torch.bfloat16).as_subclass(_OnDevice).transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16).as_subclass(_OnDevice)
    return x, weight


def _device_with_dsl(monkeypatch, module, capability, target_error):
    """A device of this capability beside a DSL at the version floor; only the target requirement is scripted."""

    import cudnn._causal_conv1d_arch as arch
    import cudnn.frost.buffers as buffers

    asked = []

    def requirement(compute_capability):
        asked.append(compute_capability)
        return target_error

    floor = ".".join(str(part) for part in buffers.CUTEDSL_MIN_VERSION)
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", floor)))
    monkeypatch.setattr(module.torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(arch, "cutedsl_target_requirement_error", requirement)
    return asked


def test_route_check_takes_sm107_only_with_a_dsl_for_its_target(monkeypatch):
    module = _ops_module()
    x, weight = _native_layout_operands()

    asked = _device_with_dsl(monkeypatch, module, (10, 7), None)
    assert module._can_route_causal_conv1d_bulk(x, weight, None, None, "silu") is True
    assert asked == [(10, 7)]

    asked = _device_with_dsl(monkeypatch, module, (10, 7), "an older compiler")
    assert module._can_route_causal_conv1d_bulk(x, weight, None, None, "silu") is False
    assert asked == [(10, 7)]

    # An unlisted target is refused before the DSL is asked about it.
    asked = _device_with_dsl(monkeypatch, module, (10, 1), None)
    assert module._can_route_causal_conv1d_bulk(x, weight, None, None, "silu") is False
    assert asked == []


def _without_se(monkeypatch, module):
    """``auto`` asks SE first; these cases check the native and library routes behind it."""

    monkeypatch.setattr(module, "_se_admits", lambda *args, **kwargs: False)
    monkeypatch.setattr(module, "_try_causal_conv1d_se", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_try_causal_conv1d_se_dense", lambda *args, **kwargs: None)


def test_sm107_with_a_dsl_for_its_target_takes_the_native_route(monkeypatch):
    module = _ops_module()
    x, weight = _native_layout_operands()
    _device_with_dsl(monkeypatch, module, (10, 7), None)
    _without_se(monkeypatch, module)

    def generic(*args):
        raise AssertionError("the generic route must not run")

    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", lambda x_btd, native_weight, bias, cu_seqlens, forward_output=None: torch.empty_like(x_btd))
    monkeypatch.setattr(module.torch.ops.cudnn, "causal_conv1d_fwd_primitive", generic)

    output = module.causal_conv1d(x, weight, activation="silu")
    assert output.shape == x.shape
    assert module._get_causal_conv1d_last_route() == "native-inference"


def test_sm107_without_a_dsl_for_its_target_leaves_the_native_route(monkeypatch):
    module = _ops_module()
    x, weight = _native_layout_operands()
    expected = torch.empty_like(x)
    _device_with_dsl(monkeypatch, module, (10, 7), "an older compiler")
    _without_se(monkeypatch, module)

    def native(*args, **kwargs):
        raise AssertionError("the native route must not run")

    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", native)
    monkeypatch.setattr(module.torch.ops.cudnn, "causal_conv1d_fwd_primitive", lambda *args: expected)

    # A plain call uses the library primitive.
    assert module.causal_conv1d(x, weight, activation="silu") is expected
    assert module._get_causal_conv1d_last_route() == "generic-cudnn"

    # A stateful or packed call has no other route: it declines.
    with pytest.raises(NotImplementedError, match="cannot execute this stateful causal_conv1d call"):
        module.causal_conv1d(x, weight, activation="silu", return_final_states=True)
    assert module._get_causal_conv1d_last_route() is None
    with pytest.raises(NotImplementedError, match="cannot execute this cu_seqlens-packed causal_conv1d call"):
        module.causal_conv1d(x, weight, activation="silu", cu_seqlens=torch.tensor([0, 2, 5], dtype=torch.int32))
    assert module._get_causal_conv1d_last_route() is None


@pytest.mark.parametrize("target_error", [None, "an older compiler"])
def test_dense_se_on_sm107_asks_the_dsl_target_before_it_runs(monkeypatch, target_error):
    """Under torch.compile the kernel's own target check runs only at execution, so the route asks first."""

    module = _ops_module()
    x, weight = _native_layout_operands()
    _device_with_dsl(monkeypatch, module, (10, 7), target_error)
    from cudnn.causal_conv1d_se import dense

    ran = []
    monkeypatch.setattr(dense, "_tuned", lambda *args: True)
    monkeypatch.setattr(dense, "dense_causal_conv1d", lambda *args: ran.append(args) or torch.empty_like(x))

    result = module._try_causal_conv1d_se_dense(x, weight, None, "silu")
    assert (result is None) == (target_error is not None)
    assert len(ran) == (target_error is None)


def _pitched_operands(batch=1, tokens=5, channels=16, pitch=24, column=0):
    """``x`` as the ``[B, D, T]`` view of rows that stand at ``pitch`` elements inside a wider buffer, from ``column`` on."""

    slab = torch.randn(batch, tokens, pitch).to(torch.bfloat16).as_subclass(_OnDevice)
    x = slab[:, :, column : column + channels].transpose(1, 2)
    weight = torch.randn(channels, 4, dtype=torch.bfloat16).as_subclass(_OnDevice)
    return x, weight


def _recording_backend(monkeypatch, seen):
    """A stand-in for the compiled entry that allocates its results as the entry does and records the rows it is handed."""

    def forward(x_btd, weight, *, cu_seqlens_tensor=None, initial_state_tensor=None, output_final_state=False, bias_tensor=None):
        seen.append(x_btd)
        batch, tokens, channels = x_btd.shape
        sequences = batch if cu_seqlens_tensor is None else cu_seqlens_tensor.shape[0] - 1
        result = {"output_tensor": torch.empty(batch, tokens, channels, dtype=x_btd.dtype)}
        result["final_state_tensor"] = torch.zeros(sequences, channels, 4, dtype=x_btd.dtype) if output_final_state else torch.empty(0)
        seen.append(result["output_tensor"])
        return result

    # The route imports ``autograd``, whose ``backward`` takes more from ``api`` than this stand-in has: load it first.
    importlib.import_module("cudnn.causal_conv1d_bulk_sm100.autograd")
    fake_api = SimpleNamespace(causal_conv1d_bulk_fwd_wrapper_sm100=forward)
    monkeypatch.setitem(sys.modules, "cudnn.causal_conv1d_bulk_sm100.api", fake_api)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7), (11, 0), (12, 0), (12, 1)])
@pytest.mark.parametrize("tokens,channels,pitch", [(2, 10240, 16384), (5, 16, 24)])
def test_route_check_takes_rows_at_a_pitch_on_the_vector_schedule(monkeypatch, capability, tokens, channels, pitch):
    module = _ops_module()
    x, weight = _pitched_operands(tokens=tokens, channels=channels, pitch=pitch)
    assert not x.transpose(1, 2).is_contiguous()
    _device_with_dsl(monkeypatch, module, capability, None)

    assert module._can_route_causal_conv1d_bulk(x, weight, None, None, "silu") is True
    with torch.no_grad():
        assert module._can_route_causal_conv1d_bulk(x, weight.requires_grad_(), None, None, "silu") is True


@pytest.mark.parametrize(
    "case,batch",
    [
        # One sequence wherever the layout allows it, so that the packed call (B == 1) is held as well.
        ("pitch-not-a-multiple-of-eight", 1),
        ("pitch-under-the-channel-count", 1),
        ("batch-axis-off-the-pitch", 2),
        ("channel-stride", 1),
        ("unaligned-base", 1),
        ("one-token-rows", 2),
    ],
)
def test_every_other_layout_stays_off_the_native_route(monkeypatch, case, batch):
    module = _ops_module()
    capability = (10, 0)
    x, weight = _pitched_operands(batch=batch)
    if case == "pitch-not-a-multiple-of-eight":
        x, weight = _pitched_operands(batch=batch, pitch=20)
    elif case == "pitch-under-the-channel-count":
        # Rows of 16 channels that stand 8 elements apart: they overlap.
        rows = torch.randn(4 * 8 + 16).to(torch.bfloat16).as_subclass(_OnDevice).as_strided((batch, 5, 16), (40, 8, 1))
        x = rows.transpose(1, 2)
    elif case == "batch-axis-off-the-pitch":
        x = torch.randn(batch, 6, 24).to(torch.bfloat16).as_subclass(_OnDevice)[:, :5, :16].transpose(1, 2)
    elif case == "channel-stride":
        x = torch.randn(batch, 5, 32).to(torch.bfloat16).as_subclass(_OnDevice)[:, :, ::2].transpose(1, 2)
    elif case == "unaligned-base":
        x, weight = _pitched_operands(batch=batch, column=1)
    elif case == "one-token-rows":
        # One token row per sequence: only the batch axis steps, by an extent of the caller's buffer, never a pitch to compile for.
        x, weight = _pitched_operands(batch=batch, tokens=1)
        assert tuple(x.transpose(1, 2).stride()) == (24, 24, 1)
    else:
        raise AssertionError(f"unhandled case {case}")
    expected = torch.empty_like(x)
    _device_with_dsl(monkeypatch, module, capability, None)
    _without_se(monkeypatch, module)

    def native(*args, **kwargs):
        raise AssertionError("the native route must not run")

    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", native)
    monkeypatch.setattr(module.torch.ops.cudnn, "causal_conv1d_fwd_primitive", lambda *args: expected)

    assert module._can_route_causal_conv1d_bulk(x, weight, None, None, "silu") is False
    # A plain call keeps the library primitive, which takes any layout.
    assert module.causal_conv1d(x, weight, activation="silu") is expected
    assert module._get_causal_conv1d_last_route() == "generic-cudnn"
    # A stateful or packed call has no other route: it declines.
    with pytest.raises(NotImplementedError, match="cannot execute this stateful causal_conv1d call"):
        module.causal_conv1d(x, weight, activation="silu", return_final_states=True)
    if batch == 1:
        with pytest.raises(NotImplementedError, match="cannot execute this cu_seqlens-packed causal_conv1d call"):
            module.causal_conv1d(x, weight, activation="silu", cu_seqlens=torch.tensor([0, 2, 5], dtype=torch.int32))


def test_pitched_rows_with_a_differentiable_initial_state_route_to_training(monkeypatch):
    module = _ops_module()
    x, weight = _pitched_operands()
    initial_states = torch.randn(1, 16, 3).to(torch.bfloat16).requires_grad_()
    _device_with_dsl(monkeypatch, module, (10, 0), None)
    seen = []

    def fake_training_backend(x_btd, w, bias, cu_seqlens, initial_state, output_final_state, deterministic):
        def run(x_in, w_in, cu_in, *, bias=None, initial_state=None, output_final_state=False, forward_output=None):
            seen.append(x_in)
            batch, tokens, channels = x_in.shape
            out = torch.empty(batch, tokens, channels, dtype=x_in.dtype)
            final = torch.zeros(batch, channels, 4, dtype=x_in.dtype)
            return {"output_tensor": out, "final_state_tensor": final}

        return run

    monkeypatch.setattr(module, "_get_causal_conv1d_training_backend", fake_training_backend)

    output, final_states = module.causal_conv1d(x, weight, activation="silu", initial_states=initial_states, return_final_states=True)
    assert len(seen) == 1
    assert seen[0].data_ptr() == x.data_ptr()
    assert tuple(seen[0].stride()) == (5 * 24, 24, 1)
    assert tuple(output.shape) == tuple(x.shape)
    assert tuple(final_states.shape) == (1, 16, 3)
    assert module._get_causal_conv1d_last_route() == "native-autograd"


@pytest.mark.parametrize("case", ["pitched", "pitched-training", "pitched-unaligned", "channel-last"])
def test_dense_se_leaves_rows_at_a_pitch_to_the_native_route_that_reads_them_in_place(monkeypatch, case):
    module = _ops_module()
    if case == "channel-last":
        x, weight = _native_layout_operands()
    else:
        x, weight = _pitched_operands(column=1 if case == "pitched-unaligned" else 0)
    if case == "pitched-training":
        weight.requires_grad_()
    _device_with_dsl(monkeypatch, module, (10, 0), None)
    from cudnn.causal_conv1d_se import dense

    ran = []
    monkeypatch.setattr(dense, "_tuned", lambda *args: True)
    monkeypatch.setattr(dense, "dense_causal_conv1d", lambda *args: ran.append(args) or torch.empty_like(x))

    result = module._try_causal_conv1d_se_dense(x, weight, None, "silu")
    # Native takes aligned pitched rows in both inference and training; dense SE keeps every call native declines.
    assert (result is None) == (case in ("pitched", "pitched-training"))
    assert len(ran) == (case not in ("pitched", "pitched-training"))


@pytest.mark.parametrize("operand", ["x-negative", "x-zero", "weight-negative", "bias-zero", "initial-states-negative"])
def test_lazy_operands_stay_off_se(monkeypatch, operand):
    """SE hands its kernels storage, which holds neither a lazy negative view's values nor a zero tensor's."""

    module = _ops_module()
    x, weight = _native_layout_operands()
    bias = torch.randn(8, dtype=torch.bfloat16).as_subclass(_OnDevice)
    initial_states = torch.randn(1, 8, 3, dtype=torch.bfloat16)
    if operand == "x-negative":
        x = torch._neg_view(x)
    elif operand == "x-zero":
        x = torch._efficientzerotensor((1, 5, 8), dtype=torch.bfloat16).as_subclass(_OnDevice).transpose(1, 2)
    elif operand == "weight-negative":
        weight = torch._neg_view(weight)
    elif operand == "bias-zero":
        bias = torch._efficientzerotensor((8,), dtype=torch.bfloat16).as_subclass(_OnDevice)
    else:
        initial_states = torch._neg_view(initial_states)
    assert any(t.is_neg() or t._is_zerotensor() for t in (x, weight, bias, initial_states))
    _device_with_dsl(monkeypatch, module, (10, 0), None)
    from cudnn.causal_conv1d_se import dense

    ran = []
    monkeypatch.setattr(dense, "_tuned", lambda *args: True)
    monkeypatch.setattr(dense, "dense_causal_conv1d", lambda *args: ran.append(args) or torch.empty_like(x))
    monkeypatch.setattr(module, "_se_packed_operands", lambda *args: ran.append(args))

    if operand != "initial-states-negative":
        assert module._try_causal_conv1d_se_dense(x, weight, bias, "silu") is None
    assert module._try_causal_conv1d_se(x, weight, bias, "silu", None, initial_states, True, None) is None
    assert ran == []


def _zero_tensors_like(tensor):
    """Zero tensors (``Tensor._is_zerotensor()``) with the shape, the strides, the dtype and the placement ``tensor`` reports.
    Neither has storage: the data pointer of the first is null, that of the second 16 bytes from null, an aligned address."""

    span = 1 + sum((extent - 1) * stride for extent, stride in zip(tensor.shape, tensor.stride()))
    zeros = []
    for elements_in in (0, 16 // tensor.element_size()):
        zero = torch._efficientzerotensor((elements_in + span,), dtype=tensor.dtype).as_strided(tuple(tensor.shape), tensor.stride(), elements_in)
        assert zero._is_zerotensor() and zero.stride() == tensor.stride() and zero.data_ptr() == elements_in * tensor.element_size()
        zeros.append(zero.as_subclass(type(tensor)))
    return zeros


@pytest.mark.parametrize(
    "operand",
    [
        "x-pitched",
        "x-contiguous",
        "weight",
        "bias",
        "cu_seqlens",
        "x-pitched-zero-tensor",
        "x-contiguous-zero-tensor",
        "weight-zero-tensor",
        "bias-zero-tensor",
        "cu_seqlens-zero-tensor",
    ],
)
def test_a_lazy_negative_view_stays_off_the_native_route(monkeypatch, operand):
    """The native route hands the kernel storage, and a lazy negative view (``Tensor.is_neg()``) stores the negation of its
    values while it keeps the layout, the pitch and the alignment of the tensor it views. A zero tensor
    (``Tensor._is_zerotensor()``) has such a layout and no storage at all."""

    module = _ops_module()
    cell, operand = operand, operand.removesuffix("-zero-tensor")
    x, weight = _native_layout_operands() if operand == "x-contiguous" else _pitched_operands()
    operands = {
        "x": x,
        "weight": weight,
        "bias": torch.zeros(x.shape[1], dtype=torch.bfloat16).as_subclass(_OnDevice),
        "cu_seqlens": torch.tensor([0, 2, 5], dtype=torch.int32).as_subclass(_OnDevice),
    }
    _device_with_dsl(monkeypatch, module, (10, 0), None)
    _without_se(monkeypatch, module)

    def native(*args, **kwargs):
        raise AssertionError("the native route must not run")

    expected = torch.empty_like(x)
    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", native)
    monkeypatch.setattr(module.torch.ops.cudnn, "causal_conv1d_fwd_primitive", lambda *args: expected)

    with torch.no_grad():
        # The stored operands take the route; the lazy negative view of one of them, same address and strides, does not, and
        # neither does a zero tensor with those strides.
        assert module._can_route_causal_conv1d_bulk(*operands.values(), "silu") is True
        name = "x" if operand.startswith("x-") else operand
        stored = operands[name]
        if cell.endswith("-zero-tensor"):
            lazy_forms = _zero_tensors_like(stored)
        else:
            lazy_forms = [torch._neg_view(stored)]
            assert lazy_forms[0].is_neg() and lazy_forms[0].data_ptr() == stored.data_ptr() and lazy_forms[0].stride() == stored.stride()
        for lazy in lazy_forms:
            operands[name] = lazy
            assert module._can_route_causal_conv1d_bulk(*operands.values(), "silu") is False

            x, weight, bias, cu_seqlens = operands.values()
            # A stateful or packed call has no other route: it declines.
            with pytest.raises(NotImplementedError, match="cannot execute this stateful causal_conv1d call"):
                module.causal_conv1d(x, weight, bias, activation="silu", cu_seqlens=cu_seqlens, return_final_states=True)
            with pytest.raises(NotImplementedError, match="cannot execute this cu_seqlens-packed causal_conv1d call"):
                module.causal_conv1d(x, weight, bias, activation="silu", cu_seqlens=cu_seqlens)
            if name != "cu_seqlens":
                # A plain call goes to the library primitive as it was given: a registered operator, which PyTorch hands resolved values.
                assert module.causal_conv1d(x, weight, bias, activation="silu") is expected
                assert module._get_causal_conv1d_last_route() == "generic-cudnn"


@pytest.mark.parametrize(
    "mode,batch,tokens,channels,pitch",
    [
        ("plain", 1, 5, 16, 24),
        ("stateful", 1, 5, 16, 24),
        ("packed", 1, 5, 16, 24),
        ("packed-stateful", 1, 5, 16, 24),
        ("plain", 2, 5, 16, 24),
        ("stateful", 2, 5, 16, 24),
        ("stateful", 1, 2, 10240, 16384),
        ("packed-stateful", 1, 2, 10240, 16384),
        ("plain-free-batch-stride", 1, 5, 16, 24),
        ("stateful-free-batch-stride", 1, 5, 16, 24),
    ],
)
def test_pitched_rows_reach_the_backend_and_its_buffer_comes_back_without_a_copy(monkeypatch, mode, batch, tokens, channels, pitch):
    module = _ops_module()
    x, weight = _pitched_operands(batch=batch, tokens=tokens, channels=channels, pitch=pitch)
    if "free-batch-stride" in mode:
        # One sequence: the batch axis is a size-1 dimension whose stride the caller's view leaves free.
        x = torch.randn(2, tokens + 1, pitch).to(torch.bfloat16).as_subclass(_OnDevice)[:1, :tokens, :channels].transpose(1, 2)
        assert tuple(x.transpose(1, 2).stride()) == ((tokens + 1) * pitch, pitch, 1)
    _device_with_dsl(monkeypatch, module, (10, 0), None)
    _without_se(monkeypatch, module)
    seen = []
    _recording_backend(monkeypatch, seen)
    keywords = {}
    sequences = batch
    if "packed" in mode:
        keywords["cu_seqlens"] = torch.tensor([0, 2, tokens], dtype=torch.int32).as_subclass(_OnDevice)
        sequences = 2
    if "stateful" in mode:
        keywords["initial_states"] = torch.randn(sequences, channels, 3).to(torch.bfloat16)
        keywords["return_final_states"] = True
        keywords["final_states_out"] = torch.empty(sequences, 3, channels, dtype=torch.bfloat16).transpose(1, 2)

    with torch.no_grad():
        result = module.causal_conv1d(x, weight, activation="silu", **keywords)

    output = result[0] if "stateful" in mode else result
    rows, backend_output = seen
    assert rows.data_ptr() == x.data_ptr()
    assert tuple(rows.shape) == (batch, tokens, channels) and tuple(rows.stride()) == (tokens * pitch, pitch, 1)
    assert output.data_ptr() == backend_output.data_ptr()
    assert tuple(output.shape) == tuple(x.shape)
    assert tuple(output.transpose(1, 2).stride()) == (tokens * channels, channels, 1)
    assert module._get_causal_conv1d_last_route() == "native-inference"
    if "stateful" in mode:
        assert result[1] is keywords["final_states_out"]


def _tensor_work_of(call):
    """Names of the tensor operations ``call`` runs that are not views: each allocates, or writes and so launches on a device."""

    from torch.utils._python_dispatch import TorchDispatchMode

    names = []

    class Work(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if not func.is_view:
                names.append(func.name())
            return func(*args, **(kwargs or {}))

    with Work(), torch.no_grad():
        call()
    return names


@pytest.mark.parametrize("mode", ["plain", "stateful", "packed-stateful"])
def test_a_call_on_pitched_rows_does_the_tensor_work_of_the_contiguous_call(monkeypatch, mode):
    module = _ops_module()
    batch, tokens, channels = 1, 5, 16
    pitched, weight = _pitched_operands(batch=batch, tokens=tokens, channels=channels, pitch=24)
    contiguous = pitched.transpose(1, 2).contiguous().as_subclass(_OnDevice).transpose(1, 2)
    assert contiguous.transpose(1, 2).is_contiguous() and not pitched.transpose(1, 2).is_contiguous()
    _device_with_dsl(monkeypatch, module, (10, 0), None)
    _without_se(monkeypatch, module)
    _recording_backend(monkeypatch, [])

    def call(x):
        keywords = {}
        sequences = batch
        if "packed" in mode:
            keywords["cu_seqlens"] = torch.tensor([0, 2, tokens], dtype=torch.int32).as_subclass(_OnDevice)
            sequences = 2
        if "stateful" in mode:
            keywords["initial_states"] = torch.zeros(sequences, channels, 3, dtype=torch.bfloat16)
            keywords["return_final_states"] = True
            keywords["final_states_out"] = torch.empty(sequences, 3, channels, dtype=torch.bfloat16).transpose(1, 2)
        return lambda: module.causal_conv1d(x, weight, activation="silu", **keywords)

    contiguous_work = _tensor_work_of(call(contiguous))
    pitched_work = _tensor_work_of(call(pitched))

    assert pitched_work == contiguous_work
    # The stand-in allocates the output and the state; the adapters of a stateful call pad the history and copy the state out.
    expected = ["aten::empty.memory_format"] * 2
    if "stateful" in mode:
        expected = ["aten::zeros_like", "aten::cat", "aten::empty.memory_format", "aten::zeros", "aten::copy_"]
    assert pitched_work == expected


@pytest.mark.parametrize(
    "layout",
    ["row-major", "channel-last", "pitched", "pitched-batch", "pitched-one-token", "stepped-channels", "stepped-tokens", "one-token", "expanded"],
)
@pytest.mark.parametrize("producer", ["native", "generic"])
def test_output_layout_adapter_returns_what_a_new_tensor_like_the_input_has(layout, producer):
    """Whatever the input's layout, the result is laid out as ``torch.empty_like(x)``; a result that already is comes back as it is."""

    module = _ops_module()
    public_x = {
        "row-major": lambda: torch.randn(2, 16, 5),
        "channel-last": lambda: torch.randn(2, 5, 16).transpose(1, 2),
        "pitched": lambda: torch.randn(1, 5, 24)[:, :, :16].transpose(1, 2),
        "pitched-batch": lambda: torch.randn(2, 5, 24)[:, :, :16].transpose(1, 2),
        "pitched-one-token": lambda: torch.randn(3, 24)[:, :16].unsqueeze(1).transpose(1, 2),
        "stepped-channels": lambda: torch.randn(2, 5, 32)[:, :, ::2].transpose(1, 2),
        "stepped-tokens": lambda: torch.randn(2, 16, 10)[:, :, ::2],
        "one-token": lambda: torch.randn(2, 16, 1),
        "expanded": lambda: torch.randn(1, 16, 5).expand(2, 16, 5),
    }[layout]()
    batch, channels, tokens = public_x.shape
    backend_output = torch.randn(batch, tokens, channels).transpose(1, 2) if producer == "native" else torch.randn(batch, channels, tokens)

    result = module._match_causal_conv1d_output_layout(backend_output, public_x)

    torch.testing.assert_close(result, backend_output)
    wanted = torch.empty_like(public_x)
    observable = [axis for axis in range(3) if public_x.shape[axis] > 1]
    assert [result.stride(axis) for axis in observable] == [wanted.stride(axis) for axis in observable]
    if layout.startswith("pitched") and producer == "native":
        assert result is backend_output


def test_mixed_fp32_weight_declines_explicitly_when_native_layout_is_unavailable(
    monkeypatch,
):
    module = _ops_module()
    x = torch.randn(1, 8, 5, dtype=torch.bfloat16)
    weight = torch.randn(8, 4, dtype=torch.float32)

    monkeypatch.setattr(module, "_can_route_causal_conv1d_bulk", lambda *args: False)
    with pytest.raises(NotImplementedError, match="BF16 activation with FP32 weight"):
        module.causal_conv1d(x, weight, activation="silu")
    assert module._get_causal_conv1d_last_route() is None


def test_plain_call_on_pitched_rows_with_an_fp32_filter_routes_training_and_declines_unaligned(monkeypatch):
    """BF16 activations with an FP32 filter have the native route only: aligned pitched rows stay on it for both
    inference and training, while an unsupported pitch declines in front of the library primitive."""

    module = _ops_module()
    x, _ = _pitched_operands()
    x_unaligned, _ = _pitched_operands(pitch=20)
    weight = torch.randn(x.shape[1], 4, dtype=torch.float32).as_subclass(_OnDevice)
    _device_with_dsl(monkeypatch, module, (10, 0), None)

    def unreachable(*args, **kwargs):
        raise AssertionError("neither route may run")

    monkeypatch.setattr(module, "_run_causal_conv1d_bulk_backend", unreachable)
    monkeypatch.setattr(module.torch.ops.cudnn, "causal_conv1d_fwd_primitive", unreachable)

    with torch.no_grad():
        assert module._can_route_causal_conv1d_bulk(x, weight, None, None, "silu") is True
    weight.requires_grad_()
    assert module._can_route_causal_conv1d_bulk(x, weight, None, None, "silu") is True
    assert module._can_route_causal_conv1d_bulk(x_unaligned, weight, None, None, "silu") is False
    with pytest.raises(NotImplementedError, match="BF16 activation with FP32 weight requires the native"):
        module.causal_conv1d(x_unaligned, weight, activation="silu")
    assert module._get_causal_conv1d_last_route() is None


def test_last_route_diagnostic_stays_out_of_torch_compile_graph(monkeypatch):
    module = _ops_module()
    x = torch.randn(2, 8, 5)
    weight = torch.randn(8, 3)

    monkeypatch.setattr(
        module.torch.ops.cudnn,
        "causal_conv1d_fwd_primitive",
        lambda public_x, *args: public_x.clone(),
    )
    module._record_causal_conv1d_route("native-inference")

    compiled = torch.compile(module.causal_conv1d, backend="eager", fullgraph=True)
    output = compiled(x, weight)

    torch.testing.assert_close(output, x)
    # Compiled calls neither graph-break on ContextVar nor replace the most
    # recent eager route with a trace-time observation.
    assert module._get_causal_conv1d_last_route() == "native-inference"


def test_last_route_diagnostic_is_thread_and_async_context_local():
    module = _ops_module()
    module._record_causal_conv1d_route("generic-cudnn")
    barrier = threading.Barrier(2)

    def thread_worker(route):
        assert module._get_causal_conv1d_last_route() is None
        module._record_causal_conv1d_route(route)
        barrier.wait()
        return module._get_causal_conv1d_last_route()

    routes = ("native-inference", "native-autograd")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert tuple(pool.map(thread_worker, routes)) == routes
    assert module._get_causal_conv1d_last_route() == "generic-cudnn"

    async def async_worker(route):
        module._record_causal_conv1d_route(route)
        await asyncio.sleep(0)
        return module._get_causal_conv1d_last_route()

    async def run_async_workers():
        return await asyncio.gather(*(async_worker(route) for route in routes))

    assert tuple(asyncio.run(run_async_workers())) == routes
    assert module._get_causal_conv1d_last_route() == "generic-cudnn"


@pytest.mark.parametrize("alias", ["x", "weight", "initial_states"])
def test_final_states_out_must_not_share_memory_with_inputs(alias):
    module = _ops_module()
    backing = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    x = backing.transpose(1, 2)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)
    initial_states = torch.randn(2, 8, 3, dtype=torch.bfloat16)
    if alias == "x":
        final_states_out = x[..., :3]
    elif alias == "weight":
        final_states_out = weight.as_strided((2, 8, 3), (0, 4, 1))
    else:
        final_states_out = initial_states

    with pytest.raises(ValueError, match=f"final_states_out must not share memory with {alias}"):
        module.causal_conv1d(
            x,
            weight,
            activation="silu",
            initial_states=initial_states,
            return_final_states=True,
            final_states_out=final_states_out,
        )


def test_shared_memory_check_uses_addressed_byte_spans_not_storage_identity():
    module = _ops_module()
    storage = torch.empty(2 * 2 * 8 * 3, dtype=torch.bfloat16)
    first = storage[: 2 * 8 * 3].view(2, 8, 3)
    second = storage[2 * 8 * 3 :].view(2, 8, 3)
    shifted = storage[1 : 2 * 8 * 3 + 1].view(2, 8, 3)

    assert not module._tensors_share_memory(first, second)
    assert module._tensors_share_memory(first, shifted)
    assert module._tensors_share_memory(first, first.transpose(1, 2))


def test_training_dispatch_keys_and_forwards_torch_deterministic_mode(monkeypatch):
    module = _ops_module()
    properties = SimpleNamespace(major=10, minor=0, multi_processor_count=148)
    monkeypatch.setattr(module.torch.cuda, "get_device_properties", lambda device: properties)
    x_btd = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    weight = torch.randn(8, 4, dtype=torch.bfloat16, requires_grad=True)

    default_key = module._causal_conv1d_training_key(x_btd, weight, None, None)
    deterministic_key = module._causal_conv1d_training_key(x_btd, weight, None, None, None, False, True)
    assert default_key != deterministic_key

    observed = []

    def get_backend(x, native_weight, bias, cu_seqlens, initial_state, output_final_state, deterministic):
        observed.append(deterministic)
        return lambda *args, **kwargs: x.clone()

    monkeypatch.setattr(module, "_get_causal_conv1d_training_backend", get_backend)
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        module._run_causal_conv1d_bulk_backend(x_btd, weight, None, None)
        torch.use_deterministic_algorithms(True, warn_only=True)
        module._run_causal_conv1d_bulk_backend(x_btd, weight, None, None)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    assert observed == [False, True]


def test_bulk_routing_accepts_aligned_padded_btd_slices_and_keys_on_row_stride(monkeypatch):
    module = _ops_module()
    _device_with_dsl(monkeypatch, module, (10, 3), None)
    properties = SimpleNamespace(major=10, minor=3, multi_processor_count=152)
    monkeypatch.setattr(module.torch.cuda, "get_device_properties", lambda device: properties)

    parent = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    x_padded = parent[:, :, 16:48].transpose(1, 2)
    x_contig = x_padded.transpose(1, 2).contiguous().transpose(1, 2)
    weight = torch.randn(32, 4, dtype=torch.bfloat16)

    assert module._btd_row_stride_if_supported(x_padded.transpose(1, 2)) == 64
    assert module._btd_row_stride_if_supported(x_contig.transpose(1, 2)) == 32

    unaligned_row = torch.randn(1, 16, 34, dtype=torch.bfloat16)[:, :, :32]
    assert module._btd_row_stride_if_supported(unaligned_row) is None

    extra_batch_pad = torch.randn(2, 17, 64, dtype=torch.bfloat16)[:, :16, 16:48]
    assert module._btd_row_stride_if_supported(extra_batch_pad) is None

    key_padded = module._causal_conv1d_training_key(x_padded.transpose(1, 2), weight, None, None)
    key_contig = module._causal_conv1d_training_key(x_contig.transpose(1, 2), weight, None, None)
    assert key_padded != key_contig


def test_pitched_b1_training_view_preserves_original_stride_without_as_strided_grad_node(monkeypatch):
    module = _ops_module()
    _device_with_dsl(monkeypatch, module, (10, 3), None)

    parent = torch.randn(1, 32, 64, dtype=torch.bfloat16).requires_grad_()
    x_bdt = parent[:, :16, 16:48].as_subclass(_OnDevice).transpose(1, 2)
    weight = torch.randn(32, 4, dtype=torch.bfloat16).as_subclass(_OnDevice).requires_grad_()
    expected_stride = tuple(x_bdt.transpose(1, 2).stride())
    assert expected_stride == (32 * 64, 64, 1)

    seen = []

    def fake_training_backend(*args, **kwargs):
        def run(x_in, w_in, cu_in, *, bias=None, initial_state=None, output_final_state=False, forward_output=None):
            seen.append(x_in)
            return torch.empty(x_in.shape, dtype=x_in.dtype)

        return run

    monkeypatch.setattr(module, "_get_causal_conv1d_training_backend", fake_training_backend)

    output = module.causal_conv1d(x_bdt, weight, activation="silu")
    assert tuple(output.shape) == tuple(x_bdt.shape)
    assert len(seen) == 1
    assert tuple(seen[0].stride()) == expected_stride
    assert seen[0].storage_offset() == x_bdt.storage_offset()
    assert seen[0].data_ptr() == x_bdt.data_ptr()
    assert seen[0].grad_fn is not None and "AsStrided" not in type(seen[0].grad_fn).__name__


def test_causal_conv1d_is_supported_matches_signature_and_native_route_contract(monkeypatch):
    module = _ops_module()
    assert inspect.signature(module.causal_conv1d_is_supported).parameters == inspect.signature(module.causal_conv1d).parameters

    _device_with_dsl(monkeypatch, module, (10, 3), None)
    parent = torch.randn(1, 16, 64, dtype=torch.bfloat16).as_subclass(_OnDevice)
    x_padded = parent[:, :, 16:48].transpose(1, 2)
    x_contig = torch.randn(1, 16, 32, dtype=torch.bfloat16).as_subclass(_OnDevice).transpose(1, 2)
    weight = torch.randn(32, 4, dtype=torch.bfloat16).as_subclass(_OnDevice)
    bias = torch.randn(32, dtype=torch.bfloat16).as_subclass(_OnDevice)
    cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int32).as_subclass(_OnDevice)

    module._record_causal_conv1d_route("sentinel")
    assert module.causal_conv1d_is_supported(x_contig, weight, bias, activation="silu")
    assert module.causal_conv1d_is_supported(x_padded, weight, activation="swish")
    assert module.causal_conv1d_is_supported(x_padded, weight, activation="silu", cu_seqlens=cu_seqlens)
    assert module.causal_conv1d_is_supported(x_padded, weight, activation="silu", return_final_states=True)
    assert module._get_causal_conv1d_last_route() == "sentinel"

    # Rejects unsupported layouts, options, dtypes, and invalid states without raising.
    x_unaligned = torch.randn(1, 16, 34, dtype=torch.bfloat16).as_subclass(_OnDevice)[:, :, :32].transpose(1, 2)
    assert not module.causal_conv1d_is_supported(x_unaligned, weight, activation="silu")
    assert not module.causal_conv1d_is_supported(x_contig, weight, activation="identity")
    assert not module.causal_conv1d_is_supported(x_contig, weight, activation="relu")
    assert not module.causal_conv1d_is_supported(x_contig, weight, activation="silu", backend="unknown")
    seq_idx = torch.zeros(1, 16, dtype=torch.int32).as_subclass(_OnDevice)
    assert not module.causal_conv1d_is_supported(x_contig, weight, activation="silu", seq_idx=seq_idx)
    bad_state = torch.randn(1, 32, 4, dtype=torch.bfloat16).as_subclass(_OnDevice)
    assert not module.causal_conv1d_is_supported(x_contig, weight, activation="silu", initial_states=bad_state)
    assert not module.causal_conv1d_is_supported(x_contig, weight, activation="silu", return_final_states=True, final_states_out=x_contig[..., :3])
    assert not module.causal_conv1d_is_supported(x_padded, weight, activation="silu", backend="cake")

    # 1-channel weight with noncanonical stride (8, 1) is contiguous to PyTorch but rejected by api.py.
    x_1ch = torch.randn(1, 16, 1, dtype=torch.bfloat16).as_subclass(_OnDevice).transpose(1, 2)
    w_1ch_bad = torch.randn(2, 8, dtype=torch.bfloat16).as_subclass(_OnDevice)[:1, :4]
    assert w_1ch_bad.is_contiguous() and w_1ch_bad.stride() == (8, 1)
    assert not module.causal_conv1d_is_supported(x_1ch, w_1ch_bad, activation="silu")
    w_1ch_ok = torch.randn(1, 4, dtype=torch.bfloat16).as_subclass(_OnDevice)
    assert module.causal_conv1d_is_supported(x_1ch, w_1ch_ok, activation="silu")

    # Span exceeding INT32_MAX is rejected for scalar forward and for training.
    x_huge_scalar = torch.empty((1, 1 << 24, 129), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice).transpose(1, 2)
    w_129 = torch.empty((129, 4), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice)
    assert not module.causal_conv1d_is_supported(x_huge_scalar, w_129, activation="silu")

    x_huge_vec8 = torch.empty((1, 1 << 24, 128), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice).transpose(1, 2)
    w_128 = torch.empty((128, 4), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice)
    assert module.causal_conv1d_is_supported(x_huge_vec8, w_128, activation="silu")
    w_128_grad = w_128.clone().requires_grad_()
    assert not module.causal_conv1d_is_supported(x_huge_vec8, w_128_grad, activation="silu")

    # Independent forward plan limits (total tokens, channels, packed sequences) are also enforced.
    from cudnn._causal_conv1d_arch import MAX_BULK_PACKED_SEQUENCES, MAX_BULK_SCALAR_GRID_CHANNELS, MAX_BULK_TOTAL_TOKENS

    x_over_tokens = torch.empty((1, MAX_BULK_TOTAL_TOKENS + 1, 8), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice).transpose(1, 2)
    w_8 = torch.empty((8, 4), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice)
    assert not module.causal_conv1d_is_supported(x_over_tokens, w_8, activation="silu")

    x_over_channels = torch.empty((1, 1, MAX_BULK_SCALAR_GRID_CHANNELS + 8), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice).transpose(1, 2)
    w_over_channels = torch.empty((MAX_BULK_SCALAR_GRID_CHANNELS + 8, 4), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice)
    assert not module.causal_conv1d_is_supported(x_over_channels, w_over_channels, activation="silu")

    cu_over_seqs = torch.empty((MAX_BULK_PACKED_SEQUENCES + 2,), dtype=torch.int32, device="meta").as_subclass(_OnDevice)
    x_over_seqs = torch.empty((1, 8, 8), dtype=torch.bfloat16, device="meta").as_subclass(_OnDevice).transpose(1, 2)
    assert not module.causal_conv1d_is_supported(x_over_seqs, w_8, activation="silu", cu_seqlens=cu_over_seqs)


@pytest.mark.parametrize("dsl", ["absent", "below-floor"])
def test_dense_se_needs_the_dsl_before_it_is_chosen(monkeypatch, dsl):
    """Under torch.compile the dense forward traces before its own DSL check runs, so the route must check first."""

    module = _ops_module()
    x, weight = _native_layout_operands()
    _device_with_dsl(monkeypatch, module, (10, 0), None)
    import cudnn.frost.buffers as buffers
    from cudnn.causal_conv1d_se import dense

    state = (False, None) if dsl == "absent" else (True, ("nvidia-cutlass-dsl", "4.0.0"))
    assert dsl == "absent" or buffers.cutedsl_too_old(state[1])
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: state)
    ran = []
    monkeypatch.setattr(dense, "_tuned", lambda *args: True)
    monkeypatch.setattr(dense, "dense_causal_conv1d", lambda *args: ran.append(args) or torch.empty_like(x))

    assert module._try_causal_conv1d_se_dense(x, weight, None, "silu") is None
    assert ran == []


@pytest.mark.parametrize("operand", ["x-negative", "weight-zero", "bias-negative"])
def test_explicit_se_refuses_lazy_operands(monkeypatch, operand):
    """An explicit SE call has no other route to fall back to, so it refuses what its kernels would misread."""

    module = _ops_module()
    x, weight = _native_layout_operands()
    bias = torch.randn(8, dtype=torch.bfloat16).as_subclass(_OnDevice)
    if operand == "x-negative":
        x = torch._neg_view(x)
    elif operand == "weight-zero":
        weight = torch._efficientzerotensor((8, 4), dtype=torch.bfloat16).as_subclass(_OnDevice)
    else:
        bias = torch._neg_view(bias)
    import cudnn.causal_conv1d_se.api as api

    ran = []
    monkeypatch.setattr(api, "causal_conv1d", lambda *args: ran.append(args) or torch.empty_like(x))
    with pytest.raises(NotImplementedError, match=f"^SE causal_conv1d: {operand.split('-')[0]} is a"):
        module.causal_conv1d(x, weight, bias, "silu", backend="se")
    assert ran == []


def test_explicit_b2b_se_refuses_lazy_operands(monkeypatch):
    module = _ops_module()
    import cudnn.causal_conv1d_se.b2b as b2b

    ran = []
    monkeypatch.setattr(b2b, "b2b_causal_conv1d", lambda *args: ran.append(args))
    x = torch._neg_view(torch.randn(1, 24, 16, dtype=torch.bfloat16))
    weights_proj = torch.randn(24, 3, dtype=torch.bfloat16)
    weights_mixer = torch.randn(8, 7, dtype=torch.bfloat16)
    skip_bias = torch.randn(8, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="x is a lazily negated view"):
        module.b2b_causal_conv1d(x, weights_proj, weights_mixer, skip_bias, backend="se")
    assert ran == []
