# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped GEMM wrappers' repeated calls run through the C++ launcher (cudnn.cpp_launcher)."""

import importlib
import inspect

import pytest
import torch

from gemm.cutedsl.test_grouped_gemm_bf16_utils import make_grouped_gemm_bf16_problem
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import make_grouped_gemm_dglu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import make_grouped_gemm_glu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_prepared import prepared_kwargs
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem
from gemm.cutedsl.test_grouped_gemm_wrapper_memo import dglu_block_scaled_inputs, raw_bytes, wgrad_inputs

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_sm100(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 is required")
    from cudnn import cpp_launcher

    if not cpp_launcher.ENABLED or cpp_launcher.VERIFY:
        pytest.skip("these tests count recordings: CUDNN_FRONTEND_CPP_LAUNCHER is 0 or verify")
    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", 2)  # record a signature's second call


def gemm_bf16():
    p = make_grouped_gemm_bf16_problem()
    kwargs = dict(a_tensor=p["a"].squeeze(-1), padded_offsets=p["offsets"], alpha_tensor=p["alpha"], b_tensor=p["b_storage"], prob_tensor=p["prob"].view(-1))
    return "", dict(kwargs, c_dtype=torch.bfloat16, d_dtype=torch.bfloat16, generate_c=True)


def glu_bf16():
    p = make_grouped_gemm_glu_bf16_problem()
    kwargs = dict(a_tensor=p["a"].squeeze(-1), sfa_tensor=None, padded_offsets=p["offsets"], alpha_tensor=p["alpha"], b_tensor=p["b_reference"])
    return "glu_", dict(kwargs, prob_tensor=p["prob"].view(-1), c_dtype=torch.bfloat16, d_dtype=torch.bfloat16, generate_c=True)


def dglu_bf16(situ_beta1=None, situ_beta2=None):
    p = make_grouped_gemm_dglu_bf16_problem()
    kwargs = dict(a_tensor=p["a"].squeeze(-1), c_tensor=p["c"].squeeze(-1), sfa_tensor=None, padded_offsets=p["offsets"], alpha_tensor=p["alpha"])
    kwargs.update(beta_tensor=p["beta"], prob_tensor=p["prob"].view(-1), dprob_tensor=torch.zeros_like(p["dprob"]).view(-1), b_tensor=p["b_reference"])
    if situ_beta1 is not None:
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            pytest.skip("BF16 dsituglu requires SM100/SM103")
        kwargs.update(act_func="dsituglu", situ_beta1=situ_beta1, situ_beta2=situ_beta2)
    return "dglu_", dict(kwargs, d_dtype=torch.bfloat16)


def wgrad_bf16(accumulate=False):
    p = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256))
    kwargs = dict(a_tensor=p["a"], b_tensor=p["b"], sfa_tensor=None, sfb_tensor=None, offsets_tensor=p["offsets"], acc_dtype=torch.float32)
    kwargs.update(wgrad_dtype=p["output_dtype"], mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1))
    if accumulate:
        kwargs.update(wgrad_tensor=torch.randn_like(p["output"]), accumulate_on_output=True)
    return "wgrad_", kwargs


def dglu_mxfp8():
    inputs = dglu_block_scaled_inputs([512] * 4)
    names = ("a_tensor", "c_tensor", "sfa_tensor", "alpha_tensor", "beta_tensor", "prob_tensor", "dprob_tensor", "b_tensor", "sfb_tensor", "norm_const_tensor")
    kwargs = {name: inputs[name] for name in names}
    return "dglu_", dict(kwargs, padded_offsets=inputs["padded_offsets_tensor"], d_dtype=torch.float8_e4m3fn, sf_vec_size=32)


def wgrad_mxfp8():
    inputs = wgrad_inputs([256, 384])
    kwargs = {name: inputs[name] for name in ("a_tensor", "b_tensor", "sfa_tensor", "sfb_tensor", "offsets_tensor")}
    return "wgrad_", dict(kwargs, wgrad_dtype=torch.bfloat16, mma_tiler_mn=(256, 256), cluster_shape_mn=(2, 1), sf_vec_size=32)


CASES = {
    "gemm_bf16": gemm_bf16,
    "glu_bf16": glu_bf16,
    "dglu_bf16": dglu_bf16,
    "dglu_bf16_situ_default": lambda: dglu_bf16(4.0, 25.0),
    "dglu_bf16_situ_custom": lambda: dglu_bf16(2.0, 8.0),
    "wgrad_bf16": wgrad_bf16,
    "wgrad_bf16_accumulate": lambda: wgrad_bf16(accumulate=True),
    "glu_mxfp8": lambda: ("glu_", prepared_kwargs("glu")),
    "quant_mxfp8": lambda: ("quant_", prepared_kwargs("quant")),
    "quant_mxfp8_amax": lambda: ("quant_", dict(prepared_kwargs("quant"), generate_amax=True)),  # amax: filled with -inf on the launch stream
    "dglu_mxfp8": dglu_mxfp8,
    "wgrad_mxfp8": wgrad_mxfp8,
}
ACCUMULATED = ("dprob_tensor", "wgrad_tensor")  # caller tensors a call accumulates into: restored before each call


def launched_wrapper(kind):
    """A fresh ``cpp_launched`` wrapper, so recordings from other tests do not answer, and the plain function."""
    from cudnn.cpp_launcher import cpp_launched
    from cudnn.gemm.cutedsl.grouped.backend_utils import LAUNCHER_ENV

    plain = inspect.unwrap(getattr(importlib.import_module("cudnn"), f"grouped_gemm_{kind}wrapper_sm100"))
    return cpp_launched(plain, env=LAUNCHER_ENV, stream="current_stream"), plain


def call(fn, kwargs, initial):
    """``fn(**kwargs)`` from the initial accumulators, with its outputs copied once it finished."""
    for name, value in initial.items():
        kwargs[name].copy_(value)
    outputs = fn(**kwargs)
    torch.cuda.synchronize()
    return {name: None if t is None else t.clone() for name, t in outputs.items()}


def assert_same_outputs(actual, expected):
    assert actual.keys() == expected.keys()
    for name, tensor in actual.items():
        if tensor is None:
            assert expected[name] is None, name
        elif name in ("dprob_tensor", "dbias_tensor"):  # atomic float accumulation: the order differs between launches
            torch.testing.assert_close(tensor, expected[name], rtol=1e-4, atol=1e-4)
        else:
            assert torch.equal(raw_bytes(tensor), raw_bytes(expected[name])), name


def the_recording(run):
    (recording,) = run.recordings.values()
    assert type(recording).__name__ == "_Recording"
    return recording


@pytest.mark.parametrize("case", list(CASES))
def test_repeated_call_is_replayed_and_matches_the_wrapper(case):
    kind, kwargs = CASES[case]()
    run, plain = launched_wrapper(kind)
    initial = {name: kwargs[name].clone() for name in ACCUMULATED if name in kwargs}
    for _ in range(3):  # compile, record, replay
        replayed_outputs = call(run, kwargs, initial)
    the_recording(run)
    assert_same_outputs(replayed_outputs, call(plain, kwargs, initial))
    fresh = {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in kwargs.items()}  # new pointers
    assert_same_outputs(call(run, fresh, initial), call(plain, fresh, initial))


def test_a_less_aligned_call_runs_the_wrapper():
    from cudnn import cpp_launcher

    run, plain = launched_wrapper("glu_")
    kwargs = prepared_kwargs("glu")
    for _ in range(3):
        run(**kwargs)
    recording = the_recording(run)
    tensor = kwargs["a_tensor"]
    nbytes = tensor.numel() * tensor.element_size()
    buffer = torch.empty(nbytes + 16, dtype=torch.uint8, device="cuda")
    shifted = dict(kwargs, a_tensor=buffer[8:][:nbytes].view(tensor.dtype).view(tensor.shape))
    shifted["a_tensor"].copy_(tensor)
    bind = cpp_launcher._binder(list(inspect.signature(plain).parameters.values()))
    assert recording(bind((), shifted)) is cpp_launcher._NOT_REPLAYED
    try:
        result, error = call(run, shifted, {}), None
    except Exception as e:  # noqa: BLE001 -- whatever the wrapper does with it
        result, error = None, e
    if error is None:
        assert_same_outputs(result, call(plain, shifted, {}))
    else:
        with pytest.raises(type(error)):
            plain(**shifted)


def test_a_negative_view_of_a_recorded_operand_is_rejected():
    """A negative view keys apart from the recorded plain tensor, so it runs the wrapper, which rejects it."""
    kind, kwargs = CASES["gemm_bf16"]()
    run, _ = launched_wrapper(kind)
    for _ in range(2):  # compile, record
        call(run, kwargs, {})
    the_recording(run)
    with pytest.raises(ValueError, match="negative view"):
        run(**dict(kwargs, a_tensor=torch._neg_view(kwargs["a_tensor"])))


def test_explicit_default_stream_replay_never_wraps_it(monkeypatch):
    """torch on a side stream and current_stream=CUstream(0): the replay places its outputs on torch's default stream,
    which the launch uses. torch.cuda.ExternalStream(0) is a different, non-blocking stream before torch 2.13."""
    import functools

    from cuda.bindings import driver as cuda
    from cudnn.cpp_launcher import cpp_launched
    from cudnn.gemm.cutedsl.grouped.backend_utils import LAUNCHER_ENV

    kind, kwargs = CASES["gemm_bf16"]()
    plain = launched_wrapper(kind)[1]
    python_calls = []

    @functools.wraps(plain)
    def counted(*args, **kw):
        python_calls.append(1)
        return plain(*args, **kw)

    run = cpp_launched(counted, env=LAUNCHER_ENV, stream="current_stream")
    kwargs = dict(kwargs, current_stream=cuda.CUstream(0))
    ambient = torch.cuda.Stream()
    ambient.wait_stream(torch.cuda.current_stream())
    original_external_stream = torch.cuda.ExternalStream

    def external_stream(handle, *args, **kw):
        assert int(handle) not in (0, 1), f"ExternalStream({int(handle)})"
        return original_external_stream(handle, *args, **kw)

    monkeypatch.setattr(torch.cuda, "ExternalStream", external_stream)
    with torch.cuda.stream(ambient):
        for _ in range(2):  # compile, record
            call(run, kwargs, {})
        assert the_recording(run).side
        recorded = len(python_calls)
        replayed_outputs = call(run, kwargs, {})
        assert len(python_calls) == recorded, "the third call ran the Python wrapper instead of the replay"
    assert_same_outputs(replayed_outputs, call(plain, dict(kwargs), {}))


@pytest.mark.parametrize("case", ["quant_mxfp8_amax", "wgrad_bf16"])
def test_outputs_are_allocated_on_the_launch_stream(case):
    """A launch stream other than torch's current one: a replay allocates its outputs there, on each call's stream."""
    from cuda.bindings import driver as cuda

    kind, kwargs = CASES[case]()
    run, plain = launched_wrapper(kind)
    for _ in range(3):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        call(run, dict(kwargs, current_stream=cuda.CUstream(side.cuda_stream)), {})
    assert any(on for *_, on in the_recording(run).outputs)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    replayed_outputs = call(run, dict(kwargs, current_stream=cuda.CUstream(side.cuda_stream)), {})
    expected = call(plain, dict(kwargs, current_stream=cuda.CUstream(side.cuda_stream)), {})
    try:
        assert_same_outputs(replayed_outputs, expected)
    except AssertionError as e:  # intermittent on CI only (GitHub #3187): leave the next failure root-causable
        raise AssertionError(f"{e}\n{side_stream_replay_diagnosis(run, kwargs, side, replayed_outputs, expected)}") from e


def side_stream_replay_diagnosis(run, kwargs, side, replayed, expected):
    """Recording, stream and input state after a mismatching side-stream replay, then replays on fresh side streams with
    every output's block poisoned first. A replay's outputs reuse cached blocks, so an output that matches may hold the
    previous call's bytes; an output still poisoned afterwards was never written."""
    from cuda.bindings import driver as cuda
    import cudnn

    rec = the_recording(run)
    lines = [
        f"torch {torch.__version__} cudnn-fe {cudnn.__version__} {torch.cuda.get_device_name()} sm_count {torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count}",
        f"recording: outputs {rec.outputs} arenas {rec.arenas} side {rec.side} stream_arg {rec.stream_arg}",
        f"streams: current {torch.cuda.current_stream().cuda_stream:#x} side {side.cuda_stream:#x} side idle {side.query()}",
    ]
    for name, t in kwargs.items():
        if isinstance(t, torch.Tensor):
            lines.append(f"input {name}: {tuple(t.shape)} {tuple(t.stride())} {t.dtype} {t.data_ptr():#x} byte sum {int(raw_bytes(t).sum(dtype=torch.int64))}")
    for name, t in replayed.items():
        if t is not None:
            lines.append(f"replayed {name}: {t.flatten()[:8].tolist()} expected {expected[name].flatten()[:8].tolist()}")
    for attempt in range(4):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        poisoned = {}
        for name, t in expected.items():
            if t is None:
                continue
            on_side = any(on for shape, _, dtype, on in rec.outputs if tuple(shape) == tuple(t.shape) and dtype == t.dtype)
            with torch.cuda.stream(s if on_side else torch.cuda.current_stream()):
                block = torch.empty_like(t)
                block.view(torch.uint8).fill_(0xFF)
                poisoned[name] = block.data_ptr()
                del block
        out = run(**dict(kwargs, current_stream=cuda.CUstream(s.cuda_stream)))
        s_idle = s.query()
        torch.cuda.synchronize()
        for name, t in out.items():
            if t is None:
                continue
            got, want = raw_bytes(t), raw_bytes(expected[name])
            unwritten = int(((got == 0xFF) & (want != 0xFF)).sum())
            lines.append(
                f"re-replay {attempt} {name}: equal {torch.equal(got, want)} poisoned block reused {t.data_ptr() == poisoned.get(name)} "
                f"unwritten bytes {unwritten}/{got.numel()} stream idle at return {s_idle} head {t.flatten()[:4].tolist()}"
            )
    return "\n".join(lines)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("case", ["gemm_bf16", "glu_mxfp8", "dglu_mxfp8", "quant_mxfp8_amax", "wgrad_bf16_accumulate"])
def test_an_int_stream_is_bound_per_call(case):
    """current_stream as an int handle, as TE passes it: a recording made on one stream launches its kernels on each
    later call's stream, so they wait for an input produced on that stream."""
    kind, kwargs = CASES[case]()
    run, plain = launched_wrapper(kind)
    initial = {name: kwargs[name].clone() for name in ACCUMULATED if name in kwargs}
    recorded, other = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(recorded):
        for _ in range(3):
            call(run, dict(kwargs, current_stream=recorded.cuda_stream), initial)
    the_recording(run)
    expected = call(plain, kwargs, initial)
    a = kwargs["a_tensor"]
    produced = a.clone()
    a.copy_(torch.zeros_like(a))
    torch.cuda.synchronize()
    with torch.cuda.stream(other):  # the same relation to torch's current stream as the recorded calls
        torch.cuda._sleep(200_000_000)
        a.copy_(produced)
        replayed_outputs = call(run, dict(kwargs, current_stream=other.cuda_stream), initial)
    assert len(run.recordings) == 1
    assert_same_outputs(replayed_outputs, expected)


def test_the_launcher_can_be_turned_off(monkeypatch):
    from cudnn import cpp_launcher

    monkeypatch.setattr(cpp_launcher, "ENABLED", False)
    plain = launched_wrapper("glu_")[1]
    assert cpp_launcher.cpp_launched(plain) is plain


@pytest.mark.parametrize("glu_layout", ["interleaved_32", "gate_then_up"])
@pytest.mark.parametrize(
    ("act_func", "first_scalars", "second_scalars"),
    [
        pytest.param(
            "geglu",
            dict(geglu_alpha=1.0, glu_clamp_min=-10.0, glu_clamp_max=10.0, linear_offset=0.0),
            dict(geglu_alpha=1.0, glu_clamp_min=-10.0, glu_clamp_max=10.0, linear_offset=1.0),
            id="bf16-geglu-linear-offset-replay",
        ),
        pytest.param(
            "situglu",
            dict(situ_beta1=2.0, situ_beta2=8.0),
            dict(situ_beta1=4.0, situ_beta2=8.0),
            id="bf16-situglu-nondefault-beta1-replay",
        ),
    ],
)
def test_glu_bf16_runtime_scalars_replay(act_func, first_scalars, second_scalars, glu_layout, monkeypatch):
    """BF16 GLU C++ launcher replays identical scalars and re-records when runtime scalars change."""
    cc = torch.cuda.get_device_capability()
    if (act_func == "situglu" or glu_layout == "gate_then_up") and cc not in ((10, 0), (10, 3)):
        pytest.skip("SiTU-GLU and gate_then_up geglu/situglu require SM100/SM103")

    from cudnn import cpp_launcher
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api

    # Require 2 per-signature calls (HOT_CALLS=3 -> 1 shape warmup + 2 per-signature calls) so a second
    # compile-specializing signature on the same a_tensor.shape compiles on call 1 and records on call 2.
    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", 3)

    p = make_grouped_gemm_glu_bf16_problem(scale=1.0)
    base_kwargs = dict(
        a_tensor=p["a"].squeeze(-1),
        sfa_tensor=None,
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        b_tensor=p["b_reference"],
        prob_tensor=p["prob"].view(-1),
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
        act_func=act_func,
        glu_layout=glu_layout,
    )
    run, plain = launched_wrapper("glu_")

    first_kwargs = dict(base_kwargs, **first_scalars)
    for _ in range(4):  # shape warmup, per-signature warmup, record, replay
        first_replayed = call(run, first_kwargs, {})
    assert len(run.recordings) == 1
    assert all(type(rec).__name__ == "_Recording" for rec in run.recordings.values())
    assert_same_outputs(first_replayed, call(plain, first_kwargs, {}))

    second_kwargs = dict(base_kwargs, **second_scalars)
    for _ in range(3):  # compile/warmup second scalar signature, record, replay
        second_replayed = call(run, second_kwargs, {})
    assert len(run.recordings) == 2
    assert all(type(rec).__name__ == "_Recording" for rec in run.recordings.values())
    assert_same_outputs(second_replayed, call(plain, second_kwargs, {}))
    assert not torch.equal(raw_bytes(first_replayed["d_tensor"]), raw_bytes(second_replayed["d_tensor"]))

    # Prove both signatures actually replay in C++ without falling back to Python execution.
    def unexpected_python_exec(*args, **kwargs):
        pytest.fail("Expected C++ launcher replay instead of Python wrapper execution")

    with monkeypatch.context() as patch:
        patch.setattr(glu_api, "execute_with_wrapper_workspace", unexpected_python_exec)
        first_again = call(run, first_kwargs, {})
        second_again = call(run, second_kwargs, {})
    assert_same_outputs(first_again, first_replayed)
    assert_same_outputs(second_again, second_replayed)
