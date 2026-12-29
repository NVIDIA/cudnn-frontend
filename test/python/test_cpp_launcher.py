# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The C++ launcher (cudnn.cpp_launcher): a function's repeated calls launch its kernels from C++."""

import pytest
import torch

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_cuda(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("cutlass")
    pytest.importorskip("tvm_ffi")
    from cudnn import cpp_launcher

    monkeypatch.setattr(cpp_launcher, "ENABLED", True)  # these tests count calls, whatever mode the run asks for
    monkeypatch.setattr(cpp_launcher, "VERIFY", False)
    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", 2)  # record a signature's second call


_compiled = {}


def scale_add():
    """y += alpha * x over n elements, compiled once with tvm-ffi."""
    if "kernel" in _compiled:
        return _compiled["kernel"]
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import from_dlpack

    @cute.kernel
    def kernel(gx: cute.Tensor, gy: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * 128 + tidx
        if i < n:
            gy[i] = gy[i] + alpha * gx[i]

    @cute.jit
    def host(mx: cute.Tensor, my: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32, stream: cuda.CUstream):
        kernel(mx, my, alpha, n).launch(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream)

    x = torch.zeros(256, device="cuda")
    _compiled["kernel"] = cute.compile(
        host,
        from_dlpack(x, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(x, assumed_align=16).mark_layout_dynamic(),
        cutlass.Float32(1.0),
        cutlass.Int32(256),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        options="--enable-tvm-ffi",
    )
    return _compiled["kernel"]


def make_api(calls, extra=None, env=()):
    """An API whose GPU work is two launches, a scratch buffer it fills and drops, and a zeroed output."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import launch, cpp_launched

    @cpp_launched(env=env)
    def api(x, *, alpha):
        calls.append(alpha)
        kernel = scale_add()
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        scratch = torch.empty_like(x).fill_(1.0)
        out = torch.zeros_like(x)
        launch(kernel, x, scratch, alpha, x.numel(), stream)
        launch(kernel, scratch, out, 1.0, x.numel(), stream)
        if extra is not None:
            extra(out)
        return out, x

    return api


def test_recording_runs_the_launches():
    calls = []
    api = make_api(calls)
    for i in range(4):
        x = torch.randn(1000, device="cuda")
        out, same = api(x, alpha=0.5)
        torch.testing.assert_close(out, 1 + 0.5 * x, rtol=0, atol=0)
        assert same is x
    assert len(calls) == 2  # the first call and the recorded one; the recording runs the rest
    (recording,) = api.recordings.values()
    assert type(recording).__name__ == "_Recording"


@pytest.mark.parametrize("environment_stream", [False, True])
def test_compiled_and_reloaded_calls_share_the_recorded_abi(tmp_path, monkeypatch, environment_stream):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    from cudnn.cpp_launcher import cpp_launched, launch
    from cudnn.frost import compiled_cache as cache

    @cute.kernel
    def write(output: cute.Tensor, value: cutlass.Int32):
        output[0] = value

    @cute.jit
    def host(output: cute.Tensor, flag: cutlass.Constexpr, value: cutlass.Int32 = 7, *, stream: cuda.CUstream, original_call: cutlass.Int32 = 2):
        write(output, value * original_call).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)

    monkeypatch.setenv(cache._ENV_DIR, str(tmp_path))
    monkeypatch.setenv(cache._ENV_MEMO, "0")
    monkeypatch.delenv(cache._ENV_DISABLE, raising=False)
    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compile_stream = make_fake_stream(use_tvm_ffi_env_stream=True) if environment_stream else stream

    def compile_host(key):
        return cache.compile_cached(host, from_dlpack(out), True, stream=compile_stream, cache_key=key, options="--enable-tvm-ffi")

    fresh = compile_host(None)
    compile_host("ffi_call_signature")
    with cache.refuse_compiles():
        loaded = compile_host("ffi_call_signature")
    assert loaded._compiled_cache_entry
    for artifact in (fresh, loaded):
        with pytest.raises(TypeError, match="positional"):
            launch(artifact, out, 7, stream)  # stream is keyword-only
        calls = []

        @cpp_launched
        def run(output):
            calls.append(1)
            kw = {} if environment_stream else {"stream": cuda.CUstream(torch.cuda.current_stream().cuda_stream)}
            launch(artifact, output, original_call=3, **kw)
            return output

        side = torch.cuda.Stream()
        for current in (torch.cuda.current_stream(), side, torch.cuda.current_stream(), side):
            with torch.cuda.stream(current):
                output = torch.zeros_like(out)
                assert run(output).item() == 21
        assert len(calls) == 2  # ordinary Python call, recording, then two C++ replays
        (recording,) = run.recordings.values()
        assert recording.held[id(artifact)] is artifact


@pytest.mark.parametrize("use_kwargs", [False, True])
def test_replay_sets_and_restores_the_tensor_producers_stream(use_kwargs):
    """A kernel with no stream argument reads the launch stream from TVM-FFI."""
    import tvm_ffi
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import cpp_launched, launch

    device = tvm_ffi.device("cuda", torch.cuda.current_device())
    seen = []

    def observe(x):
        seen.append(tvm_ffi.get_raw_stream(device))
        if len(seen) == 5:
            raise RuntimeError("replay failure")

    kernel = tvm_ffi.convert(observe)
    if use_kwargs:
        kernel = make_kwargs_wrapper(kernel, [], (), ["x"])
    calls = []

    @cpp_launched
    def run(x):
        calls.append(1)
        if use_kwargs:
            launch(kernel, x=x)
        else:
            launch(kernel, x)
        return x

    tensor = torch.empty(1, device="cuda")
    outer = torch.cuda.Stream()
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (a, b):
        stream.wait_stream(torch.cuda.current_stream())
    with tvm_ffi.use_raw_stream(device, outer.cuda_stream):
        for stream in (a, b, a, b):  # Python call, recording, then two replays
            with torch.cuda.stream(stream):
                run(tensor)
            assert tvm_ffi.get_raw_stream(device) == outer.cuda_stream
        assert len(calls) == 2
        assert seen == [a.cuda_stream, b.cuda_stream] * 2
        with torch.cuda.stream(a), pytest.raises(RuntimeError, match="replay failure"):
            run(tensor)
        assert tvm_ffi.get_raw_stream(device) == outer.cuda_stream
        assert seen[-1] == a.cuda_stream
        assert len(calls) == 2


def test_binding_uses_the_executors_pointer_conversions():
    import ctypes
    import inspect

    import cutlass.cute as cute
    import tvm_ffi
    from cutlass.base_dsl.jit_executor import ExecutionArgs
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import cpp_launched, launch

    def host(x: cute.Pointer, *, y: cute.Pointer):
        pass

    seen = []
    execution = ExecutionArgs(inspect.signature(host), "host")
    execution.record_arg_specs_from_compile_args((ctypes.c_void_p(32),), {"y": ctypes.c_void_p(64)})

    class Compiled:
        _kwargs_wrapper = staticmethod(make_kwargs_wrapper(tvm_ffi.convert(lambda *values: seen.append(values)), ["x"], (), ["y"]))

        def __call__(self, *args, **kwargs):
            args, kwargs = execution.convert_python_pointer_args_for_tvm_ffi(args, kwargs)
            self._kwargs_wrapper(*args, **kwargs)

    compiled = Compiled()

    @cpp_launched
    def run(x):
        launch(compiled, ctypes.c_void_p(x.data_ptr()), y=ctypes.c_void_p(x.data_ptr() + 4))
        return x

    inputs = [torch.empty(2, device="cuda") for _ in range(4)]
    for x in inputs:
        assert run(x) is x
    assert seen == [(x.data_ptr(), x.data_ptr() + 4) for x in inputs]
    assert type(next(iter(run.recordings.values()))).__name__ == "_Recording"


def test_external_kwargs_wrapper_records_its_actual_call():
    import weakref
    from concurrent.futures import ThreadPoolExecutor

    import tvm_ffi
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import cpp_launched, launch, watch

    seen = []

    def sink(*values):
        seen.append(values)
        if len(seen) == 2:  # during recording, another caller uses the same wrapper
            with ThreadPoolExecutor(1) as pool:
                pool.submit(wrapped, 0).result(timeout=5)

    wrapped = watch(make_kwargs_wrapper(tvm_ffi.convert(sink), ["a", "b"], (5,), ["fn"], {"fn": 7}))

    @cpp_launched
    def run(tensor):
        launch(wrapped, fn=9, a=3)
        return tensor

    tensor = torch.zeros(1, device="cuda")
    for _ in range(2):
        assert run(tensor) is tensor
    owner = weakref.ref(wrapped)
    del wrapped
    assert owner() is not None
    for _ in range(2):
        assert run(tensor) is tensor
    assert seen == [(3, 5, 9)] * 2 + [(0, 5, 7)] + [(3, 5, 9)] * 2
    assert type(next(iter(run.recordings.values()))).__name__ == "_Recording"


def test_recording_leaves_idle_wrappers_alone():
    """Recording another kernel must not patch every wrapper in the cache."""
    import tvm_ffi
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import watch

    entry = tvm_ffi.convert(lambda value: None)
    idle = [watch(make_kwargs_wrapper(entry, ["value"])) for _ in range(64)]
    targets = [wrapper.__globals__["__i_target_func"] for wrapper in idle]

    def check(x, out, stream):
        for wrapper, target in zip(idle, targets):
            assert wrapper.__globals__["__i_target_func"] is target

    assert not declined(check)


def test_watch_inside_recording_catches_a_direct_call():
    """A cache miss can load a new wrapper after the recording has started."""
    import tvm_ffi
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import watch

    seen = []
    entry = tvm_ffi.convert(lambda v: seen.append(v))

    def direct(x, out, stream):
        wrapper = make_kwargs_wrapper(entry, ["value"])
        watch(wrapper)
        wrapper(7)

    assert declined(direct)
    assert seen == [7, 7, 7]


def test_watch_during_launch_persists_across_recordings():
    import tvm_ffi
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import launch, watch

    wrapped = make_kwargs_wrapper(tvm_ffi.convert(lambda value: None), ["value"])
    calls = []

    def register(x, out, stream):
        calls.append(1)
        launch(wrapped, 7)
        if len(calls) == 2:
            watch(wrapped)

    assert not declined(register)
    assert declined(lambda x, out, stream: wrapped(7))


@pytest.mark.parametrize("watched", [False, True])
def test_wrapper_recovers_after_a_recording_error(watched):
    import tvm_ffi
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import cpp_launched, launch, watch

    seen = []
    wrapped = make_kwargs_wrapper(tvm_ffi.convert(lambda value: seen.append(value)), [], (), ["value"], {"value": 7})
    if watched:
        watch(wrapped)
    original = wrapped.__globals__["__i_target_func"]
    calls = []

    @cpp_launched
    def run(x):
        calls.append(1)
        if len(calls) == 2:
            launch(wrapped, unknown=1)
        launch(fn=wrapped)
        return x

    x = torch.empty(1, device="cuda")
    run(x)
    with pytest.raises(TypeError, match="unknown"):
        run(x)
    assert wrapped.__globals__["__i_target_func"] is original
    wrapped(value=8)
    for _ in range(3):
        assert run(x) is x
    assert seen == [7, 8, 7, 7, 7]
    assert len(calls) == 3


def test_unobserved_wrapper_declines_the_whole_recording():
    import tvm_ffi
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import launch

    entry = tvm_ffi.convert(lambda value: None)

    class AlternateCall:
        _kwargs_wrapper = staticmethod(make_kwargs_wrapper(entry, ["value"]))

        def __call__(self, value):
            entry(value)

    assert declined(lambda x, out, stream: launch(AlternateCall(), value=2))


def test_a_kernel_with_many_arguments_is_recorded():
    """A recording carries however many arguments a kernel takes; a fused FROST launch takes more than a hundred."""
    import tvm_ffi

    from cudnn.cpp_launcher import launch, cpp_launched

    seen = []
    sink = tvm_ffi.convert(lambda *values: seen.append(values))

    @cpp_launched
    def api(x):
        launch(sink, *range(300))
        return x

    x = torch.zeros(8, device="cuda")
    for _ in range(4):
        assert api(x) is x
    assert seen == [tuple(range(300))] * 4
    (recording,) = api.recordings.values()
    assert type(recording).__name__ == "_Recording"


def test_float_arguments_are_replayed_bit_for_bit():
    """A kernel's float arguments reach a replay with their bits, the infinities and NaN that JSON cannot carry included."""
    import math
    import struct

    import tvm_ffi

    from cudnn.cpp_launcher import launch, cpp_launched

    values = (math.inf, -math.inf, math.nan, -0.0, 0.1, 5e-324)
    bits = [struct.pack("d", v) for v in values]
    seen = []
    sink = tvm_ffi.convert(lambda *got: seen.append([struct.pack("d", v) for v in got]))

    @cpp_launched
    def api(x):
        launch(sink, *values)
        return x

    x = torch.zeros(8, device="cuda")
    for _ in range(4):
        assert api(x) is x
    assert seen == [bits] * 4
    (recording,) = api.recordings.values()
    assert type(recording).__name__ == "_Recording"


class OddFloat(float):
    """A float whose truth value and repr say nothing of its value."""

    def __bool__(self):
        raise ValueError("no truth value")

    def __repr__(self):
        return "odd"


@pytest.mark.parametrize("number", ["float", "numpy.float32", "numpy.float64", "OddFloat"])
def test_a_negative_zero_argument_is_not_the_recorded_zero(number):
    """0.0 and -0.0 compare equal and are different kernel arguments: each has its own recording, whatever the float's type."""
    import struct

    import numpy
    import tvm_ffi

    from cudnn.cpp_launcher import launch, cpp_launched

    number = {"float": float, "numpy.float32": numpy.float32, "numpy.float64": numpy.float64, "OddFloat": OddFloat}[number]
    seen = []
    sink = tvm_ffi.convert(lambda got: seen.append(struct.pack("d", got)))

    @cpp_launched
    def api(x, scale):
        launch(sink, float(scale))
        return x

    x = torch.zeros(8, device="cuda")
    scales = [number(v) for v in (0.0, 0.0, 0.0, -0.0, -0.0, -0.0, 1.0, 1.0, 2.0, 2.0)]
    for scale in scales:
        assert api(x, scale) is x
    assert seen == [struct.pack("d", scale) for scale in scales]
    assert [type(r).__name__ for r in api.recordings.values()] == ["_Recording"] * 4


def test_a_number_that_gives_no_double_is_keyed_by_its_value():
    import struct

    import numpy
    import tvm_ffi

    from cudnn.cpp_launcher import launch, cpp_launched

    class NoDouble(numpy.float32):
        def __float__(self):
            raise TypeError("no double")

    seen = []
    sink = tvm_ffi.convert(lambda got: seen.append(struct.pack("d", got)))

    @cpp_launched
    def api(x, scale):
        launch(sink, scale.item())
        return x

    x = torch.zeros(8, device="cuda")
    for value in (0.5, 0.5, 0.5, 0.25, 0.25):
        assert api(x, NoDouble(value)) is x
    assert seen == [struct.pack("d", value) for value in (0.5, 0.5, 0.5, 0.25, 0.25)]
    assert [type(r).__name__ for r in api.recordings.values()] == ["_Recording"] * 2


def test_a_recorded_function_called_inside_a_recording_runs_its_python():
    """A function with a recording of its own, called while another call is recorded, runs its Python: a replay's launches
    are made in C++, where the outer recording would not see them."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import cpp_launched, launch

    @cpp_launched
    def inner(x):
        out = torch.zeros_like(x)
        launch(scale_add(), x, out, 2.0, x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return out

    @cpp_launched
    def outer(x):
        mid = inner(x)
        out = torch.zeros_like(x)
        launch(scale_add(), mid, out, 3.0, x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return out

    for _ in range(4):
        x = torch.randn(1024, device="cuda")
        torch.testing.assert_close(inner(x), 2 * x, rtol=0, atol=0)
    assert [type(r).__name__ for r in inner.recordings.values()] == ["_Recording"]
    for _ in range(5):
        x = torch.randn(1024, device="cuda")
        torch.testing.assert_close(outer(x), 6 * x, rtol=0, atol=0)
    assert [type(r).__name__ for r in outer.recordings.values()] == ["_Recording"]


def test_other_torch_work_is_not_recorded():
    calls = []
    api = make_api(calls, extra=lambda out: out.add_(0.0))
    for _ in range(3):
        x = torch.randn(1000, device="cuda")
        torch.testing.assert_close(api(x, alpha=2.0)[0], 1 + 2.0 * x, rtol=0, atol=0)
    assert len(calls) == 3
    assert list(api.recordings.values()) == [-1]


def test_unwatched_raw_launch_is_caught_when_watched():
    """A kwargs wrapper over a raw tvm_ffi.Function (as the compiled cache reloads kernels) called directly declines."""
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    from cudnn.cpp_launcher import watch

    raw = make_kwargs_wrapper(scale_add().__tvm_ffi_object__(), arg_names=["x", "y", "alpha", "n", "stream"])
    watch(raw)
    calls = []
    api = make_api(calls, extra=lambda out: raw(out, out, 0.0, out.numel(), torch.cuda.current_stream().cuda_stream))
    for _ in range(3):
        x = torch.randn(1000, device="cuda")
        torch.testing.assert_close(api(x, alpha=1.0)[0], 1 + x, rtol=0, atol=0)
    assert list(api.recordings.values()) == [-1]


def test_misaligned_call_runs_the_function():
    calls = []
    api = make_api(calls)
    for _ in range(2):
        api(torch.randn(1000, device="cuda"), alpha=1.0)
    x = torch.randn(1001, device="cuda")[1:]  # 4-byte aligned; the recorded call's x was 16-byte aligned
    with pytest.raises(ValueError, match="Misaligned"):  # the function ran: its kernel takes 16-byte aligned data only
        api(x, alpha=1.0)
    assert len(calls) == 3


def test_launcher_off(monkeypatch):
    from cudnn import cpp_launcher

    monkeypatch.setattr(cpp_launcher, "ENABLED", False)

    def api(x):
        return x

    assert cpp_launcher.cpp_launched(api) is api


def test_overlapping_arguments_run_the_function():
    """A call whose argument tensors overlap differently from the recorded call's runs the function."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import launch, cpp_launched

    calls = []

    @cpp_launched
    def accumulate(x, y):
        calls.append(1)
        launch(scale_add(), x, y, 1.0, x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return y

    for _ in range(3):
        x, y = torch.randn(1024, device="cuda"), torch.randn(1024, device="cuda")
        expected = x + y
        torch.testing.assert_close(accumulate(x, y), expected, rtol=0, atol=0)
    assert len(calls) == 2
    shared = torch.randn(2048, device="cuda")
    expected = shared[:1024] * 2
    accumulate(shared[:1024], shared[:1024])  # same signature, but x and y alias
    assert len(calls) == 3
    torch.testing.assert_close(shared[:1024], expected, rtol=0, atol=0)


def test_environment_joins_the_key(monkeypatch):
    calls = []
    api = make_api(calls, env=("CUDNN_TEST_CPP_LAUNCHER_KNOB",))
    x = torch.randn(1000, device="cuda")
    for _ in range(3):
        api(x, alpha=1.0)
    assert len(calls) == 2
    monkeypatch.setenv("CUDNN_TEST_CPP_LAUNCHER_KNOB", "1")
    api(x, alpha=1.0)
    assert len(calls) == 3


def test_recordings_are_bounded(monkeypatch):
    from cudnn import cpp_launcher

    monkeypatch.setattr(cpp_launcher, "MAX_RECORDINGS", 2)
    api = make_api([])
    for n in (256, 512, 768, 1024):
        for _ in range(3):
            api(torch.randn(n, device="cuda"), alpha=1.0)
    assert len(api.recordings) == 2


def test_integer_stream_argument():
    """A named stream parameter carrying a plain handle is bound per call, fills included, on any stream."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import launch, cpp_launched

    calls = []

    @cpp_launched(stream="current_stream")
    def api(x, *, current_stream):
        calls.append(1)
        with torch.cuda.stream(torch.cuda.ExternalStream(current_stream)):
            out = torch.full_like(x, -1.0)
            launch(scale_add(), x, out, 1.0, x.numel(), cuda.CUstream(current_stream))
        return out

    side = torch.cuda.Stream()
    for handle in [torch.cuda.current_stream().cuda_stream] * 3 + [side.cuda_stream] * 4:
        x = torch.randn(1 << 20, device="cuda")
        side.wait_stream(torch.cuda.current_stream())
        out = api(x, current_stream=handle)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, x - 1, rtol=0, atol=0)
    assert len(calls) == 3  # the first call, then one recorded call for each relation of the stream to torch's current one
    assert all(type(p).__name__ == "_Recording" for p in api.recordings.values())


def test_overlapping_arguments_at_another_offset_run_the_function():
    """A recording recorded with two arguments as one tensor does not serve them overlapping at another offset."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import launch, cpp_launched

    calls = []

    @cpp_launched
    def accumulate(x, y):
        calls.append(1)
        launch(scale_add(), x, y, 1.0, x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return y

    for _ in range(3):
        same = torch.randn(1024, device="cuda")
        accumulate(same, same)
    assert len(calls) == 2
    shared = torch.randn(2048, device="cuda")
    accumulate(shared[:1024], shared[16:1040])  # same signature, overlapping, but 64 bytes apart
    assert len(calls) == 3


def test_a_signature_is_recorded_once_hot(monkeypatch):
    from cudnn import cpp_launcher

    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", 5)
    calls = []
    api = make_api(calls)
    x = torch.randn(1000, device="cuda")
    for i in range(8):
        torch.testing.assert_close(api(x, alpha=0.5)[0], 1 + 0.5 * x, rtol=0, atol=0)
        assert len(calls) == min(i + 1, 5)  # the function runs until its fifth call, which is recorded


def declined(body, calls=3):
    """Whether a ``cpp_launched`` function with ``body`` (x, out, stream) -> None after its launch gets no recording."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import launch, cpp_launched

    @cpp_launched
    def api(x):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        out = torch.zeros_like(x)
        launch(scale_add(), x, out, 1.0, x.numel(), stream)
        body(x, out, stream)
        return out

    for _ in range(calls):
        x = torch.randn(1024, device="cuda")
        torch.testing.assert_close(api(x), x, rtol=0, atol=0)
    return list(api.recordings.values()) == [-1]


def test_a_plain_call_is_recorded():
    assert not declined(lambda x, out, stream: None)


def test_reading_a_tensor_is_not_recorded():
    assert declined(lambda x, out, stream: x[0].item())
    assert declined(lambda x, out, stream: x[:2].tolist())
    assert declined(lambda x, out, stream: x.cpu())


def test_a_direct_kernel_call_is_not_recorded():
    assert declined(lambda x, out, stream: scale_add()(out, out, 0.0, out.numel(), stream))


def test_a_tensor_the_api_owns_is_not_recorded():
    """A kernel argument the call was neither passed nor allocated has no place in a later call."""
    from cudnn.cpp_launcher import launch

    owned = torch.zeros(1024, device="cuda")
    assert declined(lambda x, out, stream: launch(scale_add(), owned, out, 1.0, out.numel(), stream))


def test_declared_scratch_is_replayed_in_a_buffer_of_its_own():
    """A buffer the API keeps, declared scratch, does not decline the recording; a replay leaves the API's buffer alone."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import cpp_launched, launch, scratch

    owned = torch.zeros(1024, device="cuda")

    @cpp_launched
    def api(x):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        out = torch.zeros_like(x)
        launch(scale_add(), x, scratch(owned).fill_(0.0), 1.0, x.numel(), stream)  # owned = x
        launch(scale_add(), owned, out, 2.0, x.numel(), stream)  # out = 2 x
        return out

    for _ in range(2):
        x = torch.randn(1024, device="cuda")
        torch.testing.assert_close(api(x), 2 * x, rtol=0, atol=0)
    (recording,) = api.recordings.values()
    assert type(recording).__name__ == "_Recording"
    owned.fill_(7.0)
    x = torch.randn(1024, device="cuda")
    torch.testing.assert_close(api(x), 2 * x, rtol=0, atol=0)
    assert bool((owned == 7.0).all())


def test_a_tupledict_result_is_rebuilt():
    from cuda.bindings import driver as cuda

    from cudnn._tupledict import TupleDict
    from cudnn.cpp_launcher import cpp_launched, launch

    @cpp_launched
    def api(x):
        out = torch.zeros_like(x)
        launch(scale_add(), x, out, 3.0, x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return TupleDict(out=out, same=x, none=None)

    for _ in range(4):
        x = torch.randn(256, device="cuda")
        result = api(x)
        assert type(result) is TupleDict and list(result.keys()) == ["out", "same", "none"]
        out, same, none = result
        torch.testing.assert_close(out, 3 * x, rtol=0, atol=0)
        assert same is x and none is None
    assert [type(r).__name__ for r in api.recordings.values()] == ["_Recording"]


def test_a_tensor_the_call_keeps_is_not_recorded():
    kept = []
    not_recorded = declined(lambda x, out, stream: kept.append(torch.empty_like(x)))
    assert not_recorded


def test_a_host_tensor_argument_is_not_recorded():
    """A host tensor's values can decide the launches without the recording seeing it."""
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import launch, cpp_launched

    @cpp_launched
    def api(x, scale):
        out = torch.zeros_like(x)
        launch(scale_add(), x, out, float(scale[0]), x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return out

    x = torch.ones(1024, device="cuda")
    for value in (1.0, 1.0, 1.0, 5.0):
        torch.testing.assert_close(api(x, torch.tensor([value])), value * x, rtol=0, atol=0)
    assert list(api.recordings.values()) == [-1]


def test_equal_values_of_other_types_are_other_signatures():
    from cudnn.cpp_launcher import _key

    x = torch.ones(8, device="cuda")
    keys = {_key([x, value, flag], (), None) for value in (1, 1.0, True) for flag in (0, False)}
    assert len(keys) == 6


def test_a_sequence_argument_is_keyed_by_its_values_and_their_types():
    from cudnn.cpp_launcher import _key

    x = torch.ones(8, device="cuda")
    sequences = ((256, 256), (256, 128), (256.0, 256.0), (True, 256), [256, 256], (256, (1, 2)), (256, (1, 2.0)))
    assert len({_key([x, sequence], (), None) for sequence in sequences}) == len(sequences)
    assert _key([x, (256, 256)], (), None) == _key([x, (256, 256)], (), None)
    with pytest.raises(TypeError):
        _key([x, (256, x)], (), None)


def test_the_recordings_used_last_are_kept(monkeypatch):
    from cudnn import cpp_launcher

    monkeypatch.setattr(cpp_launcher, "MAX_RECORDINGS", 2)
    calls = []
    api = make_api(calls)
    first, second, third = (torch.randn(n, device="cuda") for n in (256, 512, 768))
    for x in (first, second):
        for _ in range(3):
            api(x, alpha=1.0)
    api(first, alpha=1.0)
    for _ in range(3):
        api(third, alpha=1.0)
    recorded = len(calls)
    api(first, alpha=1.0)
    assert len(calls) == recorded  # still replayed: the signature dropped was the one used least recently
    api(second, alpha=1.0)
    assert len(calls) == recorded + 1


def test_verify_mode_checks_every_call(monkeypatch):
    """In verify mode a call is recorded and replayed on copies of its arguments, and has to come out the same."""
    import itertools

    from cuda.bindings import driver as cuda

    from cudnn import cpp_launcher
    from cudnn.cpp_launcher import launch, cpp_launched

    monkeypatch.setattr(cpp_launcher, "VERIFY", True)
    monkeypatch.setattr(cpp_launcher, "VERIFIED", cpp_launcher.VERIFIED.copy())
    counter = itertools.count(1)

    def body(x, y, alpha):
        scratch = torch.empty_like(x).fill_(1.0)
        out = torch.empty_like(x)  # the second launch reads it: a recording has to fill it as the call left it
        out.zero_()
        launch(scale_add(), x, scratch, alpha, x.numel(), stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        launch(scale_add(), scratch, out, 1.0, x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        launch(scale_add(), out, y, 1.0, x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return out, torch.empty(0, device="cuda")

    pure = cpp_launched(lambda x, y: body(x, y, 0.5))
    impure = cpp_launched(lambda x, y: body(x, y, float(next(counter))))  # what it launches does not follow from its arguments
    x, y = torch.randn(1000, device="cuda"), torch.zeros(1000, device="cuda")
    matched = cpp_launcher.VERIFIED["matched"]
    for i in range(2):
        out, _ = pure(x, y)
        torch.testing.assert_close(out, 1 + 0.5 * x, rtol=0, atol=0)
        torch.testing.assert_close(y, (i + 1) * out, rtol=0, atol=0)  # the argument it updates is updated once per call
    assert cpp_launcher.VERIFIED["matched"] == matched + 2
    with pytest.raises(AssertionError, match="does not reproduce the call"):
        impure(x, y)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # a capture cannot be checked: the call just runs
        out, _ = pure(x, y)
    graph.replay()
    torch.testing.assert_close(out, 1 + 0.5 * x, rtol=0, atol=0)
    assert cpp_launcher.VERIFIED["matched"] == matched + 2


def test_verify_mode_takes_a_nan_argument_as_unchanged(monkeypatch):
    """A NaN is not equal to itself, and it is the same argument in the call and in its replay."""
    import math

    import numpy
    import tvm_ffi

    from cudnn import cpp_launcher
    from cudnn.cpp_launcher import launch, cpp_launched

    monkeypatch.setattr(cpp_launcher, "VERIFY", True)
    monkeypatch.setattr(cpp_launcher, "VERIFIED", cpp_launcher.VERIFIED.copy())
    sink = tvm_ffi.convert(lambda got: None)

    @cpp_launched
    def api(x, scale):
        launch(sink, float(scale))
        return x

    matched = cpp_launcher.VERIFIED["matched"]
    x = torch.zeros(8, device="cuda")
    for nan in (math.nan, float("nan"), numpy.float32("nan"), numpy.float64("nan")):
        assert api(x, nan) is x
    assert cpp_launcher.VERIFIED["matched"] == matched + 4


def test_a_call_keys_the_same_however_its_arguments_are_passed():
    from cuda.bindings import driver as cuda

    from cudnn.cpp_launcher import launch, cpp_launched

    calls = []

    @cpp_launched
    def api(x, alpha=0.5, *, n=None):
        calls.append(alpha)
        out = torch.zeros_like(x)
        launch(scale_add(), x, out, alpha, n or x.numel(), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return out

    x = torch.randn(1000, device="cuda")
    for out in (api(x), api(x, 0.5), api(x, alpha=0.5), api(x=x, n=None), api(alpha=0.5, x=x)):
        torch.testing.assert_close(out, 0.5 * x, rtol=0, atol=0)
    assert len(calls) == 2 and len(api.recordings) == 1
    for bad in (lambda: api(x, 0.5, alpha=0.5), lambda: api(x, 0.5, None), lambda: api(x, beta=1.0), lambda: api()):
        with pytest.raises(TypeError):  # a recorded signature does not answer for a call the function rejects
            bad()


def test_a_shape_that_does_not_repeat_is_only_counted(monkeypatch):
    """Under changing shapes a call costs a count by its first argument's shape: no key, and nothing kept per signature."""
    from cudnn import cpp_launcher

    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", 16)
    monkeypatch.setattr(cpp_launcher, "signature", lambda *a: pytest.fail("a shape seen fewer than 8 times was keyed"))
    calls = []
    api = make_api(calls)
    for n in range(256, 256 + 3000):
        api(torch.zeros(n, device="cuda"), alpha=1.0)
    assert len(calls) == 3000 and not api.recordings


@pytest.mark.parametrize("mode", ["1", "verify"])
def test_a_call_without_torch_runs_the_function(mode):
    """A process that cannot import torch (a JAX-only one) gets the function's own call."""
    import os
    import subprocess
    import sys

    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from cudnn import cpp_launcher\n"
        "api = cpp_launcher.cpp_launched(lambda x, alpha=1.0: x * alpha)\n"
        "n = 2 * cpp_launcher.HOT_CALLS\n"
        "assert [api(3, alpha=2.0) for _ in range(n)] == [6.0] * n\n"
    )
    env = {**os.environ, "CUDNN_FRONTEND_CPP_LAUNCHER": mode}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
