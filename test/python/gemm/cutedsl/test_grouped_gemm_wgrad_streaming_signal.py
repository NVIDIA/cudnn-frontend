# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readiness wait of the SM100 BF16 grouped GEMM wgrad (``streaming_signal_rows``, ``streaming_signal``), its
``pdl_mode='trigger_then_wait_at_exit'``, and where ``launch_pdl_dependents_at_entry`` releases with the signal.

Before its first load of a tile, the kernel's TMA warp waits until every ``streaming_signal`` entry covering the tile's
expert rows is set. The wait only delays loads, so every case compares raw bytes with the plain launch (no signal, CLC):
each output tile is computed by one CTA (pair) over its expert's whole token range in every variant.
"""

import glob
import os
import pathlib
import re

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, snapshot
from gemm.cutedsl._streaming_signal import CHAIN_ENQUEUED, DEADLOCK_REPRO_ENV, TOPOLOGY_CHILD_ENV, topology_in_child
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem


@pytest.fixture(autouse=True)
def require_sm100():
    from cudnn.tensor_adapter import has_tcgen05

    if not torch.cuda.is_available() or not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM wgrad")


# Empty experts and experts of one to eight 256-row blocks; A M-major and B N-major (an EP backward's layout) or K-major.
GROUPS = (256, 0, 1024, 256, 0, 0, 512, 2048)
M, N = 1024, 1024
L0_CONFIGS = [((128, 256), (1, 1)), ((256, 256), (2, 1))]
# Variants: "clc" (the default scheduler), "counter" (atomic_counter_claim, the helper resets the counter) and "pdl_exit"
# (a caller's scheduler_counter, use_pdl with pdl_mode='trigger_then_wait_at_exit': no helper kernel).
PRESET_CASES = [
    pytest.param(((256, 256), (2, 1)), 256, "clc", "mn", marks=pytest.mark.L0),
    pytest.param(((128, 256), (1, 1)), 512, "pdl_exit", "k", marks=pytest.mark.L0),
    pytest.param(((256, 256), (2, 1)), 128, "pdl_exit", "mn", marks=pytest.mark.L1),
    pytest.param(((128, 256), (1, 1)), 256, "counter", "mn", marks=pytest.mark.L1),
    pytest.param(((256, 256), (2, 1)), 512, "counter", "k", marks=pytest.mark.L1),
]
PRODUCER_CASES = [
    pytest.param("pdl_exit", 256, "random", marks=pytest.mark.L0),
    pytest.param("counter", 256, "random", marks=pytest.mark.L1),
    pytest.param("pdl_exit", 256, "reverse", marks=pytest.mark.L1),
    pytest.param("pdl_exit", 128, "in_order", marks=pytest.mark.L1),
    pytest.param("counter", 512, "reverse", marks=pytest.mark.L1),
]


def _config_id(config):
    (tm, tn), (cm, cn) = config
    return f"tile{tm}x{tn}-cluster{cm}x{cn}"


def _problem(majors):
    a_major, b_major = ("m", "n") if majors == "mn" else ("k", "k")
    return make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=M, n=N, a_major=a_major, b_major=b_major)


def _plain(problem, config):
    """The reference bytes: the wrapper's default launch (CLC, no signal)."""
    tile, cluster = config
    output = torch.full_like(problem["output"], float("nan"))
    cudnn.grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"],
        wgrad_tensor=output,
        acc_dtype=torch.float32,
        wgrad_dtype=output.dtype,
        mma_tiler_mn=tile,
        cluster_shape_mn=cluster,
    )
    torch.cuda.synchronize()
    return snapshot({"wgrad": output})


def _kernel(config, signal_rows, variant, **options):
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel

    tile, cluster = config
    if variant == "pdl_exit":
        options.update(atomic_counter_claim=True, use_pdl=True, pdl_mode="trigger_then_wait_at_exit")
    elif variant == "counter":
        options.update(atomic_counter_claim=True)
    return MoEGroupedGemmWgradBF16Kernel(
        use_2cta_instrs=tile[0] == 256, mma_tiler_mn=tile, cluster_shape_mn=cluster, expert_cnt=len(GROUPS), streaming_signal_rows=signal_rows, **options
    )


class _Launch:
    """The kernel compiled as the wrapper does (tvm-ffi, dense Tensor2D), with the optional caller counter and signal."""

    def __init__(self, kernel, problem, signal, clusters, counter=None):
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack, make_fake_stream

        def operand(tensor, align):
            return None if tensor is None else from_dlpack(tensor, assumed_align=align, enable_tvm_ffi=True)

        self.problem, self.signal, self.counter = problem, signal, counter
        self.workspace = torch.zeros(max(kernel.get_workspace_bytes(), 128), dtype=torch.uint8, device="cuda")
        self.compiled = cute.compile(
            kernel,
            operand(problem["a"], 16),
            operand(problem["b"], 16),
            operand(problem["output"], 16),
            operand(problem["offsets"], 4),
            operand(self.workspace, 128),
            clusters,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            None,
            operand(counter, 4),
            operand(signal, 4),
            options="--enable-tvm-ffi",
        )

    def __call__(self, output, stream=None):
        from cuda.bindings import driver as cuda

        stream = stream or torch.cuda.current_stream()
        p = self.problem
        self.compiled(p["a"], p["b"], output, p["offsets"], self.workspace, cuda.CUstream(stream.cuda_stream), None, self.counter, self.signal)


def _entries(signal_rows):
    return -(-sum(GROUPS) // signal_rows)


def _clusters(config):
    import cutlass

    _, (cluster_m, cluster_n) = config
    return cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_m * cluster_n)


@pytest.mark.parametrize("config, signal_rows, variant, majors", PRESET_CASES, ids=lambda v: _config_id(v) if isinstance(v, tuple) else str(v))
def test_preset_signal_matches_plain_launch(config, signal_rows, variant, majors):
    """Every entry already set: replays on fresh NaN outputs give the plain launch's bytes, and neither the signal nor
    the operands are written."""
    problem = _problem(majors)
    expected = _plain(problem, config)
    signal = torch.arange(_entries(signal_rows), dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda") if variant == "pdl_exit" else None
    launch = _Launch(_kernel(config, signal_rows, variant), problem, signal, _clusters(config), counter)
    inputs = {"a": problem["a"].clone(), "b": problem["b"].clone(), "signal": signal.clone()}
    for replay in range(3):
        output = torch.full_like(problem["output"], float("nan"))
        if counter is not None:
            counter.zero_()
            torch.cuda._sleep(1000)  # The PDL launch must not follow the counter reset directly (it waits at exit).
        launch(output)
        torch.cuda.synchronize()
        assert_bitwise({"wgrad": output}, expected, f"replay {replay}: preset signal vs plain launch")
    assert_bitwise({"a": problem["a"], "b": problem["b"], "signal": signal}, inputs, "operands or signal written")


@pytest.mark.L0
def test_wrapper_preset_signal_matches_plain_launch():
    """The public entry takes the signal: the same bytes as the plain launch."""
    config = L0_CONFIGS[1]
    problem = _problem("mn")
    expected = _plain(problem, config)
    signal = torch.arange(_entries(256), dtype=torch.int32, device="cuda")
    output = torch.full_like(problem["output"], float("nan"))
    cudnn.ops.grouped_gemm_wgrad_backward(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"],
        wgrad_tensor=output,
        acc_dtype=torch.float32,
        wgrad_dtype=output.dtype,
        mma_tiler_mn=config[0],
        cluster_shape_mn=config[1],
        atomic_counter_claim=True,
        streaming_signal=signal,
        streaming_signal_rows=256,
    )
    torch.cuda.synchronize()
    assert_bitwise({"wgrad": output}, expected, "wrapper with a preset signal vs plain launch")


def _release_order(order, entries):
    if order == "in_order":
        return list(range(entries))
    if order == "reverse":
        return list(reversed(range(entries)))
    return torch.randperm(entries, generator=torch.Generator().manual_seed(entries)).tolist()


@pytest.mark.parametrize("variant, signal_rows, order", PRODUCER_CASES)
def test_late_producer_gives_plain_launch_bytes(variant, signal_rows, order):
    """The GEMM starts while every entry reads -1 and A and B hold NaN; kernels on another stream then write the rows of
    one entry at a time, in ``order`` (``random`` scrambles the entries), and set the entry. Reading any row before its
    entry is set carries NaN into the output. Few clusters, so the producer finds free SMs while the GEMM waits."""
    config = L0_CONFIGS[1]
    problem = _problem("mn")
    expected = _plain(problem, config)
    final = {"a": problem["a"].clone(), "b": problem["b"].clone()}
    entries = _entries(signal_rows)
    signal = torch.arange(entries, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda") if variant == "pdl_exit" else None
    launch = _Launch(_kernel(config, signal_rows, variant), problem, signal, 4, counter)
    # One launch with every entry set loads the module: under lazy loading a first launch waits for running work.
    launch(torch.empty_like(problem["output"]))
    torch.cuda.synchronize()

    output = torch.full_like(problem["output"], float("nan"))
    gemm_stream, producer_stream = torch.cuda.Stream(), torch.cuda.Stream()
    gemm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(gemm_stream):
        signal.fill_(-1)
        problem["a"].fill_(float("nan"))
        problem["b"].fill_(float("nan"))
        if counter is not None:
            counter.zero_()
    producer_stream.wait_stream(gemm_stream)
    # Producer launches go before the GEMM's, so no host launch waits for the spinning GEMM. The sleep makes the GEMM
    # start waiting before the first row lands.
    with torch.cuda.stream(producer_stream):
        torch.cuda._sleep(50_000_000)
        for entry in _release_order(order, entries):
            rows = slice(entry * signal_rows, (entry + 1) * signal_rows)
            problem["a"][:, rows].copy_(final["a"][:, rows])
            problem["b"][rows].copy_(final["b"][rows])
            signal[entry].fill_(entry)
    with torch.cuda.stream(gemm_stream):
        if counter is not None:
            torch.cuda._sleep(1000)  # The PDL launch must not follow the counter reset directly (it waits at exit).
        launch(output, gemm_stream)
    torch.cuda.synchronize()
    assert_bitwise({"wgrad": output}, expected, f"late producer ({order}) vs plain launch")


def _ptx(kernel, problem, dump_dir, *extra):
    """The PTX of ``kernel`` compiled as the wrapper does, with ``extra`` trailing call arguments."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    workspace = torch.zeros(max(kernel.get_workspace_bytes(), 128), dtype=torch.uint8, device="cuda")
    operands = [(problem["a"], 16), (problem["b"], 16), (problem["output"], 16), (problem["offsets"], 4), (workspace, 128)]
    args = [from_dlpack(tensor, assumed_align=align, enable_tvm_ffi=True) for tensor, align in operands]
    extra = [None if t is None else from_dlpack(t, assumed_align=4, enable_tvm_ffi=True) for t in extra]
    os.makedirs(dump_dir)
    cute.compile(kernel, *args, 1, make_fake_stream(use_tvm_ffi_env_stream=False), *extra, options=f"--enable-tvm-ffi --keep-ptx --dump-dir {dump_dir}")
    paths = sorted(glob.glob(os.path.join(dump_dir, "*.ptx")))
    assert paths, f"no PTX in {dump_dir}"
    text = "".join(pathlib.Path(path).read_text() for path in paths)
    # Drop comments and debug lines, and symbol names, which may carry per-compile suffixes.
    lines = [line.split("//")[0].strip() for line in text.splitlines()]
    return [re.sub(r"[\w$]*(?:kernel|cutlass)[\w$]*", "SYM", line) for line in lines if line and not line.startswith((".loc", ".file"))]


@pytest.mark.L0
def test_signal_off_compiles_the_plain_kernel(tmp_path):
    """The defaults given explicitly (``streaming_signal_rows=0``, ``pdl_mode='wait_at_start'``, no signal) compile the
    same PTX as a kernel built and called without them, and the wrapper memoizes both calls as one; with the signal the
    PTX differs by the acquire loads."""
    from cudnn.gemm.cutedsl.grouped.wgrad import api as wgrad_api
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel

    config = L0_CONFIGS[1]
    problem = _problem("mn")
    common = dict(use_2cta_instrs=True, mma_tiler_mn=config[0], cluster_shape_mn=config[1], expert_cnt=len(GROUPS))
    plain = _ptx(MoEGroupedGemmWgradBF16Kernel(**common), problem, tmp_path / "plain")
    explicit = _ptx(
        MoEGroupedGemmWgradBF16Kernel(pdl_mode="wait_at_start", streaming_signal_rows=0, **common), problem, tmp_path / "explicit", None, None, None
    )
    assert explicit == plain, "signal off: the PTX differs from the kernel without the options"
    signal = torch.full((_entries(256),), -1, dtype=torch.int32, device="cuda")
    signaled = _ptx(MoEGroupedGemmWgradBF16Kernel(streaming_signal_rows=256, **common), problem, tmp_path / "signal", None, None, signal)
    acquires = [sum(line.count("acquire") for line in ptx) for ptx in (plain, signaled)]
    assert acquires[1] > acquires[0], f"the signaled kernel has no extra acquire loads: {acquires}"

    def call(**options):
        cudnn.ops.grouped_gemm_wgrad_backward(
            a_tensor=problem["a"],
            b_tensor=problem["b"],
            sfa_tensor=None,
            sfb_tensor=None,
            offsets_tensor=problem["offsets"],
            wgrad_tensor=problem["output"],
            mma_tiler_mn=config[0],
            cluster_shape_mn=config[1],
            **options,
        )

    call()
    entries = len(wgrad_api._wgrad_wrapper_memo)
    call(streaming_signal=None, streaming_signal_rows=0)
    torch.cuda.synchronize()
    assert len(wgrad_api._wgrad_wrapper_memo) == entries, "signal off: the wrapper compiled another kernel"


@pytest.mark.L0
@pytest.mark.parametrize(
    "options, at_entry",
    [
        (dict(launch_pdl_dependents_at_entry=True), False),
        (dict(launch_pdl_dependents_at_entry=True, producer_is_pdl_primary=True), True),
        (dict(pdl_mode="wait_then_trigger"), False),
    ],
    ids=["after_last_wait", "entry", "wait_then_trigger"],
)
def test_signal_pdl_release_placement_in_ptx(tmp_path, options, at_entry):
    """With the signal, the kernel lets its dependent launch only after the signal's acquire loads, both for
    ``launch_pdl_dependents_at_entry`` and for ``pdl_mode='wait_then_trigger'`` (the predecessor's end does not make the
    signal ready); ``producer_is_pdl_primary`` keeps the entry release in front of them (compile only)."""
    config = L0_CONFIGS[1]
    problem = _problem("mn")
    kernel = _kernel(config, 256, "clc", use_pdl=True, **options)
    signal = torch.full((_entries(256),), -1, dtype=torch.int32, device="cuda")
    ptx = _ptx(kernel, problem, tmp_path / "ptx", None, None, signal)
    releases = [i for i, line in enumerate(ptx) if "griddepcontrol.launch_dependents" in line]
    acquires = [i for i, line in enumerate(ptx) if line.startswith("ld.") and ".acquire." in line]
    where = f"launch_dependents on lines {releases}, signal acquires on lines {acquires[:1]}..{acquires[-1:]}"
    assert releases and acquires, where
    if at_entry:
        assert min(releases) < min(acquires), f"entry release: {where}"
    else:
        assert min(releases) > max(acquires), f"release after the last signal wait: {where}"


def _dependent_behind_signal_wgrad(producer_is_pdl_primary):
    """The signal GEMM releasing its dependents (at entry or after its last signal wait, by ``producer_is_pdl_primary``),
    its producer on another stream, and a dependent grid behind it that fills every free SM and waits.  Released at entry,
    the dependent can take the SMs the producer needs while the GEMM waits on it: a deadlock.  Run in a child only."""
    from pdl_dependent_copy import DependentCopy

    config, signal_rows = L0_CONFIGS[1], 256
    problem = _problem("mn")
    expected = _plain(problem, config)
    final = {"a": problem["a"].clone(), "b": problem["b"].clone()}
    entries = _entries(signal_rows)
    signal = torch.arange(entries, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    options = dict(use_pdl=True, launch_pdl_dependents_at_entry=True, producer_is_pdl_primary=producer_is_pdl_primary)
    launch = _Launch(_kernel(config, signal_rows, "counter", **options), problem, signal, 4, counter)
    dependent = DependentCopy(torch.device("cuda"))
    # Far more 256-thread blocks than the device holds: the resident ones sit in their wait and take every free SM.
    dependent_src = torch.zeros(torch.cuda.get_device_properties(0).multi_processor_count * 64 * 256, dtype=torch.uint8, device="cuda")
    dependent_dst = torch.empty_like(dependent_src)
    output = torch.full_like(problem["output"], float("nan"))
    gemm_stream, producer_stream = torch.cuda.Stream(), torch.cuda.Stream()
    # Load every module first (lazy loading makes a first launch wait for running work): the GEMM, the dependent, the producer's.
    with torch.cuda.stream(gemm_stream):
        counter.zero_()
        launch(torch.empty_like(output), gemm_stream)
        dependent(dependent_src, dependent_dst)
    with torch.cuda.stream(producer_stream):
        problem["a"][:, :signal_rows].copy_(final["a"][:, :signal_rows])
        problem["b"][:signal_rows].copy_(final["b"][:signal_rows])
        signal[0].fill_(0)
    torch.cuda.synchronize()
    gemm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(gemm_stream):
        signal.fill_(-1)
        problem["a"].fill_(float("nan"))
        problem["b"].fill_(float("nan"))
        counter.zero_()
    producer_stream.wait_stream(gemm_stream)
    # Producer launches go before the GEMM's, so no host launch waits for the spinning GEMM. The sleep holds the producer
    # back until the dependent could have filled the device.
    with torch.cuda.stream(producer_stream):
        torch.cuda._sleep(50_000_000)
        for entry in range(entries):
            rows = slice(entry * signal_rows, (entry + 1) * signal_rows)
            problem["a"][:, rows].copy_(final["a"][:, rows])
            problem["b"][rows].copy_(final["b"][rows])
            signal[entry].fill_(entry)
    with torch.cuda.stream(gemm_stream):
        launch(output, gemm_stream)
        dependent(dependent_src, dependent_dst)
    print(CHAIN_ENQUEUED, flush=True)
    torch.cuda.synchronize()
    assert_bitwise({"wgrad": output}, expected, "signal GEMM with a dependent behind it vs plain launch")


@pytest.mark.L0
def test_dependent_launch_leaves_the_producer_its_sms(request):
    """``launch_pdl_dependents_at_entry`` with the signal (``producer_is_pdl_primary`` False), the producer on another
    stream and a dependent grid that fills every free SM and waits: the GEMM releases only after its last signal wait, so
    the producer keeps its SMs and the chain ends, with the plain launch's bytes."""
    if os.environ.get(TOPOLOGY_CHILD_ENV) == "1":
        _dependent_behind_signal_wgrad(producer_is_pdl_primary=False)
        return
    killed, seconds, out = topology_in_child(request)
    stage = "the chain (deadlock)" if CHAIN_ENQUEUED in out else "setup"
    assert not killed, f"child killed in {stage}, {seconds:.0f} s after the chain was enqueued\n{out[-4000:]}"
    assert "1 passed" in out, out[-8000:]


@pytest.mark.L1
@pytest.mark.skipif(os.environ.get(DEADLOCK_REPRO_ENV) != "1", reason=f"deliberate deadlock: set {DEADLOCK_REPRO_ENV}=1 to run it")
def test_entry_release_with_a_cross_stream_producer_deadlocks(request):
    """The misuse ``producer_is_pdl_primary`` guards against: the entry release with the producer on another stream.
    The dependent grid takes the producer's SMs and the chain never ends; the child is killed at the deadline, and the
    device stays usable for this process."""
    if os.environ.get(TOPOLOGY_CHILD_ENV) == "1":
        _dependent_behind_signal_wgrad(producer_is_pdl_primary=True)
        return
    killed, seconds, out = topology_in_child(request)
    assert CHAIN_ENQUEUED in out, f"the child never enqueued the chain (setup failed or timed out)\n{out[-4000:]}"
    if not killed:
        assert "1 passed" in out, f"the child failed instead of deadlocking:\n{out[-8000:]}"
        pytest.skip(f"inconclusive: the chain completed {seconds:.0f} s after enqueue; the dependent did not take the producer's SMs")


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize(
    "options, match",
    [
        (dict(streaming_signal_rows=-1), "streaming_signal_rows"),
        (dict(streaming_signal_rows="256"), "streaming_signal_rows"),
        (dict(use_pdl=True, pdl_mode="wait_at_exit"), "pdl_mode"),
        (dict(pdl_mode="trigger_then_wait_at_exit"), "pdl_mode"),
        (dict(use_pdl=True, launch_pdl_dependents_at_entry=True, pdl_mode="trigger_then_wait_at_exit"), "pdl_mode"),
        (dict(use_pdl=True, pdl_mode="trigger_then_wait_at_exit", weight_mode="discrete"), "pdl_mode"),
        (dict(use_pdl=True, pdl_mode="trigger_then_wait_at_exit", input_order="ragged"), "pdl_mode"),
        (dict(use_pdl=True, launch_pdl_dependents_at_entry=True, producer_is_pdl_primary=True), "producer_is_pdl_primary"),
        (dict(streaming_signal_rows=256, use_pdl=True, producer_is_pdl_primary=True), "producer_is_pdl_primary"),
    ],
    ids=[
        "negative_rows",
        "str_rows",
        "unknown_mode",
        "exit_without_pdl",
        "exit_with_entry_trigger",
        "exit_discrete",
        "exit_ragged",
        "primary_without_signal",
        "primary_without_entry_release",
    ],
)
def test_kernel_rejects_options(options, match):
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode, WGradInputOrder
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel

    if options.get("weight_mode") == "discrete":
        options["weight_mode"] = MoEWeightMode.DISCRETE
    if options.get("input_order") == "ragged":
        options["input_order"] = WGradInputOrder.TensorRagged
    with pytest.raises(ValueError, match=match):
        MoEGroupedGemmWgradBF16Kernel(mma_tiler_mn=(128, 256), expert_cnt=len(GROUPS), **options)


@pytest.mark.L0
@pytest.mark.parametrize(
    "signal_rows, variant, signal_dtype, caller_counter, match",
    [
        (0, "clc", torch.int32, False, "streaming_signal"),
        (256, "clc", None, False, "streaming_signal"),
        (256, "clc", torch.int64, False, "streaming_signal"),
        (256, "pdl_exit", torch.int32, False, "scheduler_counter"),
        (96, "clc", torch.int32, False, "multiple of the K tile"),
    ],
    ids=["signal_without_rows", "rows_without_signal", "int64_signal", "exit_with_helper", "rows_not_k_tile_multiple"],
)
def test_kernel_rejects_arguments_at_trace(signal_rows, variant, signal_dtype, caller_counter, match):
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=256, n=256)
    signal = None if signal_dtype is None else torch.full((_entries(signal_rows or 256),), -1, dtype=signal_dtype, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda") if caller_counter else None
    with pytest.raises(ValueError, match=match):
        _Launch(_kernel(((128, 256), (1, 1)), signal_rows, variant), problem, signal, 1, counter)


@pytest.mark.L0
@pytest.mark.parametrize(
    "layout, match",
    [("strided", "unit stride"), ("rank2", "rank-1"), ("short", "entries")],
)
def test_kernel_rejects_signal_layout_at_trace(layout, match):
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=256, n=256)
    entries = _entries(256)
    signal = {
        "strided": lambda: torch.full((2 * entries,), -1, dtype=torch.int32, device="cuda")[::2],
        "rank2": lambda: torch.full((entries, 1), -1, dtype=torch.int32, device="cuda"),
        "short": lambda: torch.full((entries - 1,), -1, dtype=torch.int32, device="cuda"),
    }[layout]()
    with pytest.raises(ValueError, match=match):
        _Launch(_kernel(((128, 256), (1, 1)), 256, "clc"), problem, signal, 1)


@pytest.mark.L0
def test_api_rejects_bad_signal():
    config = L0_CONFIGS[0]
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=256, n=256)
    common = dict(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"],
        wgrad_tensor=torch.empty_like(problem["output"]),
        mma_tiler_mn=config[0],
        cluster_shape_mn=config[1],
    )
    entries = _entries(256)
    bad = {
        "missing": dict(streaming_signal_rows=256),
        "without_rows": dict(streaming_signal=torch.zeros(entries, dtype=torch.int32, device="cuda")),
        "short": dict(streaming_signal=torch.zeros(entries - 1, dtype=torch.int32, device="cuda"), streaming_signal_rows=256),
        "int64": dict(streaming_signal=torch.zeros(entries, dtype=torch.int64, device="cuda"), streaming_signal_rows=256),
        "strided": dict(streaming_signal=torch.zeros(2 * entries, dtype=torch.int32, device="cuda")[::2], streaming_signal_rows=256),
        "negative_rows": dict(streaming_signal_rows=-256),
        "rows_not_k_tile_multiple": dict(streaming_signal=torch.zeros(_entries(96), dtype=torch.int32, device="cuda"), streaming_signal_rows=96),
    }
    for name, options in bad.items():
        with pytest.raises(ValueError, match="streaming_signal"):
            cudnn.ops.grouped_gemm_wgrad_backward(**common, **options)
        torch.cuda.synchronize()

    fp8 = torch.zeros((256, 512), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    scales = torch.zeros(4096, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    op = cudnn.GroupedGemmWgradSm100(
        sample_a=fp8,
        sample_b=fp8.t(),
        sample_sfa=scales,
        sample_sfb=scales,
        sample_offsets=problem["offsets"],
        sample_wgrad=torch.empty((len(GROUPS), 256, 256), dtype=torch.bfloat16, device="cuda"),
        sf_vec_size=32,
        streaming_signal_rows=256,
    )
    for _ in range(2):
        with pytest.raises(ValueError, match="streaming_signal_rows requires the BF16"):
            op.check_support()
    op = cudnn.GroupedGemmWgradSm100(
        sample_a=fp8,
        sample_b=fp8.t(),
        sample_sfa=scales,
        sample_sfb=scales,
        sample_offsets=problem["offsets"],
        sample_wgrad=torch.empty((len(GROUPS), 256, 256), dtype=torch.bfloat16, device="cuda"),
        sf_vec_size=32,
        producer_is_pdl_primary=True,
    )
    for _ in range(2):  # a repeated check keeps the ValueError (the pending options are not consumed)
        with pytest.raises(ValueError, match="producer_is_pdl_primary requires the BF16"):
            op.check_support()


@pytest.mark.L0
@pytest.mark.parametrize("capability", [(9, 0), (12, 0)], ids=["sm90", "sm120"])
def test_api_rejects_unsupported_arch(monkeypatch, capability):
    """Off SM100-class devices the BF16 API rejects the configuration, the signal included, before compiling."""
    from cudnn.gemm.cutedsl.grouped.wgrad import _bf16_api

    monkeypatch.setattr(_bf16_api, "get_compute_capability", lambda *args, **kwargs: capability)
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=256, n=256)
    op = cudnn.GroupedGemmWgradSm100(
        sample_a=problem["a"],
        sample_b=problem["b"],
        sample_sfa=None,
        sample_sfb=None,
        sample_offsets=problem["offsets"],
        sample_wgrad=problem["output"],
        streaming_signal_rows=256,
    )
    with pytest.raises(RuntimeError, match="SM100"):
        op.check_support()


@pytest.mark.L0
def test_wgrad_backward_keeps_the_wrapper_signature():
    """cudnn.ops.grouped_gemm_wgrad_backward takes the parameters of grouped_gemm_wgrad_wrapper_sm100."""
    import inspect

    assert inspect.signature(cudnn.ops.grouped_gemm_wgrad_backward) == inspect.signature(cudnn.grouped_gemm_wgrad_wrapper_sm100)


@pytest.mark.L0
@pytest.mark.parametrize(
    "capability,error,match",
    [((9, 0), ValueError, "streaming_signal is not supported on SM90"), ((12, 0), RuntimeError, "grouped_gemm_wgrad_backward requires SM100")],
    ids=["sm90", "sm120"],
)
def test_wgrad_backward_rejects_other_gpus(monkeypatch, capability, error, match):
    """The streaming signal runs on SM100-family GPUs only: SM90, whose wgrad kernel has no readiness wait, rejects it
    by name, and other GPUs reject the call."""
    from cudnn.gemm.cutedsl.grouped.wgrad import api as wgrad_api

    monkeypatch.setattr(wgrad_api, "get_compute_capability", lambda device_index=None: capability)
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=256, n=256)
    with pytest.raises(error, match=match):
        cudnn.ops.grouped_gemm_wgrad_backward(
            a_tensor=problem["a"],
            b_tensor=problem["b"],
            sfa_tensor=None,
            sfb_tensor=None,
            offsets_tensor=problem["offsets"],
            wgrad_tensor=problem["output"],
            streaming_signal=torch.full((_entries(256),), -1, dtype=torch.int32, device="cuda"),
            streaming_signal_rows=256,
        )
