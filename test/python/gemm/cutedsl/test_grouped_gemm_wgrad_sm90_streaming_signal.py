# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readiness wait of the SM90 BF16 grouped GEMM wgrad (``streaming_signal_rows``, ``streaming_signal``) and its
``pdl_mode='trigger_then_wait_at_exit'``.

Before its first load of a tile, the kernel's TMA warp waits until every ``streaming_signal`` entry covering the tile's
expert rows is set. The wait only delays loads, so every case compares raw bytes with the same kernel launched without
the signal: each output tile is computed by one CTA over its expert's whole token range.
"""

import glob
import os
import re

import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem


@pytest.fixture(autouse=True)
def require_sm90():
    from cudnn.tensor_adapter import has_wgmma

    if not torch.cuda.is_available() or not has_wgmma(torch.cuda.get_device_capability()[0]):
        pytest.skip("The SM90 grouped GEMM wgrad needs a cc 9.0 device")


# Empty experts and experts of one to eight 256-row blocks; A M-major and B N-major (an EP backward's layout) or K-major.
GROUPS = (256, 0, 1024, 256, 0, 0, 512, 2048)
M, N = 1024, 768
# schedule -> (tile, cluster)
CONFIGS = {"cooperative": ((128, 256), (2, 1)), "cooperative-c11": ((128, 128), (1, 1)), "pingpong": ((128, 192), (2, 1))}
# Variants: "counter" (the helper resets the workspace counter), "pdl" (the same with use_pdl) and "pdl_exit" (a caller's
# scheduler_counter, use_pdl with pdl_mode='trigger_then_wait_at_exit': no helper kernel).
PRESET_CASES = [
    pytest.param("cooperative", 256, "counter", "mn", marks=pytest.mark.L0),
    pytest.param("cooperative", 512, "pdl_exit", "k", marks=pytest.mark.L0),
    pytest.param("cooperative-c11", 128, "pdl", "mn", marks=pytest.mark.L1),
    pytest.param("pingpong", 256, "pdl_exit", "mn", marks=pytest.mark.L1),
    pytest.param("pingpong", 64, "counter", "k", marks=pytest.mark.L1),
]
PRODUCER_CASES = [
    pytest.param("cooperative", "pdl_exit", 256, "random", marks=pytest.mark.L0),
    pytest.param("cooperative", "counter", 256, "random", marks=pytest.mark.L1),
    pytest.param("cooperative", "pdl_exit", 128, "in_order", marks=pytest.mark.L1),
    pytest.param("pingpong", "pdl_exit", 256, "reverse", marks=pytest.mark.L1),
    pytest.param("cooperative-c11", "counter", 512, "reverse", marks=pytest.mark.L1),
]


def _problem(majors):
    a_major, b_major = ("m", "n") if majors == "mn" else ("k", "k")
    return make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=M, n=N, a_major=a_major, b_major=b_major)


def _kernel(schedule, signal_rows=0, variant="counter", **options):
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad_sm90 import MoEGroupedGemmWgradBF16KernelSm90

    tile, cluster = CONFIGS[schedule]
    if variant == "pdl_exit":
        options.update(atomic_counter_claim=True, use_pdl=True, pdl_mode="trigger_then_wait_at_exit")
    elif variant == "pdl":
        options.update(use_pdl=True)
    return MoEGroupedGemmWgradBF16KernelSm90(
        mma_tiler_mn=tile,
        cluster_shape_mn=cluster,
        expert_cnt=len(GROUPS),
        pingpong=schedule == "pingpong",
        streaming_signal_rows=signal_rows,
        **options,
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


def _clusters(schedule):
    import cutlass

    _, (cluster_m, cluster_n) = CONFIGS[schedule]
    return cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_m * cluster_n)


def _plain(problem, schedule):
    """The reference bytes: the same kernel without the signal and PDL."""
    output = torch.full_like(problem["output"], float("nan"))
    _Launch(_kernel(schedule), problem, None, _clusters(schedule))(output)
    torch.cuda.synchronize()
    return snapshot({"wgrad": output})


@pytest.mark.parametrize("schedule, signal_rows, variant, majors", PRESET_CASES)
def test_preset_signal_matches_plain_launch(schedule, signal_rows, variant, majors):
    """Every entry already set: replays on fresh NaN outputs give the plain launch's bytes, and neither the signal nor
    the operands are written."""
    problem = _problem(majors)
    expected = _plain(problem, schedule)
    signal = torch.arange(_entries(signal_rows), dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda") if variant == "pdl_exit" else None
    launch = _Launch(_kernel(schedule, signal_rows, variant), problem, signal, _clusters(schedule), counter)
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


def _release_order(order, entries):
    if order == "in_order":
        return list(range(entries))
    if order == "reverse":
        return list(reversed(range(entries)))
    return torch.randperm(entries, generator=torch.Generator().manual_seed(entries)).tolist()


@pytest.mark.parametrize("schedule, variant, signal_rows, order", PRODUCER_CASES)
def test_late_producer_gives_plain_launch_bytes(schedule, variant, signal_rows, order):
    """The GEMM starts while every entry reads -1 and A and B hold NaN; kernels on another stream then write the rows of
    one entry at a time, in ``order`` (``random`` scrambles the entries), and set the entry. Reading any row before its
    entry is set carries NaN into the output. Few clusters, so the producer finds free SMs while the GEMM waits."""
    problem = _problem("mn")
    expected = _plain(problem, schedule)
    final = {"a": problem["a"].clone(), "b": problem["b"].clone()}
    entries = _entries(signal_rows)
    signal = torch.arange(entries, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda") if variant == "pdl_exit" else None
    launch = _Launch(_kernel(schedule, signal_rows, variant), problem, signal, 4, counter)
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
    text = ""
    for path in paths:
        with open(path) as f:
            text += f.read()
    # Drop comments and debug lines, and symbol names, which may carry per-compile suffixes.
    lines = [line.split("//")[0].strip() for line in text.splitlines()]
    return [re.sub(r"[\w$]*(?:kernel|cutlass)[\w$]*", "SYM", line) for line in lines if line and not line.startswith((".loc", ".file"))]


@pytest.mark.L0
def test_signal_off_compiles_the_plain_kernel(tmp_path):
    """The defaults given explicitly (``streaming_signal_rows=0``, ``pdl_mode='wait_at_start'``, no signal) compile the
    same PTX as a kernel built and called without them; with the signal the PTX differs by the acquire loads."""
    problem = _problem("mn")
    plain = _ptx(_kernel("cooperative"), problem, tmp_path / "plain")
    explicit = _ptx(_kernel("cooperative", 0, pdl_mode="wait_at_start"), problem, tmp_path / "explicit", None, None, None)
    assert explicit == plain, "signal off: the PTX differs from the kernel without the options"
    signal = torch.full((_entries(256),), -1, dtype=torch.int32, device="cuda")
    signaled = _ptx(_kernel("cooperative", 256), problem, tmp_path / "signal", None, None, signal)
    acquires = [sum(line.count("acquire") for line in ptx) for ptx in (plain, signaled)]
    assert acquires[1] > acquires[0], f"the signaled kernel has no extra acquire loads: {acquires}"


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
    ],
    ids=["negative_rows", "str_rows", "unknown_mode", "exit_without_pdl", "exit_with_entry_trigger"],
)
def test_kernel_rejects_options(options, match):
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad_sm90 import MoEGroupedGemmWgradBF16KernelSm90

    with pytest.raises(ValueError, match=match):
        MoEGroupedGemmWgradBF16KernelSm90(expert_cnt=len(GROUPS), **options)


@pytest.mark.L0
@pytest.mark.parametrize(
    "signal_rows, variant, signal_dtype, caller_counter, match",
    [
        (0, "counter", torch.int32, False, "streaming_signal"),
        (256, "counter", None, False, "streaming_signal"),
        (256, "counter", torch.int64, False, "streaming_signal"),
        (256, "pdl_exit", torch.int32, False, "scheduler_counter"),
        (96, "counter", torch.int32, False, "multiple of the K tile"),
    ],
    ids=["signal_without_rows", "rows_without_signal", "int64_signal", "exit_with_helper", "rows_not_k_tile_multiple"],
)
def test_kernel_rejects_arguments_at_trace(signal_rows, variant, signal_dtype, caller_counter, match):
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=GROUPS, m=256, n=256)
    signal = None if signal_dtype is None else torch.full((_entries(signal_rows or 256),), -1, dtype=signal_dtype, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda") if caller_counter else None
    kernel = _kernel("cooperative", signal_rows, variant)
    with pytest.raises(ValueError, match=match):
        _Launch(kernel, problem, signal, 1, counter)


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
        _Launch(_kernel("cooperative", 256, "counter"), problem, signal, 1)
