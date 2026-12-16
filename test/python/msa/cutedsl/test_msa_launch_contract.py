# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch contract shared by the ``cudnn.ops.msa`` ops: caller-provided output buffers and an explicit ``stream``."""

import pytest
import torch
from cuda.bindings import driver

from cudnn.ops import msa
from msa.msa_reference import generate_attention_inputs, generate_indexer_inputs, generate_top_k_inputs, same_bytes

pytestmark = pytest.mark.L0

SEED = 20261126
SLEEP_CYCLES = 200_000_000  # about 0.1 s: long enough that a launch queued behind it has not run when checked
SENTINEL = 0x7B


def _segments(inp):
    return dict(
        cu_seqlens_q=inp["cu_seqlens_q"],
        cu_seqlens_k=inp["cu_seqlens_k"],
        fragment_indices=inp["fragment_indices"],
    )


class _Attention:
    outputs = {"out": "out", "lse": "lse_out"}

    @staticmethod
    def inputs(seed):
        return generate_attention_inputs(64, 4, "cuda", seed, docs=[3000, 1200], pattern="b0p99_local_spread")

    @staticmethod
    def call(inp, **kwargs):
        return msa.sparse_attention_forward(inp["q"], inp["k"], inp["v"], inp["block_ids"], softmax_scale=inp["softmax_scale"], **_segments(inp), **kwargs)


class _Indexer:
    outputs = {"block_ids": "block_ids_out", "lse": "lse_out"}

    @staticmethod
    def inputs(seed):
        return generate_indexer_inputs(4, "cuda", seed, docs=[3000, 1200])

    @staticmethod
    def call(inp, **kwargs):
        return msa.indexer_forward(inp["qi"], inp["ki"], softmax_scale=inp["softmax_scale"], **_segments(inp), **kwargs)


class _TopK:
    outputs = {"block_ids": "block_ids_out"}

    @staticmethod
    def inputs(seed):
        return generate_top_k_inputs(4, "cuda", seed, docs=[3000, 1200])

    @staticmethod
    def call(inp, **kwargs):
        return msa.top_k_forward(inp["block_scores"], **_segments(inp), **kwargs)


OPS = [pytest.param(_Attention, id="attention"), pytest.param(_Indexer, id="indexer"), pytest.param(_TopK, id="top_k")]


def _sentinel_buffers(op, expected):
    """One buffer per output, shaped like the default call's, filled with a byte pattern no kernel writes."""
    buffers = {}
    for name, argument in op.outputs.items():
        buffer = torch.empty_like(expected[name])
        buffer.view(torch.uint8).fill_(SENTINEL)
        buffers[argument] = buffer
    return buffers


@pytest.mark.parametrize("op", OPS)
def test_outputs_are_written_into_caller_buffers(op):
    inp = op.inputs(SEED)
    expected = op.call(inp)
    buffers = _sentinel_buffers(op, expected)
    result = op.call(inp, **buffers)
    for name, argument in op.outputs.items():
        assert result[name] is buffers[argument]
        assert same_bytes(result[name], expected[name]), name


@pytest.mark.parametrize("op", OPS)
def test_explicit_stream_orders_the_launch_behind_its_queue(op):
    """The call runs on ``stream``: parked there behind a delay kernel, it has not written while the delay still runs,
    and it writes the default call's bytes once ``stream`` drains."""
    inp = op.inputs(SEED)
    expected = op.call(inp)
    buffers = _sentinel_buffers(op, expected)

    def written():
        return [name for name, buffer in buffers.items() if not bool((buffer.view(torch.uint8) == SENTINEL).all())]

    assert not written()  # also loads the comparison kernels before anything is timed
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    delay_done = torch.cuda.Event()
    with torch.cuda.stream(side):
        torch.cuda._sleep(SLEEP_CYCLES)
        delay_done.record()
    result = op.call(inp, stream=driver.CUstream(side.cuda_stream), **buffers)
    written_early = written()
    if delay_done.query():
        side.synchronize()
        pytest.skip("the delay ended before the host checked the outputs; the stream order was not observed")
    assert not written_early, f"{written_early} written before the launch stream reached the call"
    side.synchronize()
    for name in op.outputs:
        assert same_bytes(result[name], expected[name]), name


@pytest.mark.parametrize("explicit", [False, True], ids=["current_stream", "explicit_stream"])
@pytest.mark.parametrize("op", OPS)
def test_capture_is_sync_free_and_replays_changed_inputs(op, explicit):
    """Captured on the current stream with the outputs the op allocates, or on an explicit stream into caller buffers."""
    inp = op.inputs(SEED)
    static = {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in inp.items()}
    side = torch.cuda.Stream()
    first = op.call(static)  # compiles outside the capture
    options = dict(stream=driver.CUstream(side.cuda_stream), **_sentinel_buffers(op, first)) if explicit else {}
    side.wait_stream(torch.cuda.current_stream())  # the sentinel fills run on the current stream
    with torch.cuda.stream(side):
        op.call(static, **options)
    side.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=side):
            torch.cuda.set_sync_debug_mode("error")
            try:
                captured = op.call(static, **options)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        changed = op.inputs(SEED + 1)
        for name, value in changed.items():
            if isinstance(value, torch.Tensor):
                static[name].copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        eager = op.call(changed)
        for name in op.outputs:
            assert same_bytes(captured[name], eager[name]), name
    finally:
        graph.reset()


@pytest.mark.parametrize("op", OPS)
def test_per_thread_default_stream_is_refused(op):
    with pytest.raises(ValueError, match="CUstream\\(2\\)"):
        op.call(op.inputs(SEED), stream=driver.CUstream(2))
