# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dense BF16 batch-invariant GEMM under programmatic dependent launch: an activation written by a predecessor that releases its
dependents first (on the GEMM's stream, or on another stream joined by an event inside a CUDA-graph capture), a dependent grid behind
the GEMM large enough to take every free SM, and the PTX lint."""

import pathlib

import pytest
import torch

import cudnn
from pdl_hazards import dump_ptx, pdl_lint, wait_or_exit

pytestmark = pytest.mark.L0

M, N, K = 2, 1024, 2048  # a decode token count: the short A box


def _graph(x, w):
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    tx, tw = graph.tensor_like(x), graph.tensor_like(w)
    ty = graph.matmul(A=tx, B=tw)
    ty.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    assert graph.selected_engine.name == "batch_invariant_gemm"
    return graph, tx, tw, ty


def _operands():
    rng = torch.Generator(device="cuda").manual_seed(1210)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16, generator=rng)
    w = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16, generator=rng) * K**-0.5).T
    return x, w


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured-cross-stream"])
def test_early_writer_and_big_dependent(gemm_device, cudnn_handle, captured):
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    x, w = _operands()
    x_live = torch.empty_like(x)
    graph, tx, tw, ty = _graph(x, w)
    out_bytes = M * N * 2
    # The output lives inside a buffer whose dependent copy has far more 256-thread blocks than the device holds.
    big = torch.zeros(max(out_bytes, torch.cuda.get_device_properties(gemm_device).multi_processor_count * 64 * 256), dtype=torch.uint8, device=gemm_device)
    out = big[:out_bytes].view(torch.bfloat16).view(M, N)
    workspace = torch.empty(max(1, graph.get_workspace_size()), device=gemm_device, dtype=torch.uint8)
    pack = {tx: x_live, tw: w, ty: out}
    writer, dependent = EarlyReleaseWriter(gemm_device), DependentCopy(gemm_device)
    seen = torch.empty_like(big)

    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    previous = cudnn.get_stream(cudnn_handle)
    capture = torch.cuda.CUDAGraph()
    try:
        cudnn.set_stream(cudnn_handle, main.cuda_stream)
        main.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main):
            x_live.copy_(x)
            graph.execute(pack, workspace, handle=cudnn_handle)
            expected = out.clone()
            writer(x, x_live)  # compile both copies outside any capture
            dependent(big, seen)

        def chain():
            if captured:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    writer(x, x_live)
                main.wait_stream(side)
            else:
                writer(x, x_live)
            graph.execute(pack, workspace, handle=cudnn_handle)
            dependent(big, seen)

        with torch.cuda.stream(main):
            x_live.zero_()
            out.fill_(float("nan"))
            seen.zero_()
            if captured:
                with torch.cuda.graph(capture, stream=main):
                    chain()
                capture.replay()
            else:
                chain()
            done = torch.cuda.Event()
            done.record()
        wait_or_exit(done, 60, "early writer -> batch-invariant GEMM -> big dependent")
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(seen[:out_bytes], big[:out_bytes])
    finally:
        torch.cuda.synchronize()
        capture.reset()
        cudnn.set_stream(cudnn_handle, previous)


_PROBE = """
import torch
import cudnn
from test_matmul_pdl import _graph, _operands

handle = cudnn.create_handle()
x, w = _operands()
graph, tx, tw, ty = _graph(x, w)
out = torch.empty((x.shape[0], w.shape[1]), device="cuda", dtype=torch.bfloat16)
ws = torch.empty(max(1, graph.get_workspace_size()), device="cuda", dtype=torch.uint8)
graph.execute({tx: x, tw: w, ty: out}, ws, handle=handle)
torch.cuda.synchronize()
"""


def test_ptx_waits_before_global_access_and_never_spins_after_release(gemm_device, tmp_path):
    from cudnn.frost.pdl import graph_pdl_default

    here = pathlib.Path(__file__).resolve().parent
    dump = dump_ptx(tmp_path, _PROBE, paths=[here, here.parent.parent])
    if not graph_pdl_default():  # CUDNN_FRONTEND_DISABLE_PDL=1: the GEMM launches, plainly
        assert dump.launches and not any(dump.launches.values()), dump.launches
        return
    # the kernel's tensor maps in parameter order are A, B (the weight, a graph input no grid ahead writes), C: its decode
    # path prefetches B into L2 ahead of the wait
    findings = pdl_lint(dump, read_only_maps={"BlockGemm": (1,)})
    assert not findings, "\n".join(findings)
