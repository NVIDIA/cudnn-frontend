# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FROST block-scale GEMM under programmatic dependent launch: an operand written by a predecessor that releases its
dependents first (on the GEMM's stream, or on another stream joined by an event inside a CUDA-graph capture, where the joined
edge is programmatic too), a dependent grid behind the GEMM large enough to take every free SM, and the PTX lint."""

import pathlib

import pytest
import torch

import cudnn
from gemm_test_utils import requires_sm100, to_blocked
from pdl_hazards import dump_ptx, s1_violations, s3_violations, wait_or_exit
from test_block_scale_matmul import _build_nvfp4_graph, _make_block_scale_inputs

pytestmark = [pytest.mark.L0, requires_sm100]

SHAPE = (256, 256, 256)


def _gemm():
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding

    m, n, k = SHAPE
    torch.manual_seed(1203)
    a, b, sfa, sfb, _, block_size, sf_dtype, a_dtype = _make_block_scale_inputs("nvfp4", m, n, k)
    sfa = to_blocked(sfa).view(1, m, -1)
    sfb = to_blocked(sfb).view(1, n, -1)
    graph = _build_nvfp4_graph(m, n, k, block_size=block_size, sf_dt=sf_dtype, a_dt=a_dtype)
    _, binding = analyze_with_binding(graph)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    plans = [i for i in range(graph.get_execution_plan_count()) if graph.get_plan_name_at_index(i).startswith("frost_gemm")]
    assert plans, "expected a FROST block-scale plan"
    graph.select_plan(plans[0])
    graph.check_support()
    graph.build_plans()
    return graph, binding, a, b, sfa, sfb


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured-cross-stream"])
def test_early_writer_and_big_dependent(cudnn_handle, monkeypatch, captured):
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    graph, binding, a, b, sfa, sfb = _gemm()
    m, n, _ = SHAPE
    out_bytes = m * n * 2
    # The output lives inside a buffer whose dependent copy has far more 256-thread blocks than the device holds.
    big = torch.zeros(max(out_bytes, torch.cuda.get_device_properties(0).multi_processor_count * 64 * 256), dtype=torch.uint8, device="cuda")
    out = big[:out_bytes].view(torch.float16).view(1, m, n)
    a_live = torch.empty_like(a)
    workspace = torch.empty(max(1, graph.get_workspace_size()), device="cuda", dtype=torch.uint8)
    pack = {binding.a_operands[0]: a_live, binding.b_operands[0]: b, binding.sfa_operands[0]: sfa, binding.sfb_operands[0]: sfb, binding.outputs[0]: out}
    writer, dependent = EarlyReleaseWriter(torch.device("cuda")), DependentCopy(torch.device("cuda"))
    seen = torch.empty_like(big)

    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    previous = cudnn.get_stream(cudnn_handle)
    capture = torch.cuda.CUDAGraph()
    try:
        cudnn.set_stream(cudnn_handle, main.cuda_stream)
        main.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main):
            a_live.copy_(a)
            graph.execute(pack, workspace, handle=cudnn_handle)
            expected = out.clone()
            writer(a, a_live)  # compile both copies outside any capture
            dependent(big, seen)

        def chain():
            if captured:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    writer(a, a_live)
                main.wait_stream(side)
            else:
                writer(a, a_live)
            graph.execute(pack, workspace, handle=cudnn_handle)
            dependent(big, seen)

        with torch.cuda.stream(main):
            a_live.view(torch.uint8).zero_()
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
        wait_or_exit(done, 60, "early writer -> block-scale GEMM -> big dependent")
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(seen[:out_bytes], big[:out_bytes])
    finally:
        torch.cuda.synchronize()
        capture.reset()
        cudnn.set_stream(cudnn_handle, previous)


_PROBE = """
import os
os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "1"
import torch
import cudnn
from test_block_scale_pdl import SHAPE, _gemm

handle = cudnn.create_handle()
graph, binding, a, b, sfa, sfb = _gemm()
m, n, _ = SHAPE
out = torch.empty((1, m, n), device="cuda", dtype=torch.float16)
ws = torch.empty(max(1, graph.get_workspace_size()), device="cuda", dtype=torch.uint8)
graph.execute({binding.a_operands[0]: a, binding.b_operands[0]: b, binding.sfa_operands[0]: sfa, binding.sfb_operands[0]: sfb, binding.outputs[0]: out}, ws, handle=handle)
torch.cuda.synchronize()
"""


def test_ptx_waits_before_global_access_and_never_spins_after_release(tmp_path):
    here = pathlib.Path(__file__).resolve().parent
    ptx = dump_ptx(tmp_path, _PROBE, paths=[here, here.parent.parent])
    pdl = {name: text for name, text in ptx.items() if "griddepcontrol.wait" in text}
    assert pdl, f"no PDL kernel among the compiled PTX: {sorted(ptx)}"
    found = {name: (s1_violations(text), s3_violations(text)) for name, text in pdl.items()}
    assert not {name: v for name, v in found.items() if v != ([], [])}, "S1 (access before the wait) / S3 (spin after the release)"
