# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dense BF16 and TF32 batch-invariant GEMMs under programmatic dependent launch: an activation written by a predecessor that releases its
dependents first (on the GEMM's stream, or on another stream joined by an event inside a CUDA-graph capture), a dependent grid behind
the GEMM large enough to take every free SM, and the PTX lint."""

import pathlib

import pytest
import torch

import cudnn
from pdl_hazards import _GLOBAL, _bodies, dump_ptx, pdl_lint, wait_or_exit

pytestmark = pytest.mark.L0


def _graph(x, w, fmt):
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    tx, tw = graph.tensor_like(x), graph.tensor_like(w)
    ty = graph.matmul(A=tx, B=tw)
    ty.set_output(True).set_data_type(cudnn.data_type.FLOAT if w.dtype == torch.float32 else cudnn.data_type.BFLOAT16)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.MonkeyPatch.context() as patch:
        if fmt == "tf32":
            # Exercise cast -> GEMM -> workspace fold independently of the tuned placement for this weight.
            from cudnn.gemm.batch_invariant import _schedule
            from cudnn.gemm.batch_invariant._knobs import Knobs

            knobs = Knobs(mma_tiler_mn=(64, 64), cluster_shape_mn=(1, 1), use_2cta_instrs=False)
            patch.setattr(_schedule, "_schedule_for_profile", _schedule._schedule_for_profile.__wrapped__)
            patch.setattr(_schedule, "_router_decode", lambda *shape: None)
            patch.setattr(_schedule, "widen_in_kernel", lambda *shape: False)
            patch.setattr(_schedule, "knob_product", lambda **kwargs: (knobs,))
        graph.build()
    assert graph.selected_engine.name == "batch_invariant_gemm"
    return graph, tx, tw, ty


def _has_router_decode(device):
    from cudnn.gemm.batch_invariant._schedule import _hardware

    part, _, _, capacity = _hardware(device.index)
    return part.family == "sm_103" and capacity[1] >= 128


def _operands(fmt):
    m, n, k = (2, 1024, 2048) if fmt == "bf16" else ({"tf32": 48, "resident": 8, "tmem": 128}[fmt], 512, 8704)
    weight_dtype = torch.bfloat16 if fmt == "bf16" else torch.float32
    rng = torch.Generator(device="cuda").manual_seed(1210)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=rng)
    w = (torch.randn((n, k), device="cuda", dtype=weight_dtype, generator=rng) * k**-0.5).T
    return x, w


@pytest.mark.parametrize(
    "fmt,captured",
    [("bf16", False), ("bf16", True), ("tf32", False), ("tf32", True), ("resident", True), ("tmem", True)],
    ids=["eager", "captured-cross-stream", "tf32-split-eager", "tf32-split-captured-cross-stream", "tf32-resident", "tf32-tmem"],
)
def test_early_writer_and_big_dependent(gemm_device, cudnn_handle, fmt, captured):
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    if fmt in ("resident", "tmem") and not _has_router_decode(gemm_device):
        pytest.skip("TF32 router placement requires SM103 with at least 128 single-block clusters")
    x, w = _operands(fmt)
    x_live = torch.empty_like(x)
    graph, tx, tw, ty = _graph(x, w, fmt)
    m, n = x.shape[0], w.shape[1]
    out_bytes = m * n * w.element_size()
    # The output lives inside a buffer whose dependent copy has far more 256-thread blocks than the device holds.
    big = torch.zeros(max(out_bytes, torch.cuda.get_device_properties(gemm_device).multi_processor_count * 64 * 256), dtype=torch.uint8, device=gemm_device)
    out = big[:out_bytes].view(w.dtype).view(m, n)
    workspace = torch.zeros(max(1, graph.get_workspace_size()), device=gemm_device, dtype=torch.uint8)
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
            workspace.fill_(0xFF)  # stale cast or partial reads must not see the reference launch's bytes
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
        assert torch.isfinite(out).all()
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(seen[:out_bytes], big[:out_bytes])
    finally:
        torch.cuda.synchronize()
        capture.reset()
        cudnn.set_stream(cudnn_handle, previous)


_PROBE = """
import sys
import torch
import cudnn
from test_matmul_pdl import _graph, _operands

handle = cudnn.create_handle()
x, w = _operands(sys.argv[1])
graph, tx, tw, ty = _graph(x, w, sys.argv[1])
out = torch.empty((x.shape[0], w.shape[1]), device="cuda", dtype=w.dtype)
ws = torch.empty(max(1, graph.get_workspace_size()), device="cuda", dtype=torch.uint8)
torch.cuda.synchronize()
graph.execute({tx: x, tw: w, ty: out}, ws, handle=handle)
torch.cuda.synchronize()
"""


def _assert_early_fold_release(dump):
    folds = {name: lines for text in dump.ptx.values() for name, lines in _bodies(text) if dump.launches.get(name) and "_fold_" in name}
    assert len(folds) == 1, dump.launches
    name, lines = next(iter(folds.items()))
    wait = next((i for i, line in enumerate(lines) if "griddepcontrol.wait" in line), -1)
    release = next((i for i, line in enumerate(lines) if "griddepcontrol.launch_dependents" in line), -1)
    # The unscaled TF32 fold reads only the workspace partials.
    load = next((i for i, line in enumerate(lines) if "ld." in line and _GLOBAL.search(line)), -1)
    assert 0 <= wait < release < load, f"{name}: expected wait < launch_dependents < first partial load, got {wait}, {release}, {load}"


def test_ptx_waits_before_global_access_and_never_spins_after_release(gemm_device, tmp_path):
    from cudnn.frost.pdl import graph_pdl_default

    here = pathlib.Path(__file__).resolve().parent
    enabled = graph_pdl_default()
    # The DSL reuses the same PTX dump name for both plans.
    cases = [("bf16", 1), ("tf32", 3)]
    if _has_router_decode(gemm_device):
        cases.extend([("resident", 2), ("tmem", 2)])
    for fmt, count in cases:
        work = tmp_path / fmt
        work.mkdir()
        dump = dump_ptx(work, _PROBE, fmt, paths=[here, here.parent.parent])
        # Exclude the DSL occupancy probe. The TF32 cast, GEMM and fold all follow the PDL setting.
        launches = [flag for name, flag in dump.launches.items() if name.startswith("cudnn_")]
        assert launches == [enabled] * count, dump.launches
        if enabled:
            findings = pdl_lint(dump)
            assert not findings, "\n".join(findings)
            if fmt != "bf16":
                _assert_early_fold_release(dump)
