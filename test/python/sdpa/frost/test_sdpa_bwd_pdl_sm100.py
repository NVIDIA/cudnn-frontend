# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SM100 d192 FROST backward chain (its stage-3 GEMMs launch with PDL) under programmatic dependent launch: dO written by a
predecessor that releases its dependents first (on the chain's stream, or on another stream joined by an event inside a CUDA-graph
capture), and two kernels after the chain -- a PDL copy that waits, sized to take every free SM, and a plain copy -- that must read
the chain's complete dQ / dK / dV.  Plus the PTX lint of every kernel the chain compiles."""

import pathlib

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell, select_engine
from pdl_hazards import dump_ptx, s1_violations, s3_violations, wait_or_exit
from test_sdpa_bwd_dsl_sm107 import _build_graph, _reference64

pytestmark = [pytest.mark.L0, requires_dsl, requires_pre_rubin_blackwell]

ENGINE = "sdpa_bwd_sm100_d256"
B, H, SQ, SK, D, DV = 2, 4, 256, 512, 192, 128
DT = torch.bfloat16


def _chain():
    graph, ports, grad_ports = _build_graph(b=B, hq=H, hkv=H, sq=SQ, skv=SK, d=D, d_v=DV, dt=DT, use_deterministic_algorithm=True)
    select_engine(graph, ENGINE)
    graph.check_support()
    graph.build_plans()
    gen = torch.Generator(device="cpu").manual_seed(1209)

    def draw(s, dim):
        return torch.randn(B, s, H, dim, generator=gen).to(device="cuda", dtype=DT).permute(0, 2, 1, 3)

    q, k, v, do = draw(SQ, D), draw(SK, D), draw(SK, DV), draw(SQ, DV)
    o64, lse64, _, *_ = _reference64(q, k, v, do)
    o = torch.empty(B, SQ, H, DV, device="cuda", dtype=DT).permute(0, 2, 1, 3).copy_(o64)
    inputs = dict(q=q, k=k, v=v, do=do, o=o, stats=lse64.float().unsqueeze(-1).contiguous())
    return graph, ports, grad_ports, inputs


def _grads_in(big):
    """dQ, dK, dV as BSHD-backed views at 256-byte aligned offsets of ``big``; returns the views and the bytes they span."""
    views, offset = [], 0
    for s, dim in ((SQ, D), (SK, D), (SK, DV)):
        n = B * s * H * dim * 2
        views.append(big[offset : offset + n].view(DT).view(B, s, H, dim).permute(0, 2, 1, 3))
        offset = (offset + n + 255) // 256 * 256
    return views, offset


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured-cross-stream"])
def test_early_writer_and_kernels_after_the_chain(captured):
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    graph, ports, grad_ports, inputs = _chain()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    big = torch.zeros(B * H * (SQ * D + SK * D + SK * DV) * 2 + 1024 + sms * 64 * 256, dtype=torch.uint8, device="cuda")
    grads, span = _grads_in(big)
    # The writer copies whole contiguous storages: dO and its source as BSHD memory.
    do_src = inputs["do"].permute(0, 2, 1, 3).contiguous()
    do_store = torch.empty_like(do_src)
    do_live = do_store.permute(0, 2, 1, 3)
    ws = torch.empty(max(1, graph.get_workspace_size()), dtype=torch.uint8, device="cuda")
    pack = {**{ports[name]: value for name, value in inputs.items() if name != "do"}, ports["do"]: do_live, **dict(zip(grad_ports, grads))}
    writer, dependent = EarlyReleaseWriter(torch.device("cuda")), DependentCopy(torch.device("cuda"))
    seen, plain = torch.empty_like(big), torch.empty_like(big)

    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    handle = cudnn.create_handle()
    cudnn.set_stream(handle, main.cuda_stream)
    capture = torch.cuda.CUDAGraph()
    try:
        main.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main):
            do_live.copy_(inputs["do"])
            graph.execute(pack, ws, handle=handle)
            expected = big[:span].clone()
            writer(do_src, do_store)  # compile both copies outside any capture
            dependent(big, seen)

        def run():
            if captured:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    writer(do_src, do_store)
                main.wait_stream(side)
            else:
                writer(do_src, do_store)
            graph.execute(pack, ws, handle=handle)
            dependent(big, seen)
            plain.copy_(big)

        with torch.cuda.stream(main):
            do_store.zero_()
            for grad in grads:
                grad.fill_(float("nan"))
            seen.zero_()
            plain.zero_()
            if captured:
                with torch.cuda.graph(capture, stream=main):
                    run()
                capture.replay()
            else:
                run()
            done = torch.cuda.Event()
            done.record()
        wait_or_exit(done, 120, "early writer -> SM100 d192 backward chain -> big dependent")
        torch.cuda.synchronize()
        assert torch.equal(big[:span], expected), "the chain read dO in front of its writer"
        assert torch.equal(seen[:span], expected), "the PDL copy after the chain read incomplete gradients"
        assert torch.equal(plain[:span], expected), "the plain copy after the chain read incomplete gradients"
    finally:
        torch.cuda.synchronize()
        capture.reset()
        cudnn.destroy_handle(handle)


_PROBE = """
import os
os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "1"
import torch
from test_sdpa_bwd_pdl_sm100 import _chain

graph, ports, grad_ports, inputs = _chain()
grads = [torch.empty_like(inputs[n]) for n in ("q", "k", "v")]
ws = torch.empty(max(1, graph.get_workspace_size()), dtype=torch.uint8, device="cuda")
graph.execute({**{ports[n]: t for n, t in inputs.items()}, **dict(zip(grad_ports, grads))}, ws)
torch.cuda.synchronize()
"""


def test_ptx_waits_before_global_access_and_never_spins_after_release(tmp_path):
    here = pathlib.Path(__file__).resolve().parent
    ptx = dump_ptx(tmp_path, _PROBE, paths=[here, here.parent.parent])
    pdl = {name: text for name, text in ptx.items() if "griddepcontrol.wait" in text}
    assert pdl, f"no PDL kernel among the compiled PTX: {sorted(ptx)}"
    found = {name: (s1_violations(text), s3_violations(text)) for name, text in pdl.items()}
    assert not {name: v for name, v in found.items() if v != ([], [])}, "S1 (access before the wait) / S3 (spin after the release)"
