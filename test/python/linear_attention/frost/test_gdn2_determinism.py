# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from linear_attention.determinism import LinearAttentionDeterminism, sequences
from linear_attention.test_la import LEAF_NAMES


class TestGDN2(LinearAttentionDeterminism):
    variant = "gdn2"

    @pytest.mark.L0
    def test_prepared_reverse_summary_rejects_live_changes(self):
        from cudnn.frost.device import current_device, multiprocessor_count
        from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
        from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS
        from cudnn.linear_attention.frost.kernel import gdn2_bprop_summary_f16, gdn2_uncut_backward_f16 as summary
        from cudnn.linear_attention.frost.kernel.gdn2_certified_reverse_f16 import CertifiedReverseWorkspace

        device = current_device()
        sms = multiprocessor_count(device)
        if torch.cuda.get_device_capability(device) != (10, 0) or sms < 144:
            pytest.skip("the certified reverse summary requires one 144-item wave on SM100")

        tokens, heads, width = 4096, 16, 128
        (sample,) = sequences("gdn2", (tokens,), heads=heads, key_dim=width, value_dim=width)
        opts = {"device": sample["q"].device}
        carrier_shape = (1, heads, width, width)
        offsets = torch.tensor([0, tokens], dtype=torch.int32, **opts)
        outputs = [torch.empty(carrier_shape, dtype=torch.float32, **opts) for _ in range(2)]
        scheduler = torch.empty(2, dtype=torch.int32, **opts)
        buffers = dict(
            q=sample["q"], k=sample["k"], do=sample["do"], gate=sample["g"], beta=sample["beta"],
            a_log=None, dt_bias=None, cu_seqlens=offsets, dstate0=outputs[0], dstate_in=None,
            work_items=torch.empty((heads, WORK_ITEM_FIELDS), dtype=torch.int32, **opts),
            work_count=torch.empty(1, dtype=torch.int32, **opts), scheduler=scheduler, scheduler_all=scheduler,
            workspace=torch.empty(tensormap_workspace_bytes(gdn2_bprop_summary_f16, 1) // 8, dtype=torch.int64, **opts),
            dstate_scratch=torch.empty(carrier_shape, dtype=torch.float32, **opts), transition=None,
            transition_m=None, scheduler_transition=None, transition_words=None,
        )
        scratch = torch.empty(CertifiedReverseWorkspace("int32").size, dtype=torch.uint8, **opts)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        options = dict(
            scale=width**-0.5, num_sm=sms, b_t=16, log_gate=True, safe_gate=True, gate_lower_bound=-5.0,
            use_qk_l2norm=True, use_beta_sigmoid=True, allow_neg_eigval=False, beta_guard=False, transition_rows=1,
            device=device, stream=stream.cuda_stream,
        )
        with torch.cuda.stream(stream):
            reference = summary.build_uncut_summary_backward(**buffers, **options)
            candidate = dict(buffers, dstate0=outputs[1])
            prepared = summary.prepare_dense_uncut_summary_backward(scratch, candidate, reference, **options)
            assert prepared is not None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                prepared.run(scratch, candidate, stream=stream.cuda_stream)
            try:
                for raw_gate, begin, nonfinite in ((-2.0, 0, False), (-12.0, 0, False), (-2.0, 64, False), (-2.0, 0, True)):
                    buffers["gate"].fill_(raw_gate)
                    offsets[0] = begin
                    if nonfinite:
                        buffers["do"][-1, 0, 0] = float("inf")
                    summary.run_uncut_summary_backward(reference, **buffers, scale=options["scale"], stream=stream.cuda_stream)
                    for _ in range(2):
                        outputs[1].fill_(2.0)
                        graph.replay()
                        assert torch.equal(outputs[0].view(torch.int32), outputs[1].view(torch.int32)), (raw_gate, begin, nonfinite)
            finally:
                stream.synchronize()
                graph.reset()

    @pytest.mark.L0
    def test_dense_recompute_certificate_with_changed_gates(self):
        from cudnn.frost.device import current_device, multiprocessor_count
        from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
        from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS
        from cudnn.linear_attention.frost.kernel import gdn2_recompute_f16, gdn2_uncut_forward_f16 as summary
        from cudnn.linear_attention.frost.kernel.gdn2_certified_recompute_f16 import CertifiedRecomputeWorkspace

        device = current_device()
        sms = multiprocessor_count(device)
        if torch.cuda.get_device_capability(device) != (10, 0) or sms < 144:
            pytest.skip("the dense certified launch requires one 144-item wave on SM100")

        tokens, heads, width = 4096, 16, 128
        (sample,) = sequences("gdn2", (tokens,), heads=heads, key_dim=width, value_dim=width)
        opts = {"device": sample["k"].device}
        offsets = torch.tensor([0, tokens], dtype=torch.int32, **opts)
        explicit_offsets = torch.tensor([17, 81], dtype=torch.int32, **opts)
        states = [torch.empty((1, heads, width, width), dtype=torch.float32, **opts) for _ in range(2)]
        buffers = dict(
            k=sample["k"], v=sample["v"], gate=sample["g"], beta=sample["beta"], w=sample["w"],
            a_log=None, dt_bias=None, cu_seqlens=offsets, state_in=None, state_out=states[0], transition=None,
            work_items=torch.empty((heads, WORK_ITEM_FIELDS), dtype=torch.int32, **opts),
            work_count=torch.empty(1, dtype=torch.int32, **opts), scheduler=torch.empty(2, dtype=torch.int32, **opts),
            workspace=torch.empty(tensormap_workspace_bytes(gdn2_recompute_f16, 1) // 8, dtype=torch.int64, **opts),
        )
        buffers["scheduler_all"] = buffers["scheduler"]
        scratch = torch.empty(CertifiedRecomputeWorkspace("int32").size, dtype=torch.uint8, **opts)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        options = dict(
            num_sm=sms, b_t=16, log_gate=True, safe_gate=True, gate_lower_bound=-5.0, use_qk_l2norm=True,
            use_beta_sigmoid=True, allow_neg_eigval=False, beta_guard=False, device=device, stream=stream.cuda_stream,
        )
        with torch.cuda.stream(stream):
            reference = summary.build_uncut_summary(**buffers, **options)
            candidate = dict(buffers, state_out=states[1])
            prepared = summary.prepare_dense_uncut_summary(scratch, candidate, reference, **options)
            assert prepared is not None
            dense_graph = torch.cuda.CUDAGraph()
            explicit_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(dense_graph, stream=stream):
                prepared.run(scratch, candidate, stream=stream.cuda_stream)
            with torch.cuda.graph(explicit_graph, stream=stream):
                prepared.run(scratch, dict(candidate, cu_seqlens=explicit_offsets), stream=stream.cuda_stream)
            try:
                for label, raw_gate in (("strong", -2.0), ("weak", -12.0), ("restored", -2.0)):
                    buffers["gate"].fill_(raw_gate)
                    for name, selected, graph in (("dense", offsets, dense_graph), ("explicit", explicit_offsets, explicit_graph)):
                        states[1].fill_(2.0)
                        summary.run_uncut_summary(reference, **dict(buffers, cu_seqlens=selected), stream=stream.cuda_stream)
                        graph.replay()
                        expected = snapshot({"state": states[0]})
                        assert_bitwise({"state": states[1]}, expected, f"{label} {name}")
                        graph.replay()
                        assert_bitwise({"state": states[1]}, expected, f"{label} {name} replay")
            finally:
                stream.synchronize()
                dense_graph.reset()
                explicit_graph.reset()

    @pytest.mark.L0
    @pytest.mark.parametrize(("length", "heads"), ((2048, 16), (2048, 17), (8192, 16)), ids=("bf16_2048_h16", "bf16_2048_h17", "bf16_8192_h16"))
    def test_one_wave_piece_chain_replays_with_changed_inputs(self, length, heads, monkeypatch):
        from cudnn.linear_attention.frost.kernel import gdn2_chain_forward_f16 as chain, gdn2_chain_prologue_f16 as prologue
        from cudnn.linear_attention.ops.common import execute_graph, make_execution_resources, select_plan, torch_dtype_to_cudnn
        from cudnn.linear_attention.ops.gdn2 import build_fprop_graph

        if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count < 144:
            pytest.skip("these prefill shapes need a 144-item wave to select the piece chain")
        width, chunk = 128, 16
        (sample,) = sequences(self.variant, (length,), heads=heads, key_dim=width, value_dim=width)
        inputs = {name: sample[name] for name in LEAF_NAMES[self.variant]}
        gate = inputs["g"]
        gate.fill_(-2.0)
        cu = torch.tensor((0, length), dtype=torch.int32, device=gate.device)
        inputs["cu"] = cu
        io_dtype = torch_dtype_to_cudnn(inputs["q"].dtype)

        def build_forward():
            graph, ports = build_fprop_graph(
                total=length,
                N=1,
                H=heads,
                HK=heads,
                HV=heads,
                K=width,
                V=width,
                io_dtype=io_dtype,
                g_dtype=torch_dtype_to_cudnn(gate.dtype),
                gate_dtype=io_dtype,
                state_dtype=None,
                cu_dtype=torch_dtype_to_cudnn(cu.dtype),
                scale=width**-0.5,
                output_final_state=False,
                use_qk_l2norm=True,
                batch_invariant=False,
                safe_gate=True,
                gate_lower_bound=-5.0,
                checkpoint=0,
                checkpoint_dtype=None,
                use_beta_sigmoid=True,
            )
            select_plan(graph, "gdn2_frost")
            output = torch.empty_like(inputs["v"])
            bindings = {ports[name]: tensor for name, tensor in inputs.items()}
            bindings[ports["O"]] = output
            workspace, handle = make_execution_resources(graph, gate.device)

            def launch():
                execute_graph(graph, bindings, workspace, handle)

            assert graph._compiled_plans[graph._plan_index].compiled.chain
            return launch, output

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        specializations = []
        compile_cached = chain.compile_cached

        def record_compile(host, *args, **kwargs):
            if host is chain.chain_forward_host:
                specializations.append(kwargs["single_wave"])
            return compile_cached(host, *args, **kwargs)

        with torch.cuda.stream(stream), monkeypatch.context() as patch:
            patch.setattr(chain, "chain_forward_cache", {})
            patch.setattr(chain, "compile_cached", record_compile)
            forward, captured = build_forward()
            forward()
            # Keep the same plan selection and compile the generic piece table.
            stock, stock_output = build_forward()
            patch.setattr(prologue, "SINGLE_WAVE_THREADS", 0)
            stock()
            unchanged = snapshot({name: tensor for name, tensor in inputs.items() if name not in ("g", "cu")})
        assert specializations == [True, False]
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        variants = (
            ("strong", 0, length),
            ("weak", 0, length),
            ("mixed", 0, length),
            ("unsampled", 0, length),
            ("short", 0, length - chunk),
            ("shifted", chunk, length - chunk),
            ("one-token", 5, 6),
            ("chunk-and-tail", 5, 5 + chunk + 1),
            ("empty", chunk, chunk),
            ("restored", 0, length),
        )
        try:
            with torch.cuda.graph(graph, stream=stream):
                forward()
            first = None
            for draw, start, end in variants:
                with torch.cuda.stream(stream):
                    cu.copy_(torch.tensor((start, end), dtype=cu.dtype, device=cu.device))
                    gate.fill_(-2.0)
                    if draw in ("weak", "unsampled"):
                        gate.fill_(-8.0)
                    if draw == "mixed":
                        gate[:, ::2].fill_(-8.0)
                    if draw == "unsampled":
                        gate[:: length // 8, :, :4].zero_()
                    live_inputs = snapshot({"g": gate, "cu": cu})
                    captured.fill_(2.0)
                    stock_output.fill_(2.0)
                    graph.replay()
                    stock()
                stream.synchronize()
                assert_bitwise(snapshot({"out": captured}), {"out": stock_output}, draw)
                assert bool((captured[:start] == 2.0).all() & (captured[end:] == 2.0).all()), draw
                assert_bitwise({"g": gate, "cu": cu}, live_inputs, draw)
                if draw == "strong":
                    first = snapshot({"out": captured})
                if draw == "restored":
                    assert_bitwise({"out": captured}, first, draw)
            assert_bitwise({name: inputs[name] for name in unchanged}, unchanged, "inputs changed")
        finally:
            stream.synchronize()
            graph.reset()
