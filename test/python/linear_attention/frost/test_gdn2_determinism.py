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
