# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from linear_attention.determinism import LinearAttentionDeterminism, sequences
from linear_attention.test_la import FWD_TOL, LEAF_NAMES, assert_rms_close


class TestGDN2(LinearAttentionDeterminism):
    variant = "gdn2"

    @pytest.mark.L0
    @pytest.mark.parametrize("length", (2048, 8192), ids=("bf16_2048", "bf16_8192"))
    def test_exact_overlap_replays_with_changed_inputs(self, length, monkeypatch):
        from cudnn.linear_attention.frost.kernel import gdn2_overlap_guard as guard
        from cudnn.linear_attention.ops.common import execute_graph, make_execution_resources, select_plan, torch_dtype_to_cudnn
        from cudnn.linear_attention.ops.gdn2 import build_fprop_graph

        if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count < guard.OVERLAP_ROWS:
            pytest.skip("the overlap schedule requires one SM per work item")
        heads, width = guard.HEADS, guard.STATE_WIDTH
        (sample,) = sequences(self.variant, (length,), heads=heads, key_dim=width, value_dim=width)
        inputs = {name: sample[name] for name in LEAF_NAMES[self.variant]}
        gate = inputs["g"]
        gate.fill_(-2.0)
        cu = torch.tensor((0, length), dtype=torch.int32, device=gate.device)
        inputs["cu"] = cu
        io_dtype = torch_dtype_to_cudnn(inputs["q"].dtype)

        def build_forward(*, batch_invariant=False):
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
                batch_invariant=batch_invariant,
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

            plan = graph._compiled_plans[graph._plan_index].compiled
            return launch, output, workspace, plan

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward, captured, workspace, plan = build_forward()
            assert plan.overlap_tokens == length
            # Build a stock plan with the same graph attributes and tensor bindings.
            with monkeypatch.context() as patch:
                patch.setattr(guard, "OVERLAP_ROWS", plan.num_sm + 1)
                stock, stock_output, _, stock_plan = build_forward()
            assert stock_plan.chain and stock_plan.overlap_tokens == 0
            full_history, history_output, _, _ = build_forward(batch_invariant=True)

            counters = {
                name: workspace[offset : offset + 4].view(torch.int32)
                for name, offset, _, _ in plan.workspace_regions
                if name in ("overlap_work_count", "overlap_retry", "main_count")
            }
            unchanged = snapshot({name: tensor for name, tensor in inputs.items() if name not in ("g", "cu")})
            forward()
            stock()
            full_history()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        variants = (
            ("strong", 0, length, guard.OVERLAP_ROWS, 0),
            ("weak", 0, length, 0, 1),
            ("mixed", 0, length, 0, 1),
            ("unsampled", 0, length, guard.OVERLAP_ROWS, 1),
            ("short", 0, length - guard.BT, 0, 1),
            ("shifted", guard.BT, length - guard.BT, 0, 1),
            ("restored", 0, length, guard.OVERLAP_ROWS, 0),
        )
        try:
            with torch.cuda.graph(graph, stream=stream):
                forward()
            first = None
            for draw, start, end, overlap_count, retry in variants:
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
                    for word in counters.values():
                        word.fill_(-1)
                    graph.replay()
                    stock()
                    if not retry:
                        full_history()
                stream.synchronize()
                assert counters["overlap_work_count"].item() == overlap_count, draw
                assert counters["overlap_retry"].item() == retry, draw
                main_count = counters["main_count"].item()
                if retry:
                    assert main_count > 0, draw
                    assert_bitwise({"out": captured[start:end]}, {"out": stock_output[start:end]}, draw)
                else:
                    assert main_count == 0, draw
                    assert_bitwise({"out": captured[start:end]}, {"out": history_output[start:end]}, draw)
                    assert_rms_close(draw, captured[start:end], stock_output[start:end], FWD_TOL[captured.dtype])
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
