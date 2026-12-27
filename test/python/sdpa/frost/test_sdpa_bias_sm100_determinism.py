# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 / SM103 forward O/Stats repeatability and batch isolation with an additive bias and a per-key KV mask on the
bodies that read the bias from global memory: D128 multi-Q (engine 20535), D192/V128 multi-Q (20531) and D256 lookahead
(20519). The backward of a graph with a bias is covered for engine 20607 in
``test_sdpa_bwd_d256_implementation_determinism.py``.

Fixed plans are compared within one GPU/compiler/runtime. No cross-runtime byte identity is claimed. The query tail is
a one-row tile, the key tail an eight-key tile, and query row 0 of every sequence is keyless under a bias. The bias and
the mask stage nothing in shared memory, so these operands add no refilled stage to the bodies.
"""

import pytest
import torch

import test_sdpa_bias_sm107 as _t7
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (100, 103), reason="needs a cc 10.0 / 10.3 device")]

_ROWS = {128: "sdpa_fwd_sm100_d128_multi_q", 192: "sdpa_fwd_sm100_d192_multi_q", 256: "sdpa_fwd_sm100_d256_lookahead"}
_B, _H_Q, _H_KV, _S_Q, _S_KV, _BIAS_PITCH = 3, 4, 2, 129, 264, 272


def _check_determinism(dtype, d, operands, causal, *, golden, bias_dtype=None):
    """Replays, batch reordering and insertion with changed neighbours, captured replay and the golden for the unsplit
    plan of the row that serves head width ``d`` (the value width is 128 under the 192-wide head). ``operands`` names
    what the graph carries: ``bias``, ``kv_mask`` or both; ``bias_dtype`` overrides the bias dtype (the io dtype by default)."""
    import cudnn

    d_v = 128 if d == 192 else d
    scale = d**-0.5
    # CPU seeding preserves inputs independently of the GPU's SM count.
    gen = torch.Generator().manual_seed(4407)
    base = {
        "q": (torch.randn(_B, _S_Q, _H_Q, d, generator=gen) * 0.2).to(dtype).cuda(),
        "k": (torch.randn(_B, _S_KV, _H_KV, d, generator=gen) * 0.2).to(dtype).cuda(),
        "v": (torch.randn(_B, _S_KV, _H_KV, d_v, generator=gen) * 0.2).to(dtype).cuda(),
    }
    if "bias" in operands:
        # A row pitch wider than S_kv, an empty logical row and masked single cells.
        bias = torch.randn(_B, _H_Q, _S_Q, _BIAS_PITCH, generator=gen) * 0.7
        bias.masked_fill_(torch.rand(_B, _H_Q, _S_Q, _BIAS_PITCH, generator=gen) < 0.1, -torch.inf)
        bias[:, :, 0] = -torch.inf
        base["bias"] = bias.to(bias_dtype or dtype).cuda()
    if "kv_mask" in operands:
        keep = torch.rand(_B, 1, 1, _S_KV, generator=gen) >= 0.3
        keep[..., 0] = True
        base["kv_mask"] = keep.cuda()

    def build(order, *, changed_neighbors=False):
        index = torch.tensor(order, dtype=torch.int64, device="cuda")
        tensors = {name: value.index_select(0, index) for name, value in base.items()}
        if changed_neighbors:
            for i, source in enumerate(order):
                if source != 0:
                    for name in ("q", "k", "v"):
                        tensors[name][i].mul_(-0.5)
                    if "bias" in tensors:
                        tensors["bias"][i].mul_(0.5)
                    if "kv_mask" in tensors:
                        tensors["kv_mask"][i, ..., 1:].logical_not_()
        # BSHD storage declared in its logical (B, H, S, D) order, as the row's own tests bind it.
        q, k, v = (tensors[name].transpose(1, 2) for name in ("q", "k", "v"))
        bias = tensors["bias"][..., :_S_KV] if "bias" in tensors else None
        graph, pack, o_ref, o, stats = _t7._build(
            q, k, v, scale=scale, bias=bias, kv_mask=tensors.get("kv_mask"), sdpa_kwargs=dict(use_causal_mask=True) if causal else None
        )
        graph.create_execution_plans([cudnn.heur_mode.A])
        row = _ROWS[d]
        names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
        plan = next((i for i, name in enumerate(names) if (name == row or name.startswith(row + "[")) and graph.plans[i].knobs.split_kv in (None, 1)), None)
        assert plan is not None, f"no unsplit {row} plan in {names}"
        graph.select_plan(plan)
        graph.check_support()
        graph.build_plans()
        pack[o_ref] = o
        workspace = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)

        def run():
            o.fill_(torch.nan)
            stats.fill_(torch.nan)
            graph.execute(pack, workspace)
            return {"o": o, "lse": stats}

        return run, dict(q=q, k=k, v=v, bias=bias, kv_mask=tensors.get("kv_mask"))

    run, bound = build(list(range(_B)))
    original = assert_replays(run, repeats=4)
    # Independent FP64 reference, distinct from the bytewise comparisons.
    reference = _t7._ref(bound["q"], bound["k"], bound["v"], scale=scale, bias=bound["bias"], kv_mask=bound["kv_mask"], causal=causal)
    if "bias" in operands:
        assert reference["empty"][:, :, 0].all() and not reference["empty"][:, :, 64:].all(), "row 0 is keyless; the body rows are live"
    _t7._check(dict(o=original["o"], stats=original["lse"]), reference)
    want = {name: value[:1] for name, value in original.items()}
    for order, changed in [([0], False), ([2, 0, 1], False), ([0, 0, 2, 1], True)]:
        fresh, _ = build(order, changed_neighbors=changed)
        actual = assert_replays(fresh, repeats=3)
        for i, source in enumerate(order):
            if source == 0:
                assert_bitwise({name: value[i : i + 1] for name, value in actual.items()}, want, f"batch {order}, changed={changed}, index={i}")
        captured = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.graph(captured, stream=stream):
                outputs = fresh()
            torch.cuda.current_stream().wait_stream(stream)
            captured.replay()
            assert_bitwise(snapshot(outputs), actual, "captured replay")
        finally:
            captured.reset()

    assert_golden(golden, {name: value for name, value in base.items()}, original)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("d", [128, 192, 256], ids=["d128", "d192v128", "d256"])
def test_sm100_bias_forward_determinism(dtype, d):
    """The bias alone: every softmax lane reads its own row from global memory."""
    from cutlass.base_dsl.version_info import CUDA_VERSION

    _check_determinism(dtype, d, ("bias",), False, golden=f"sdpa_sm100_bias_fwd_{str(dtype).split('.')[-1]}_d{d}_cuda{CUDA_VERSION.major}{CUDA_VERSION.minor}")


@pytest.mark.parametrize("d", [128, 192, 256], ids=["d128", "d192v128", "d256"])
def test_sm100_fp32_bias_forward_determinism(d):
    """An FP32 bias over BF16 Q/K/V: every softmax lane reads its own FP32 row from global memory."""
    from cutlass.base_dsl.version_info import CUDA_VERSION

    _check_determinism(
        torch.bfloat16,
        d,
        ("bias",),
        False,
        golden=f"sdpa_sm100_fp32_bias_fwd_bfloat16_d{d}_cuda{CUDA_VERSION.major}{CUDA_VERSION.minor}",
        bias_dtype=torch.float32,
    )


@pytest.mark.parametrize("operands", [("kv_mask",), ("bias", "kv_mask")], ids=["kv-mask", "bias-kv-mask"])
@pytest.mark.parametrize("d", [128, 192, 256], ids=["d128", "d192v128", "d256"])
def test_sm100_kv_mask_forward_determinism(operands, d):
    """The boolean per-key mask, alone and under a bias, with the causal mask (BF16)."""
    from cutlass.base_dsl.version_info import CUDA_VERSION

    _check_determinism(
        torch.bfloat16,
        d,
        operands,
        True,
        golden=f"sdpa_sm100_{'_'.join(operands)}_fwd_bfloat16_d{d}_causal1_cuda{CUDA_VERSION.major}{CUDA_VERSION.minor}",
    )
