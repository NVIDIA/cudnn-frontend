# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An A-only bias graph keeps its FROST plans, behind every backend block unless FROST is opted in.

Every A set splits KV or packs GQA, which the bias arm declines; the FALLBACK sets are reused instead.
Host-only: real graph declarations, no CUDA allocation.
"""

import cudnn
import pytest

from cudnn.engines.base import PlanConfig
from cudnn.engines.heuristics import BACKEND, LAST_RESORT, _assemble
from cudnn.engines.manifest import MANIFEST
from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa.fwd import heuristics

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_CASES = {
    "sm100-d64": dict(cc=(10, 0), sm=148, d=64, sq=128, sk=256, bias_heads=4, bias_fp32=False),
    "sm103-d64": dict(cc=(10, 3), sm=152, d=64, sq=128, sk=256, bias_heads=4, bias_fp32=False),
    "sm120-d128": dict(cc=(12, 0), sm=188, d=128, sq=67, sk=139, bias_heads=1, bias_fp32=True),
}


def _facts(monkeypatch, dtype, cc, sm, d, sq, sk, bias_heads, bias_fp32):
    monkeypatch.setattr(ga, "_device_cc", lambda: cc)
    monkeypatch.setattr(ga, "_device_sm_count", lambda: sm)
    graph = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def tensor(name, heads, seq):
        return graph.tensor(name=name, dim=[2, heads, seq, d], stride=[seq * heads * d, d, heads * d, 1], data_type=dtype)

    pitch = (sk + 7) // 8 * 8
    bias = graph.tensor(
        name="bias",
        dim=[1, bias_heads, sq, sk],
        stride=[bias_heads * sq * pitch, sq * pitch, pitch, 1],
        data_type=cudnn.data_type.FLOAT if bias_fp32 else dtype,
    )
    o, stats = graph.sdpa(q=tensor("q", 4, sq), k=tensor("k", 2, sk), v=tensor("v", 2, sk), bias=bias, generate_stats=True, attn_scale=d**-0.5)
    o.set_output(True).set_data_type(dtype).set_dim([2, 4, sq, d]).set_stride([sq * 4 * d, d, 4 * d, 1])
    stats.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([2, 4, sq, 1]).set_stride([4 * sq, sq, 1, 1])
    facts = ga.analyze(graph)
    assert facts is not None and facts.invalid is None
    return facts


def _ids(plans):
    return [p.engine_id for p in plans]


@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("opt_in", [False, True], ids=["default", "opt-in"])
@pytest.mark.parametrize("case", list(_CASES))
def test_a_only_bias_graph_keeps_frost_plans_behind_the_backend(monkeypatch, dtype, opt_in, case):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1" if opt_in else "0")
    offered = next(family for family in MANIFEST if family.name == "frost_sdpa_fwd").offered_ids()
    facts = _facts(monkeypatch, dtype, **_CASES[case])

    plans = heuristics.recommend("A", facts, offered)
    assert plans and plans == heuristics.recommend("FALLBACK", facts, offered)
    proposal = heuristics.propose("A", facts, offered)
    assert proposal == (plans + [BACKEND] if opt_in else [BACKEND, LAST_RESORT] + plans)

    # A backend plan only FALLBACK mode finds: by default the recovered plans trail it too.
    backend = PlanConfig(8, mode=cudnn.heur_mode.FALLBACK)
    ranked = _assemble([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK], lambda kind: proposal if kind == "A" else [], [backend])
    assert _ids(ranked) == (_ids(plans) + [8] if opt_in else [8] + _ids(plans))
    assert _ids(_assemble([cudnn.heur_mode.A], lambda kind: proposal, [])) == _ids(plans)
