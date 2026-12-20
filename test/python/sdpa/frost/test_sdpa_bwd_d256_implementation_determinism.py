# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded repeatability and batch isolation for the fixed D256 and D192 backward bodies and the D64 / D128 deterministic pair.

Engines 20607 and 20638 are also covered on head pairs they serve through the 256/256 geometry and with a dense additive bias.
Packed THD pairs of that envelope have no case here.
"""

import pytest

from frost_test_utils import requires_bwd_engine_row, requires_dsl, requires_pre_rubin_blackwell, requires_rubin

pytestmark = [pytest.mark.L0, requires_dsl]
_PAIR = 20629  # sdpa_bwd_sm100_d128_pair: serves only a deterministic request on grouped heads
_DETERMINISTIC_RECORDS = (_PAIR, 20632, 20633)  # run with use_deterministic_algorithm, the guarantee they claim
requires_pair_row = requires_bwd_engine_row("sdpa_bwd_sm100_d128_pair")


def _check_fixed_record(dtype_name, hkv, record_id, d, dv, *, golden, bias=None):
    """Replays, batch reordering and duplication, neighbor isolation and the golden of one fixed backward record.

    ``bias`` is None, ``"cell"`` (one value per cell in the IO dtype) or ``"key-fp32"`` (one FP32 value per key row, the
    query axis declared with stride 0). A third of its entries are ``-inf``; key 0 stays live in every row."""
    import torch

    import cudnn
    import test_sdpa_bwd_dsl_sm107 as helper
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

    dtype = getattr(torch, dtype_name)
    h, sq, skv = 4, 257, 257
    generator = torch.Generator(device="cpu").manual_seed(34608)
    inputs = {}
    for name, length, heads, width in (("q", sq, h, d), ("k", skv, hkv, d), ("v", skv, hkv, dv), ("do", sq, h, dv)):
        inputs[name] = (torch.randn(3, length, heads, width, generator=generator) * 0.5).to(device="cuda", dtype=dtype).permute(0, 2, 1, 3)
    bias_values = None
    if bias is not None:
        rows = sq if bias == "cell" else 1
        values = torch.randn(3, 1, rows, skv, generator=generator) * 2
        dead = torch.rand(3, 1, rows, skv, generator=generator) < 0.33
        dead[..., 0] = False
        bias_values = values.masked_fill(dead, float("-inf")).to(device="cuda", dtype=dtype if bias == "cell" else torch.float32)
    keep = helper._causal_keep(sq, skv)
    o, stats, _, *expected = helper._reference64(*(inputs[name] for name in ("q", "k", "v", "do")), keep, h // hkv, bias=bias_values)
    inputs["o"] = helper._bshd_empty(3, sq, h, dv, dt=dtype)
    inputs["o"].copy_(o)
    inputs["stats"] = stats.float().unsqueeze(-1).contiguous()
    compiled = {}

    def run(indices, *, change_neighbors=False):
        b = len(indices)
        selected = {}
        for name, value in inputs.items():
            shape = (b, *value.shape[1:])
            dest = (
                torch.empty(shape, device="cuda", dtype=value.dtype)
                if name == "stats"
                else helper._bshd_empty(b, value.shape[2], value.shape[1], value.shape[3], dt=value.dtype)
            )
            dest.copy_(value[list(indices)])
            selected[name] = dest
        if bias_values is not None:
            # Each sequence keeps its own bias rows; the per-key form broadcasts over the query axis.
            selected["bias"] = bias_values[list(indices)].clone().expand(b, 1, sq, skv)
        if change_neighbors:
            # The target sequence is the first one; modify only its neighbor's upstream gradient.
            selected["do"][1:].mul_(1.5)
        before = snapshot(selected, allowed_inf={"bias": float("-inf")})
        for dst, src in (("dq", "q"), ("dk", "k"), ("dv", "v")):
            selected[dst] = torch.empty_like(selected[src]).fill_(float("nan"))
        if b not in compiled:
            declared = {}
            if bias_values is not None:
                bias_dtype = cudnn.data_type.FLOAT if selected["bias"].dtype == torch.float32 else None
                declared["bias"] = (tuple(selected["bias"].shape), tuple(selected["bias"].stride()), bias_dtype)
            graph, refs, outputs = helper._half_bwd_graph(
                b=b,
                hq=h,
                hkv=hkv,
                sq=sq,
                skv=skv,
                d=d,
                d_v=dv,
                dt=dtype,
                use_causal_mask=True,
                use_deterministic_algorithm=record_id in _DETERMINISTIC_RECORDS,
                **declared,
            )
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plan(record_id, {})
            graph.select_plan(0)
            graph.check_support()
            graph.build_plans()
            refs.update(zip(("dq", "dk", "dv"), outputs))
            compiled[b] = graph, refs
        graph, refs = compiled[b]
        workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8).fill_(0xBD)
        graph.execute({refs[name]: value for name, value in selected.items()}, workspace)
        assert_bitwise({name: selected[name] for name in before}, before, "input mutation")
        actual = snapshot({name: selected[name] for name in ("dq", "dk", "dv")})
        reference = tuple(value[list(indices)].clone() for value in expected)
        if change_neighbors:
            for value in reference:
                value[1:].mul_(1.5)
        for name, want in zip(("dq", "dk", "dv"), reference):
            helper._check(name, selected[name], want, dtype)
        return actual

    alone = assert_replays(lambda: run([0]))
    for indices in ([0, 1, 2], [2, 0, 1], [0, 0, 2]):
        actual = run(indices)
        for position, source in enumerate(indices):
            if source == 0:
                assert_bitwise({name: value[position : position + 1] for name, value in actual.items()}, alone, f"batch {indices} position {position}")
    changed = run([0, 1, 2], change_neighbors=True)
    assert_bitwise({name: value[:1] for name, value in changed.items()}, alone, "neighbor isolation")
    golden_inputs = {name: value[:1] for name, value in inputs.items()}
    if bias_values is not None:
        golden_inputs["bias"] = bias_values[:1]
    assert_golden(golden, golden_inputs, alone)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"], ids=["fp16", "bf16"])
@pytest.mark.parametrize("hkv", [2, 4], ids=["gqa", "mha"])
@pytest.mark.parametrize(
    "record_id,d,dv",
    [
        pytest.param(20607, 256, 256, marks=requires_pre_rubin_blackwell, id="sm100-d256"),
        pytest.param(20607, 192, 128, marks=requires_pre_rubin_blackwell, id="sm100-d192"),
        pytest.param(20632, 256, 256, marks=requires_rubin, id="sm107-native"),
        pytest.param(20633, 256, 256, marks=requires_rubin, id="sm107-two-by-two"),
        pytest.param(20610, 192, 128, marks=requires_rubin, id="sm107-d192"),
        pytest.param(_PAIR, 128, 128, marks=requires_pair_row, id="pair-d128"),
        pytest.param(_PAIR, 64, 64, marks=requires_pair_row, id="pair-d64"),
    ],
)
def test_fixed_record_replay_batch_and_golden(dtype_name, hkv, record_id, d, dv):
    _check_fixed_record(dtype_name, hkv, record_id, d, dv, golden=f"sdpa_bwd_fixed_{record_id}_d{d}v{dv}_{dtype_name}_hkv{hkv}")


@requires_pre_rubin_blackwell
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "d,dv,hkv,bias",
    [
        pytest.param(96, 96, 2, None, id="d96-envelope-gqa"),
        pytest.param(200, 192, 4, None, id="d200v192-envelope-mha"),
        pytest.param(64, 128, 4, None, id="d64v128-envelope-mha"),
        pytest.param(256, 256, 2, "cell", id="d256-cell-bias-gqa"),
        pytest.param(160, 160, 4, "key-fp32", id="d160-envelope-key-bias-fp32-mha"),
    ],
)
def test_sm100_d256_envelope_and_bias_replay_batch_and_golden(dtype_name, d, dv, hkv, bias):
    """Engine 20607 below its native pairs (the 256/256 geometry serves them) and with a dense additive bias."""
    form = "nobias" if bias is None else bias.replace("-", "_")
    _check_fixed_record(dtype_name, hkv, 20607, d, dv, golden=f"sdpa_bwd_fixed_20607_d{d}v{dv}_{dtype_name}_hkv{hkv}_{form}", bias=bias)


@requires_rubin
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "d,dv,hkv,bias",
    [
        pytest.param(96, 96, 2, None, id="d96-gqa"),
        pytest.param(64, 128, 4, None, id="d64v128-mha"),
        pytest.param(128, 128, 2, "cell", id="d128-cell-bias-gqa"),
        pytest.param(160, 160, 4, "key-fp32", id="d160-key-bias-fp32-mha"),
    ],
)
def test_sm107_d256_envelope_and_bias_replay_batch_and_golden(dtype_name, d, dv, hkv, bias):
    """Engine 20638: the cc 10.7 head pairs below 256/256, served on that geometry, with and without a dense additive bias."""
    form = "nobias" if bias is None else bias.replace("-", "_")
    _check_fixed_record(dtype_name, hkv, 20638, d, dv, golden=f"sdpa_bwd_fixed_20638_d{d}v{dv}_{dtype_name}_hkv{hkv}_{form}", bias=bias)
