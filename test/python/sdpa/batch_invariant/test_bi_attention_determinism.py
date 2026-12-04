# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism of the batch-invariant attention functions: replays with fresh outputs under concurrent GPU work, small
committed goldens per operation and class, and a warm stress of the two kernel bodies' refilled K / V stages (Rule 11).

The batch-invariance cases (alone, reordered, duplicated, changed neighbours, another unit split) are in
``test_bi_attention.py``, ``test_bi_attention_lowbit.py`` and ``test_bi_attention_mask.py``; the fixed-launch replays in
``test_bi_attention_graph.py``."""

from pathlib import Path

import pytest
import torch

import cudnn
import warm_stress
from determinism_utils import assert_golden, assert_replays

from attention_problem import E4M3, Problem, assert_close_to_reference, reference, run_decode_last, run_prefill_paged, run_prefill_ragged

pytestmark = pytest.mark.L0

GOLDENS = Path(__file__).with_name("goldens")
_RUNNERS = {"prefill_paged": run_prefill_paged, "prefill_ragged": run_prefill_ragged, "decode_paged": run_decode_last}


def _outputs(res):
    return {"out": res["out"], "lse": res["lse"]}


@pytest.mark.parametrize("op", list(_RUNNERS))
def test_replays_are_bitwise(bi_device, op):
    pr = Problem([7, 1, 130, 2, 33], [2900, 1, 900, 2, 33], seed=211)
    assert_replays(lambda: _outputs(_RUNNERS[op](pr, return_lse=True)), repeats=6)


def _dyadic(pr: Problem) -> Problem:
    """``pr`` with multiples of 1/8 in [-2, 2) as queries, keys and values: exact in bf16 whatever the generator's float
    stream, so a golden records the class's bytes for stable inputs."""
    g = torch.Generator().manual_seed(7)

    def dy(t):
        return (torch.randint(-16, 16, t.shape, generator=g).float() / 8).to(t.dtype).to(t.device)

    out = pr.subset(range(len(pr.q_lens)))
    out.q = dy(pr.q)
    out.k_req = [dy(t) for t in pr.k_req]
    out.v_req = [dy(t) for t in pr.v_req]
    out._build_layouts(torch.Generator().manual_seed(3))
    return out


_GOLDEN_CASES = {
    "bf16_prefill_paged_d128": (dict(), "prefill_paged", {}),
    "bf16_prefill_ragged_d64": (dict(D=64), "prefill_ragged", {}),
    "bf16_decode_paged_d256": (dict(D=256), "decode_paged", {}),
    "bf16_prefill_paged_d128_sinks": (dict(), "prefill_paged", dict(sinks=True)),
}


@pytest.mark.parametrize("case", list(_GOLDEN_CASES))
def test_golden(bi_device, case):
    shape, op, extra = _GOLDEN_CASES[case]
    pr = _dyadic(Problem([3, 1, 40], [700, 9, 40], seed=223, **shape))
    kw = dict(return_lse=True)
    if extra.get("sinks"):
        kw["sinks"] = torch.tensor([0.5, -1.0, 2.0, 0.0, -0.25, 1.5, -2.0, 0.75], device=bi_device)
    res = _RUNNERS[op](pr, **kw)
    ref_out, _ = reference(pr, sinks=kw.get("sinks"))
    rows = pr.last_rows() if op == "decode_paged" else slice(None)
    assert_close_to_reference(res["out"], ref_out[rows], case, pr)
    assert_golden(
        f"batch_invariant_attention_{case}",
        {"q": pr.q, "k": pr.k_rag, "v": pr.v_rag},
        _outputs(res),
        baseline_dir=GOLDENS,
    )


@pytest.mark.parametrize("fmt", [E4M3, "nvfp4"], ids=["e4m3", "nvfp4"])
def test_golden_lowbit(bi_device, fmt):
    pr = Problem([3, 1, 40], [700, 9, 40], kv_dtype=fmt, seed=227)
    res = run_prefill_paged(pr, return_lse=True)
    ref_out, _ = reference(pr)
    assert_close_to_reference(res["out"], ref_out, f"{fmt} golden", pr)
    inputs = {"q": pr.q, "k": pr.k_rag, "v": pr.v_rag}
    if pr.k_sf_pool is not None:
        inputs.update(k_sf=pr.k_sf_rag, v_sf=pr.v_sf_rag)
    name = "nvfp4" if fmt == "nvfp4" else "e4m3"
    assert_golden(f"batch_invariant_attention_{name}_prefill_paged_d128", inputs, _outputs(res), baseline_dir=GOLDENS)


@pytest.mark.parametrize("op", ["prefill_paged", "decode_paged"], ids=["row_body", "decode_body"])
def test_warm_stress(bi_device, op):
    """Long requests refill every CTA's K / V stages many times within one launch; the two bodies' outputs must keep their
    bytes over warm and shared-memory-poisoned launches."""
    if op == "prefill_paged":
        pr = Problem([64] * 4, [4096] * 4, seed=229)
    else:
        pr = Problem([1] * 64, [2048] * 64, seed=229)
    kw = dict(num_qo_heads=pr.Hq, num_kv_heads=pr.Hkv, head_dim=pr.D, page_size=pr.page)
    if op == "prefill_paged":
        plan = cudnn.ops.prefill_paged_plan(pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, **kw)
        q, fwd = pr.q, cudnn.ops.prefill_paged_forward
    else:
        plan = cudnn.ops.decode_paged_plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, **kw)
        q, fwd = pr.q[pr.last_rows()].contiguous(), cudnn.ops.decode_paged_forward
    k, v = pr.cache()
    out = torch.empty_like(q)
    host_plan = plan._delegate._planned.plan
    case = warm_stress.StressCase(
        name=f"batch-invariant attention {op}",
        launch=lambda: fwd(q, k, v, plan, out=out),
        outputs={"out": out},
        thread_blocks=max(1, min(int(host_plan.num_units), torch.cuda.get_device_properties(bi_device).multi_processor_count)),
        refills_per_launch=max(pr.kv_lens) // 128,
        reference=None,
    )
    warm_stress.assert_warm_stress(case, warm=600, poisoned=600)
