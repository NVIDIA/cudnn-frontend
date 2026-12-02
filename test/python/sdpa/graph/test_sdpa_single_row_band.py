# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A bottom-right band with no left bound masks nothing when Q holds one row per sequence, so the backend graph leaves
it out (SDPANodeBase::band_masks_nothing, GitHub #3024). Every other band at the boundary keeps its mask."""

import math

import cudnn
import pytest
import torch

from sdpa.fp16 import exec_sdpa
from sdpa.random_config import ExecConfig

BR = cudnn.diagonal_alignment.BOTTOM_RIGHT
TL = cudnn.diagonal_alignment.TOP_LEFT

# id: (s_q, layout, diag_align, left_bound, right_bound). The first four drop the band, the rest keep it.
CASES = {
    "q1_dense_br": (1, "dense", BR, None, 0),
    "q1_padded_br": (1, "padded", BR, None, 0),
    "q1_thd_br": (1, "thd", BR, None, 0),
    "q1_paged_br": (1, "paged", BR, None, 0),
    "q1_dense_tl_kept": (1, "dense", TL, None, 0),
    "q1_paged_br_window_kept": (1, "paged", BR, 64, 0),
    "q2_padded_br_kept": (2, "padded", BR, None, 0),
}


def _config(s_q, layout, diag_align, left_bound, right_bound):
    batches, s_kv = 3, 384
    padded = layout in ("padded", "thd", "paged")
    cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=1234,
        rng_geom_seed=5678,
        is_alibi=False,
        is_infer=True,
        is_paged=layout == "paged",
        is_bias=False,
        is_block_mask=False,
        is_padding=padded,
        is_cu_seq_len=False,
        is_ragged=layout == "thd",
        is_dropout=False,
        is_determin=False,
        batches=batches,
        d_qk=128,
        d_v=128,
        s_q=s_q,
        s_kv=s_kv,
        h_q=8,
        h_k=2,
        h_v=2,
        block_size=16 if layout == "paged" else None,
        diag_align=diag_align,
        left_bound=left_bound,
        right_bound=right_bound,
        seq_len_q=[s_q] * batches if padded else [],
        seq_len_kv=[s_kv, 200, 77] if padded else [],
        implementation=cudnn.attention_implementation.AUTO,
        plan_pin={"engine": "backend"},
    )
    cfg.fill_derived_fields()
    return cfg


@pytest.mark.L0
@pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
def test_single_row_band_matches_reference(case, request, cudnn_handle):
    exec_sdpa(_config(*CASES[case]), request, cudnn_handle)


def _first_backend_plan(handle, causal_bottom_right, implementation):
    b, h_q, h_kv, s_kv, d = 2, 16, 4, 4096, 128
    q = torch.randn(b, h_q, 1, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h_kv, s_kv, d, device="cuda", dtype=torch.bfloat16)
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=handle,
    )
    o, _ = g.sdpa(
        q=g.tensor_like(q),
        k=g.tensor_like(k),
        v=g.tensor_like(k),
        generate_stats=False,
        attn_scale=1 / math.sqrt(d),
        use_causal_mask_bottom_right=causal_bottom_right,
        implementation=implementation,
    )
    o.set_output(True).set_dim([b, h_q, 1, d]).set_stride([h_q * d, d, d, 1])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    return next((g.get_plan_name_at_index(i) for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith("eng")), None)


# Both lowerings, pinned: AUTO resolves to one of them, so it alone would not catch a predicate missing from the other.
@pytest.mark.L0
@pytest.mark.parametrize("implementation", ["COMPOSITE", "UNIFIED"])
def test_single_row_bottom_right_band_reaches_backend_as_unmasked(implementation, cudnn_handle):
    if implementation == "UNIFIED" and cudnn.backend_version() < 91301:
        pytest.skip("unified SDPA implementation requires cudnn 9.13.1 or higher")
    impl = getattr(cudnn.attention_implementation, implementation)
    unmasked = _first_backend_plan(cudnn_handle, False, impl)
    if unmasked is None:
        pytest.skip("no backend plan for single-row decode on this backend / GPU")
    assert _first_backend_plan(cudnn_handle, True, impl) == unmasked
