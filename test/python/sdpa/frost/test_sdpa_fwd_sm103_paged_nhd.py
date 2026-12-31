# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 paged THD D128 routing, single-token decode split preservation, and pre-compile workspace limit checks."""

from types import SimpleNamespace

import pytest

import cudnn
from cudnn.engines.heuristics import is_backend_block
from cudnn.engines.manifest import MANIFEST
from cudnn.sdpa.fwd import api_dsl, engines, heuristics, placement
from cudnn.sdpa.fwd.kernels.sm100.d128_f16_multi_q import contract as multi_q
from cudnn.sdpa.fwd.kernels.sm100.d128_f16_single_q import contract as single_q
from cudnn.sdpa.fwd.kernels.sm100.d256_f16_lookahead import contract as lookahead
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = pytest.mark.L0

SPECS = {s.name: s for s in engines.ENGINE_SPECS}
OFFERED = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
NAME_OF = {engine_id: name for name, engine_id in OFFERED.items()}


def _hnd_pool(h_kv: int, page_size: int, d: int = 128):
    return SimpleNamespace(
        get_dim=lambda: (256, h_kv, page_size, d),
        get_stride=lambda: (h_kv * page_size * d, page_size * d, d, 1),
        get_data_type=lambda: cudnn.data_type.BFLOAT16,
    )


def _nhd_pool(h_kv: int, page_size: int, d: int = 128):
    return SimpleNamespace(
        get_dim=lambda: (256, h_kv, page_size, d),
        get_stride=lambda: (page_size * h_kv * d, d, h_kv * d, 1),
        get_data_type=lambda: cudnn.data_type.BFLOAT16,
    )


def _ragged_thd_tensor(total_tokens: int, heads: int, d: int = 128):
    cu_off = SimpleNamespace(
        uid_assigned=True,
        get_uid=lambda: 901,
        get_dim=lambda: (2, 1, 1, 1),
        get_stride=lambda: (1, 1, 1, 1),
        get_data_type=lambda: cudnn.data_type.INT32,
    )
    return (
        SimpleNamespace(
            get_dim=lambda: (1, heads, total_tokens, d),
            get_stride=lambda: (total_tokens * heads * d, d, heads * d, 1),
            get_data_type=lambda: cudnn.data_type.BFLOAT16,
            ragged_offset=cu_off,
            get_ragged_offset_multiplier=lambda: heads * d,
        ),
        cu_off,
    )


def _sm103_paged_thd_facts(*, k_layout: str = "nhd", v_layout: str = "nhd", s_q: int = 16, s_kv: int = 131072, b: int = 1, page_size: int = 16, **over):
    h_q, h_kv, d = over.pop("h_q", 32), over.pop("h_kv", 8), over.pop("d", 128)
    k_pool = _hnd_pool(h_kv, page_size, d) if k_layout == "hnd" else _nhd_pool(h_kv, page_size, d)
    v_pool = _hnd_pool(h_kv, page_size, d) if v_layout == "hnd" else _nhd_pool(h_kv, page_size, d)
    q_t, cu_q = _ragged_thd_tensor(b * s_q, h_q, d)
    o_t, _ = _ragged_thd_tensor(b * s_q, h_q, d)
    max_pages = (s_kv + page_size - 1) // page_size
    tbl = SimpleNamespace(
        get_dim=lambda: (b, 1, max_pages, 1),
        get_stride=lambda: (max_pages, max_pages, 1, 1),
        get_data_type=lambda: cudnn.data_type.INT32,
    )
    seq_kv = SimpleNamespace(
        get_dim=lambda: (b, 1, 1, 1),
        get_stride=lambda: (1, 1, 1, 1),
        get_data_type=lambda: cudnn.data_type.INT32,
    )
    base = dict(
        b=b,
        h_q=h_q,
        h_kv=h_kv,
        s_q=s_q,
        s_kv=s_kv,
        d_qk=d,
        d_v=d,
        dtype=cudnn.data_type.BFLOAT16,
        kv_dtype=cudnn.data_type.BFLOAT16,
        uniform_dtype=True,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=page_size,
        max_total_seq_len_q=b * s_q,
        q_t=q_t,
        k_t=k_pool,
        v_t=v_pool,
        o_t=o_t,
        cu_seq_q_t=cu_q,
        seq_kv_t=seq_kv,
        paged_k_table_t=tbl,
        paged_v_table_t=tbl,
        device_cc=(10, 3),
        device_sm_count=148,
    )
    base.update(over)
    return SdpaGraphFacts(**base)


@pytest.mark.parametrize("k_layout,v_layout", [("nhd", "nhd"), ("hnd", "hnd"), ("nhd", "hnd"), ("hnd", "nhd")])
def test_sm103_paged_thd_nhd_hnd_and_mixed_pool_routing(k_layout, v_layout):
    facts = _sm103_paged_thd_facts(k_layout=k_layout, v_layout=v_layout)
    plans = heuristics.propose("A", facts, OFFERED)
    assert plans and not is_backend_block(plans[0])
    assert NAME_OF[plans[0].engine_id] == single_q.NAME
    assert placement.place(SPECS[single_q.NAME], facts, knobs=plans[0].knobs) == placement.LEAD
    assert (plans[0].knobs.split_kv or 1) >= 2
    assert single_q.mismatch(facts, engines.SdpaFwdKnobs(cga=1, tile_m=128, tile_n=128, pack_gqa=True, split_kv=2)) is None
    # Multi-Q binds K and V pool orders independently, so mixed pools stay on it.
    assert multi_q.mismatch(facts, engines.SdpaFwdKnobs(cga=2, tile_m=128, tile_n=128, pack_gqa=True, split_kv=1)) is None


@pytest.mark.parametrize("batch_stride,page_stride", [(8192, 1), (16384, 1), (16384, 2)])
def test_sm103_paged_thd_distinct_tables(batch_stride, page_stride):
    v_table = SimpleNamespace(
        get_dim=lambda: (1, 1, 8192, 1),
        get_stride=lambda: (batch_stride, 1, page_stride, 1),
        get_data_type=lambda: cudnn.data_type.INT32,
    )
    facts = _sm103_paged_thd_facts(paged_v_table_t=v_table)
    lead = heuristics.propose("A", facts, OFFERED)[0]
    assert NAME_OF[lead.engine_id] == single_q.NAME
    assert single_q.mismatch(facts, lead.knobs) is None
    # Multi-Q and the D256 lookahead bind one (batch, page) table stride pair for both tables.
    d256 = _sm103_paged_thd_facts(d=256, paged_v_table_t=v_table)
    for reason in (
        multi_q.mismatch(facts, engines.SdpaFwdKnobs(cga=2, tile_m=128, tile_n=128, pack_gqa=True, split_kv=1)),
        engines.mismatch(SPECS[lookahead.NAME].capabilities, d256, engines.SdpaFwdKnobs(cga=2, tile_m=128, tile_n=128, pack_gqa=True, split_kv=1)),
    ):
        if (batch_stride, page_stride) == (8192, 1):
            assert reason is None
        else:
            assert "page table strides" in reason


def test_sm103_paged_thd_q1_preserves_decode_split_count():
    facts = _sm103_paged_thd_facts(k_layout="nhd", v_layout="nhd", s_q=1, s_kv=131072)
    single_q_spec = SPECS[single_q.NAME]
    assert engines._thd_decode_leg(single_q_spec.capabilities, facts)
    assert not engines.device_split_domain(single_q_spec.capabilities, facts)
    geom = single_q.small_geometry(facts, engines.SdpaFwdKnobs(cga=1, pack_gqa=True, split_kv=16))
    assert not geom.runtime_split and not geom.device_split
    plans = heuristics.propose("A", facts, OFFERED)
    lead = next(p for p in plans if not is_backend_block(p) and NAME_OF[p.engine_id] == single_q.NAME)
    assert (lead.knobs.split_kv or 1) == 16
    assert not lead.knobs.split_kv_runtime


def test_device_split_workspace_reservation_respects_split_ceiling(monkeypatch):
    monkeypatch.setattr(api_dsl, "_device_sm_count", lambda _dev: 148)
    stub = SimpleNamespace(
        batch_size=1,
        h_q=32,
        h_kv=8,
        s_q_max=16,
        max_total_seq_len_q=16,
        head_dim_v=128,
        has_sink=False,
        packed_thd_split=True,
        pack_gqa=True,
        split_kv=2,
        _thd_origin_specs=None,
        q_desc=SimpleNamespace(device=SimpleNamespace(index=0)),
        _device_cc=(10, 3),
    )
    stub._thd_meta_words = lambda: api_dsl.SdpaFwdDslSm100._thd_meta_words(stub)
    stub._device_split = lambda: True
    stub._bi_om_bytes = lambda: 0
    _, total_bytes = api_dsl.SdpaFwdDslSm100._thd_workspace_layout(stub)
    # Capped at DEVICE_SPLIT_MAX * capacity = 16 * 16 = 256 token rows (~4.03 MiB), rather than 3 * 148 * 32 / 8 = 1,776 rows (~28 MiB).
    assert total_bytes < (5 << 20)


def test_precompile_build_workspace_limit_skips_oversized_plan(monkeypatch):
    compile_called = False

    class FakeAdapter:
        def __init__(self, **kwargs):
            self.split_kv = kwargs.get("split_kv") or 1
            self.cga = kwargs.get("cga") or 1
            self.pack_gqa = bool(kwargs.get("pack_gqa"))
            self.packed_thd_split = True
            self.thd_decode_leg = False
            self.flavor = (128, 128)

        def check_support(self):
            return None

        def scratch_workspace_bytes(self):
            return 4 << 20

        def compile(self):
            nonlocal compile_called
            compile_called = True

        @staticmethod
        def execute(q_tensor, k_tensor, v_tensor, o_tensor, workspace=None):
            return None

    monkeypatch.setattr(engines, "_adapter", lambda _api_type: FakeAdapter)
    monkeypatch.setattr(engines.ga, "tensor_desc_from_ir", lambda _t, name="": SimpleNamespace(name=name))
    facts = _sm103_paged_thd_facts(build_workspace_limit=0)
    with pytest.raises(NotImplementedError, match="workspace bytes"):
        engines.lower_dsl_prefill(SPECS[single_q.NAME], facts, engines.SdpaFwdKnobs(cga=1, pack_gqa=True, split_kv=2, split_kv_runtime=True))
    assert not compile_called
