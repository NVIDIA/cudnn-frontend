# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant numerical-note discovery, selection and replay without kernel compilation."""

from types import SimpleNamespace

import pytest

import cudnn
from cudnn._pygraph import pygraph
from cudnn.engines import manifest
from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID

pytestmark = pytest.mark.L0


@pytest.mark.cpu_only_test
def test_batch_invariant_gemm_manifest_slot():
    family = next(row for row in manifest.MANIFEST if row.name == "frost_gemm")
    assert family.slots["batch_invariant_gemm"].slot == 1


@pytest.mark.cpu_only_test
def test_batch_invariant_bf16_chunk_rule_bounds_the_chain():
    """The bf16 chunk count is a power of two of whole MMA steps, grows with K, and keeps every chunk's chain within
    CHAIN_MAX_K on weights of at most CHAIN_MAX_N columns."""
    from cudnn.gemm.batch_invariant import _schedule as S

    for n in (16, 64, 120, 256, 1024, 2048, 4096, 8192):
        previous = 1
        for k in (256, 1024, 2048, 4096, 7168, 8192, 16384, 32768):
            c = S.chunks_for(n, k)
            assert c & (c - 1) == 0 and k % (16 * c) == 0 and c >= previous, (n, k, c)
            capped = n > S.CHAIN_MAX_N or c == S.SPLIT_MAX_CHUNKS or k // (2 * c) < S.SPLIT_MIN_KC or k % (32 * c)
            assert k // c <= S.CHAIN_MAX_K or capped, (n, k, c)
            previous = c


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("family", ["sm_100", "sm_103"])
def test_batch_invariant_bf16_decode_placement_spreads_the_weight(family):
    """At decode a bf16 weight streams on 1-CTA tiles with no N cluster, at the narrowest tile whose CTAs fit one wave."""
    from cudnn.gemm.batch_invariant import _schedule as S
    from cudnn.gemm.batch_invariant._knobs import TILES_N

    part = S.PART_TABLE[family]
    cap = dict(part.capacity)
    for n in (2048, 4096, 4608, 5120, 6400, 8704, 10240, 16384):
        for k in (2048, 4608, 8192, 16384):
            if S.chunks_for(n, k) != 1:
                continue
            want = min(t for t in TILES_N if -(-n // t) <= cap[1])
            for m in (1, 8, 32, 64):
                knobs = S._pick(m, n, k, "k", "bf16", 1, part, part.sm_count, part.l2_bytes, cap)
                assert (knobs.cluster_n, knobs.use_2cta_instrs, knobs.tile_n) == (1, False, want), (n, k, m, knobs)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("blocks,columns", [(1, 96), (2, 64)])
def test_batch_invariant_bf16_sm103_single_wave(monkeypatch, blocks, columns):
    """At the capacity boundary the whole weight fits in one wave. Outside the window the general chooser owns the placement."""
    from cudnn.gemm.batch_invariant import _schedule as S

    def hardware(device):
        part = S.PART_TABLE["sm_103" if device == 0 else "sm_100"]
        return part, part.sm_count, part.l2_bytes, dict(part.capacity)

    monkeypatch.setattr(S, "_hardware", hardware)
    capacity = hardware(0)[3][blocks]
    first, last = (1, S.DECODE_M) if blocks == 1 else (S.DECODE_M + 1, S.TOKEN_BOX_ROWS)
    lower, upper = (columns - 32) * capacity, columns * capacity
    for m, n in ((first, lower + 8), (last, upper)):
        plan = S.select_schedule(m, n, 4096, "k", 0)
        assert plan.knobs.well_formed() and plan.knobs.cluster_m == blocks
        assert plan.total_clusters == plan.resident_clusters == -(-n // columns)

    def check_fallback(m, n, k=4096, major="k", device=0, batch=1):
        plan = S.select_schedule(m, n, k, major, device, batch=batch)
        assert plan.knobs == S._pick(m, n, k, major, "bf16", plan.chunks, *hardware(device))

    check_fallback(last, lower)
    check_fallback(last, upper + 8)
    check_fallback(last + 1, upper)
    check_fallback(last, upper, major="n")
    check_fallback(last, upper, device=1)
    check_fallback(last, upper, batch=2)
    if blocks == 2:
        check_fallback(last, 4096, k=131072)  # Two K chunks share the same N window.


def _sm100_host(monkeypatch):
    """Substitute only the device probe and kernel compilation; selection uses the shipped manifest."""
    from cudnn.engines.base import CompiledPlan
    from cudnn.gemm.batch_invariant import _schedule, engine

    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)
    monkeypatch.setattr(engine.devices, "current_device", lambda: 0)
    monkeypatch.setattr(engine.devices, "compute_capability", lambda device: (10, 0))
    part = _schedule.PART_TABLE["sm_100"]
    monkeypatch.setattr(_schedule, "_hardware", lambda device: (part, part.sm_count, part.l2_bytes, dict(part.capacity)))
    monkeypatch.setattr(engine, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(engine, "cutedsl_requirement_error", lambda *args: None)
    monkeypatch.setattr(engine.BatchInvariantGemmEngine, "build_plan", lambda self, graph, plan, ctx: CompiledPlan())
    monkeypatch.setattr(pygraph, "_resolve_stream", lambda self, handle, device=None: 0)


@pytest.mark.parametrize("late", [False, True])
def test_batch_invariant_note_unlocks_gemm_and_preserves_the_contract_on_replay(monkeypatch, late):
    """Exercise discovery and serialization on a CPU host."""
    from cudnn.engines.base import PlanConfig

    _sm100_host(monkeypatch)
    graph = pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    graph.matmul(graph.tensor([3, 32]), graph.tensor([32, 8])).set_output(True)
    if late:
        # An opaque backend candidate has no C++ index on which a classic note
        # filter could act. A late request must bar it in the Python walk too.
        graph._lowered_graph = SimpleNamespace()
        graph._cpp_bog_done = graph._cpp_plans_created = True
        graph._backend_entries = [PlanConfig(BACKEND_HEURISTIC_ENGINE_ID)]
        graph.create_execution_plans()
        assert graph.selected_engine is None
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    if not late:
        graph.create_execution_plans()
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine.name == "batch_invariant_gemm"
    if late:
        with pytest.raises(ValueError, match="excluded"):
            graph.build_plan_at_index(0)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="BATCH_INVARIANT"):
        graph.create_execution_plan(0)

    restored = pygraph()
    restored.deserialize(graph.serialize(as_bytes=True, include_kernels=False))
    assert restored.selected_engine.name == "batch_invariant_gemm"
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="BATCH_INVARIANT"):
        restored.create_execution_plan(0)


def test_batch_invariant_note_offers_only_the_engine_for_fp32_output(monkeypatch):
    _sm100_host(monkeypatch)
    graph = pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    graph.matmul(graph.tensor([5, 2048]), graph.tensor([2048, 128])).set_output(True).set_data_type(cudnn.data_type.FLOAT)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.create_execution_plans()
    family = next(row for row in manifest.MANIFEST if row.name == "frost_gemm")
    assert [plan.engine_id for plan in graph.plans] == [family.engine_id + family.slots["batch_invariant_gemm"].slot]
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine.name == "batch_invariant_gemm"


def test_batch_invariant_note_declines_fp32_output_from_fp16_inputs(monkeypatch):
    _sm100_host(monkeypatch)
    graph = pygraph(io_data_type=cudnn.data_type.HALF, compute_data_type=cudnn.data_type.FLOAT)
    graph.matmul(graph.tensor([5, 2048]), graph.tensor([2048, 128])).set_output(True).set_data_type(cudnn.data_type.FLOAT)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_gemm.*BF16"):
        graph.create_execution_plans()


@pytest.mark.cpu_only_test
def test_batch_invariant_note_declines_an_unsupported_matmul(monkeypatch):
    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)
    graph = pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    graph.matmul(graph.tensor([3, 32]), graph.tensor([32, 8], data_type=cudnn.data_type.BFLOAT16)).set_output(True)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_gemm.*BF16"):
        graph.create_execution_plans()


def test_batch_invariant_fp32_weight_declares_down_conversion(monkeypatch):
    """An FP32 weight is read as TF32: the plan carries DOWN_CONVERT_INPUTS, and deselecting that note declines it."""
    _sm100_host(monkeypatch)
    graph = pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    graph.matmul(graph.tensor([5, 2048], data_type=cudnn.data_type.BFLOAT16), graph.tensor([2048, 128], stride=[1, 2048])).set_output(True)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.create_execution_plans()
    assert cudnn.numerical_note.DOWN_CONVERT_INPUTS in graph._notes_of(graph._plans[0], "numerical")

    graph = pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    graph.matmul(graph.tensor([5, 2048], data_type=cudnn.data_type.BFLOAT16), graph.tensor([2048, 128], stride=[1, 2048])).set_output(True)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.deselect_numeric_notes([cudnn.numerical_note.DOWN_CONVERT_INPUTS])
    graph.create_execution_plans()
    assert set(range(len(graph._plans))) <= graph._barred_indices()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        graph.build_plans()


@pytest.mark.cpu_only_test
def test_batch_invariant_note_rejects_native_graph():
    graph = cudnn._pybind_module.backend_graph(handle=0)
    with pytest.raises(ValueError, match="BATCH_INVARIANT"):
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])


@pytest.mark.cpu_only_test
def test_batch_invariant_note_distinguishes_the_graph_cache_key():
    graph = pygraph()
    graph._lowered_graph = SimpleNamespace(key=lambda: 721075, get_execution_plan_count=lambda: 0)
    ordinary = graph.key()
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    assert 0 <= graph.key() < 2**64 and graph.key() != ordinary
