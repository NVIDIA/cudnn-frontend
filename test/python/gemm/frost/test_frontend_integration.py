# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frontend integration: the GEMM engine ``frost_gemm`` joins the ONE ranked
plan list the graph API builds at create_execution_plans() — discovered from
``cudnn/engines/manifest.py``, no registration call and no environment variable.
Exercises its presence in the list, select_plan, ineligible graphs, and the
wrapper.Graph path.
"""

from __future__ import annotations

import pytest
import torch

from gemm_test_utils import requires_sm100, requires_sm120

import cudnn
from cudnn.engines import MANIFEST, is_backend_engine, is_python_engine

pytestmark = pytest.mark.L0

_GPU = requires_sm100


@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("first", ["graph_analyzer", "gather_execution", "grouped_lowering", "compiler"])
def test_frost_gather_import_order_keeps_analysis_independent(family, first):
    import os
    import subprocess
    import sys

    script = f"""
import importlib
import sys
root = 'cudnn.gemm.frost'
importlib.import_module(root + '.{first}')
if '{first}' != 'compiler':
    assert root + '.compiler' not in sys.modules
    assert root + '.sm100.compiler' not in sys.modules
    assert root + '.sm120.compiler' not in sys.modules
backend = importlib.import_module(root + '.compiler')
assert backend.__name__ == root + '.{family}.compiler'
from cudnn.gemm.frost import build_gemm_plan, probe_gemm_plan
from cudnn.gemm.frost.engine import build_gemm_plan as engine_build
assert build_gemm_plan is engine_build
assert callable(probe_gemm_plan)
"""
    env = dict(os.environ, CUDNN_FRONTEND_GEMM_ARCH_FAMILY=family)
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


M, N, K = 256, 256, 128
_FROST = "frost_gemm"


def _build_plans_or_skip(g) -> None:
    """`build_plans()`, but a BACKEND-side NVRTC failure is an environment
    precondition, not a product failure.

    The tests that need it run the same graph twice -- once on the native cuDNN
    plan as the reference -- so cuDNN has to JIT its own kernel. `cuda.pathfinder`
    resolves libnvrtc from site-packages BEFORE $CUDA_PATH, and cuDNN dlopens it
    by absolute path, so neither LD_LIBRARY_PATH nor LD_PRELOAD can redirect it:
    a wheel too old for the active SM fails here and only here. Skip loudly
    instead of reporting it as a FROST regression.
    """
    try:
        g.build_plans()
    except Exception as e:  # noqa: BLE001 -- the backend raises its own type
        if "NVRTC" in str(e) or "runtime kernel compilation" in str(e):
            pytest.skip(f"the cuDNN backend could not JIT its own kernel (nvrtc/backend version mismatch): {str(e)[:120]}")
        raise


def _build_matmul_bias_relu():
    """A recorded bf16 matmul + per-col bias + relu graph → (g, A, B, bias, Y)."""
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(
        name="A",
        dim=[1, M, K],
        stride=[M * K, K, 1],
        data_type=cudnn.data_type.BFLOAT16,
    )
    B = g.tensor(
        name="B",
        dim=[1, K, N],
        stride=[K * N, 1, K],
        data_type=cudnn.data_type.BFLOAT16,
    )
    bias = g.tensor(name="bias", dim=[1, 1, N], stride=[N, N, 1], data_type=cudnn.data_type.BFLOAT16)
    C = g.matmul(A=A, B=B, name="mm")
    Cb = g.bias(input=C, bias=bias, name="bs")
    Y = g.relu(input=Cb, name="r")
    Y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    return g, A, B, bias, Y


def _operands():
    a = torch.empty(1, M, K, dtype=torch.int32).random_(-2, 2).to(torch.bfloat16).cuda()
    b = torch.empty(1, N, K, dtype=torch.int32).random_(-2, 2).to(torch.bfloat16).cuda()
    bias_t = torch.randn(1, 1, N, dtype=torch.bfloat16).cuda()
    ref = torch.relu(torch.einsum("bmk,bnk->bmn", a.float(), b.float()) + bias_t.float()).to(torch.bfloat16)
    return a, b, bias_t, ref


def _plan(g):
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    return g


def _plan_names(g):
    return [g.get_plan_name_at_index(i) for i in range(len(g.plans))]


def _is_plan_for(plan_name, engine):
    """A python plan is named ``engine`` or ``engine[<public knobs>]``."""
    return plan_name == engine or plan_name.startswith(engine + "[")


def _index_of(g, name):
    names = _plan_names(g)
    hits = [i for i, n in enumerate(names) if _is_plan_for(n, name)]
    assert hits, f"no plan for engine {name!r} in {names}"
    return hits[0]


def _pin_frost(g):
    """Pin the FROST entry of the ranked list. The placeholder frontend
    heuristics rank the backend's plans first, so a test that means FROST says
    so by index (graph.plans / select_plan) instead of relying on position."""
    g.select_plan(_index_of(g, _FROST))
    return g


def _first_backend_index(g):
    return next(i for i, p in enumerate(g.plans) if is_backend_engine(p.engine_id))


@pytest.mark.cpu_only_test
def test_engine_is_in_the_manifest():
    """The engine ships in the library's static table — discovery is the
    library's job, not a registration call the user has to make."""
    (row,) = [r for r in MANIFEST if r.name == _FROST]
    assert is_python_engine(row.engine_id)
    assert row.module == "cudnn.gemm.frost.engine" and row.factory == "FrostGemmEngines"
    assert row.slots[_FROST].slot == 0


@_GPU
def test_select_frost_engine_runs_frost():
    a, b, bias_t, ref = _operands()
    g, A, B, bias, Y = _build_matmul_bias_relu()
    _plan(g)
    _pin_frost(g)
    g.check_support()
    g.build_plans()
    assert g.selected_engine.name == _FROST
    assert g.get_workspace_size() == 0  # honest 0: this executor carves no per-execute scratch
    ws = torch.empty(1, device="cuda", dtype=torch.uint8)
    y = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
    g.execute({A: a, B: b, bias: bias_t, Y: y}, ws)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, ref, atol=1e-1, rtol=1e-2)


_OVERRIDE_CASES = {
    "dense": ((256, 256, 128), ((1024, 512, 512), (200, 768, 256), (333, 512, 264))),
    "splitk": ((128, 128, 16384), ((256, 256, 16384), (128, 256, 16384), (64, 128, 16384))),
}


def _build_matmul_uids(m, n, k):
    """A plain bf16 matmul with fixed uids (needed for override_uids)."""
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(name="A", uid=1, dim=[1, m, k], stride=[m * k, k, 1], data_type=cudnn.data_type.BFLOAT16)
    B = g.tensor(name="B", uid=2, dim=[1, k, n], stride=[k * n, 1, k], data_type=cudnn.data_type.BFLOAT16)
    C = g.matmul(A=A, B=B, name="mm")
    C.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_uid(3)
    return g, A, B, C


def _mm_operands(m, n, k):
    a = torch.empty(1, m, k, dtype=torch.int32).random_(-2, 2).to(torch.bfloat16).cuda()
    b = torch.empty(1, n, k, dtype=torch.int32).random_(-2, 2).to(torch.bfloat16).cuda()
    ref = torch.einsum("bmk,bnk->bmn", a.float(), b.float()).to(torch.bfloat16)
    return a, b, ref


@_GPU
@pytest.mark.parametrize("case", _OVERRIDE_CASES, ids=tuple(_OVERRIDE_CASES))
def test_override_shape_frost(case):
    """A FROST plan built for one problem size runs OTHER sizes through the native
    override-shape API — ``get_workspace_size_plan_at_index`` /
    ``execute_plan_at_index`` with ``override_uids/shapes/strides`` — and through
    plain ``execute`` with new-shape buffers. The compiled kernel is shape-agnostic
    (M/N/K symbolic), so no rebuild; results are bit-exact (small-int inputs)."""
    h = cudnn.create_handle()
    (m0, n0, k0), override_shapes = _OVERRIDE_CASES[case]
    g, _A, _B, _C = _build_matmul_uids(m0, n0, k0)
    _plan(g)
    frost = _index_of(g, _FROST)
    g.select_plan(frost)
    g.check_support()
    _build_plans_or_skip(g)  # one JIT compile, at the anchor shape
    ws0 = g.get_workspace_size()
    if case == "splitk" and ws0 == 0:
        pytest.skip("auto selector did not split at this anchor")

    ou = [1, 2, 3]
    for m, n, k in override_shapes:
        a, b, ref = _mm_operands(m, n, k)
        osh = [[1, m, k], [1, k, n], [1, m, n]]
        ost = [[m * k, k, 1], [k * n, 1, k], [m * n, n, 1]]

        # (a) native override-shape API: workspace query + indexed execute.
        wsz = g.get_workspace_size_plan_at_index(frost, h, ou, osh, ost)
        # dense gemm is 0
        # splitK: ws0 = S * B * m0 * n0 * 4, wsz = S * B * m * n * 4
        assert wsz == ws0 * (m * n) // (m0 * n0)
        ws = torch.empty(max(wsz, 1), device="cuda", dtype=torch.uint8)
        c = torch.empty(1, m, n, dtype=torch.bfloat16, device="cuda")
        g.execute_plan_at_index(
            {1: a, 2: b, 3: c},
            ws,
            frost,
            handle=h,
            override_uids=ou,
            override_shapes=osh,
            override_strides=ost,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(c, ref, atol=0, rtol=0)

        # (b) plain execute() with override args (FROST reads the new shape from
        # the buffers; override_* accepted for API parity).
        c2 = torch.empty(1, m, n, dtype=torch.bfloat16, device="cuda")
        g.execute(
            {1: a, 2: b, 3: c2},
            ws,
            handle=h,
            override_uids=ou,
            override_shapes=osh,
            override_strides=ost,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(c2, ref, atol=0, rtol=0)


def _reduced_dim(reduced, m, n):
    return [1, m, 1] if reduced == "row" else [1, 1, n]


def _build_amax_only_uids(m, n, k, reduced):
    """bf16 matmul -> AMAX as the graph's ONLY output (uids 1, 2, 3): output 0 is
    the reduction ([1, m, 1] or [1, 1, n]), not the [1, m, n] the split-K partials span."""
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(name="A", uid=1, dim=[1, m, k], stride=[m * k, k, 1], data_type=cudnn.data_type.BFLOAT16)
    B = g.tensor(name="B", uid=2, dim=[1, k, n], stride=[k * n, 1, k], data_type=cudnn.data_type.BFLOAT16)
    R = g.reduction(input=g.matmul(A=A, B=B, name="mm"), mode=cudnn.reduction_mode.AMAX, name="amax")
    dim = _reduced_dim(reduced, m, n)
    R.set_dim(dim).set_stride([dim[1] * dim[2], dim[2], 1])
    R.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_uid(3)
    return g


def _pin_sm120_split_k(g, slices, swap_ab=False):
    """Plan ``g`` and select a FROST plan pinned to an SM120 workspace split-K
    config, not the heuristic's pick. Returns the plan's index."""
    from dataclasses import replace

    from cudnn.gemm.frost.knobs import GemmKnobs
    from cudnn.gemm.frost.tile_config import by_name

    _plan(g)
    engine_id, _ = g.get_engine_and_knobs_at_index(_index_of(g, _FROST))
    config = replace(by_name("CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2"), split_k_slices=slices, swap_ab=swap_ab)
    g.create_execution_plan(engine_id, GemmKnobs.from_config(config).to_public())
    index = g.get_execution_plan_count() - 1
    g.select_plan(index)
    g.check_support()
    _build_plans_or_skip(g)
    return index


@requires_sm120
@pytest.mark.parametrize(("reduced", "swap_ab"), [("row", False), ("col", True)], ids=("row", "col_swap_ab"))
def test_sm120_splitk_reduction_only_workspace_follows_a_and_b(reduced, swap_ab):
    """A split-K plan writes S*B*M*N fp32 partials whatever its outputs are, so
    the override-shape workspace query and execute's pre-check size them from
    the A and B extents. Output 0 cannot stand in: a graph whose only output is
    a reduction has the reduction there (it under-reported by N or M), and an
    override that leaves it unchanged (only A at a new M) fell back to the
    plan's own size. A list naming only the reduction gives the extent it
    carries (M for a per-row one, N for a per-column one)."""
    h = cudnn.create_handle()
    m0, n0, k, slices = 128, 256, 1024, 2
    g = _build_amax_only_uids(m0, n0, k, reduced)
    index = _pin_sm120_split_k(g, slices, swap_ab)
    assert g.get_workspace_size() == slices * m0 * n0 * 4

    for m, n in ((m0, n0), (2 * m0, n0), (m0, 2 * n0)):
        need = slices * m * n * 4
        dim = _reduced_dim(reduced, m, n)
        uids = [1, 2, 3]
        shapes = [[1, m, k], [1, k, n], dim]
        strides = [[m * k, k, 1], [k * n, 1, k], [dim[1] * dim[2], dim[2], 1]]
        assert g.get_workspace_size(h, uids, shapes, strides) == need
        assert g.get_workspace_size_plan_at_index(index, h, uids, shapes, strides) == need
        if reduced == "col" and n == n0:  # the reduction keeps its shape: A alone carries the new M
            assert g.get_workspace_size(h, uids[:1], shapes[:1], strides[:1]) == need
        if dim != _reduced_dim(reduced, m0, n0):  # the reduction alone carries the new extent
            assert g.get_workspace_size(h, uids[2:], shapes[2:], strides[2:]) == need

        a = torch.empty(1, m, k, dtype=torch.int32).random_(-2, 3).to(torch.bfloat16).cuda()
        b = torch.empty(1, n, k, dtype=torch.int32).random_(-2, 3).to(torch.bfloat16).cuda()
        ref = torch.einsum("bmk,bnk->bmn", a.float(), b.float()).abs().amax(dim=2 if reduced == "row" else 1, keepdim=True)
        overrides = dict(handle=h, override_uids=uids, override_shapes=shapes, override_strides=strides)

        # A buffer of exactly the reported size runs, with A and B as tensors or as bare
        # addresses (which borrow the graph's axis order); one 128 bytes short is refused
        # before the reduction output is seeded.
        out = torch.full(dim, float("nan"), dtype=torch.float32, device="cuda")
        ws = torch.empty(need, dtype=torch.uint8, device="cuda")
        for x, y in ((a, b), (a.data_ptr(), b.data_ptr())):
            out.fill_(float("nan"))
            g.execute({1: x, 2: y, 3: out}, ws, **overrides)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
        out.fill_(float("nan"))
        with pytest.raises(ValueError, match=f"needs a {need}-byte workspace"):
            g.execute({1: a, 2: b, 3: out}, ws[: need - 128], **overrides)
        assert out.isnan().all()

        # A raw address carries no capacity to check: kernel 1 must stay inside the reported size.
        arena = torch.full((need + 4096,), 0xAB, dtype=torch.uint8, device="cuda")
        g.execute({1: a, 2: b, 3: out}, arena.data_ptr(), **overrides)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        assert (arena[need:] == 0xAB).all()


@requires_sm120
def test_sm120_splitk_workspace_follows_a_named_output():
    """An override list may name the output and leave A out. A strided view of A
    keeps its own description, so the launch runs at the view's M and holds the
    output to it: the query reads M off the named output, not the plan's own M,
    and kernel 1 stays inside that size in a raw-address workspace."""
    h = cudnn.create_handle()
    m0, n0, k, slices = 128, 256, 1024, 2
    g, _A, _B, _C = _build_matmul_uids(m0, n0, k)
    _pin_sm120_split_k(g, slices)
    m = 2 * m0
    need = slices * m * n0 * 4
    shape, stride = [1, m, n0], [m * n0, n0, 1]
    assert g.get_workspace_size(h, [3], [shape], [stride]) == need

    a, b, ref = _mm_operands(m, n0, k)
    a = torch.zeros(1, m, k + 64, dtype=a.dtype, device=a.device)[:, :, :k].copy_(a)
    c = torch.full(shape, float("nan"), dtype=torch.bfloat16, device="cuda")
    arena = torch.full((need + 4096,), 0xAB, dtype=torch.uint8, device="cuda")
    g.execute({1: a, 2: b, 3: c}, arena.data_ptr(), handle=h, override_uids=[3], override_shapes=[shape], override_strides=[stride])
    torch.cuda.synchronize()
    torch.testing.assert_close(c, ref, atol=0, rtol=0)
    assert (arena[need:] == 0xAB).all()


@_GPU
def test_misaligned_buffer_rejected():
    """A 16-byte-misaligned operand (a byte-offset view) is rejected with a clean
    ValueError rather than faulting deep in TMA descriptor creation — the runtime
    honors the compile-time ``assumed_align=16`` contract. Especially relevant to
    override-shape, where callers may pass sliced / offset views."""
    h = cudnn.create_handle()
    m, n, k = 256, 256, 128
    g, _A, _B, _C = _build_matmul_uids(m, n, k)
    _plan(g)
    _pin_frost(g)
    g.check_support()
    g.build_plans()

    a, b, ref = _mm_operands(m, n, k)
    ws = torch.empty(1, device="cuda", dtype=torch.uint8)

    # aligned baseline works
    c = torch.empty(1, m, n, dtype=torch.bfloat16, device="cuda")
    g.execute({1: a, 2: b, 3: c}, ws, handle=h)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, ref, atol=0, rtol=0)

    # 16-misaligned A (base pointer offset 8 bytes) → clean ValueError, no CUDA fault
    nbytes = 1 * m * k * 2
    storage = torch.empty(nbytes + 16, dtype=torch.uint8, device="cuda")
    a_mis = storage[8 : 8 + nbytes].view(torch.bfloat16).view(1, m, k)
    a_mis.copy_(a)
    assert a_mis.data_ptr() % 16 != 0
    c2 = torch.empty(1, m, n, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="alignment .* < required"):
        g.execute({1: a_mis, 2: b, 3: c2}, ws, handle=h)


@_GPU
@pytest.mark.parametrize("route", ["default", "frost"])
def test_ranked_list_routes_and_all_routes_agree(route):
    """The same graph runs on whichever entry of the ranked list is selected:
    the default, or the FROST entry pinned by select_plan. Both produce the
    right numbers.

    The default route asserts nothing about WHICH engine served it — that is
    the placeholder in engines/heuristics.py, and a cost model will change it."""
    a, b, bias_t, ref = _operands()
    g, A, B, bias, Y = _build_matmul_bias_relu()
    _plan(g)
    if route == "frost":
        _pin_frost(g)
    g.check_support()
    g.build_plans()
    if route == "frost":
        assert g.selected_engine.name == _FROST
        # Honest workspace: 0 because this executor carves no per-execute
        # scratch from the caller (its TMA-descriptor buffer is a one-time,
        # plan-owned allocation) — not a blanket FROST 0.
        assert g.get_workspace_size() == 0
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    y = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
    g.execute({A: a, B: b, bias: bias_t, Y: y}, ws)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, ref, atol=1e-1, rtol=1e-2)


@_GPU
def test_frost_is_one_entry_of_the_ranked_list():
    """ONE list: get_execution_plan_count() counts the backend's plans AND the
    python ones, and FROST appears exactly once."""
    g, _A, _B, _bias, _Y = _build_matmul_bias_relu()
    _plan(g)
    names = _plan_names(g)
    assert sum(1 for n in names if _is_plan_for(n, _FROST)) == 1
    assert g.get_execution_plan_count() == len(names)
    assert sum(1 for p in g.plans if is_python_engine(p.engine_id)) == 1


def _build_moe(S=512, N=256, K=256, E=4):
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    tok = g.tensor(name="token", dim=[1, S, K], stride=[S * K, K, 1], data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(name="weight", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.BFLOAT16)
    fto = g.tensor(name="fto", dim=[E + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    out = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE)
    out.set_data_type(cudnn.data_type.BFLOAT16).set_output(True)
    return g, tok, w, fto, out, (S, N, K, E)


@_GPU
def test_moe_reports_and_uses_caller_workspace():
    """The MoE plan needs a per-CTA TMA-descriptor scratch. get_workspace_size()
    must report it (not 0) and execute() must carve from the CALLER's buffer, so
    the pointer is caller-owned and stable — the workspace contract in
    cudnn/gemm/frost/engine.py."""
    g, tok, w, fto, out, (S, N, K, E) = _build_moe()
    _plan(g)
    _pin_frost(g)
    g.check_support()
    g.build_plans()
    assert g.selected_engine.name == _FROST
    wsz = g.get_workspace_size()
    assert wsz > 0  # honest: this plan really does own per-CTA scratch

    t = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    wt = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    off = torch.tensor([0, S // 4, S // 2, 3 * S // 4, S], dtype=torch.int32, device="cuda")
    o = torch.empty(1, S, N, dtype=torch.bfloat16, device="cuda")
    ws = torch.empty(wsz, dtype=torch.uint8, device="cuda")
    g.execute({tok: t, w: wt, fto: off, out: o}, ws)
    torch.cuda.synchronize()

    bounds = off.tolist()
    ref = torch.empty_like(o)
    for gi in range(E):
        lo, hi = bounds[gi], bounds[gi + 1]
        ref[0, lo:hi] = (t[0, lo:hi].float() @ wt[gi].float().T).to(torch.bfloat16)
    torch.testing.assert_close(o.float(), ref.float(), atol=2e-1, rtol=2e-2)

    with pytest.raises(ValueError, match="needs a .*-byte workspace"):
        g.execute({tok: t, w: wt, fto: off, out: o}, torch.empty(16, dtype=torch.uint8, device="cuda"))


@_GPU
def test_build_convenience_then_select():
    """build() runs the whole sequence on the default entry; select_plan then
    re-pins FROST and build_plans compiles it."""
    a, b, bias_t, ref = _operands()
    g, A, B, bias, Y = _build_matmul_bias_relu()
    g.build([cudnn.heur_mode.A])
    _pin_frost(g)
    g.build_plans()
    assert g.selected_engine.name == _FROST
    ws = torch.empty(1, device="cuda", dtype=torch.uint8)
    y = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
    g.execute({A: a, B: b, bias: bias_t, Y: y}, ws)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, ref, atol=1e-1, rtol=1e-2)


def test_ineligible_graph_not_listed():
    """fp32 matmul (no fp32 MMA path) is declined → no python entry at all."""
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.FLOAT,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(
        name="A",
        dim=[1, 64, 64],
        stride=[64 * 64, 64, 1],
        data_type=cudnn.data_type.FLOAT,
    )
    B = g.tensor(
        name="B",
        dim=[1, 64, 64],
        stride=[64 * 64, 1, 64],
        data_type=cudnn.data_type.FLOAT,
    )
    C = g.matmul(A=A, B=B, name="mm", compute_data_type=cudnn.data_type.FLOAT)
    C.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    _plan(g)
    assert not any(is_python_engine(p.engine_id) for p in g.plans)


def _bf16_graph(m, n, k, *, epi=None, out_dt=None, b_major="k", ntap=0):
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(name="A", dim=[1, m, k], stride=[m * k, k, 1])
    bs = [k * n, 1, k] if b_major == "k" else [k * n, n, 1]
    B = g.tensor(name="B", dim=[1, k, n], stride=bs)
    C = g.matmul(A=A, B=B, name="mm")
    if ntap:
        C.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    T = getattr(g, epi)(input=C, name="e") if epi else C
    T.set_output(True).set_data_type(out_dt or cudnn.data_type.BFLOAT16)
    return g


def _moe_graph(s, n, k, e, *, token_major="k"):
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    ts = [s * k, k, 1] if token_major == "k" else [s * k, 1, s]
    tok = g.tensor(name="token", dim=[1, s, k], stride=ts, data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(name="weight", dim=[e, k, n], stride=[k * n, 1, k], data_type=cudnn.data_type.BFLOAT16)
    fto = g.tensor(name="first_token_offset", dim=[e + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    out = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE, compute_data_type=cudnn.data_type.FLOAT, name="moe")
    out.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    return g


def _gather_graph():
    g = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = g.tensor(name="source", dim=[5, 7], stride=[7, 1], data_type=cudnn.data_type.FLOAT)
    indices = g.tensor(name="indices", dim=[3], stride=[1], data_type=cudnn.data_type.INT64)
    g.gather(source, indices, axis=1).set_output(True)
    return g


_AGREEMENT_GRAPHS = {
    "plain": lambda: _bf16_graph(256, 256, 256),
    "relu": lambda: _bf16_graph(256, 256, 256, epi="relu"),
    "tap": lambda: _bf16_graph(256, 256, 256, epi="relu", ntap=1),
    "fp32_out": lambda: _bf16_graph(256, 256, 256, out_dt=cudnn.data_type.FLOAT),
    "b_n_major": lambda: _bf16_graph(256, 256, 256, b_major="n"),
    "tall_narrow": lambda: _bf16_graph(4096, 64, 256),
    "moe": lambda: _moe_graph(2048, 256, 256, 8),
    "moe_token_m_major": lambda: _moe_graph(2048, 256, 256, 8, token_major="m"),
    "standalone_gather": _gather_graph,
}


@_GPU
@pytest.mark.parametrize("name", sorted(_AGREEMENT_GRAPHS))
def test_probe_and_build_agree(name):
    """``probe_gemm_plan`` is what puts frost_gemm in the ranked list, and
    ``build_gemm_plan`` is what has to honour it. When the probe is the more
    permissive of the two, the engine is listed, ``build_plans`` drops it and
    native cuDNN silently serves the graph -- a rejection with NO test failure.
    This pins them equal, which is the only regression signal the epilogue gates
    have on the public path."""
    from cudnn.gemm.frost import build_gemm_plan, probe_gemm_plan

    g = _AGREEMENT_GRAPHS[name]()
    probed = probe_gemm_plan(g)
    try:
        build_gemm_plan(_AGREEMENT_GRAPHS[name]())
        built, why = True, ""
    except (NotImplementedError, ValueError) as exc:
        built, why = False, str(exc)
    assert probed == built, f"probe={probed} but build={built}" + (f" ({why})" if why else "")


@_GPU
def test_wrapper_graph_path():
    """wrapper.Graph(heuristics=[A]) plans and executes the fused graph."""
    from cudnn.wrapper import Graph

    a, b, bias_t, ref = _operands()
    with Graph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        heuristics=[cudnn.heur_mode.A],
        handle="auto",
    ) as g:
        A = g.tensor(
            name="A",
            dim=[1, M, K],
            stride=[M * K, K, 1],
            data_type=cudnn.data_type.BFLOAT16,
        )
        B = g.tensor(
            name="B",
            dim=[1, K, N],
            stride=[K * N, 1, K],
            data_type=cudnn.data_type.BFLOAT16,
        )
        bias = g.tensor(
            name="bias",
            dim=[1, 1, N],
            stride=[N, N, 1],
            data_type=cudnn.data_type.BFLOAT16,
        )
        C = g.matmul(A=A, B=B, name="mm")
        Cb = g.bias(input=C, bias=bias, name="bs")
        Y = g.relu(input=Cb, name="r")
        Y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)

    y = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
    g({A: a, B: b, bias: bias_t, Y: y})
    torch.cuda.synchronize()
    torch.testing.assert_close(y, ref, atol=1e-1, rtol=1e-2)


# Override shape is a BACKEND feature: `is_override_shape_enabled=True` is rejected
# by build_operation_graph(), before create_execution_plans() ever probes an engine.
# So this gate is on the backend regardless of which plan ends up serving the graph.
@pytest.mark.skipif(
    cudnn.backend_version() < 92100,
    reason="override shape requires cuDNN backend 9.21.0+",
)
@_GPU
def test_override_shape_inside_a_max_allocation_matches_the_backend():
    """The case override shape is FOR: allocate once at a cache shape, name the
    live shape per call.

    A caller does not pick the plan, so the two paths have to answer the same
    question. FROST reads its M/N/K off the operands, so this only works if
    ``execute`` applies the overrides to what it hands the engine -- and in the
    axis order the operand already uses, since ``override_shapes`` speaks the
    graph's declaration (B is ``[batch, K, N]``) while the buffer is allocated
    ``(batch, N, K)``. Getting that wrong reads N as K and the kernel rejects
    the launch, or worse runs the whole allocation.
    """
    mb, nb, kb = 256, 256, 128
    m, n, k = 128, 192, 64
    a = torch.empty(1, mb, kb, dtype=torch.int32).random_(-2, 2).to(torch.bfloat16).cuda()
    b = torch.empty(1, nb, kb, dtype=torch.int32).random_(-2, 2).to(torch.bfloat16).cuda()
    ref = torch.einsum("bmk,bnk->bmn", a[:, :m, :k].float(), b[:, :n, :k].float()).to(torch.bfloat16)

    uids = [1, 2, 3]
    shapes = [[1, m, k], [1, k, n], [1, m, n]]
    strides = [[mb * kb, kb, 1], [nb * kb, 1, kb], [mb * nb, nb, 1]]

    results = {}
    for want_frost in (False, True):
        g = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            is_dynamic_shape_enabled=True,
            is_override_shape_enabled=True,
        )
        A = g.tensor(name="A", uid=1, dim=[1, mb, kb], stride=[mb * kb, kb, 1], data_type=cudnn.data_type.BFLOAT16)
        B = g.tensor(name="B", uid=2, dim=[1, kb, nb], stride=[kb * nb, 1, kb], data_type=cudnn.data_type.BFLOAT16)
        C = g.matmul(A=A, B=B, name="mm")
        C.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_uid(3)
        _plan(g)
        index = _index_of(g, _FROST) if want_frost else _first_backend_index(g)
        g.select_plan(index)
        g.check_support()
        _build_plans_or_skip(g)

        h = cudnn.create_handle()
        wsz = g.get_workspace_size_plan_at_index(index, h, uids, shapes, strides)
        ws = torch.empty(max(wsz, 1), device="cuda", dtype=torch.uint8)
        c = torch.zeros(1, mb, nb, dtype=torch.bfloat16, device="cuda")
        g.execute({1: a, 2: b, 3: c}, ws, handle=h, override_uids=uids, override_shapes=shapes, override_strides=strides)
        torch.cuda.synchronize()
        results[g.get_plan_name_at_index(index)] = c[:, :m, :n].clone()

    for name, got in results.items():
        torch.testing.assert_close(got, ref, atol=0, rtol=0, msg=lambda s, name=name: f"{name} ran the wrong shape\n{s}")


@pytest.mark.cpu_only_test
def test_moe_kernel_order_compares_the_declaration_in_storage_slots():
    """A graph-described B operand arrives in the graph's [b, k, n] order and is
    permuted to the kernel's (b, n, k); an fp4 declaration spells elements while
    the slot spells x2 pairs, so the comparison must convert first."""
    from cudnn.gemm.frost.compiler import _kernel_order

    E, K, N = 4, 256, 512
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    w_bf16 = g.tensor(name="w", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.BFLOAT16)
    w_fp4 = g.tensor(name="w4", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.FP4_E2M1)
    graph_order = torch.empty(E, N, K, dtype=torch.bfloat16).permute(0, 2, 1)  # (E, K, N) strides (K*N, 1, K)
    assert tuple(_kernel_order(graph_order, w_bf16).shape) == (E, N, K)
    kernel_order = torch.empty(E, N, K, dtype=torch.bfloat16)  # the caller's own (b, n, k): left alone
    assert _kernel_order(kernel_order, w_bf16) is kernel_order
    fp4_slots = torch.empty(E, N, K // 2, dtype=torch.uint8).permute(0, 2, 1)  # (E, K/2, N) strides (K*N/2, 1, K/2)
    assert tuple(_kernel_order(fp4_slots, w_fp4).shape) == (E, N, K // 2)
