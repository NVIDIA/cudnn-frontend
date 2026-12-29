# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""graph.execute() normalizes the variant pack once, and both paths see the same thing.

The property under test is that a caller never has to know whether the
heuristics landed the graph on the cuDNN backend or on a python engine. Before
normalization the backend accepted a bare device address (its `_ptr` had
`if type(d) is int: return d`) while a python engine did not — `resolve_node_buffers`
handed the engine the caller's object untouched and `frost.buffers.probe` then
raised "buffer of type int exposes neither __cuda_array_interface__ nor
__dlpack__". Same call, two answers, and the caller does not pick the plan.
"""

import threading

import pytest
import torch

import cudnn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="execute() needs a device to run a plan on")

M = N = K = 64


def _matmul_graph():
    """A graph the cuDNN backend serves."""
    a = torch.randn(1, M, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(1, K, N, dtype=torch.bfloat16, device="cuda")
    c = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    A, B = g.tensor_like(a), g.tensor_like(b)
    C = g.matmul(A=A, B=B)
    C.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.build_plans()
    return g, {A: a, B: b, C: c}, (a, b, c)


@pytest.mark.L0
@pytest.mark.parametrize(
    "form",
    ["tensor_keys", "uid_keys", "int_values", "int_values_and_workspace"],
)
def test_every_variant_pack_form_still_works(form):
    """The four shapes a variant pack has always been allowed to take."""
    g, vp, (a, b, c) = _matmul_graph()
    handle = cudnn.create_handle()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    ws_arg = ws

    if form == "uid_keys":
        vp = {t.get_uid(): v for t, v in vp.items()}
    elif form == "int_values":
        vp = {t: v.data_ptr() for t, v in vp.items()}
    elif form == "int_values_and_workspace":
        vp = {t.get_uid(): v.data_ptr() for t, v in vp.items()}
        ws_arg = ws.data_ptr()

    g.execute(vp, ws_arg, handle=handle)
    torch.cuda.synchronize()
    ref = (a.float() @ b.float()).to(torch.bfloat16)
    torch.testing.assert_close(c, ref, atol=0.2, rtol=0.05)


@pytest.mark.L0
def test_missing_operand_names_the_tensor():
    g, vp, _ = _matmul_graph()
    handle = cudnn.create_handle()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    partial = dict(list(vp.items())[:-1])
    with pytest.raises(ValueError, match="missing a buffer for tensor uid"):
        g.execute(partial, ws, handle=handle)


@pytest.mark.L0
def test_operand_order_is_the_backend_order():
    """The layout is the backend's own, ascending by uid — not a python guess.

    A walk over node ports cannot produce it: a tensor's ragged_offset is a
    user operand but hangs off the Tensor rather than off a port, and the slots
    the graph fills internally (slice replacement destinations and workspace
    modifications) must be excluded. Runtime PBV scalars remain overridable
    input slots even when the graph owns their default value.
    """
    g, _, _ = _matmul_graph()
    order = g._variant_pack_uids()
    assert order == sorted(order), f"not ascending: {order}"
    assert order == list(g._lowered_graph._get_variant_pack_uids_sorted())


@pytest.mark.L0
def test_execute_is_reentrant():
    """One built graph, many threads, each with its own buffers.

    The pointer array is per call for this reason. Sharing one across calls
    hands each thread the other's pointers — silently, because every pointer in
    it is individually valid, so the failure is a wrong number and not a raise.
    """
    g, _, _ = _matmul_graph()
    handle = cudnn.create_handle()
    uids = g._variant_pack_uids()
    wrong = [0] * 8

    def worker(i):
        a = torch.full((1, M, K), float(i + 1), dtype=torch.bfloat16, device="cuda")
        b = torch.eye(K, N, dtype=torch.bfloat16, device="cuda").unsqueeze(0)
        c = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
        # one workspace per thread: it is scratch the plan writes, so sharing
        # it would be the very crossing this test is looking for
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
        want = float(i + 1)
        for _ in range(200):
            g.execute({uids[0]: a, uids[1]: b, uids[2]: c}, ws, handle=handle)
            torch.cuda.synchronize()
            if c[0, 0, 0].item() != want:
                wrong[i] += 1

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(wrong) == 0, f"crossed buffers between threads: {wrong}"


@pytest.mark.L0
def test_describing_tensor_matches_the_dataclass():
    """``describing_tensor`` skips ``Tensor.__init__``, so every field it does
    not set has to resolve to the same default the dataclass would have given
    it. A new field with a ``default_factory`` gets no class attribute and
    would raise here rather than reach an engine as a missing attribute."""
    import dataclasses

    from cudnn.graph_types import Tensor, describing_tensor

    fast = describing_tensor(7, (4, 3), (6, 1), cudnn.data_type.FLOAT)
    slow = Tensor(uid=7, dim=(4, 3), stride=(6, 1), data_type=cudnn.data_type.FLOAT)
    for f in dataclasses.fields(Tensor):
        assert getattr(fast, f.name) == getattr(slow, f.name), f.name


@pytest.mark.L0
def test_shape_overrides_reach_a_migrated_plan_as_a_pack():
    """Overrides do not change what a python plan is handed.

    They exist so the backend can re-describe a tensor it lowered at another
    shape. A python engine reads the shape off the buffer, which is what the
    pack already carries. Branching on them used to send a migrated plan the
    raw uid map, which it cannot read.
    """
    total, h, d, nseq = 256, 4, 128, 2
    dt = cudnn.data_type.BFLOAT16
    g = cudnn.pygraph()
    q = g.tensor([total, h, d], data_type=dt, name="q")
    k = g.tensor([total, h, d], data_type=dt, name="k")
    v = g.tensor([total, h, d], data_type=dt, name="v")
    gate = g.tensor([total, h], data_type=cudnn.data_type.FLOAT, name="g")
    beta = g.tensor([total, h], data_type=cudnn.data_type.FLOAT, name="beta")
    cu = g.tensor([nseq + 1], data_type=cudnn.data_type.INT32, name="cu_seqlens")
    out, _fs, _h, _composed = g.gdn(q=q, k=k, v=v, g=gate, beta=beta, cu_seqlens=cu, scale=1.0 / d**0.5, name="gdn")
    out.set_output(True).set_data_type(dt)
    try:
        g.build()
    except Exception as exc:  # no python engine on this arch -- nothing to assert
        pytest.skip(f"no GDN engine here: {exc}")
    if not g._compiled_plans[g._plan_index].takes_variant_pack:
        pytest.skip("the selected plan has not migrated to the variant pack")

    per = total // nseq
    data = {
        q: torch.randn(total, h, d, dtype=torch.bfloat16, device="cuda"),
        k: torch.randn(total, h, d, dtype=torch.bfloat16, device="cuda"),
        v: torch.randn(total, h, d, dtype=torch.bfloat16, device="cuda"),
        gate: torch.rand(total, h, device="cuda").log(),
        beta: torch.rand(total, h, device="cuda"),
        cu: torch.tensor([0, per, 2 * per], dtype=torch.int32, device="cuda"),
        out: torch.empty(total, h, d, dtype=torch.bfloat16, device="cuda"),
    }
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(data, ws)
    torch.cuda.synchronize()
    plain = data[out].clone()

    data[out].zero_()
    g.execute(data, ws, override_uids=[q.get_uid()], override_shapes=[[total, h, d]], override_strides=[[h * d, d, 1]])
    torch.cuda.synchronize()
    torch.testing.assert_close(data[out], plain)


# ---------------------------------------------------------------------------
# The declaration is the contract: a caller buffer whose own geometry disagrees
# with the graph's but covers its bytes is described AS the declaration, the
# way a bare address is. This is how the backend has always read a buffer
# (pointer only), and it is what lets a 2-D matrix serve a [1, m, k] tensor or
# a flat blob serve a reordered scale tensor on a python plan too.
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_a_buffer_that_disagrees_with_the_declaration_is_described_from_it():
    g, vp, (a, b, c) = _matmul_graph()
    A, B, C = vp.keys()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    two_d = {A: a.view(M, K), B: b.view(K, N), C: c}  # what FlashInfer binds
    pack = g._normalize(g._uid_to_data(two_d), ws)
    for t, buf in ((A, a), (B, b)):
        i = pack.index_of(t)
        assert list(pack.native.shape(i)) == list(t.get_dim()) and list(pack.native.stride(i)) == list(t.get_stride())
        assert i in pack.graph_described  # an engine reads it in the graph's axis order
        assert pack.native.pointer(i) == buf.data_ptr()
    assert pack.index_of(C) not in pack.graph_described  # bound as declared: its own description stands
    # ... and the backend plan runs the 2-D binding bit-identically to the 3-D one.
    g.execute(vp, ws)
    torch.cuda.synchronize()
    ref = c.clone()
    c.zero_()
    g.execute(two_d, ws)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, ref)


@pytest.mark.L0
def test_the_declared_layout_is_built_once_and_the_rule_runs_natively():
    """The rule is on every execute's critical path (backend plans included),
    so the declaration side is computed once per graph and the comparison is
    one crossing per pack. Preparation may happen at build or on first use;
    subsequent normalizations reuse that same declaration."""
    g, vp, (a, b, c) = _matmul_graph()
    A, B, C = vp.keys()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    layout = g._declared_layout(g._variant_pack_uids())
    first = g._normalize(g._uid_to_data({A: a.view(M, K), B: b.view(K, N), C: c}), ws)
    assert g._declared_layout_native is layout and len(layout) == len(first)
    second = g._normalize(g._uid_to_data({A: a, B: b, C: c}), ws)
    assert g._declared_layout_native is layout
    assert set(first.graph_described) == {first.index_of(A), first.index_of(B)} and second.graph_described == ()


@pytest.mark.L0
def test_the_declared_extents_under_the_callers_own_strides_are_kept():
    """A padded / transposed view of the declared tensor: the strides carry
    information and the engine honours them (the linear-attention engines
    serve strided inputs this way), so the slot is NOT re-described."""
    g, vp, (a, b, c) = _matmul_graph()
    A, B, C = vp.keys()
    ws = torch.empty(1, dtype=torch.uint8, device="cuda")
    padded = torch.empty(1, M, 2 * K, dtype=torch.bfloat16, device="cuda")[:, :, :K]  # declared extents, row stride 2K
    pack = g._normalize(g._uid_to_data({A: padded, B: b, C: c}), ws)
    i = pack.index_of(A)
    assert list(pack.native.shape(i)) == [1, M, K] and list(pack.native.stride(i)) == [2 * M * K, 2 * K, 1]
    assert i not in pack.graph_described
    strided_other = torch.empty(2 * M, K, dtype=torch.bfloat16, device="cuda")[::2]  # other extents AND strided: left alone too
    pack = g._normalize(g._uid_to_data({A: strided_other, B: b, C: c}), ws)
    assert pack.index_of(A) not in pack.graph_described


@pytest.mark.L0
def test_a_strided_view_of_the_declared_elements_in_another_axis_order_is_re_described():
    """TransformerEngine binds K and V as (B, S, H, D) slices of one interleaved buffer for a graph that declares
    (B, H, S, D) with their strides. A view whose non-singleton (extent, stride) pairs are the declaration's, in any
    order and rank, addresses exactly the declared elements: it is re-described AS the declaration."""
    interleaved = torch.randn(M, 2, K, dtype=torch.bfloat16, device="cuda")
    declared = interleaved[:, 0, :].unsqueeze(0)  # (1, M, K), strides (2MK, 2K, 1)
    b = torch.randn(1, K, N, dtype=torch.bfloat16, device="cuda")
    c = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    A, B = g.tensor_like(declared), g.tensor_like(b)
    C = g.matmul(A=A, B=B)
    C.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    for view in (interleaved[:, 0, :], interleaved[:, 0, :].t()):  # other rank; other rank and axis order
        pack = g._normalize(g._uid_to_data({A: view, B: b, C: c}), ws)
        i = pack.index_of(A)
        assert list(pack.native.shape(i)) == [1, M, K] and list(pack.native.stride(i)) == [2 * M * K, 2 * K, 1]
        assert i in pack.graph_described
        c.zero_()
        g.execute({A: view, B: b, C: c}, ws)
        torch.cuda.synchronize()
        torch.testing.assert_close(c.float(), declared.float() @ b.float(), atol=0.5, rtol=2e-2)


@pytest.mark.L0
def test_a_compact_transposed_buffer_is_re_described_by_capacity():
    """Capacity accepts compact storage with non-permutable extents, but not a gapped view."""
    from cudnn import _pybind_module as native_mod
    from cudnn.datatypes import _dlpack_code_bits, _dlpack_lanes

    shape, strides = [1, 24, 64], [24 * 64, 64, 1]
    dtype = cudnn.data_type.BFLOAT16
    code, bits = _dlpack_code_bits(dtype)
    layout = native_mod.DeclaredLayout(1)
    layout.set(0, shape, strides, 2, code, bits, _dlpack_lanes(dtype))

    transposed = torch.empty(32, 48, dtype=torch.bfloat16, device="cuda").transpose(0, 1)
    pack = native_mod.VariantPackNative(1)
    assert pack.read_from({1: transposed}, [1]) == []
    assert pack.describe_from(layout, []) == [0]
    assert list(pack.shape(0)) == shape and list(pack.stride(0)) == strides

    gapped = torch.empty(48, 64, dtype=torch.bfloat16, device="cuda")[:, ::2]
    pack = native_mod.VariantPackNative(1)
    assert pack.read_from({1: gapped}, [1]) == []
    assert pack.describe_from(layout, []) == []
    assert list(pack.shape(0)) == list(gapped.shape) and list(pack.stride(0)) == list(gapped.stride())


@pytest.mark.L0
def test_an_equal_shaped_storage_view_of_a_non_dense_declaration_is_read_as_declared():
    """With S == H, TransformerEngine's (B, S, H, D) storage slice has the shape of its (B, H, S, D) declaration. When the
    declaration spells non-dense strides and the buffer addresses exactly its elements, the declaration names the axes
    (as on the backend); under a dense declaration an equal-shaped transposed view keeps its own strides."""
    storage = torch.randn(1, K, M, dtype=torch.bfloat16, device="cuda")  # square: the bound shape equals the declared one
    declared = storage.transpose(1, 2)  # (1, M, K), strides (MK, 1, M)
    b = torch.randn(1, K, N, dtype=torch.bfloat16, device="cuda")
    c = torch.empty(1, M, N, dtype=torch.bfloat16, device="cuda")
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    A, B = g.tensor_like(declared), g.tensor_like(b)
    C = g.matmul(A=A, B=B)
    C.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    pack = g._normalize(g._uid_to_data({A: storage, B: b, C: c}), ws)
    i = pack.index_of(A)
    assert list(pack.native.shape(i)) == [1, M, K] and list(pack.native.stride(i)) == [M * K, 1, M]
    assert i in pack.graph_described
    c.zero_()
    g.execute({A: storage, B: b, C: c}, ws)
    torch.cuda.synchronize()
    torch.testing.assert_close(c.float(), declared.float() @ b.float(), atol=0.5, rtol=2e-2)

    g, vp, (_, b, c) = _matmul_graph()  # dense declaration: the caller's strides carry the axes
    A, B, C = vp.keys()
    transposed = torch.randn(1, K, M, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    pack = g._normalize(g._uid_to_data({A: transposed, B: b, C: c}), ws)
    i = pack.index_of(A)
    assert list(pack.native.stride(i)) == [M * K, 1, M] and i not in pack.graph_described


@pytest.mark.L0
def test_a_buffer_too_small_for_the_declaration_keeps_its_own_description():
    g, vp, (a, b, c) = _matmul_graph()
    A, B, C = vp.keys()
    ws = torch.empty(1, dtype=torch.uint8, device="cuda")
    half = a[:, : M // 2, :]  # a strided view spanning fewer slots than [1, M, K]
    pack = g._normalize(g._uid_to_data({A: half, B: b, C: c}), ws)
    i = pack.index_of(A)
    assert list(pack.native.shape(i)) == [1, M // 2, K] and i not in pack.graph_described


@pytest.mark.L0
def test_a_narrower_buffer_covering_the_slot_count_but_not_the_bytes_is_not_re_described():
    g, vp, (a, b, c) = _matmul_graph()
    A, B, C = vp.keys()
    ws = torch.empty(1, dtype=torch.uint8, device="cuda")
    as_bytes = torch.empty(a.numel(), dtype=torch.uint8, device="cuda")  # as many SLOTS as [1, M, K] bf16, half the bytes
    pack = g._normalize(g._uid_to_data({A: as_bytes, B: b, C: c}), ws)
    i = pack.index_of(A)
    assert list(pack.native.shape(i)) == [a.numel()] and i not in pack.graph_described


@pytest.mark.L0
def test_a_buffer_of_the_declared_width_is_read_as_the_declared_dtype():
    """FlashInfer binds packed fp4 as uint8 and the e4m3 scale blob as uint8:
    the declaration names the dtype, the buffer only has to be as wide. A
    byte blob covering a bf16 output is re-described as that output, dtype
    included; a too-small buffer keeps its own dtype and description. Exercised
    at the native level, where the rule lives; the FlashInfer-shaped GEMM suite
    runs the whole graph with these bindings."""
    from cudnn import _pybind_module as native_mod
    from cudnn.datatypes import _dlpack_code_bits, _dlpack_lanes

    fp4, bf16 = cudnn.data_type.FP4_E2M1, cudnn.data_type.BFLOAT16
    assert (_dlpack_code_bits(fp4), _dlpack_lanes(fp4)) == ((17, 4), 2)  # spelled as torch exports float4_e2m1fn_x2
    bf16_dl = (*_dlpack_code_bits(bf16), _dlpack_lanes(bf16))
    layout = native_mod.DeclaredLayout(4)
    layout.set(0, [1, M, K // 2], [M * K // 2, K // 2, 1], 1, 17, 4, 2)  # fp4 [1, M, K] declared, in storage slots
    layout.set(1, [1, M, K // 2], [M * K // 2, K // 2, 1], 1, 17, 4, 2)
    layout.set(2, [1, M, N], [M * N, N, 1], 2, *bf16_dl)  # bf16 [1, M, N]
    layout.set(3, [1, M, N], [M * N, N, 1], 2, *bf16_dl)
    a_u8 = torch.zeros(M, K // 2, device="cuda", dtype=torch.uint8)  # what FlashInfer binds: other extents, same width
    a_u8_declared = torch.zeros(1, M, K // 2, device="cuda", dtype=torch.uint8)  # the declared storage extents already
    c_bytes = torch.empty(1, M, N, device="cuda", dtype=torch.bfloat16).view(torch.uint8)  # a byte blob covering the output
    c_small = torch.empty(1, M, N, device="cuda", dtype=torch.uint8)  # the declared extents at half the width: too small
    pack = native_mod.VariantPackNative(4)
    assert pack.read_from({1: a_u8, 2: a_u8_declared, 3: c_bytes, 4: c_small}, [1, 2, 3, 4]) == []
    assert pack.describe_from(layout, []) == [0, 2]  # extents re-described: the 2-D fp4 buffer and the byte blob
    assert list(pack.shape(0)) == [1, M, K // 2] and pack.dtype(0) == (17, 4)
    assert list(pack.shape(1)) == [1, M, K // 2] and pack.dtype(1) == (17, 4)  # dtype reinterpreted even when the extents already matched
    assert list(pack.shape(2)) == [1, M, N] and pack.dtype(2) == bf16_dl[:2]  # the blob became the declared output
    slot = pack.operand(0, 0)  # what an engine is handed: one byte per fp4 x2 slot, spelled as torch spells it
    assert slot.dtype == "float4_e2m1fn_x2" and slot.element_size() == 1 and slot.nbytes == M * K // 2
    assert list(pack.shape(3)) == [1, M, N] and pack.dtype(3) == (1, 8)  # too small: its own dtype and description stand
    x2 = getattr(torch, "float4_e2m1fn_x2", None)
    if x2 is not None:  # torch's own spelling arrives as the same dtype and is left alone
        pack = native_mod.VariantPackNative(4)
        pack.read_from({1: a_u8.view(x2)}, [1])
        assert pack.describe_from(layout, []) == [0] and pack.dtype(0) == (17, 4)
    # override_shapes: a buffer SMALLER than the declaration (a cache-M graph run
    # at a smaller M) is too small to re-describe, but the override names the
    # declared tensor at this call's size -- dtype included, when as wide
    pack = native_mod.VariantPackNative(4)
    pack.read_from({1: torch.zeros(M // 2, K // 2, device="cuda", dtype=torch.uint8)}, [1])
    assert pack.describe_from(layout, []) == [] and pack.dtype(0) == (1, 8)
    pack.override_operand(0, [1, M // 2, K // 2], [M * K // 4, K // 2, 1], 17, 4, 2)
    assert list(pack.shape(0)) == [1, M // 2, K // 2] and pack.dtype(0) == (17, 4)
    pack.override_operand(0, [1, M // 2, K // 2], [M * K // 4, K // 2, 1], *bf16_dl)  # a wider dtype: the buffer's stands
    assert pack.dtype(0) == (17, 4)


@pytest.mark.L0
def test_a_producer_whose_elements_are_not_whole_bytes_is_counted_packed_and_never_re_described():
    """The native reader counts the whole bytes a producer's packed bits fill, and a producer whose element is not a
    whole number of bytes is never read as the declaration, however many elements it has; a count that does not fit
    holds nothing.  Metadata only: nothing is launched."""
    from cudnn import _pybind_module as native_mod

    shape, strides = [2, 2, 64, 128], [16384, 8192, 128, 1]
    need = 4 * 2 * 2 * 64 * 128
    layout = native_mod.DeclaredLayout(1)
    layout.set(0, shape, strides, 4, 2, 32, 1)  # float32
    ptr = torch.zeros(shape, device="cuda").data_ptr()

    def read(count, code, bits, steps=()):
        pack = native_mod.VariantPackNative(1)
        assert pack.read_from({1: native_mod.make_operand_buffer(ptr, [count], code, bits, 0, list(steps))}, [1]) == []
        return pack

    for code, bits, count, held in (
        (17, 4, need, need // 2),  # the declaration's bytes as elements: half the bytes
        (17, 4, 2 * need, need),
        (17, 4, need + 1, need // 2),
        (2, 12, need // 2, 3 * need // 4),
        (2, 12, need, 3 * need // 2),
        (6, 1, need, need // 8),
        (2, 6, need, 3 * need // 4),
        (2, 0, need, 0),
        (0, 31, need // 4, 31 * need // 32),  # as many elements as the declaration, a bit short each
        (0, 25, need // 4, 25 * need // 32),
    ):
        for steps in ((), (1,)):
            pack = read(count, code, bits, steps)
            assert pack.observed_bytes(0) == held, (code, bits, count)
            assert pack.describe_from(layout, []) == [] and list(pack.shape(0)) == [count] and pack.dtype(0) == (code, bits)
            pack.override_operand(0, shape, strides, 2, 32, 1)
            assert pack.dtype(0) == (code, bits)  # the override's extents, never its dtype
    for code, bits, count in ((1, 8, need), (2, 32, need // 4), (1, 16, need // 2)):  # whole bytes, enough of them
        pack = read(count, code, bits)
        assert pack.observed_bytes(0) == need and pack.describe_from(layout, []) == [0]
        assert list(pack.shape(0)) == shape and pack.dtype(0) == (2, 32)
    for code, bits, count in ((1, 8, need - 1), (2, 32, need // 4 - 1)):
        pack = read(count, code, bits)
        assert pack.observed_bytes(0) < need and pack.describe_from(layout, []) == []
    for bits in (25, 31):  # the declared extents at almost the declared width: never the declared dtype
        pack = native_mod.VariantPackNative(1)
        pack.read_from({1: native_mod.make_operand_buffer(ptr, shape, 0, bits, 0)}, [1])
        assert pack.observed_bytes(0) == bits * need // 32 and pack.describe_from(layout, []) == [] and pack.dtype(0) == (0, bits)
        pack.override_operand(0, shape, strides, 2, 32, 1)
        assert pack.dtype(0) == (0, bits)
    for extents, steps, held in (
        ([2, need], [2 * need - 1, 0], 8 * need),  # two elements a long way apart, each expanded: not the bytes between
        ([2, 2], [-1, 3], 16),
        ([-1, need // 4], [need // 4, 1], 0),  # a negative extent holds nothing
    ):
        pack = native_mod.VariantPackNative(1)
        pack.read_from({1: native_mod.make_operand_buffer(ptr, extents, 2, 32, 0, steps)}, [1])
        assert pack.observed_bytes(0) == held and pack.describe_from(layout, []) == [] and list(pack.shape(0)) == extents
    short = torch.zeros(need // 8, device="cuda")  # half the bytes
    pack = native_mod.VariantPackNative(1)
    pack.read_from({1: short}, [1])
    pack.override_operand(0, shape, strides, 2, 32, 1)  # described as the declaration by an override
    again = native_mod.VariantPackNative(1)
    again.read_from({1: pack.operand(0, 0)}, [1])  # the pack's own view of it, bound again
    assert list(again.shape(0)) == shape and again.observed_bytes(0) == need // 2
    empty = native_mod.DeclaredLayout(1)
    empty.set(0, [0, 64], [64, 1], 4, 2, 32, 1)
    pack = native_mod.VariantPackNative(1)
    pack.read_from({1: torch.zeros(0, device="cuda")}, [1])
    assert pack.describe_from(empty, []) == [0] and list(pack.shape(0)) == [0, 64]  # an empty buffer for an empty declaration
    pack = read(2**62, 2, 32)  # 2**64 bytes
    assert pack.observed_bytes(0) == 0 and pack.describe_from(layout, []) == [] and pack.dtype(0) == (2, 32)
    assert native_mod.read_buffer_extent(native_mod.make_operand_buffer(ptr, [need], 17, 4, 0)) == (ptr, need // 2)
    assert native_mod.read_buffer_extent(native_mod.make_operand_buffer(ptr, [2**62], 2, 32, 0)) == (ptr, 0)


@pytest.mark.L0
def test_storage_geometry_packs_fp4_two_per_slot():
    from cudnn.graph_types import storage_geometry as _storage_geometry

    bf16, fp4 = cudnn.data_type.BFLOAT16, cudnn.data_type.FP4_E2M1
    assert _storage_geometry([1, 256, 256], [65536, 256, 1], bf16) == ((1, 256, 256), (65536, 256, 1))
    # row-major A [1, M, K]: K halves, the outer strides halve with it
    assert _storage_geometry([1, 256, 256], [65536, 256, 1], fp4) == ((1, 256, 128), (32768, 128, 1))
    # column-major B [1, K, N] (stride 1 on K): K halves, N's stride halves
    assert _storage_geometry([1, 256, 512], [131072, 1, 256], fp4) == ((1, 128, 512), (65536, 1, 128))
    assert _storage_geometry([1, 256, 255], [65280, 255, 1], fp4) is None  # no slot geometry spells an odd extent
    # a singleton axis may carry stride 1 too; the packed axis is the one with the even extent above one
    assert _storage_geometry([1, 256, 256], [1, 256, 1], fp4) == ((1, 256, 128), (1, 128, 1))


@pytest.mark.L0
def test_a_bare_address_for_an_fp4_tensor_is_lent_the_storage_geometry():
    """A bare address borrows the declaration; for fp4 that is the x2 SLOT
    geometry, so an engine's per-slot packing factor applies to it like to any
    typed buffer (the caller guarantees the allocation covers the bytes)."""
    g = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    a = g.tensor(name="a", dim=[1, 256, 256], stride=[65536, 256, 1], data_type=cudnn.data_type.FP4_E2M1)
    b = g.tensor(name="b", dim=[1, 256, 512], stride=[131072, 1, 256], data_type=cudnn.data_type.FP4_E2M1)
    _, ta, _ = g._describe(0x1000, a.get_uid())
    _, tb, _ = g._describe(0x2000, b.get_uid())
    assert (tuple(ta.dim), tuple(ta.stride)) == ((1, 256, 128), (32768, 128, 1))
    assert (tuple(tb.dim), tuple(tb.stride)) == ((1, 128, 512), (65536, 1, 128))


@pytest.mark.L0
@pytest.mark.parametrize("capacity", [512, 2560])
@pytest.mark.parametrize("rank", [1, 3])
def test_reordered_scale_blob_keeps_physical_capacity(capacity, rank):
    from cudnn.datatypes import _dlpack_code_bits

    g = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    token = g.tensor(name="token", dim=[1, 137, 128], stride=[137 * 128, 128, 1], data_type=cudnn.data_type.FP8_E4M3)
    scale = g.tensor(
        name="scale",
        dim=[1, 256, 4],
        stride=[1024, 4, 1],
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    g.block_scale_dequantize(token, scale, block_size=[1, 32]).set_output(True).set_data_type(cudnn.data_type.FLOAT)
    shape = (capacity,) if rank == 1 else (1, capacity // 4, 4)
    blob = torch.empty(shape, dtype=torch.uint8, device="cuda")
    pack = g._normalize({scale.get_uid(): blob}, None)
    slot = pack.index_of(scale)
    operand = pack.operand(slot)
    assert operand.numel() * operand.element_size() == capacity
    assert tuple(operand.shape) == ((1, capacity, 1) if rank == 1 else shape)
    assert slot not in pack.graph_described
    assert operand.data_ptr() == blob.data_ptr()
    assert pack.native.dtype(slot) == _dlpack_code_bits(cudnn.data_type.FP8_E8M0)


@pytest.mark.L0
@pytest.mark.parametrize("capacity", [4096, 4097])
def test_reordered_batched_flat_scale_blob_preserves_batch_count(capacity):
    g = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    scale = g.tensor(name="scale", dim=[4, 128, 4], stride=[512, 4, 1], data_type=cudnn.data_type.FP8_E8M0, reordering_type=cudnn.tensor_reordering.F8_128x4)
    token = g.tensor(name="token", dim=[4, 128, 128], stride=[16384, 128, 1], data_type=cudnn.data_type.FP8_E4M3)
    g.block_scale_dequantize(token, scale, block_size=[1, 32]).set_output(True).set_data_type(cudnn.data_type.FLOAT)
    blob = torch.empty(capacity, dtype=torch.uint8, device="cuda")
    pack = g._normalize({scale.get_uid(): blob}, None)
    operand = pack.operand(pack.index_of(scale))
    assert list(operand.shape) == ([4, capacity // 4, 1] if capacity % 4 == 0 else [capacity])
    assert list(operand.stride()) == ([capacity // 4, 1, 1] if capacity % 4 == 0 else [1])
    assert operand.numel() == capacity
    assert operand.data_ptr() == blob.data_ptr()


@pytest.mark.L0
@pytest.mark.parametrize("stride", [(1023, 0), (1024, 1), (1, 2)])
def test_reordered_scale_blob_keeps_noncontiguous_view(stride):
    g = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    scale = g.tensor(name="scale", dim=[1, 128, 4], stride=[512, 4, 1], data_type=cudnn.data_type.FP8_E8M0, reordering_type=cudnn.tensor_reordering.F8_128x4)
    token = g.tensor(name="token", dim=[1, 128, 128], stride=[16384, 128, 1], data_type=cudnn.data_type.FP8_E4M3)
    g.block_scale_dequantize(token, scale, block_size=[1, 32]).set_output(True).set_data_type(cudnn.data_type.FLOAT)
    blob = torch.empty(2048, dtype=torch.uint8, device="cuda").as_strided((2, 512), stride)
    pack = g._normalize({scale.get_uid(): blob}, None)
    slot = pack.index_of(scale)
    operand = pack.operand(slot)
    assert tuple(operand.shape) == tuple(blob.shape)
    assert tuple(operand.stride()) == stride
    assert slot not in pack.graph_described
    assert operand.data_ptr() == blob.data_ptr()


@pytest.mark.L0
def test_override_many_matches_the_per_operand_path():
    """The single-crossing override (``VariantPackNative.override_many``) must land exactly where the
    per-operand Python path did: storage-slot geometry (fp4 packing), the axis-order permutation against
    the buffer's EFFECTIVE strides (an omitted stride vector is compact row-major, not "no strides"),
    and the declared dtype when the slots are as wide. Differential over producers with and without
    strides, a column-major declaration, fp4 packing, singleton axes and a dtype-only declaration."""
    from cudnn import _pybind_module as native_mod
    from cudnn._pygraph import _in_axis_order_of
    from cudnn.datatypes import _dlpack_code_bits, _dlpack_lanes
    from cudnn.graph_types import storage_geometry

    bf16, fp4 = cudnn.data_type.BFLOAT16, cudnn.data_type.FP4_E2M1
    bf16_dl = (*_dlpack_code_bits(bf16), _dlpack_lanes(bf16))
    fp4_dl = (*_dlpack_code_bits(fp4), _dlpack_lanes(fp4))
    ptr = 0x10000
    # (declared geometry or None, declared dtype, producer shape, producer stride or () for omitted, override shape, override stride)
    cases = [
        (([1, 8, 8], [64, 1, 8]), bf16, (1, 8, 8), (), [1, 4, 8], [64, 1, 8]),  # omitted strides, column-major declaration
        (([1, 8, 8], [64, 1, 8]), bf16, (1, 8, 8), (64, 8, 1), [1, 4, 8], [64, 1, 8]),  # the same, strides spelled out
        (([1, 8, 8], [64, 8, 1]), bf16, (1, 8, 8), (), [1, 4, 8], [32, 8, 1]),  # row-major: identity permutation
        (([1, 8, 8], [64, 8, 1]), fp4, (1, 8, 4), (), [1, 4, 8], [32, 8, 1]),  # fp4: unit-stride extent halves, other strides halve
        (([2, 1, 8], [8, 8, 1]), bf16, (2, 1, 8), (8, 8, 1), [1, 1, 8], [8, 8, 1]),  # singleton / tied-stride axis
        (None, bf16, (8, 8), (8, 1), [4, 8], [8, 1]),  # dtype-only declaration (no storage geometry)
        # Equal axis order need not mean equal strides or equal tie groups.
        (None, bf16, (2, 3, 4), (1, 1, 0), [2, 3, 4], [8, 4, 0]),
        # Breaking a stable tie in the opposite order must still permute.
        (None, bf16, (2, 3, 4), (1, 1, 0), [2, 3, 4], [4, 8, 0]),
        (None, bf16, (2, 3, 4), (1, 4, 8), [2, 3, 4], [4, 8, 1]),  # non-self-inverse permutation
        (None, bf16, (2,) * 8, (4, 4, 3, 2, 1, 1, 0, 0), list(range(2, 10)), [16, 8, 7, 6, 5, 4, 2, 1]),
        (None, bf16, (2,) * 9, (4, 4, 3, 2, 1, 1, 0, 0, 0), list(range(2, 11)), [1, 2, 4, 5, 6, 7, 8, 16, 32]),
    ]
    for decl, dtype, pshape, pstride, oshape, ostride in cases:
        dl = (*_dlpack_code_bits(dtype), _dlpack_lanes(dtype))
        layout = native_mod.DeclaredLayout(1)
        if decl is not None:
            st = storage_geometry(decl[0], decl[1], dtype)
            layout.set(0, list(st[0]), list(st[1]), 1 if dtype == fp4 else 2, *dl)
        else:
            layout.set_dtype(0, *dl)
        # a producer whose own dtype is a byte (FlashInfer-style blob) so the declared dtype applies when as wide
        own = (1, 8, 1) if dtype == fp4 else dl
        old, new = native_mod.VariantPackNative(1), native_mod.VariantPackNative(1)
        for pk in (old, new):
            pk.set_operand(0, ptr, tuple(pshape), tuple(pstride), *own, -1, 2, 0)
        # the per-operand path as _normalize wrote it before
        storage = storage_geometry(oshape, ostride, dtype)
        old.override_operand(0, *_in_axis_order_of(storage[0], storage[1], old.stride(0)), *dl)
        new.override_many(layout, [0], [list(oshape)], [list(ostride)])
        assert (list(new.shape(0)), list(new.stride(0)), new.dtype(0)) == (list(old.shape(0)), list(old.stride(0)), old.dtype(0)), (
            decl,
            dtype,
            pshape,
            pstride,
            (list(new.shape(0)), list(new.stride(0))),
            (list(old.shape(0)), list(old.stride(0))),
        )
    # an odd fp4 extent has no storage geometry: both paths refuse it
    layout = native_mod.DeclaredLayout(1)
    layout.set(0, [1, 8, 4], [32, 4, 1], 1, *fp4_dl)
    pk = native_mod.VariantPackNative(1)
    pk.set_operand(0, ptr, (1, 8, 4), (), 1, 8, 1, -1, 2, 0)
    assert storage_geometry([1, 8, 7], [56, 7, 1], fp4) is None
    with pytest.raises(ValueError, match="fp4"):
        pk.override_many(layout, [0], [[1, 8, 7]], [[56, 7, 1]])


# ---------------------------------------------------------------------------
# A lazy negative view carries its sign only in producer metadata. The binding
# boundary must reject it before converting to raw pointers: both engines read
# bytes, so the sign would otherwise be lost silently (the backend returned the
# un-negated product).
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("form", ["mapping", "ordered"])
def test_negative_view_is_rejected_at_the_common_binding_boundary(form):
    g, vp, (a, b, c) = _matmul_graph()
    A, B, C = vp.keys()
    handle = cudnn.create_handle()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    bad = dict(vp)
    bad[B] = torch._neg_view(b)
    c.fill_(float("nan"))
    with pytest.raises(ValueError, match=f"uid {B.get_uid()}.*negative bit"):
        if form == "mapping":
            g.execute(bad, ws, handle=handle)
        else:
            g.execute(list(bad.values()), ws, handle=handle, tensor_uids=[t.get_uid() for t in bad])
    # Rejected while binding: no backend launch and no output write.
    assert torch.isnan(c).all()
    # The resolved copy is a distinct tensor with negated values; it runs.
    bad[B] = torch._neg_view(b).resolve_neg()  # negated values, materialized
    g.execute(bad, ws, handle=handle)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, (-(a.float() @ b.float())).to(torch.bfloat16), atol=0.2, rtol=0.05)


@pytest.mark.L0
def test_negative_view_rejected_by_raw_pointer_and_normalize_boundaries():
    """Both intermediate routes `execute` can take reject before pointer extraction."""
    g, vp, (a, b, c) = _matmul_graph()
    A, B, C = vp.keys()
    bad = dict(vp)
    bad[B] = torch._neg_view(b)
    with pytest.raises(ValueError, match=f"uid {B.get_uid()}.*negative bit"):
        g._normalize(g._uid_to_data(bad), None)
    with pytest.raises(ValueError, match=f"uid {B.get_uid()}.*negative bit"):
        g._native_var_pack(g._uid_to_data(bad), None)
    # Unused bindings stay ignored, as for every other caller-contract rule.
    unused = dict(vp)
    unused[987654321] = torch._neg_view(b)
    pack = g._normalize(g._uid_to_data(unused), None)
    assert pack.index_of(B) is not None


def _sdpa_device_scale_graph(b=1, h=2, s=128, d=64):
    """A causal SDPA forward graph with a device-resident attn_scale, and its buffers."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(b, h, s, d, dtype=torch.bfloat16, device="cuda") for _ in range(3))
    scale = torch.full((1, 1, 1, 1), d**-0.5, dtype=torch.float32, device="cuda")
    o = torch.empty_like(q)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q, K, V = g.tensor_like(q), g.tensor_like(k), g.tensor_like(v)
    S = g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=False)
    O, _ = g.sdpa(Q, K, V, attn_scale=S, generate_stats=False, diagonal_band_right_bound=0)
    O.set_output(True).set_dim(tuple(o.shape)).set_stride(tuple(o.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    return g, (Q, K, V, S, O), (q, k, v, scale, o), ws


def _sdpa_reference(q, k, v, scale):
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    return torch.softmax(s, -1) @ v.float()


class _ArrayInterfaceView:
    """A producer read by the python fallback (no DLPack exchange vtable) that reports torch's lazy negative bit."""

    def __init__(self, t):
        self._t = t
        self.__cuda_array_interface__ = t.__cuda_array_interface__

    def is_neg(self):
        return True


@pytest.mark.L0
@pytest.mark.parametrize("operand", ["q", "scale", "scale_fallback"])
def test_a_lazy_negative_view_is_refused_and_its_resolved_copy_runs(operand):
    """A torch view with the lazy negative bit shares memory with the un-negated values; DLPack exports that memory
    without the bit, so execute would read the opposite sign. It is refused before any launch, naming the tensor's uid,
    and its ``resolve_neg()`` copy runs at the negated value."""
    g, (Q, K, V, S, O), (q, k, v, scale, o), ws = _sdpa_device_scale_graph()
    pack = {Q: q, K: k, V: v, S: scale, O: o}
    node, base = (Q, q) if operand == "q" else (S, scale)
    if operand != "q":
        # The stored scale is negative, so the negated view (and its resolved copy) is the positive scale: the backend
        # gives NaN for a device-resident attn_scale <= 0 (a documented limitation), and on some parts it serves this graph.
        scale.neg_()
    view = base._neg_view()
    assert view.is_neg() and view.data_ptr() == base.data_ptr()
    pack[node] = _ArrayInterfaceView(base) if operand == "scale_fallback" else view
    o.fill_(float("nan"))
    with pytest.raises(ValueError, match=f"uid {node.get_uid()}.*negative bit"):
        g.execute(pack, ws)
    torch.cuda.synchronize()
    assert o.isnan().all(), "a refused execute launched"
    pack[node] = view.resolve_neg()
    g.execute(pack, ws)
    torch.cuda.synchronize()
    want = _sdpa_reference(-q if operand == "q" else q, k, v, -scale if operand != "q" else scale)
    assert (operand == "q") or (-scale).item() > 0
    torch.testing.assert_close(o.float(), want, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
def test_a_lazy_conjugate_view_is_refused_by_the_native_reader():
    """The conjugate bit of a complex view is the same trap for the imaginary part; a plain complex tensor reads."""
    from cudnn import _pybind_module as native_mod

    z = torch.ones(2, dtype=torch.complex64, device="cuda")
    pack = native_mod.VariantPackNative(1)
    with pytest.raises(ValueError, match="uid 7.*conjugate bit"):
        pack.read_from({7: z.conj()}, [7])
    pack = native_mod.VariantPackNative(1)
    assert pack.read_from({7: z.conj().resolve_conj()}, [7]) == []


_PAST_THE_TYPE_CACHE = """
import torch
from cudnn import _pybind_module as native_mod

# More producer types than the reader's per-type cache holds: the last ones are read without a cache slot.
kinds = [type(f"Throwaway{i}", (torch.Tensor,), {}) for i in range(12)]
for kind in kinds:
    base = torch.ones(2).as_subclass(kind)
    view = base._neg_view()
    assert type(view) is kind and view.is_neg(), (type(view), view.is_neg())
    try:
        native_mod.VariantPackNative(1).read_from({3: view}, [3])
    except ValueError as e:
        assert "uid 3" in str(e) and "negative bit" in str(e), e
    else:
        raise AssertionError(f"{kind.__name__}: a negated view was read")
    assert native_mod.VariantPackNative(1).read_from({3: view.resolve_neg()}, [3]) == []
print("ok")
"""


@pytest.mark.L0
def test_a_lazy_negative_view_is_refused_past_the_type_cache():
    """The refusal holds for a producer type the reader's per-type cache has no slot for. Run in a fresh interpreter:
    the throwaway types would otherwise occupy this process's cache slots for every later test."""
    import subprocess
    import sys

    run = subprocess.run([sys.executable, "-c", _PAST_THE_TYPE_CACHE], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and run.stdout.strip().endswith("ok"), run.stdout + run.stderr


@pytest.mark.L0
def test_every_python_plan_refuses_a_lazy_negative_operand_in_both_pack_forms():
    """A python plan that is handed the caller's uid map unread refuses a lazy negative view as the plans that read a
    normalized pack do, in the map form and the ordered form alike, and runs the resolved copy as it runs the explicitly
    negated tensor. Swept over every python plan this device builds for an RMSNorm forward graph."""
    from cudnn.engines import manifest
    from cudnn.engines.engine_ids import is_backend_engine

    torch.manual_seed(0)
    rows, hidden = 64, 1024
    x = torch.randn(rows, hidden, 1, 1, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(1, hidden, 1, 1, dtype=torch.bfloat16, device="cuda")
    eps = torch.full((1, 1, 1, 1), 1e-5, dtype=torch.float32)
    y = torch.empty_like(x)
    g = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    X, W, E = g.tensor_like(x), g.tensor_like(w), g.tensor_like(eps)
    Y, _ = g.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=X, scale=W, bias=None, epsilon=E)
    Y.set_output(True).set_dim(tuple(y.shape)).set_stride(tuple(y.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    nodes = (X, W, E, Y)
    uids = [t.get_uid() for t in nodes]
    served = []
    for engine in manifest.engines_for(g):
        if is_backend_engine(engine.engine_id):
            continue
        try:
            g.create_execution_plan(engine.engine_id, {})
            index = g.get_execution_plan_count() - 1
            g.build_plan_at_index(index)
        except (cudnn.cudnnGraphNotSupportedError, NotImplementedError, ValueError):
            continue
        ws = torch.empty(max(g.get_workspace_size_plan_at_index(index), 1), dtype=torch.uint8, device="cuda")

        def run(inp, form):
            bound = [inp, w, eps, y]
            if form == "map":
                g.execute_plan_at_index(dict(zip(uids, bound)), ws, index=index)
            else:
                g.execute_plan_at_index(bound, ws, index=index, tensor_uids=uids)
            torch.cuda.synchronize()

        run(torch.neg(x), "map")
        want = y.clone()
        for form in ("map", "ordered"):
            y.fill_(123)
            with pytest.raises(ValueError, match=f"uid {X.get_uid()}.*negative bit"):
                run(x._neg_view(), form)
            assert torch.all(y == 123).item(), f"{engine.name} ({form}): a refused execute launched"
        run(x._neg_view().resolve_neg(), "map")
        torch.testing.assert_close(y, want, atol=0, rtol=0)
        served.append(engine.name)
    if not served:
        pytest.skip("this device builds no python plan for the RMSNorm graph")
