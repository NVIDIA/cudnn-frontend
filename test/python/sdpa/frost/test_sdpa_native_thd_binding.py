# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Metadata-only differential contracts for the native f16 THD binder.

The Python binder is an explicit reference here, never an exception-driven
production fallback for native plans. No test pins a heuristic or timing.
"""

import sdpa_binding_reference as binding_reference

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import cudnn
from cudnn.sdpa.fwd import prepared as prep

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def _fixture(dtype="bfloat16", layout="NH", rank=4):
    s = binding_reference.ReferenceThdLaunchSpec()
    s.b, s.qh, s.kh, s.d_qk, s.d_v = 4, 8, 2, 128, 128
    s.cga_tile_m = 512
    s.paged, s.has_sink, s.lse_padded = False, False, False
    s.has_lse, s.lse_head_major = layout is not None, layout == "HN"
    s.lse_head_stride, s.lse_stride = (16 if layout == "HN" else 0), None
    s.lse_stride_override = False
    s.device_index, s.lens_form = 0, 3
    s.total_q, s.total_kv, s.off_o_desc = 16, 512, 4096
    s.expect = dict.fromkeys(("q", "k", "v", "o"), dtype)
    s.decl = {name: (h, 128, h * 128, 128, 1, h * 128) for name, h in (("q", 8), ("k", 2), ("v", 2), ("o", 8))}
    # Model the existing half host ABI with one shared K/V table stride pair.
    # Hosts declaring a separate V slot are exercised independently below.
    s.order = sorted((prep._FILLED_AT_BUILD | prep._FILLED_PER_CALL) - {"table_v_strides"})
    s.index = {name: i for i, name in enumerate(s.order)}
    s.template = [None] * len(s.order)
    s.template[s.index["n_thd_units"]] = 32
    s.template[s.index["lse_ext"]] = s.lse_head_stride
    s.template[s.index["scale_softmax_log2"]] = 0.125
    s._geometry_cache, s.native = None, None
    s.owner = object()
    frames = []
    s.fn = lambda *frame: frames.append(frame)
    facts = {}
    for i, (name, h, sq) in enumerate((("q", 8, 4), ("k", 2, 128), ("v", 2, 128), ("o", 8, 4))):
        shape, strides = ((4, h, sq, 128), (sq * h * 128, 128, h * 128, 1)) if rank == 4 else ((4 * sq, h, 128), (h * 128, 128, 1))
        facts[name] = prep.BufferFacts(0x1000 * (i + 1), dtype, (2, 0), 4 * h * sq * 128, shape, strides)
    for i, role in enumerate(("q_lens", "kv_lens")):
        facts[role] = prep.BufferFacts(0x10000 + i * 0x1000, "int32", (2, 0), 5, (5,), (1,))
    if layout:
        shape, strides = ((1, 8, 16), (128, 16, 1)) if layout == "HN" else ((4, 8, 4, 1), (32, 1, 8, 1))
        facts["lse"] = prep.BufferFacts(0x20000, "float32", (2, 0), 128, shape, strides)
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    return s, facts, frames


def _native(s, facts, workspace=0x30000, stream=17):
    return s.native.bind(prep._native_pack_from_facts(facts), prep._NATIVE_THD_INDICES, workspace, stream)


def _physical_origin_fixture():
    from cudnn.sdpa.fwd.thd_origins import ROLES

    spec, facts, _ = _fixture()
    bits = (64, 32, 64, 32, 64)
    strides = (1024, 256, 256, 1024, 8)
    spec.origin_specs = tuple((i, 1, stride, width) for i, (stride, width) in enumerate(zip(strides, bits)))
    spec.native = cudnn._pybind_module._SdpaThdBinder(spec)
    for i, (role, width) in enumerate(zip(ROLES, bits)):
        facts[role] = prep.BufferFacts(0x50000 + i * 0x1000, f"int{width}", (2, 0), 5, (5,), (1,))
    return spec, facts, prep._NATIVE_THD_ROLES + ROLES


def test_physical_origin_binding_reobserves_all_five_ports():
    spec, facts, roles = _physical_origin_fixture()
    indices = tuple(range(len(roles)))
    first = spec.native.bind(prep._native_pack_from_facts(facts, roles), indices, 0x90000, 17)
    assert list(first) == binding_reference._bind_thd_python(spec, facts, 0x90000, 17, 17)
    changed = {name: fact._replace(ptr=fact.ptr + 0x100000) for name, fact in facts.items()}
    second = spec.native.bind(prep._native_pack_from_facts(changed, roles), indices, 0xA0000, 23)
    assert list(second) == binding_reference._bind_thd_python(spec, changed, 0xA0000, 23, 23)
    slot = spec.index["thd_origin_ptrs"]
    assert first[slot] == tuple(facts[name].ptr for name in roles[-5:])
    assert second[slot] == tuple(changed[name].ptr for name in roles[-5:])
    assert spec.template[slot] is None
    assert first[spec.index["stream"]] == 17
    assert second[spec.index["stream"]] == 23


@pytest.mark.parametrize("role", ["ragged_q", "ragged_k", "ragged_v", "ragged_o", "ragged_stats"])
@pytest.mark.parametrize("defect", ["missing", "dtype", "device", "short", "strided"])
def test_physical_origins_revalidate_after_warm_binding(role, defect):
    spec, facts, roles = _physical_origin_fixture()
    indices = tuple(range(len(roles)))
    spec.native.bind(prep._native_pack_from_facts(facts, roles), indices, 0x90000, 17)
    if defect == "missing":
        del facts[role]
    else:
        update = {"dtype": {"dtype": "float32"}, "device": {"device": (1, 0)}, "short": {"span": 4}, "strided": {"strides": (2,), "span": 9}}[defect]
        facts[role] = facts[role]._replace(**update)
    with pytest.raises(ValueError):
        spec.native.bind(prep._native_pack_from_facts(facts, roles), indices, 0x90000, 17)


def _reference(s, facts, workspace=0x30000, stream=17):
    return binding_reference._bind_thd_python(s, facts, workspace, stream, stream)


def test_ordered_thd_rebinds_storage_and_validates_workspace_before_launch():
    import torch

    from cudnn.engines.base import ExecutionContext
    from cudnn.sdpa._plan import _FrostSdpaPlan

    spec, facts, frames = _fixture()
    spec.scratch_bytes = 8192
    spec.quant = spec.origin_specs = None
    spec.native = cudnn._pybind_module._SdpaThdBinder(spec)
    native = cudnn._pybind_module
    roles = tuple(facts)
    uids = tuple(range(1, len(roles) + 1))
    layout = native.DeclaredLayout(len(roles))
    for i, role in enumerate(roles):
        fact = facts[role]
        code, bits = prep._buffers.DTYPES[fact.dtype]
        layout.set(i, fact.shape, fact.strides, fact.span * (bits // 8), code, bits)
    schema = native._OrderedBindingSchema(uids, layout, False)
    tensors = {role: SimpleNamespace(get_uid=lambda uid=uid: uid) for role, uid in zip(roles, uids)}
    binding = SimpleNamespace(
        **{role: tensors[role] for role in ("q", "k", "v", "o")},
        cu_seq_len_q=tensors["q_lens"],
        cu_seq_len_kv=tensors["kv_lens"],
        stats=tensors["lse"],
        bound_tensors=lambda: tensors.values(),
    )
    launch = prep.PreparedThdLaunch(spec, binding)
    plan = _FrostSdpaPlan("thd-test", SimpleNamespace(binding=binding, prepared=launch, workspace_bytes=spec.scratch_bytes))
    assert plan._ordered_native is spec.native
    graph = cudnn.pygraph()
    graph._ordered_binding_uids = uids
    graph._slot_of_uid = dict(zip(uids, range(len(uids))))

    def buffers(current):
        result = []
        for role, fact in current.items():
            shape = fact.shape
            if len(shape) == 4:
                b, h, s, d = shape
                shape = (b * s, h) if role == "lse" else (b * s, h, d)
            result.append(native.make_operand_buffer(fact.ptr, shape, *prep._buffers.DTYPES[fact.dtype], fact.device[1]))
        return tuple(result)

    def call(current, workspace, stream=17):
        return plan._execute_ordered(graph, schema, buffers(current), uids, workspace, None, None, None, stream)

    for offset, stream in ((0, 17), (2**33, 23)):
        current = {role: fact._replace(ptr=fact.ptr + offset) for role, fact in facts.items()}
        address = 0x30000 + offset
        expected = _reference(spec, current, address, plan._stream_handle(stream))
        assert int(expected[spec.index["stream"]]) == stream
        ws = native.make_operand_buffer(address, [spec.scratch_bytes], 1, 8, 0)
        result = call(current, ws, stream)
        frame = frames.pop()
        assert result is None
        assert list(frame) == expected
        for bad, message in (
            (None, "received none"),
            (native.make_operand_buffer(address, [0], 1, 8, 0), "got 0 bytes"),
            (native.make_operand_buffer(address, [spec.scratch_bytes - 1], 1, 8, 0), "got 8191 bytes"),
            (native.make_operand_buffer(address, [spec.scratch_bytes], 1, 8, 1), "workspace must be on CUDA device 0"),
        ):
            with pytest.raises(ValueError, match=message):
                call(current, bad, stream)
            assert not frames
        if hasattr(torch.Tensor, "__dlpack_c_exchange_api__"):
            # CPU storage has a valid pointer and enough bytes, but its device
            # must be rejected even after this schema has accepted CUDA storage.
            cpu_workspace = torch.empty(spec.scratch_bytes, dtype=torch.uint8, device="cpu")
            with pytest.raises(ValueError, match="workspace must be on CUDA device 0"):
                call(current, cpu_workspace, stream)
            assert not frames
        # Unknown-capacity raw pointers use the normal Python completion path;
        # the native entry must not launch before that path validates the call.
        result = call(current, address, stream)
        assert result[2] is None and not frames
        pack = graph._finish_ordered(schema, result, address, None)
        plan.execute(graph, pack, ExecutionContext(stream=stream, workspace=address))
        frame = frames.pop()
        assert list(frame) == expected
        result = call(current, ws, stream)
        frame = frames.pop()
        assert result is None
        assert list(frame) == expected


def _equal(s, facts, **kwargs):
    actual, reference = _native(s, facts, **kwargs), _reference(s, facts, **kwargs)
    assert (actual is None) == (reference is None)
    if actual is not None:
        assert list(actual) == reference
    return actual


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("rank", [3, 4])
def test_native_matches_python_contract(dtype, layout, rank):
    s, facts, _ = _fixture(dtype, layout, rank)
    _equal(s, facts)
    replacement = {name: f._replace(ptr=f.ptr + 0x100000) for name, f in facts.items()}
    replacement["q"] = replacement["q"]._replace(span=8 * s.qh * s.d_qk)
    first = _equal(s, facts)
    second = _equal(s, replacement, workspace=0x40000, stream=23)
    assert first[s.index["problem_size"]][3] == 16
    assert second[s.index["problem_size"]][3] == 8
    assert first[s.index["meta_ptr"]] == 0x30000
    assert second[s.index["meta_ptr"]] == 0x40000
    assert first[s.index["stream"]] == 17 and second[s.index["stream"]] == 23


def test_one_batch_token_view_binds_like_the_packed_buffer():
    """A (1, H, T, D) view of the token-packed buffer, as the backend plan accepts, binds the same frame as (T, H, D)."""
    s, facts, _ = _fixture(rank=3)
    packed = _equal(s, facts)
    views = {}
    for name in ("q", "k", "v", "o"):
        f = facts[name]
        tokens, h, d = f.shape
        views[name] = f._replace(shape=(1, h, tokens, d), strides=(tokens * h * d, d, h * d, 1))
    assert _equal(s, dict(facts, **views)) == packed
    other_batch = dict(facts, q=views["q"]._replace(shape=(2,) + views["q"].shape[1:]))
    with pytest.raises(ValueError):
        _reference(s, other_batch)
    with pytest.raises(ValueError):
        _native(s, other_batch)


@pytest.mark.parametrize(
    "role,updates",
    [
        ("q", {"device": (1, 0)}),
        ("q", {"device": (2, 1)}),
        ("q", {"dtype": "float32"}),
        ("q", {"ptr": 4097}),
        ("q", {"span": -1}),
        ("q", {"shape": (4, 7, 4, 128)}),
        ("q", {"shape": (4, 8, 4, 127)}),
        ("q", {"strides": (4096, 128, 1024, 2)}),
        ("q", {"strides": (4096, 129, 1032, 1)}),
        ("q", {"strides": (4096, 128, 1016, 1)}),
        ("q_lens", {"dtype": "int64"}),
        ("q_lens", {"device": (1, 0)}),
        ("q_lens", {"ptr": 0x10001}),
        ("q_lens", {"span": 4}),
        ("q_lens", {"shape": (6,), "span": 6}),
        ("q_lens", {"strides": (2,), "span": 9}),
        ("kv_lens", {"shape": (4,), "span": 4}),
        ("lse", {"dtype": "bfloat16"}),
        ("lse", {"ptr": 0x20001}),
        ("lse", {"device": (2, 1)}),
        ("lse", {"span": -1}),
        ("lse", {"strides": (32, 4, 1, 1)}),
    ],
)
def test_native_rejects_invalid_runtime_contract_without_fallback(role, updates, monkeypatch):
    s, facts, frames = _fixture()
    _equal(s, facts)  # rejection must still happen after a valid warm binding
    changed = dict(facts, **{role: facts[role]._replace(**updates)})
    with pytest.raises(ValueError):
        _reference(s, changed)
    monkeypatch.setattr(prep, "_bind_thd_python", lambda *args: pytest.fail("native plans must not fall back after a validation error"), raising=False)
    with pytest.raises(ValueError):
        _native(s, changed)
    assert frames == []


@pytest.mark.parametrize("role", ["q", "k", "v", "o", "q_lens", "kv_lens", "lse"])
def test_native_rejects_missing_roles(role):
    s, facts, _ = _fixture()
    del facts[role]
    with pytest.raises(ValueError):
        _native(s, facts)
    with pytest.raises(ValueError):
        _reference(s, facts)


def test_native_stats_and_workspace_contracts():
    s, facts, _ = _fixture(layout="HN")
    for updates in ({"span": 127}, {"shape": (1, 8, 15)}, {"strides": (128, 17, 1)}, {"strides": (128, 16, 2)}):
        changed = dict(facts, lse=facts["lse"]._replace(**updates))
        with pytest.raises(ValueError):
            _native(s, changed)
        with pytest.raises(ValueError):
            _reference(s, changed)
    with pytest.raises(ValueError, match="workspace must be 16-byte aligned"):
        _native(s, facts, workspace=0x30001)
    s0, facts0, _ = _fixture(layout=None)
    with pytest.raises(ValueError, match="without a Stats output"):
        _native(s0, dict(facts0, lse=facts["lse"]))
    with pytest.raises(ValueError, match="without a sink"):
        _native(s, dict(facts, sinks=facts["lse"]))


def _score_fixture(layout="NH", outputs=("score_max", "score_sum_exp")):
    """``_fixture`` with score outputs in Stats' layout (separate storage for each)."""
    s, facts, frames = _fixture(layout=layout)
    s.has_score_max, s.has_score_sum_exp = "score_max" in outputs, "score_sum_exp" in outputs
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    for i, role in enumerate(outputs):
        facts[role] = facts["lse"]._replace(ptr=0x60000 + i * 0x1000)
    return s, facts, frames


@pytest.mark.parametrize("outputs", [("score_max", "score_sum_exp"), ("score_max",), ("score_sum_exp",)], ids=["both", "max", "sum_exp"])
@pytest.mark.parametrize("layout", ["NH", "HN"])
def test_native_score_outputs_match_python_contract(layout, outputs):
    s, facts, _ = _score_fixture(layout, outputs)
    frame = _equal(s, facts)
    for i, role in enumerate(outputs):
        assert frame[s.index[role + "_ptr"]] == 0x60000 + i * 0x1000
    for role in {"score_max", "score_sum_exp"} - set(outputs):
        assert frame[s.index[role + "_ptr"]] is None


@pytest.mark.parametrize(
    "updates",
    [
        {"dtype": "bfloat16"},
        {"ptr": 0x60002},
        {"device": (2, 1)},
        {"shape": (1, 8, 15)},
        {"strides": (128, 17, 1)},
        {"span": 127},
        "missing",
    ],
)
def test_native_rejects_invalid_score_outputs(updates):
    s, facts, frames = _score_fixture("HN")
    _equal(s, facts)
    changed = dict(facts)
    if updates == "missing":
        del changed["score_sum_exp"]
    else:
        changed["score_sum_exp"] = facts["score_sum_exp"]._replace(**updates)
    with pytest.raises(ValueError):
        _reference(s, changed)
    with pytest.raises(ValueError):
        _native(s, changed)


def test_native_rejects_score_outputs_on_a_plan_without_them():
    s, facts, _ = _fixture(layout="NH")
    unexpected = dict(facts, score_max=facts["lse"]._replace(ptr=0x60000))
    with pytest.raises(ValueError, match="without score_max"):
        _native(s, unexpected)
    with pytest.raises(ValueError, match="without score_max"):
        _reference(s, unexpected)


def test_native_score_outputs_need_an_unpadded_stats_reference():
    s, _, _ = _fixture(layout="NH")
    s.has_score_max, s.lse_padded = True, True
    with pytest.raises(ValueError, match="unpadded Stats-layout reference"):
        cudnn._pybind_module._SdpaThdBinder(s)


@pytest.mark.parametrize("bind", [_native, _reference], ids=["native", "python"])
def test_head_major_padding_separates_logical_rows_from_storage(bind):
    s, facts, _ = _fixture(layout="HN")
    s.lse_head_stride = 32
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    # Sixteen packed Q rows, but 32 elements between heads. The producer
    # owns all padding; the logical descriptor need not count it as tokens.
    lse = facts["lse"]._replace(span=256, shape=(1, 8, 16), strides=(256, 32, 1))
    expected = bind(s, dict(facts, lse=lse._replace(shape=(1, 8, 32))))
    assert list(bind(s, dict(facts, lse=lse))) == list(expected)
    for bad in (lse._replace(span=255), lse._replace(shape=(1, 8, 15)), lse._replace(span=-1)):
        with pytest.raises(ValueError):
            bind(s, dict(facts, lse=bad))


def test_native_dynamic_batch_stride_capacity_and_empty_semantics():
    s, facts, _ = _fixture()
    for batch in (2, 4, 1, 4):
        changed = dict(facts)
        for role in ("q", "k", "v", "o"):
            f = facts[role]
            # Huge singleton/unused batch stride is legal and never narrowed.
            changed[role] = f._replace(shape=(batch, *f.shape[1:]), strides=(2**35, *f.strides[1:]))
        for role in ("q_lens", "kv_lens"):
            changed[role] = facts[role]._replace(shape=(batch + 1,), span=batch + 1)
        frame = _equal(s, changed)
        assert frame[s.index["problem_size"]][0] == batch
    for role in ("q", "o"):
        changed = dict(facts, **{role: facts[role]._replace(shape=(0,), strides=(1,), span=0)})
        assert _equal(s, changed) is None
    changed = dict(facts, k=facts["k"]._replace(shape=(0,), strides=(1,), span=0), v=facts["v"]._replace(shape=(0,), strides=(1,), span=0))
    frame = _equal(s, changed)
    assert frame[s.index["problem_size"]][4] == 1
    assert frame[s.index["k_ptr"]] == facts["q"].ptr
    assert frame[s.index["v_ptr"]] == facts["o"].ptr
    interleaved = dict(facts)
    for role in ("k", "v"):
        f = facts[role]
        interleaved[role] = f._replace(strides=(f.strides[0] * 2, f.strides[1], f.strides[2] * 2, 1), span=f.span * 2 - 256)
    _equal(s, interleaved)


def test_native_pack_uses_effective_dtype_but_observed_byte_capacity():
    s, facts, _ = _fixture(rank=3)
    pack = prep._native_pack_from_facts(facts)
    q = facts["q"]
    # An opaque uint8 producer is described as BF16, preserving its byte span.
    pack.set_operand(0, q.ptr, (q.span * 2,), (), 1, 8, 1, q.span * 2, 2, 0)
    declared = cudnn._pybind_module.DeclaredLayout(len(prep._NATIVE_THD_ROLES))
    declared.set(0, q.shape, q.strides, 2, 4, 16)
    pack.describe_from(declared, [])
    actual = s.native.bind(pack, prep._NATIVE_THD_INDICES, 0x30000, 17)
    assert list(actual) == _reference(s, facts)
    # A compact DLPack producer may spell strides as null/empty.
    pack.set_operand(0, q.ptr, q.shape, (), 4, 16, 1, q.span * 2, 2, 0)
    assert list(s.native.bind(pack, prep._NATIVE_THD_INDICES, 0x30000, 17)) == _reference(s, facts)


def test_native_launch_retains_owner_but_never_reuses_an_invocation_frame():
    s, facts, recorded = _fixture()

    def run(i):
        changed = {name: f._replace(ptr=f.ptr + i * 0x100000) for name, f in facts.items()}
        pack = prep._native_pack_from_facts(changed)
        assert s.native.execute(pack, prep._NATIVE_THD_INDICES, 0x30000 + i * 0x10000, 17 + i, 0.5 + i)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, range(8)))
    assert len(recorded) == 8
    for frame in recorded:
        i = frame[s.index["stream"]] - 17
        assert frame[s.index["q_ptr"]] == facts["q"].ptr + i * 0x100000
        assert frame[s.index["meta_ptr"]] == 0x30000 + i * 0x10000
        assert frame[s.index["scale_softmax_log2"]] == 0.5 + i
    # A native plan holds its original callable even if the mutable Python spec
    # is later reused/replaced; the prepared artifact is immutable.
    s.fn = lambda *args: pytest.fail("a prepared binder must retain its original entry")
    run(9)
    assert len(recorded) == 9


def test_native_unknown_metadata_span_keeps_the_bare_pointer_contract():
    s, facts, _ = _fixture(layout="HN")
    changed = dict(facts)
    for role in ("q_lens", "kv_lens", "lse"):
        changed[role] = facts[role]._replace(span=-1, device=(-1, -1))
    _equal(s, changed)


@pytest.mark.parametrize(
    "field,value", [("b", 0), ("qh", 0), ("kh", 0), ("device_index", -1), ("lens_form", 4), ("total_q", -2), ("total_kv", -2), ("cga_tile_m", 0)]
)
def test_native_rejects_malformed_plan(field, value):
    s, _, _ = _fixture()
    setattr(s, field, value)
    with pytest.raises(ValueError):
        cudnn._pybind_module._SdpaThdBinder(s)


def test_native_rejects_zero_divisor_declaration_and_overflow():
    s, facts, _ = _fixture()
    s.decl["q"] = (1, 0, 0, 0, 1, 0)
    with pytest.raises(ValueError, match="declaration"):
        cudnn._pybind_module._SdpaThdBinder(s)
    s, facts, _ = _fixture()
    facts["q"] = facts["q"]._replace(shape=(2**62, 8, 4, 128))
    with pytest.raises(ValueError, match="int64"):
        _native(s, facts)


def test_native_asymmetric_head_dims_and_int64_runtime_token_strides():
    s, facts, _ = _fixture()
    s.d_qk = 192
    for role in ("q", "k"):
        f = facts[role]
        h = f.shape[1]
        sq = f.shape[2]
        s.decl[role] = (h, 192, h * 192, 192, 1, h * 192)
        facts[role] = f._replace(shape=(4, h, sq, 192), strides=(sq * h * 192, 192, h * 192, 1), span=4 * h * sq * 192)
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    _equal(s, facts)
    q = facts["q"]
    token_stride = 2**32
    facts["q"] = q._replace(strides=(2**36, 192, token_stride, 1), span=15 * token_stride + 8 * 192)
    frame = _equal(s, facts)
    assert frame[s.index["q_strides"]] == (token_stride, token_stride, 192)
    assert frame[s.index["problem_size"]][3] == 16


def _paged_fixture(hnd=False, layout="NH", table_rank=4, dtype="bfloat16", kh=2, v_hnd=None):
    s, facts, frames = _fixture(dtype=dtype, layout=layout)
    s.paged, s.paged_hnd, s.page_size, s.kh = True, hnd, 16, kh
    s.paged_v_hnd = hnd if v_hnd is None else v_hnd
    s.lens_form = 1  # cumulative Q, direct per-sequence KV lengths
    facts["kv_lens"] = facts["kv_lens"]._replace(shape=(4,), strides=(1,), span=4)
    for role in ("k", "v"):
        s.decl[role] = (kh, 128, kh * 128, 128, 1, kh * 128)
        pool_hnd = s.paged_v_hnd if role == "v" else hnd
        strides = (16 * kh * 128, 16 * 128, 128, 1) if pool_hnd else (16 * kh * 128, 128, kh * 128, 1)
        facts[role] = facts[role]._replace(shape=(8, kh, 16, 128), strides=strides, span=8 * kh * 16 * 128)
    shape, strides = ((4, 1, 4, 1), (4, 4, 1, 1)) if table_rank == 4 else ((4, 4), (4, 1))
    for i, role in enumerate(("block_table", "block_table_v")):
        facts[role] = prep.BufferFacts(0x40000 + i * 0x1000, "int32", (2, 0), 16, shape, strides)
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    return s, facts, frames


@pytest.mark.parametrize("hnd,v_hnd", [(False, False), (True, True), (False, True), (True, False)])
@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("table_rank", [2, 4])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_native_paged_matches_python_and_rebinds(hnd, layout, table_rank, dtype, v_hnd):
    s, facts, _ = _paged_fixture(hnd, layout, table_rank, dtype, v_hnd=v_hnd)
    original = tuple(s.template)
    first = _equal(s, facts)
    changed = {name: f._replace(ptr=f.ptr + 0x100000) for name, f in facts.items()}
    for role in ("k", "v"):
        f = changed[role]
        bs = 2**32 + f.strides[0]
        changed[role] = f._replace(strides=(bs, *f.strides[1:]), span=7 * bs + f.strides[0])
    for role in ("block_table", "block_table_v"):
        f = changed[role]
        changed[role] = f._replace(shape=(4, 4), strides=(0, 2**33), span=-1)
    second = _equal(s, changed, workspace=0x50000, stream=29)
    assert first[s.index["problem_size"]][4] == 64
    assert second[s.index["table_strides"]] == (0, 2**33)
    assert second[s.index["block_table_ptr"]] == changed["block_table"].ptr
    assert second[s.index["k_strides"]][0] > 2**32
    assert tuple(s.template) == original


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("role", ["k", "v", "block_table", "block_table_v"])
@pytest.mark.parametrize("defect", ["span", "dtype", "device", "pointer", "stride", "shape", "missing"])
def test_native_paged_revalidates_each_call(hnd, role, defect, monkeypatch):
    s, facts, frames = _paged_fixture(hnd)
    _equal(s, facts)
    f = facts[role]
    if defect == "missing":
        changed = dict(facts)
        del changed[role]
    else:
        is_pool = role in ("k", "v")
        update = {
            "span": dict(span=f.span - 1),
            "dtype": dict(dtype="float32"),
            "device": dict(device=(2, 1)),
            "pointer": dict(ptr=f.ptr + 1),
            "stride": dict(strides=(f.strides[0] + 1, *f.strides[1:])) if is_pool else dict(strides=(4, 4, -1, 1)),
            "shape": dict(shape=(0, *f.shape[1:])),
        }[defect]
        changed = dict(facts, **{role: f._replace(**update)})
    with pytest.raises(ValueError):
        _reference(s, changed)
    monkeypatch.setattr(prep, "_bind_thd_python", lambda *args: pytest.fail("native paged plans must not fall back"), raising=False)
    with pytest.raises(ValueError):
        _native(s, changed)
    assert frames == []


@pytest.mark.parametrize("hnd", [False, True])
def test_native_paged_singleton_strides_and_empty_q(hnd):
    s, facts, _ = _paged_fixture(hnd=hnd, kh=1)
    for role in ("k", "v"):
        f = facts[role]
        # The head axis is not stepped. Preserve the compiled ordering kind.
        hs = 2**35 if hnd else 128
        facts[role] = f._replace(shape=(1, 1, 16, 128), strides=(2**37, hs, 128, 1), span=2048)
    _equal(s, facts)
    empty = dict(facts, q=facts["q"]._replace(shape=(0,), strides=(1,), span=0))
    del empty["block_table"]
    del empty["block_table_v"]
    assert _equal(s, empty) is None


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("table_rank", [2, 4])
def test_native_paged_shared_table_stride_contract(hnd, table_rank):
    s, facts, _ = _paged_fixture(hnd=hnd, table_rank=table_rank)
    _equal(s, facts)

    # Distinct table pointers are valid, but the half host has one stride pair.
    stride = 2**33
    shape, strides = ((4, 1, 4, 1), (1, 1, stride, 1)) if table_rank == 4 else ((4, 4), (1, stride))
    v = facts["block_table_v"]._replace(ptr=0x90000, shape=shape, strides=strides, span=3 * stride + 4)
    changed = dict(facts, block_table_v=v)
    for bind in (_reference, _native):
        with pytest.raises(ValueError):
            bind(s, changed)
    changed["block_table"] = v._replace(ptr=0xA0000)
    frame = _equal(s, changed)
    assert frame[s.index["table_strides"]] == (1, stride)
    assert frame[s.index["block_table_v_ptr"]] == v.ptr
    assert frame[s.index["block_table_ptr"]] == 0xA0000
    # Shared geometry still requires checking each table's observed span.
    changed["block_table_v"] = v._replace(span=v.span - 1)
    for bind in (_reference, _native):
        with pytest.raises(ValueError):
            bind(s, changed)


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("table_rank", [2, 4])
def test_native_half_host_binds_declared_independent_table_strides(hnd, table_rank):
    """A half host with a V-stride slot receives each table's current geometry."""
    spec, facts, _ = _paged_fixture(hnd=hnd, table_rank=table_rank)
    spec.index["table_v_strides"] = len(spec.order)
    spec.order.append("table_v_strides")
    spec.template.append(None)
    spec.native = cudnn._pybind_module._SdpaThdBinder(spec)
    first = _native(spec, facts)
    assert first[spec.index["table_v_strides"]] == (4, 1)
    stride = 2**33
    shape, strides = ((4, 1, 4, 1), (1, 1, stride, 1)) if table_rank == 4 else ((4, 4), (1, stride))
    value_table = facts["block_table_v"]._replace(ptr=0x90000, shape=shape, strides=strides, span=3 * stride + 4)
    changed = dict(facts, block_table_v=value_table)
    second = _native(spec, changed)
    assert second[spec.index["table_strides"]] == (4, 1)
    assert second[spec.index["table_v_strides"]] == (1, stride)
    assert first[spec.index["table_v_strides"]] == (4, 1)
    assert spec.template[spec.index["table_v_strides"]] is None
    changed["block_table_v"] = value_table._replace(span=value_table.span - 1)
    with pytest.raises(ValueError):
        _native(spec, changed)


def test_native_nonpaged_host_does_not_require_paged_slots():
    """SM120's nonpaged host omits page tables entirely."""
    s, facts, _ = _fixture()
    slots = {"block_table_ptr", "block_table_v_ptr", "table_strides", "n_pages"}
    kept = [(n, value) for n, value in zip(s.order, s.template) if n not in slots]
    s.order = [n for n, _ in kept]
    s.template = [value for _, value in kept]
    s.index = {n: i for i, n in enumerate(s.order)}
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    _equal(s, facts)


@pytest.mark.parametrize("batch,tokens,expected_limit", [(1, 8192, 128), (4, 512, 32), (4, 1, 32)])
def test_native_thd_launch_bound_uses_current_capacity(batch, tokens, expected_limit):
    """A cache-shape envelope must not launch millions of dead THD units."""
    s, facts, _ = _fixture(layout=None, rank=3)
    s.b, s.s_q_max, s.total_q = 4096, 65536, None
    declared_units = 4096 * 128 * s.qh
    s.template[s.index["n_thd_units"]] = declared_units
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    for role in ("q", "o"):
        facts[role] = facts[role]._replace(shape=(tokens, s.qh, 128), span=tokens * s.qh * 128)
    for role in ("q_lens", "kv_lens"):
        facts[role] = facts[role]._replace(shape=(batch + 1,), span=batch + 1)
    before = list(s.template)
    frame = _equal(s, facts)
    assert frame[s.index["n_thd_units"]] <= expected_limit
    assert frame[s.index["n_thd_units"]] >= s.qh
    assert s.template == before, "launch bounds belong to the invocation, not the shared plan"


def test_native_thd_launch_bound_retains_persistent_cap():
    s, facts, _ = _fixture(layout=None)
    s.template[s.index["n_thd_units"]] = 7
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    assert _equal(s, facts)[s.index["n_thd_units"]] == 7
    assert s.template[s.index["n_thd_units"]] == 7


@pytest.mark.parametrize("envelope", [128, 4096 * 128 * 8])
def test_native_thd_initial_waves_track_current_capacity(envelope):
    """A broad declaration must not hide small runtime work from the wave policy."""
    s, facts, _ = _fixture(layout=None, rank=3)
    s.b, s.s_q_max, s.total_q = 4096, 65536, None
    s.template[s.index["n_thd_units"]] = 102
    s.wave_policy = (envelope, 102, 2)
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    before = list(s.template)
    # Cross the two-wave threshold, then return to a smaller fresh binding.
    for batch, tokens, expected_bound in [(1, 1, 8), (2, 8192, 136), (2, 11777, 200), (2, 12289, 208), (1, 8192, 128)]:
        current = dict(facts)
        for role in ("q", "o"):
            current[role] = facts[role]._replace(ptr=facts[role].ptr + tokens * 4096, shape=(tokens, s.qh, 128), span=tokens * s.qh * 128)
        for role in ("q_lens", "kv_lens"):
            current[role] = facts[role]._replace(shape=(batch + 1,), span=batch + 1)
        bound = min(envelope, expected_bound)
        expected = bound if bound <= 204 else 102
        frame = _equal(s, current)
        assert frame[s.index["n_thd_units"]] == expected
        assert s.template == before and s.wave_policy == (envelope, 102, 2)


@pytest.mark.parametrize("policy", [(0, 102, 2), (1000, 0, 2), (1000, 102, 1), (1000, 2**62, 4)])
def test_native_thd_rejects_invalid_initial_wave_policy(policy):
    s, _, _ = _fixture(layout=None)
    s.wave_policy = policy
    with pytest.raises(ValueError, match="initial-wave policy|fit in int64"):
        cudnn._pybind_module._SdpaThdBinder(s)


@pytest.mark.parametrize(
    "hq,hk,pack,bindings",
    [
        (64, 8, 1, [(1, 1, 64), (1, 769, 128), (1, 1025, 102), (1, 769, 128)]),
        (64, 8, 8, [(1, 1, 8), (1, 769, 104), (1, 1025, 136), (2, 2049, 102), (1, 1025, 136)]),
        (48, 4, 4, [(2, 1090, 120), (2, 2049, 102), (1, 1025, 108)]),
        (16, 4, 4, [(2, 4096, 132), (2, 8194, 102), (1, 1, 4)]),
    ],
    ids=["unpacked", "whole_group", "partial_group", "ragged"],
)
def test_native_thd_initial_wave_geometry_rebinds(hq, hk, pack, bindings):
    """Packed token tiles and an explicit work budget survive changing bindings."""
    s, facts, _ = _fixture(layout=None, rank=3)
    s.b, s.s_q_max, s.total_q, s.qh, s.kh = 4096, 65536, None, hq, hk
    for role, heads in (("q", hq), ("k", hk), ("v", hk), ("o", hq)):
        tokens = facts[role].shape[0]
        s.decl[role] = (heads, 128, heads * 128, 128, 1, heads * 128)
        facts[role] = facts[role]._replace(shape=(tokens, heads, 128), strides=(heads * 128, 128, 1), span=tokens * heads * 128)
    s.template[s.index["n_thd_units"]] = 102
    s.wave_policy = (4096 * 128 * hq, 102, 2)
    s.wave_geometry = (512 // pack, hq // pack, 178)
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    before = list(s.template)
    policy, geometry = s.wave_policy, s.wave_geometry
    for batch, tokens, expected in bindings:
        current = dict(facts)
        for role in ("q", "o"):
            current[role] = facts[role]._replace(ptr=facts[role].ptr + tokens * 4096, shape=(tokens, hq, 128), span=tokens * hq * 128)
        for role in ("q_lens", "kv_lens"):
            current[role] = facts[role]._replace(shape=(batch + 1,), span=batch + 1)
        assert _equal(s, current)[s.index["n_thd_units"]] == expected
        assert s.template == before and s.wave_policy == policy and s.wave_geometry == geometry


@pytest.mark.parametrize(
    "hq,hk,tokens_per_unit,bindings", [(24, 8, 168, [(1, 505, 32), (1, 504, 24), (2, 505, 40)]), (40, 8, 100, [(1, 501, 48)])], ids=["g3", "g5"]
)
def test_native_thd_whole_group_unit_geometry_bounds_the_packed_units(hq, hk, tokens_per_unit, bindings):
    """A whole group the tile does not divide packs fewer tokens per unit than the unpacked bound assumes: the binder counts
    the packed token clusters (G 3 at 505 tokens: 32 units, where the unpacked bound gives 24)."""
    s, facts, _ = _fixture(layout=None, rank=3)
    s.b, s.s_q_max, s.total_q, s.qh, s.kh = 4096, 65536, None, hq, hk
    for role, heads in (("q", hq), ("k", hk), ("v", hk), ("o", hq)):
        tokens = facts[role].shape[0]
        s.decl[role] = (heads, 128, heads * 128, 128, 1, heads * 128)
        facts[role] = facts[role]._replace(shape=(tokens, heads, 128), strides=(heads * 128, 128, 1), span=tokens * heads * 128)
    s.template[s.index["n_thd_units"]] = 4096 * 65536
    s.unit_geometry = (tokens_per_unit, hk)
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    for batch, tokens, expected in bindings:
        current = dict(facts)
        for role in ("q", "o"):
            current[role] = facts[role]._replace(ptr=facts[role].ptr + tokens * 4096, shape=(tokens, hq, 128), span=tokens * hq * 128)
        for role in ("q_lens", "kv_lens"):
            current[role] = facts[role]._replace(shape=(batch + 1,), span=batch + 1)
        assert _equal(s, current)[s.index["n_thd_units"]] == expected


@pytest.mark.parametrize("geometry", [(0, 2), (168, 0), (168, 3), (168, 1), (168, 16)])
def test_native_thd_rejects_invalid_unit_geometry(geometry):
    s, _, _ = _fixture(layout=None)
    s.unit_geometry = geometry
    with pytest.raises(ValueError, match="unit geometry"):
        cudnn._pybind_module._SdpaThdBinder(s)


@pytest.mark.parametrize(
    "geometry,policy",
    [
        ((128, 2, 178), None),
        ((0, 2, 178), (1000, 102, 2)),
        ((128, 0, 178), (1000, 102, 2)),
        ((128, 3, 178), (1000, 102, 2)),
        ((128, 4, 178), (1000, 102, 2)),
        ((64, 1, 178), (1000, 102, 2)),
        ((129, 2, 178), (1000, 102, 2)),
        ((128, 2, 101), (1000, 102, 2)),
        ((128, 2, 205), (1000, 102, 2)),
        ((2**62, 2, 178), (1000, 102, 2)),
    ],
)
def test_native_thd_rejects_invalid_initial_wave_geometry(geometry, policy):
    s, _, _ = _fixture(layout=None)
    s.wave_policy, s.wave_geometry = policy, geometry
    with pytest.raises(ValueError, match="initial-wave geometry"):
        cudnn._pybind_module._SdpaThdBinder(s)


def test_native_thd_single_q_packed_split_rebinds_tail():
    """A single-Q G6 split plan counts complete 21-token tiles at each binding."""
    s, facts, _ = _fixture(layout=None, rank=3)
    s.b, s.s_q_max, s.total_q, s.qh, s.kh = 2, 128, None, 48, 8
    s.cga_tile_m, s.unit_geometry = 128, (21, 8)
    for role, heads in (("q", s.qh), ("k", s.kh), ("v", s.kh), ("o", s.qh)):
        tokens = facts[role].shape[0]
        s.decl[role] = (heads, 128, heads * 128, 128, 1, heads * 128)
        facts[role] = facts[role]._replace(shape=(tokens, heads, 128), strides=(heads * 128, 128, 1), span=tokens * heads * 128)
    s.order += ["lse_partial_ptr", "partial_o_strides", "table_v_strides"]
    s.index = {name: i for i, name in enumerate(s.order)}
    s.template.extend([None] * 3)
    s.template[s.index["n_thd_units"]] = 224
    off_lse = 8192 + 2 * 256 * s.qh * 128 * 4
    s.split_workspace = prep.ThdSplitWorkspace(2, 256, 8192, off_lse)
    s.scratch_bytes = off_lse + 2 * 256 * s.qh * 4
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    before = list(s.template)
    for batch, tokens, expected in [(1, 126, 96), (1, 127, 112), (2, 127, 128), (1, 126, 96)]:
        current = dict(facts)
        for role in ("q", "o"):
            current[role] = facts[role]._replace(shape=(tokens, s.qh, 128), span=tokens * s.qh * 128)
        for role in ("q_lens", "kv_lens"):
            current[role] = facts[role]._replace(shape=(batch + 1,), span=batch + 1)
        assert _equal(s, current)[s.index["n_thd_units"]] == expected
        assert s.template == before


def test_native_dynamic_hn_stride_keeps_invocation_frames_independent():
    s, facts, recorded = _fixture(layout="HN")
    s.lse_stride_override = True
    s.native = cudnn._pybind_module._SdpaThdBinder(s)

    def run(i):
        stride = 16 + i
        changed = dict(facts)
        changed["lse"] = facts["lse"]._replace(ptr=0x20000 + 0x1000 * i, shape=(1, 8, stride), strides=(8 * stride, stride, 1), span=8 * stride)
        frame = _equal(s, changed, stream=17 + i)
        assert frame[s.index["lse_ext"]] == stride
        assert s.native.execute(prep._native_pack_from_facts(changed), prep._NATIVE_THD_INDICES, 0x30000, 17 + i)
        return frame

    with ThreadPoolExecutor(2) as pool:
        frames = list(pool.map(run, range(8)))
    assert len(recorded) == 8
    for i, frame in enumerate(frames):
        assert frame[s.index["lse_ext"]] == 16 + i
        assert frame[s.index["lse_ptr"]] == 0x20000 + 0x1000 * i
    assert s.template[s.index["lse_ext"]] == s.lse_head_stride == 16
    for updates in ({"span": 127}, {"strides": (128, 17, 1)}, {"strides": (128, 0, 1)}, {"strides": (128, 16, 2)}):
        changed = dict(facts, lse=facts["lse"]._replace(**updates))
        with pytest.raises(ValueError):
            _native(s, changed)
        with pytest.raises(ValueError):
            _reference(s, changed)


@pytest.mark.parametrize(
    "hnd,d_qk,has_sink",
    [(False, 128, False), (True, 128, False), (None, 192, False), (None, 128, False), (None, 256, False), (False, 128, True), (True, 128, True)],
    ids=["paged_nhd", "paged_hnd", "nonpaged_mla", "nonpaged_d128", "nonpaged_d256", "paged_nhd_sink", "paged_hnd_sink"],
)
@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("splits", [4, 16])
def test_native_packed_split_matches_reference_and_rebinds(hnd, d_qk, layout, dtype, splits, has_sink):
    """Packed splits bind independent frames without weakening observed spans."""
    if hnd is None:
        s, facts, frames = _fixture(dtype, layout)
        s.d_qk, s.d_v = d_qk, (256 if d_qk == 256 else 128)
        for role, heads, width in (("q", s.qh, d_qk), ("k", s.kh, d_qk), ("v", s.kh, s.d_v), ("o", s.qh, s.d_v)):
            f = facts[role]
            facts[role] = f._replace(
                span=f.span * width // 128,
                shape=(*f.shape[:-1], width),
                strides=(*(x * width // 128 for x in f.strides[:-1]), 1),
            )
            s.decl[role] = (heads, width, heads * width, width, 1, heads * width)
    else:
        s, facts, frames = _paged_fixture(hnd, layout, dtype=dtype)
    if has_sink:
        s.has_sink = True
        facts["sinks"] = prep.BufferFacts(0x50000, "float32", (2, 0), s.qh, (s.qh,), (1,))
    s.cga_tile_m = s.d_v
    s.order = list(s.order) + ["lse_partial_ptr", "partial_o_strides"]
    s.index = {name: i for i, name in enumerate(s.order)}
    s.template = list(s.template) + [None, None]
    s.template[s.index["n_thd_units"]] = 148
    capacity, off_o = 16, 8192
    off_lse = off_o + splits * capacity * s.qh * s.d_v * 4
    s.split_workspace = prep.ThdSplitWorkspace(splits, capacity, off_o, off_lse)
    s.scratch_bytes = off_lse + splits * capacity * s.qh * 4
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    original = tuple(s.template)
    first = _equal(s, facts, workspace=0x4000000, stream=17)
    changed = {name: f._replace(ptr=f.ptr + 0x100000) for name, f in facts.items()}
    second = _equal(s, changed, workspace=0x8000000, stream=29)
    assert first[s.index["o_partial_ptr"]] == 0x4000000 + off_o
    assert second[s.index["lse_partial_ptr"]] == 0x8000000 + off_lse
    assert second[s.index["partial_o_strides"]] == (16 * s.qh * s.d_v, s.qh * s.d_v, s.d_v)
    if hnd is not None:
        assert second[s.index["block_table_v_ptr"]] == changed["block_table_v"].ptr
    if has_sink:
        assert first[s.index["sinks_ptr"]] == facts["sinks"].ptr
        assert second[s.index["sinks_ptr"]] == changed["sinks"].ptr
        for bad in (None, changed["sinks"]._replace(span=1), changed["sinks"]._replace(dtype="bfloat16"), changed["sinks"]._replace(device=(2, 1))):
            for bind in (_native, _reference):
                with pytest.raises(ValueError):
                    bind(s, dict(changed, sinks=bad))
    assert tuple(s.template) == original
    s.native.execute(prep._native_pack_from_facts(changed), prep._NATIVE_THD_INDICES, 0x8000000, 29)
    assert frames[-1] == tuple(second)
    for role in (("q", "k", "v", "o") if hnd is None else ("k", "v", "block_table", "block_table_v")):
        # Nonpaged storage may legitimately shrink to an empty packed buffer;
        # its TMA pointer must still satisfy the ordinary alignment contract.
        malformed = changed[role]._replace(ptr=changed[role].ptr + 1) if hnd is None else changed[role]._replace(span=1)
        invalid = dict(changed, **{role: malformed})
        for bind in (_native, _reference):
            with pytest.raises(ValueError):
                bind(s, invalid)
    saved = tuple(first)
    for bind in (_native, _reference):
        with pytest.raises(ValueError, match="non-null workspace"):
            bind(s, facts, workspace=0)
    assert tuple(first) == saved


@pytest.mark.parametrize("bind", [_native, _reference], ids=["native", "python"])
@pytest.mark.parametrize("layout", [None, "NH", "HN"])
def test_split_workspace_bounds_oversized_storage_without_total_hint(bind, layout):
    """Storage slack does not enlarge the declared live-Q/workspace bound."""
    s, facts, _ = _paged_fixture(layout=layout)
    s.cga_tile_m, s.s_q_max = 128, 4
    s.order = list(s.order) + ["lse_partial_ptr", "partial_o_strides"]
    s.index = {name: i for i, name in enumerate(s.order)}
    s.template = list(s.template) + [None, None]
    capacity, splits, off_o = s.b * s.s_q_max, 4, 8192
    off_lse = off_o + splits * capacity * s.qh * 128 * 4
    s.split_workspace = prep.ThdSplitWorkspace(splits, capacity, off_o, off_lse)
    s.scratch_bytes = off_lse + splits * capacity * s.qh * 4
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    expected = list(bind(s, facts))
    s.total_q = None  # capacity comes from B*S_q, with no max_total_seq_len_q
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    roomy = {name: f._replace(span=f.span * 2) if name in ("q", "o", "lse") else f for name, f in facts.items()}
    assert list(bind(s, roomy)) == expected
    assert expected[s.index["problem_size"]][3] == capacity
    assert expected[s.index["partial_o_strides"]][0] == capacity * s.qh * s.d_v


def test_native_paged_packed_split_rejects_other_head_geometry():
    s, _, _ = _paged_fixture()
    s.cga_tile_m, s.d_qk = 128, 192
    s.split_workspace = prep.ThdSplitWorkspace(4, 16, 8192, 8192 + 4 * 16 * s.qh * 128 * 4)
    s.scratch_bytes = s.split_workspace.off_lse + 4 * 16 * s.qh * 4
    with pytest.raises(ValueError, match="packed split geometry"):
        cudnn._pybind_module._SdpaThdBinder(s)


@pytest.mark.parametrize("capacity", [1, 2])
def test_native_paged_batch_capacity_survives_geometry_cache_hits(capacity):
    """A B1 plan stays B1; a larger plan can repeatedly bind smaller batches."""
    s, facts, _ = _paged_fixture()
    s.b = capacity
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    for batch in (1, 2, 1, 2):
        changed = dict(facts)
        for role in ("q", "o"):
            f = facts[role]
            changed[role] = f._replace(shape=(batch, *f.shape[1:]), span=batch * 4 * s.qh * s.d_qk)
        for role, size in (("q_lens", batch + 1), ("kv_lens", batch)):
            changed[role] = facts[role]._replace(shape=(size,), span=size)
        for role in ("block_table", "block_table_v"):
            changed[role] = facts[role]._replace(shape=(batch, 4), strides=(4, 1), span=batch * 4)
        if batch > capacity:
            for bind in (_native, _reference):
                with pytest.raises(ValueError, match="prepared for|batch capacity"):
                    bind(s, changed)
        else:
            frame = _equal(s, changed)
            assert frame[s.index["problem_size"]][0] == batch


@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("splits", [3, 5])
def test_physical_paged_split_origins_bind_independent_frames(layout, splits):
    from cudnn.sdpa.fwd.thd_origins import ROLES

    s, facts, _ = _paged_fixture(hnd=True, layout=layout)
    s.cga_tile_m = 128
    s.order += ["lse_partial_ptr", "partial_o_strides"]
    s.index = {name: i for i, name in enumerate(s.order)}
    s.template += [None, None]
    capacity, off_o = 16, 8192
    off_lse = off_o + splits * capacity * s.qh * s.d_v * 4
    s.split_workspace = prep.ThdSplitWorkspace(splits, capacity, off_o, off_lse)
    s.scratch_bytes = off_lse + splits * capacity * s.qh * 4
    s.origin_specs = ((0, 128, 1024, 64), None, None, (3, 1, 1024, 32), (4, 1, 1 if layout == "HN" else 8, 64) if layout else None)
    for i, spec in enumerate(s.origin_specs):
        if spec is not None:
            facts[ROLES[i]] = prep.BufferFacts(0x50000 + i * 0x1000, f"int{spec[3]}", (2, 0), 5, (5,), (1,))
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    roles = prep._NATIVE_THD_ROLES + ROLES
    indices = tuple(range(len(roles)))
    original = tuple(s.template)
    for shift, workspace in ((0, 0x4000000), (0x100000, 0x8000000)):
        current = {name: fact._replace(ptr=fact.ptr + shift) for name, fact in facts.items()}
        actual = s.native.bind(prep._native_pack_from_facts(current, roles), indices, workspace, 17)
        assert list(actual) == binding_reference._bind_thd_python(s, current, workspace, 17, 17)
        assert actual[s.index["o_partial_ptr"]] == workspace + off_o
        assert actual[s.index["thd_origin_ptrs"]] == tuple(current[name].ptr if name in current else None for name in ROLES)
    assert tuple(s.template) == original
    # This still clears the old compact map bound, but overlaps the larger
    # physical-origin map/row reservation and must be rejected before launch.
    s.split_workspace = s.split_workspace._replace(off_o=s.off_o_desc + (s.b + 3) * 128)
    with pytest.raises(ValueError, match="overlap.*physical-origin"):
        cudnn._pybind_module._SdpaThdBinder(s)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("splits", [2, 5])
def test_native_d576_thd_split_frames(paged, layout, splits):
    _wide_thd_split_frames(paged, layout, splits, 576, 512)


@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("splits", [2, 5])
def test_native_d192_thd_split_frames(layout, splits):
    _wide_thd_split_frames(False, layout, splits, 192, 128)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("splits", [2, 5])
def test_native_d64_thd_split_frames(paged, layout, splits):
    _wide_thd_split_frames(paged, layout, splits, 64, 64)


@pytest.mark.parametrize("layout", [None, "NH", "HN"])
@pytest.mark.parametrize("splits", [2, 5])
@pytest.mark.parametrize("paged", [False, True])
def test_native_d256_paged_split_frames(layout, splits, paged):
    _wide_thd_split_frames(paged, layout, splits, 256, 256, cga_tile_m=256)


def _wide_thd_split_frames(paged, layout, splits, d_qk, d_v, cga_tile_m=128):
    """Asymmetric partial widths, origins and independent tables survive rebinding."""
    from cudnn.sdpa.fwd.thd_origins import ROLES

    s, facts, _ = _paged_fixture(hnd=True, layout=layout, v_hnd=False) if paged else _fixture(layout=layout)
    s.d_qk, s.d_v, s.cga_tile_m = d_qk, d_v, cga_tile_m
    for role, dim in (("q", d_qk), ("k", d_qk), ("v", d_v), ("o", d_v)):
        h, _, ts, hs, _, span = s.decl[role]
        s.decl[role] = (h, dim, ts * dim // 128, hs * dim // 128, 1, span * dim // 128)
        f = facts[role]
        facts[role] = f._replace(shape=(*f.shape[:-1], dim), strides=tuple(x * dim // 128 for x in f.strides[:-1]) + (1,), span=f.span * dim // 128)
    s.order += ["lse_partial_ptr", "partial_o_strides"] + (["table_v_strides"] if "table_v_strides" not in s.order else [])
    s.index = {name: i for i, name in enumerate(s.order)}
    s.template += [None] * (len(s.order) - len(s.template))
    capacity, off_o = 16, 8192
    off_lse = off_o + splits * capacity * s.qh * s.d_v * 4
    s.split_workspace = prep.ThdSplitWorkspace(splits, capacity, off_o, off_lse)
    s.scratch_bytes = off_lse + splits * capacity * s.qh * 4
    s.origin_specs = tuple(
        (
            None
            if (paged and i in (1, 2)) or (i == 4 and layout is None)
            else (i, 1, s.decl[role][2] if i < 4 else (1 if layout == "HN" else s.qh), 64 if i % 2 == 0 else 32)
        )
        for i, role in enumerate(("q", "k", "v", "o", "stats"))
    )
    for i, spec in enumerate(s.origin_specs):
        if spec is not None:
            facts[ROLES[i]] = prep.BufferFacts(0x500000 + i * 0x1000, f"int{spec[3]}", (2, 0), 5, (5,), (1,))
    roles = prep._NATIVE_THD_ROLES + ROLES
    indices = tuple(range(len(roles)))
    s.native = cudnn._pybind_module._SdpaThdBinder(s)
    for shift, step in ((0, 2), (0x1000000, 3)):
        current = {name: fact._replace(ptr=fact.ptr + shift) for name, fact in facts.items()}
        if paged:
            table = current["block_table_v"]
            current["block_table_v"] = table._replace(shape=(4, 1, 4, 1), strides=(4 * step + 5, 1, step, 1), span=3 * (4 * step + 5) + 3 * step + 1)
        frame = s.native.bind(prep._native_pack_from_facts(current, roles), indices, 0x4000000, 17)
        assert list(frame) == binding_reference._bind_thd_python(s, current, 0x4000000, 17, 17)
        assert frame[s.index["partial_o_strides"]] == (capacity * s.qh * d_v, s.qh * d_v, d_v)
        assert frame[s.index["o_partial_ptr"]] == 0x4000000 + off_o
        if paged:
            assert frame[s.index["table_v_strides"]] == (4 * step + 5, step)
    s.split_workspace = s.split_workspace._replace(off_o=s.off_o_desc + (s.b + 3) * 128)
    with pytest.raises(ValueError, match="overlap.*physical-origin"):
        cudnn._pybind_module._SdpaThdBinder(s)
