# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native packed binder preserves the actual SM80 pointer-host ABI."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import cudnn
import pytest

from cudnn.sdpa.fwd import prepared_sm80_thd
from cudnn.sdpa.fwd.prepared import BufferFacts, _native_pack_from_facts

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]
ROLES = ("q", "k", "v", "o", "stats", "cu_q", "cu_k", "sink")


def _fixture(dtype="bfloat16", prefix_dtype="int32", sink=True, wide=0, empty=False):
    tq, tk = (0 if empty else 13), 17
    frames = []
    spec = SimpleNamespace(
        fn=lambda *frame: frames.append(frame),
        artifact=object(),
        device_index=0,
        heads=(4, 2),
        dimensions=(64, 64),
        n_seq=2,
        dtype=dtype,
        prefix_dtypes=(prefix_dtype, prefix_dtype),
        sink_dtype="float32",
        has_sink=sink,
    )
    facts = {}
    for i, role in enumerate(ROLES):
        if role == "sink" and not sink:
            continue
        if i < 4:
            t, h = (tq, 4) if i in (0, 3) else (tk, 2)
            shape, strides = (1, t, h, 64), (t * h * 64, h * 64, 64, 1)
            if wide and i < 3:
                strides = (0, 2**32 if wide == 1 else 2**30, 64, 1)
            dt = dtype
        elif role == "stats":
            shape, strides, dt = (1, 4, tq), (4 * max(tq, 1), max(tq, 1), 1), "float32"
        else:
            # Prefix and sink strides are ABI values, not mandatory compact carriers.
            shape, strides, dt = (4 if role == "sink" else 3,), (2,), "float32" if role == "sink" else prefix_dtype
        count = math.prod(shape)
        span = 1 + sum((n - 1) * st for n, st in zip(shape, strides)) if count else 0
        facts[role] = BufferFacts(2**48 + i * 2**44 if count else 0, dt, (2, 0), span, shape, strides)
    return spec, cudnn._pybind_module._SdpaSm80ThdBinder(spec), facts, frames


def _expected(facts, max_sq=19, scale=0.125, stream=17):
    return (
        *(facts[r].ptr if r in facts else None for r in ROLES),
        facts["q"].shape[1],
        facts["k"].shape[1],
        max_sq,
        *(stride for role in ROLES[:3] for stride in facts[role].strides[1:3]),
        scale * math.log2(math.e),
        1 / scale,
        0,
        tuple(facts[r].strides[0] if r in facts else 1 for r in ("cu_q", "cu_k", "sink")),
        stream,
    )


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("prefix_dtype", ["int32", "int64"])
@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("wide", [0, 1, 2])
def test_packed_native_frames_match_host_signature_and_rebind(dtype, prefix_dtype, sink, wide):
    spec, launch, facts, frames = _fixture(dtype, prefix_dtype, sink, wide)
    path = Path(prepared_sm80_thd.__file__).parent / "kernels/sm80/prepared_host.py"
    host = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "thd_host")
    names = [a.arg for a in host.args.args if a.annotation is None or "Constexpr" not in ast.unparse(a.annotation)]
    assert names == [
        *ROLES,
        "t_q",
        "t_kv",
        "max_sq",
        "q_s",
        "q_h",
        "k_s",
        "k_h",
        "v_s",
        "v_h",
        "scale_log2",
        "inv_scale",
        "right_bound",
        "aux_strides",
        "stream",
    ]
    for delta, stream in ((0, 17), (2**35, 29)):
        current = {r: f._replace(ptr=f.ptr + delta) for r, f in facts.items()}
        launch.execute(_native_pack_from_facts(current, ROLES), 19, 0.125, 0, stream)
        assert frames[-1] == _expected(current, stream=stream)
    assert frames[0][0] != frames[1][0]


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("fault", ["missing", "dtype", "device", "alignment", "short"])
def test_packed_rejects_bad_storage_before_host(role, fault):
    _, launch, facts, frames = _fixture()
    f = facts[role]
    bad = {
        "missing": None,
        "dtype": f._replace(dtype="uint8"),
        "device": f._replace(device=(2, 1)),
        "alignment": f._replace(ptr=f.ptr + 1),
        "short": f._replace(span=f.span - 1),
    }[fault]
    with pytest.raises(ValueError):
        launch.execute(_native_pack_from_facts(dict(facts, **{role: bad}), ROLES), 19, 0.125, 0, 17)
    assert frames == []


def test_empty_packed_query_capacity_has_no_live_address():
    _, launch, facts, frames = _fixture(empty=True)
    launch.execute(_native_pack_from_facts(facts, ROLES), 19, 0.125, 0, 17)
    assert frames == [_expected(facts)]


def test_packed_spans_cannot_overflow_int64():
    _, launch, facts, frames = _fixture()
    q = facts["q"]._replace(span=-1, strides=(0, 2**62, 64, 1))
    with pytest.raises(ValueError, match="int64"):
        launch.execute(_native_pack_from_facts(dict(facts, q=q), ROLES), 19, 0.125, 0, 17)
    assert frames == []


def _graph_thd_binder(cu_seq=False):
    def role(nm, dtype, alignment, required=0, exact=False, capacity=None):
        return SimpleNamespace(name=nm, dtype=dtype, alignment=alignment, required=int(required), exact=exact, capacity=capacity)

    lens_name = "cu_seq_len" if cu_seq else "seq_lens"
    lens_count = 3 if cu_seq else 2
    roles = [
        role("q", "bfloat16", 16, capacity=(1024, 1024)),
        role("k", "bfloat16", 16, required=256),
        role("v", "bfloat16", 16, required=256),
        role("o", "bfloat16", 16, capacity=(1024, 1024)),
        None,
        role(lens_name, "int32", 4, required=lens_count, exact=True),
        role(lens_name, "int32", 4, required=lens_count, exact=True),
        None,
        role("block_table", "int32", 4, required=2),
        role("block_table_v", "int32", 4, required=2),
        None,
        None,
        None,
        None,
        None,
    ]
    spec = SimpleNamespace(
        name="sdpa_fwd_sm80_thd",
        device_index=0,
        fn=lambda *args: args,
        artifact=object(),
        roles=tuple(roles),
        paged=True,
        h=8,
        t_q_bound=16,
        t_kv_bound=16,
        s_q_max=8,
        cu_q_offset=8,
        cu_kv_offset=20,
        partials_offset=-1,
        strides=(1024, 128, 256, 128, 256, 128),
        scale_log2=1.0,
        inv_scale=1.0,
        right_bound=0,
        sink_stride=1,
        workspace_bytes=0,
        lse=None,
    )
    return cudnn._pybind_module._SdpaSm80GraphThdBinder(spec), lens_name, lens_count


def _graph_thd_pack(q_lens_buf=None, q_lens_shape=(2,), q_lens_stride=(1,), q_lens_bytes=8, kv_lens_count=2):
    m = cudnn._pybind_module
    pack = m.VariantPackNative(10)
    pack.set_operand(0, 0x10000, [16, 8, 128], [1024, 128, 1], 4, 16, 1, 16 * 1024 * 2, 2, 0)
    pack.set_operand(1, 0x20000, [256], [1], 4, 16, 1, 256 * 2, 2, 0)
    pack.set_operand(2, 0x30000, [256], [1], 4, 16, 1, 256 * 2, 2, 0)
    pack.set_operand(3, 0x40000, [16, 8, 128], [1024, 128, 1], 4, 16, 1, 16 * 1024 * 2, 2, 0)
    if q_lens_buf is not None:
        assert pack.read_operand(4, q_lens_buf)
    else:
        pack.set_operand(4, 0x50000, list(q_lens_shape), list(q_lens_stride), 0, 32, 1, q_lens_bytes, 2, 0)
    pack.set_operand(5, 0x60000, [kv_lens_count], [1], 0, 32, 1, kv_lens_count * 4, 2, 0)
    pack.set_operand(6, 0x70000, [2], [1], 0, 32, 1, 8, 2, 0)
    pack.set_operand(7, 0x80000, [2], [1], 0, 32, 1, 8, 2, 0)
    return pack


_GRAPH_THD_INDICES = [0, 1, 2, 3, -1, 4, 5, -1, 6, 7, -1, -1, -1, -1, -1]


@pytest.mark.parametrize(
    "shape,stride,nbytes",
    [
        ([2], [1], 8),
        ([1, 2, 1, 1], [2, 1, 1, 1], 8),
        ([1, 2, 1, 1], [99, 1, 99, 99], 8),
        ([2], [1], -1),  # bare address retains unknown metadata
    ],
)
def test_graph_thd_binder_accepts_valid_exact_lengths(shape, stride, nbytes):
    binder, _, _ = _graph_thd_binder()
    pack = _graph_thd_pack(q_lens_shape=shape, q_lens_stride=stride, q_lens_bytes=nbytes)
    assert pack.observed_numel(4) == (-1 if nbytes < 0 else 2)
    binder.bind(pack, _GRAPH_THD_INDICES, 0x90000, 0)


@pytest.mark.parametrize(
    "cu_seq,shape,stride,override,match",
    [
        (False, [2, 2], [1, 0], False, "seq_lens.*contiguous"),
        (False, [2, 2], [0, 1], False, "seq_lens.*contiguous"),
        (False, [2, 2], [1, 2], False, "seq_lens.*contiguous"),
        (False, [2, 2], [1, 0], True, "seq_lens.*contiguous"),
        (False, [2, 2], [1, 2], True, "seq_lens.*contiguous"),
        (False, [4], [1], False, "seq_lens.*2-element"),
        (False, [0], [1], False, "seq_lens.*2-element"),
        (True, [3, 2], [1, 0], False, "cu_seq_len.*contiguous"),
        (True, [3, 2], [0, 1], False, "cu_seq_len.*contiguous"),
        (True, [3, 2], [1, 3], True, "cu_seq_len.*contiguous"),
    ],
)
def test_graph_thd_binder_refuses_noncontiguous_or_mismatched_exact_lengths(cu_seq, shape, stride, override, match):
    m = cudnn._pybind_module
    binder, _, count = _graph_thd_binder(cu_seq=cu_seq)
    buf = m.make_operand_buffer(0x50000, shape, 0, 32, 0, stride)
    pack = _graph_thd_pack(q_lens_buf=buf, kv_lens_count=count)
    expected_numel = math.prod(shape)
    assert pack.observed_numel(4) == expected_numel
    if override:
        pack.override_operand(4, [count], [1])
        assert pack.observed_numel(4) == expected_numel
    with pytest.raises(ValueError, match=match):
        binder.bind(pack, _GRAPH_THD_INDICES, 0x90000, 0)


def test_variant_pack_preserves_observed_numel_across_describe_and_override():
    m = cudnn._pybind_module
    layout = m.DeclaredLayout(1)
    layout.set(0, [2, 1, 1, 1], [1, 1, 1, 1], 4, 0, 32, 1)

    pack = m.VariantPackNative(1)
    # Transposed (2, 2) stride (1, 2) is dense on a permuted axis order, so describe_from re-describes it.
    transposed = m.make_operand_buffer(0x50000, [2, 2], 0, 32, 0, [1, 2])
    assert pack.read_from({0: transposed}, [0]) == []
    assert pack.observed_numel(0) == 4
    assert pack.describe_from(layout, []) == [0]
    assert list(pack.shape(0)) == [2, 1, 1, 1]
    assert pack.observed_numel(0) == 4

    pack.override_operand(0, [2], [1])
    assert pack.observed_numel(0) == 4
    pack.override_many(layout, [0], [[2]], [[1]])
    assert pack.observed_numel(0) == 4

    # Bare address stays unknown (-1).
    bare = m.VariantPackNative(1)
    bare.set_operand(0, 0x50000, [2], [1], 0, 32, 1, -1, -1, -1)
    assert bare.observed_numel(0) == -1

    # Overflowing product reports unknown numel (-1), zero bytes, and non-contiguous even with empty DLPack strides.
    binder, _, _ = _graph_thd_binder()
    overflow = _graph_thd_pack(q_lens_buf=m.make_operand_buffer(0x50000, [2**62, 4], 0, 32, 0, []))
    assert overflow.observed_numel(4) == -1
    assert overflow.observed_bytes(4) == 0
    with pytest.raises(ValueError, match="seq_lens.*contiguous"):
        binder.bind(overflow, _GRAPH_THD_INDICES, 0x90000, 0)

    # Zero-extent tensor has observed_numel == 0 (contiguous, like PyTorch is_contiguous()).
    empty_pack = m.VariantPackNative(1)
    assert empty_pack.read_from({0: m.make_operand_buffer(0x50000, [0, 2], 0, 32, 0, [1, 0])}, [0]) == []
    assert empty_pack.observed_numel(0) == 0


def _thd_lens_case():
    from test_sdpa_native_thd_binding import _fixture

    prep = __import__("cudnn.sdpa.fwd.prepared", fromlist=["_NATIVE_THD_ROLES", "_NATIVE_THD_INDICES"])
    spec, facts, _ = _fixture()
    n_roles = len(prep._NATIVE_THD_ROLES)
    pack = lambda: prep._native_pack_from_facts(facts)
    bind = lambda p: spec.native.bind(p, prep._NATIVE_THD_INDICES, 0x30000, 17)
    return pack, bind, n_roles, prep._NATIVE_THD_ROLES.index("q_lens"), facts["q_lens"].ptr, 5, "q_lens"


def _dense_lens_case():
    from test_sdpa_native_dense_binding import _fixture

    prep = __import__("cudnn.sdpa.fwd.prepared", fromlist=["_NATIVE_DENSE_ROLES"])
    spec, facts, _ = _fixture(paged=True)
    n_roles = len(prep._NATIVE_DENSE_ROLES)
    indices = tuple(range(n_roles))

    def pack():
        p = cudnn._pybind_module.VariantPackNative(n_roles)
        for i, role in enumerate(prep._NATIVE_DENSE_ROLES):
            prep._set_native_fact(p, i, facts.get(role))
        return p

    bind = lambda p: spec.native.bind(p, indices, 17)
    return pack, bind, n_roles, prep._NATIVE_DENSE_ROLES.index("seq_q_lens"), facts["seq_q_lens"].ptr, 4, "seq_q_lens"


@pytest.mark.parametrize("case", [_thd_lens_case, _dense_lens_case], ids=["thd", "dense"])
def test_length_binders_check_observed_layout_under_override_and_describe(case):
    m = cudnn._pybind_module
    new_pack, bind, n_roles, role_idx, ptr, n, name = case()

    def pack_with(buf):
        p = new_pack()
        assert p.read_operand(role_idx, buf)
        return p

    # A larger contiguous carrier overridden down to n stays valid (Rule 1).
    larger = pack_with(m.make_operand_buffer(ptr, [n + 1], 0, 32, 0, [1]))
    larger.override_operand(role_idx, [n], [1])
    bind(larger)

    # A bare address stays untouched.
    bare = new_pack()
    bare.set_operand(role_idx, ptr, [n], [1], 0, 32, 1, -1, -1, -1)
    bind(bare)

    # Expanded and transposed producer views masked by override_operand are refused.
    for shape, stride in (([n, 2], [1, 0]), ([2, n], [0, 1]), ([2, n], [1, 2])):
        masked = pack_with(m.make_operand_buffer(ptr, shape, 0, 32, 0, stride))
        masked.override_operand(role_idx, [n], [1])
        with pytest.raises(ValueError, match=f"{name}.*contiguous"):
            bind(masked)

    # A transposed producer view masked by describe_from is refused.
    layout = m.DeclaredLayout(n_roles)
    layout.set(role_idx, [n, 1, 1, 1], [1, 1, 1, 1], 4, 0, 32, 1)
    described = pack_with(m.make_operand_buffer(ptr, [2, n], 0, 32, 0, [1, 2]))
    assert described.describe_from(layout, [i for i in range(n_roles) if i != role_idx]) == [role_idx]
    with pytest.raises(ValueError, match=f"{name}.*contiguous"):
        bind(described)


def test_operand_buffer_roundtrip_preserves_producer_numel_and_noncontiguity():
    m = cudnn._pybind_module
    binder, _, _ = _graph_thd_binder()

    # Expanded (2, 2) stride (1, 0) re-described via override_operand, then re-read from OperandBuffer.
    pack1 = m.VariantPackNative(1)
    expanded = m.make_operand_buffer(0x50000, [2, 2], 0, 32, 0, [1, 0])
    assert pack1.read_operand(0, expanded)
    pack1.override_operand(0, [2], [1])
    assert pack1.observed_numel(0) == 4
    view1 = pack1.operand(0, 0)
    pack2 = _graph_thd_pack(q_lens_buf=view1)
    assert pack2.observed_numel(4) == 4
    assert pack2.observed_bytes(4) == 8
    with pytest.raises(ValueError, match="seq_lens.*contiguous"):
        binder.bind(pack2, _GRAPH_THD_INDICES, 0x90000, 0)

    # Contiguous (2, 2) permuted to (2, 2) stride (1, 2) must stay non-contiguous after re-read.
    pack5 = m.VariantPackNative(1)
    assert pack5.read_operand(0, m.make_operand_buffer(0x50000, [2, 2], 0, 32, 0, [2, 1]))
    pack6 = _graph_thd_pack(q_lens_buf=pack5.operand(0, 0).permute([1, 0]))
    assert pack6.observed_numel(4) == 4
    with pytest.raises(ValueError, match="seq_lens.*contiguous"):
        binder.bind(pack6, _GRAPH_THD_INDICES, 0x90000, 0)

    # Bare address stays valid on re-read (producer_contiguous == -1 does not force rejection).
    bare = m.VariantPackNative(1)
    bare.set_operand(0, 0x50000, [2], [1], 0, 32, 1, -1, -1, -1)
    pack7 = _graph_thd_pack(q_lens_buf=bare.operand(0, 0))
    assert pack7.observed_numel(4) == 2
    binder.bind(pack7, _GRAPH_THD_INDICES, 0x90000, 0)
