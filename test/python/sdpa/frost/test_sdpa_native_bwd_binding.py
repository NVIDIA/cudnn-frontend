# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed backward host ABI parity and current-storage validation."""

import ast
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cudnn
import pytest

from frost_test_utils import requires_dsl

from cudnn.sdpa.bwd import prepared as prep
from cudnn.sdpa.fwd.prepared import BufferFacts, _set_native_fact

pytestmark = [pytest.mark.L0]
_ARCHES = (
    "sm80",
    "sm100",
    "sm107",
    "sm107_thd",
    "sm120",
    "sm100_d128",
    "sm100_d128_pair",
    "sm100_d128_thd",
    "sm100_d128_grouped_thd",
)
_D128_THD_ARCHES = ("sm100_d128_thd", "sm100_d128_grouped_thd")
_WORKSPACE = 0x700000000000


def _fixture(arch="sm100", dtype="bfloat16", features=True, wide=0, workspace_bytes=4096):
    family = "sm100" if arch.startswith("sm100_d128") else arch.split("_thd")[0]
    # Read the selected implementation's actual pointer entry, including the isolated recompute body.
    d128_entry = {
        "sm100_d128": "host_recompute",
        "sm100_d128_pair": "host_pair",
        "sm100_d128_accum": "host_accum",
        "sm100_d128_thd": "host_thd",
        "sm100_d128_grouped_dense": "host_grouped_dense",
        "sm100_d128_grouped_thd": "host_grouped_thd",
    }.get(arch)
    filename = {"sm100_d128": "d128_f16_recompute/prepared_host.py", "sm100_d128_pair": "d128_f16_pair/prepared_host.py"}.get(
        arch, "d128_f16_accum/prepared_host.py" if d128_entry else "prepared_host.py"
    )
    path = Path(prep.__file__).parent / "kernels" / family / filename
    entry = d128_entry or ("host_f16_thd" if arch == "sm107_thd" else "host_f16" if family == "sm107" else "host")
    host = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == entry)
    names = [arg.arg for arg in host.args.args if arg.annotation is None or "Constexpr" not in ast.unparse(arg.annotation)]
    # SM80 binds these four immutable launch bounds through functools.partial.
    if family == "sm80":
        assert names[:4] == ["t_q", "t_kv", "max_sq", "max_skv"]
        names = names[4:]
    if arch in _D128_THD_ARCHES:
        assert names[:8] == ["t_q", "t_kv", "t_q_phys", "t_kv_phys", "max_sq", "max_skv", "stats_head_stride", "batch"]
        names = names[8:]
    aliases = {"lse": "stats", "q_lens": "seq_q", "kv_lens": "seq_kv"}
    if arch in _D128_THD_ARCHES:
        aliases.update({"ro_" + port: "ragged_" + port for port in ("q", "k", "v", "o", "do", "dq", "dk", "dv", "stats")})
    roles = tuple(aliases.get(name.removesuffix("_ptr"), name.removesuffix("_ptr")) for name in names[: names.index("workspace")])
    ops, declared, facts = [], [], {}
    for i, role in enumerate(roles):
        enabled = i < (11 if arch in _D128_THD_ARCHES else 9) or (features and role != "delta")
        if not enabled:
            ops.append(None)
            declared.append(None)
            continue
        # ro_*: the SM80 bound ragged offsets, int64 like the graph's.
        dt = (
            "int32"
            if role.startswith("seq_")
            else "int64" if role.startswith(("ro_", "ragged_")) else "float32" if role in ("stats", "sink", "dsink", "bias", "dbias") else dtype
        )
        shape, strides = ((2,), (1,)) if i >= 9 else ((2, 3, 5, 8), (160, 8, 32, 1))
        if role.startswith("ragged_"):
            shape, strides = (3,), (1,)
        if role == "stats":
            shape, strides = (2, 3, 5, 1), (21, 7, 1, 1)
        if wide and i < 9:
            strides = ((2**32 + strides[0]) if wide == 1 else 2**30, *strides[1:])
            shape = ((2 if wide == 1 else 6), *shape[1:])
        span = 1 + sum((n - 1) * st for n, st in zip(shape, strides))
        size = 2 if dt in ("float16", "bfloat16") else 8 if dt == "int64" else 4
        alignment = 16 if i < 9 and role != "stats" else size
        ops.append(prep.Operand(dt, shape, strides, span, alignment, size))
        declared.append((shape, strides))
        facts[role] = BufferFacts(0x100000000000 + i * 2**40, dt, (2, 0), span, shape, strides)
    frames = []

    def entry(*frame):
        assert len(frame) == len(names), (names, frame)
        frames.append(frame)

    spec = prep.BwdLaunchSpec(
        object(),
        entry,
        tuple(ops),
        workspace_bytes,
        0,
        0.125,
        "sdpa_bwd_" + family,
        roles=roles,
        scale_log2="scale_log2" in names,
        length_form=any(n in names for n in ("lens_form", "length_form")),
        native_binding=False,
    )
    native = cudnn._pybind_module._SdpaBwdBinder(spec, tuple(declared))
    return spec, native, facts, tuple(declared), frames


def _pack(spec, facts):
    pack = cudnn._pybind_module.VariantPackNative(len(spec.operands))
    for i, role in enumerate(spec.roles):
        _set_native_fact(pack, i, facts.get(role))
    return pack


def _native(spec, native, facts, workspace=_WORKSPACE, stream=17, overridden=()):
    return native.bind(_pack(spec, facts), tuple(range(len(spec.operands))), workspace, stream, overridden)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("scale", [None, 0.0, -0.0, 0.375])
def test_standalone_uses_the_native_host_contract(arch, scale, monkeypatch):
    spec, _, facts, geometry, frames = _fixture(arch)
    expected = prep._bind_python(spec, facts, _WORKSPACE, 29, scale=scale, geometry=geometry)
    # An explicit 0 is a zero scale; only an omitted scale takes the plan's. hex() keeps -0.0 distinct from 0.0.
    slot = len(spec.operands) + 1 + spec.scale_log2
    assert expected[slot].hex() == float(spec.scale if scale is None else scale).hex()
    spec = replace(spec, native_binding=True)
    monkeypatch.setattr(prep, "_bind_python", lambda *a, **k: pytest.fail("half template entered the Python binder"))
    prep.execute(spec, facts, _WORKSPACE, 29, scale=scale, geometry=geometry)
    assert frames == [tuple(expected)]
    assert frames[0][slot].hex() == expected[slot].hex()
    changed = {role: fact._replace(ptr=fact.ptr + 0x10000) for role, fact in facts.items()}
    rebound = prep.bind(spec, changed, _WORKSPACE, 31, geometry=geometry)
    for i, role in enumerate(spec.roles):
        if role in changed:
            assert rebound[i] == changed[role].ptr
    assert rebound[-1] == 31


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("native_binding", [False, True])
@pytest.mark.parametrize("external_delta", [False, True])
@pytest.mark.parametrize("scale", [None, 0.0, -0.0, 0.375])
def test_shared_standalone_adapter_uses_current_native_storage(native_binding, external_delta, scale, monkeypatch):
    from types import SimpleNamespace

    import torch
    import cudnn._device as device
    from cudnn.sdpa.bwd import prepared_sm107
    from cudnn.sdpa.fwd import prepared as fwd_prep

    spec, _, facts, _, frames = _fixture("sm107", features=False)
    ops = list(spec.operands)
    # Kernel operands use BSHD; standalone carriers declare logical BHSD.
    for i, role in enumerate(spec.roles[:9]):
        op = ops[i]
        if role == "stats":
            ops[i] = replace(op, shape=(2, 3, 5), strides=(15, 5, 1), span=30)
            facts[role] = facts[role]._replace(shape=(30,), strides=(1,), span=30)
        else:
            facts[role] = facts[role]._replace(shape=tuple(op.shape[j] for j in (0, 2, 1, 3)), strides=tuple(op.strides[j] for j in (0, 2, 1, 3)))
    if external_delta:
        i = spec.roles.index("delta")
        ops[i] = prep.Operand("float32", (2, 3, 5), (15, 5, 1), 30, 4, 4)
        facts["delta"] = BufferFacts(0x100000000000 + i * 2**40, "float32", (2, 0), 30, (2, 3, 5), (15, 5, 1))
    spec = replace(spec, operands=tuple(ops), native_binding=native_binding)
    api = SimpleNamespace(_prepared=spec, q_desc=SimpleNamespace(device=torch.device("cuda", 0)))
    workspace = BufferFacts(_WORKSPACE, "uint8", (2, 0), 4096, (4096,), (1,))
    contexts = []
    monkeypatch.setattr(fwd_prep, "facts_of_tensor", lambda tensor: tensor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=17))
    monkeypatch.setattr(device, "ensure_current_context", lambda stream, dev: contexts.append((stream, dev)))
    expected_bind = prep._bind_python
    if native_binding:
        monkeypatch.setattr(prep, "_bind_python", lambda *a, **kw: pytest.fail("standalone adapter fell back to Python binding"))

    def execute(current, ws=workspace, stream=None):
        prepared_sm107.execute_standalone(api, [current.get(role) for role in spec.roles], ws, stream, scale)

    for offset, stream in ((0, None), (0x10000, 29)):
        current = {role: f._replace(ptr=f.ptr + offset) for role, f in facts.items()}
        expected = expected_bind(spec, current, workspace.ptr, 17 if stream is None else stream, scale=scale)
        execute(current, stream=stream)
        assert frames[-1] == tuple(expected)
        scale_slot = len(spec.operands) + 1 + spec.scale_log2
        assert frames[-1][scale_slot].hex() == float(spec.scale if scale is None else scale).hex()
    assert contexts == [(17, 0), (29, 0)]
    # Reject current storage before entry, including the optional external delta.
    bad_facts = [
        dict(current, q=current["q"]._replace(shape=(current["q"].span,), strides=(1,))),
        dict(current, stats=current["stats"]._replace(shape=(29,), span=29)),
        dict(current, dq=current["dq"]._replace(ptr=current["dq"].ptr + 1)),
    ]
    if external_delta:
        bad_facts.extend([dict(current, delta=None), dict(current, delta=current["delta"]._replace(dtype="bfloat16"))])
    for bad in bad_facts:
        with pytest.raises(ValueError):
            execute(bad)
    with pytest.raises(ValueError, match="workspace"):
        execute(current, ws=workspace._replace(span=4095))
    assert len(frames) == 2


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", ["sm100", "sm107"])
def test_standalone_geometry_accepts_lists(arch):
    """#1631: the SM100/SM107 standalone callers pass the geometry as a list; nanobind's cast<tuple> rejected it."""
    spec, native, facts, geometry, _ = _fixture(arch)
    pack, indices = _pack(spec, facts), tuple(range(len(spec.operands)))
    expected = native.bind(pack, indices, _WORKSPACE, 17, (), None, True, geometry)
    as_lists = [None if g is None else [list(g[0]), list(g[1])] for g in geometry]
    assert native.bind(pack, indices, _WORKSPACE, 17, (), None, True, as_lists) == expected
    assert native.bind(pack, indices, _WORKSPACE, 17, (), None, True, list(geometry)) == expected
    wrong = list(geometry)
    wrong[0] = [list(wrong[0][0][::-1]), list(wrong[0][1])]
    with pytest.raises(ValueError, match="runtime geometry"):
        native.bind(pack, indices, _WORKSPACE, 17, (), None, True, wrong)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", ["sm80", "sm100", "sm107_thd", *_D128_THD_ARCHES])
@pytest.mark.parametrize("q_prefix,kv_prefix", [(False, False), (True, False), (False, True), (True, True)])
def test_native_standalone_prefix_form_and_storage(arch, q_prefix, kv_prefix):
    spec, _, facts, _, _ = _fixture(arch)
    ops = list(spec.operands)
    for role, prefix in (("seq_q", q_prefix), ("seq_kv", kv_prefix)):
        i = spec.roles.index(role)
        ops[i] = replace(ops[i], allowed_numels=(2, 3))
        count = 3 if prefix else 2
        facts[role] = facts[role]._replace(shape=(count,), strides=(1,), span=count)
    spec = replace(spec, operands=tuple(ops), native_binding=True)
    frame = prep.bind(spec, facts, _WORKSPACE, 17)
    assert frame[-2] == int(q_prefix) | (int(kv_prefix) << 1)
    for role, prefix in (("seq_q", q_prefix), ("seq_kv", kv_prefix)):
        if prefix:
            with pytest.raises(ValueError, match="backing storage"):
                prep.bind(spec, dict(facts, **{role: facts[role]._replace(span=2)}), _WORKSPACE, 17)
        with pytest.raises(ValueError, match="contiguous"):
            prep.bind(spec, dict(facts, **{role: facts[role]._replace(strides=(2,), span=6)}), _WORKSPACE, 17)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _D128_THD_ARCHES)
@pytest.mark.parametrize(
    "role,fault",
    [
        ("seq_q", "missing"),
        ("seq_kv", "short"),
        ("ragged_q", "dtype"),
        ("ragged_stats", "alignment"),
        ("ragged_dv", "overlap"),
    ],
)
def test_d128_thd_metadata_revalidates_current_storage(arch, role, fault):
    spec, native, facts, _, frames = _fixture(arch)
    indices = tuple(range(len(spec.operands)))
    native.execute(_pack(spec, facts), indices, _WORKSPACE, 17, ())
    assert len(frames) == 1
    fact = facts[role]
    bad = {
        "missing": None,
        "dtype": fact._replace(dtype="float32"),
        "alignment": fact._replace(ptr=fact.ptr + 1),
        "short": fact._replace(span=fact.span - 1),
        "overlap": fact._replace(ptr=_WORKSPACE),
    }[fault]
    changed = facts | {role: bad}
    with pytest.raises(ValueError):
        prep.bind(spec, changed, _WORKSPACE, 31, raw_storage=True)
    with pytest.raises(ValueError):
        native.execute(_pack(spec, changed), indices, _WORKSPACE, 31, ())
    assert len(frames) == 1
    native.execute(_pack(spec, facts), indices, _WORKSPACE, 47, ())
    assert len(frames) == 2 and frames[-1][-1] == 47


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("features", [False, True])
@pytest.mark.parametrize("wide", [0, 1, 2], ids=["ordinary", "wide_stride", "wide_product"])
def test_actual_backward_host_frames_match_python(arch, dtype, features, wide):
    spec, native, facts, declared, frames = _fixture(arch, dtype, features, wide)
    held = []
    for delta, stream in ((0, 0), (2**34, 17), (2**35, 29)):
        current = {role: f._replace(ptr=f.ptr + delta) for role, f in facts.items()}
        actual = _native(spec, native, current, _WORKSPACE + delta, stream)
        expected = prep.bind(spec, current, _WORKSPACE + delta, stream, raw_storage=True)
        assert list(actual) == expected
        native.execute(_pack(spec, current), tuple(range(len(spec.operands))), _WORKSPACE + delta, stream, ())
        assert list(frames[-1]) == expected
        held.append((actual, tuple(expected)))
    assert all(actual == expected for actual, expected in held)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", ["sm100_d128_accum", "sm100_d128_grouped_dense"])
def test_dense_d128_accumulation_host_frame_matches_python(arch):
    # These dense variants share the nine-operand ABI. Retain a complete frame
    # comparison, including pointer rebinding, stream changes and wide products.
    test_actual_backward_host_frames_match_python(arch, "bfloat16", False, 2)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("role", ["q", "stats", "dq", "dk", "dv"])
@pytest.mark.parametrize("fault", ["missing", "dtype", "device", "cpu", "alignment", "short", "overlap"])
def test_backward_rejects_current_storage_after_warmup(arch, role, fault):
    spec, native, facts, declared, frames = _fixture(arch)
    _native(spec, native, facts)
    f = facts[role]
    bad = {
        "missing": None,
        "dtype": f._replace(dtype="int32" if f.dtype != "int32" else "float32"),
        "device": f._replace(device=(2, 1)),
        "cpu": f._replace(device=(1, 0)),
        "alignment": f._replace(ptr=f.ptr + 1),
        "short": f._replace(span=f.span - 1),
        "overlap": f._replace(ptr=_WORKSPACE),
    }[fault]
    changed = dict(facts, **{role: bad})
    with pytest.raises(ValueError):
        prep.bind(spec, changed, _WORKSPACE, 0, raw_storage=True)
    with pytest.raises(ValueError):
        native.execute(_pack(spec, changed), tuple(range(len(spec.operands))), _WORKSPACE, 0, ())
    assert frames == []
    assert list(_native(spec, native, facts)) == prep.bind(spec, facts, _WORKSPACE, 17, raw_storage=True)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("role", ["q", "stats", "dv"])
def test_backward_raw_storage_and_explicit_geometry(arch, role):
    spec, native, facts, declared, _ = _fixture(arch)
    i = spec.roles.index(role)
    f = facts[role]
    changed = dict(facts, **{role: f._replace(shape=(f.span,), strides=(1,))})
    # Producer shape is not a graph override. Both binders accept raw storage.
    assert list(_native(spec, native, changed)) == prep.bind(spec, changed, _WORKSPACE, 17, raw_storage=True)
    geometry = tuple(g if j == i else None for j, g in enumerate(declared))
    with pytest.raises(ValueError, match="runtime geometry"):
        prep.bind(spec, changed, _WORKSPACE, 17, geometry=geometry, raw_storage=True)
    with pytest.raises(ValueError, match="runtime geometry"):
        _native(spec, native, changed, overridden=(i,))
    # Singleton dimensions and their strides do not change addressed geometry.
    same = f._replace(shape=(*f.shape, 1), strides=(*f.strides, 999))
    assert list(_native(spec, native, dict(facts, **{role: same}), overridden=(i,))) == prep.bind(
        spec, dict(facts, **{role: same}), _WORKSPACE, 17, geometry=geometry, raw_storage=True
    )


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _ARCHES)
def test_backward_native_binder_converts_sequence_geometry(arch):
    # The standalone adapters hand ``bind`` their per-call geometry as a LIST of (shape, strides) pairs
    # (``prepared_sm100.execute_standalone`` / ``prepared_sm107.execute_standalone``); the graph path builds tuples.  The native
    # binder converts any sequence, as the Python binder does, instead of refusing a list with a C++ cast error before the
    # geometry check runs.
    spec, _, facts, declared, _ = _fixture(arch)
    spec = replace(spec, native_binding=True)
    expected = prep.bind(spec, facts, _WORKSPACE, 17, geometry=declared, raw_storage=True)
    as_lists = [None if g is None else [list(g[0]), list(g[1])] for g in declared]
    assert prep.bind(spec, facts, _WORKSPACE, 17, geometry=list(declared), raw_storage=True) == expected
    assert prep.bind(spec, facts, _WORKSPACE, 17, geometry=as_lists, raw_storage=True) == expected
    changed = dict(facts, q=facts["q"]._replace(shape=(facts["q"].span,), strides=(1,)))
    with pytest.raises(ValueError, match="runtime geometry"):
        prep.bind(spec, changed, _WORKSPACE, 17, geometry=as_lists, raw_storage=True)
    with pytest.raises(ValueError, match="geometry count"):
        prep.bind(spec, facts, _WORKSPACE, 17, geometry=as_lists[:-1], raw_storage=True)
    # Something that is not a sequence is refused by Python's own TypeError, not by a C++ cast error.
    with pytest.raises(TypeError):
        prep.bind(spec, facts, _WORKSPACE, 17, geometry=7, raw_storage=True)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _ARCHES)
def test_backward_optional_and_unknown_raw_addresses(arch):
    spec, native, facts, _, frames = _fixture(arch, features=False)
    unknown = {role: f._replace(dtype="", device=(-1, -1), span=-1, shape=(), strides=()) for role, f in facts.items()}
    assert list(_native(spec, native, unknown)) == prep.bind(spec, unknown, _WORKSPACE, 17, raw_storage=True)
    absent = next((role for role, op in zip(spec.roles, spec.operands) if op is None), None)
    if absent:
        changed = dict(facts, **{absent: facts["stats"]})
        with pytest.raises(ValueError, match="was not compiled"):
            _native(spec, native, changed)
    assert not frames


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("workspace", [0, 1, -16, 2**63 - 16])
def test_backward_workspace_and_pointer_ranges(workspace):
    spec, native, facts, _, frames = _fixture()
    with pytest.raises(ValueError):
        native.execute(_pack(spec, facts), tuple(range(len(spec.operands))), workspace, 17, ())
    assert not frames


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("workspace_kind", ["null", "unused_overlap", "unused_unaligned"])
def test_backward_zero_workspace_preserves_host_frame(arch, workspace_kind):
    spec, native, facts, _, frames = _fixture(arch, features=False, workspace_bytes=0)
    assert cudnn._pybind_module._SdpaBwdBinder.supports_zero_workspace
    # A zero-byte region has no overlap or alignment requirement. The ABI still
    # carries its unused slot, including when a caller supplies an address.
    workspace = {"null": 0, "unused_overlap": facts["q"].ptr + 16, "unused_unaligned": 1}[workspace_kind]
    expected = prep._bind_python(spec, facts, workspace, 29, raw_storage=True)
    assert expected[len(spec.operands)] == workspace
    assert list(_native(spec, native, facts, workspace, 29)) == expected
    native.execute(_pack(spec, facts), tuple(range(len(spec.operands))), workspace, 29, ())
    prep.execute(spec, facts, workspace, 29, raw_storage=True)
    assert frames == [tuple(expected), tuple(expected)]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("native_binding", [False, True])
@pytest.mark.parametrize("workspace", [0, 1])
def test_backward_positive_workspace_rejects_missing_or_unaligned_storage(native_binding, workspace):
    spec, _, facts, _, frames = _fixture()
    spec = replace(spec, native_binding=native_binding)
    with pytest.raises(ValueError, match="aligned caller workspace"):
        prep.execute(spec, facts, workspace, 17, raw_storage=True)
    assert not frames


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "role,fault",
    [
        ("q", "missing"),
        ("stats", "alignment"),
        ("dq", "short"),
        ("dk", "alignment"),
        ("dv", "missing"),
    ],
)
def test_backward_zero_workspace_revalidates_operand_storage(role, fault):
    spec, native, facts, _, frames = _fixture(workspace_bytes=0)
    _native(spec, native, facts, 0)
    f = facts[role]
    changed = dict(facts, **{role: {"missing": None, "alignment": f._replace(ptr=f.ptr + 1), "short": f._replace(span=f.span - 1)}[fault]})
    with pytest.raises(ValueError):
        prep.execute(spec, changed, 0, 17, raw_storage=True)
    with pytest.raises(ValueError):
        native.execute(_pack(spec, changed), tuple(range(len(spec.operands))), 0, 17, ())
    assert not frames
    assert list(_native(spec, native, facts, 0)) == prep._bind_python(spec, facts, 0, 17, raw_storage=True)


@pytest.mark.cpu_only_test
def test_backward_zero_workspace_preserves_operand_address_range_check():
    spec, native, facts, _, frames = _fixture(workspace_bytes=0)
    changed = dict(facts, q=facts["q"]._replace(ptr=2**63 - 16))
    with pytest.raises(ValueError, match="storage address range"):
        native.execute(_pack(spec, changed), tuple(range(len(spec.operands))), 0, 17, ())
    assert not frames


@pytest.mark.cpu_only_test
def test_backward_frames_do_not_share_runtime_storage():
    spec, native, facts, _, _ = _fixture()

    def bind(i):
        current = {role: f._replace(ptr=f.ptr + i * 4096) for role, f in facts.items()}
        actual = _native(spec, native, current, _WORKSPACE + i * 4096, i)
        assert list(actual) == prep.bind(spec, current, _WORKSPACE + i * 4096, i, raw_storage=True)
        return actual

    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(bind, range(32)))
    assert len({frame[0] for frame in frames}) == 32
    assert [frame[-1] for frame in frames] == list(range(32))


@pytest.mark.L1
@requires_dsl
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("hkv", [4, 2])
def test_half_backward_graph_uses_native_binding(dtype, causal, hkv, monkeypatch):
    import torch

    cc = torch.cuda.get_device_capability()
    if cc in ((10, 0), (10, 3)):
        from test_sdpa_bwd_dsl_sm100 import _prepared_case, _check_prepared

        case = _prepared_case(dtype=getattr(torch, dtype), causal=causal, hkv=hkv)
    elif cc == (10, 7):
        from test_sdpa_bwd_dsl_sm107 import _prepared_case, _check_prepared

        case = _prepared_case(dt=getattr(torch, dtype), causal=causal, hkv=hkv, sq=128, skv=128)
    elif cc == (8, 0):
        from test_sdpa_bwd_prepared_sm80 import _case, _check as _check_prepared

        case = _case(dtype=getattr(torch, dtype), causal=causal, hk=hkv, features=True)
        case.tensors = case.bufs
    elif cc in ((12, 0), (12, 1)):
        from test_sdpa_bwd_dsl_sm120 import _prepared_bwd_case, _check_prepared_bwd as _check_prepared

        case = _prepared_bwd_case(getattr(torch, dtype), ("mha" if hkv == 4 else "gqa") if causal else "det2k")
    else:
        pytest.skip("requires a native half backward engine")
    launch = case.graph._compiled_plans[case.graph._plan_index]._prepared
    assert getattr(launch, "_native", None) is not None
    monkeypatch.setattr(prep, "facts_of_roles", lambda *args: pytest.fail("native backward reconstructed Python facts"))
    monkeypatch.setattr(prep, "bind", lambda *args, **kwargs: pytest.fail("native backward used the Python binder"))
    torch.cuda.set_sync_debug_mode("error")
    try:
        case.graph.execute(case.pack, case.workspace)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    _check_prepared(case)
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(captured):
            case.graph.execute(case.pack, case.workspace)
        for role in ("dq", "dk", "dv"):
            case.tensors[role].fill_(float("nan"))
        captured.replay()
        _check_prepared(case)
    finally:
        captured.reset()


@pytest.mark.cpu_only_test
def test_d128_accumulation_guard_is_shared_by_graph_and_standalone():
    from cudnn.sdpa.bwd.prepared_sm100_d128 import _GuardedAccumulationEntry

    spec, _, facts, geometry, frames = _fixture("sm100_d128_accum", features=False)
    guarded = _GuardedAccumulationEntry(spec.fn, spec.operands, spec.workspace_bytes)
    spec = replace(spec, fn=guarded, scale=0.125, native_binding=True)
    prep.execute(spec, facts, _WORKSPACE, 29, geometry=geometry)
    spec.native.execute(_pack(spec, facts), spec.native_indices, _WORKSPACE, 31, ())
    assert len(frames) == 2 and frames[-1][-2:] == (0.125, 31)
    for role in ("q", "stats", "dq"):
        changed = facts | {"dk": facts["dk"]._replace(ptr=facts[role].ptr + 16)}
        with pytest.raises(ValueError, match="overlaps"):
            spec.native.execute(_pack(spec, changed), spec.native_indices, _WORKSPACE, 31, ())
        assert len(frames) == 2
    for scale in (0.0, -0.125, float("nan"), float("inf"), 1e-50, 3e38):
        with pytest.raises(ValueError, match="scale"):
            prep.execute(spec, facts, _WORKSPACE, 29, scale=scale, geometry=geometry)
        assert len(frames) == 2


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch", _D128_THD_ARCHES)
@pytest.mark.parametrize("role", ["seq_q", "ragged_stats", "ragged_dv"])
def test_d128_thd_guard_rejects_output_metadata_aliases(arch, role):
    from cudnn.sdpa.bwd.thd_plan import GuardedFrame

    spec, _, facts, _, frames = _fixture(arch)
    spec = replace(spec, fn=GuardedFrame(spec.fn, spec.operands, spec.workspace_bytes), native_binding=True)
    prep.execute(spec, facts, _WORKSPACE, 17)
    changed = facts | {role: facts[role]._replace(ptr=facts["dk"].ptr)}
    with pytest.raises(ValueError, match="overlaps"):
        prep.execute(spec, changed, _WORKSPACE, 29)
    with pytest.raises(ValueError, match="overlaps"):
        spec.native.execute(_pack(spec, changed), spec.native_indices, _WORKSPACE, 31, ())
    assert len(frames) == 1
    spec.native.execute(_pack(spec, facts), spec.native_indices, _WORKSPACE, 47, ())
    assert len(frames) == 2


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("role", ["seq_q", "seq_kv"])
@pytest.mark.parametrize("arch", _D128_THD_ARCHES)
def test_d128_thd_guard_includes_the_last_prefix_element(arch, role):
    from cudnn.sdpa.bwd.thd_plan import GuardedFrame

    spec, _, facts, _, frames = _fixture(arch)
    operands = list(spec.operands)
    slot = spec.roles.index(role)
    operands[slot] = replace(operands[slot], allowed_numels=(2, 3))
    spec = replace(spec, operands=tuple(operands))
    spec = replace(spec, fn=GuardedFrame(spec.fn, spec.operands, spec.workspace_bytes), native_binding=True)
    # Two lengths fit immediately before dK; a third prefix word aliases it.
    current = facts | {role: facts[role]._replace(ptr=facts["dk"].ptr - 8)}
    prep.execute(spec, current, _WORKSPACE, 17)
    current[role] = current[role]._replace(shape=(3,), strides=(1,), span=3)
    with pytest.raises(ValueError, match="overlaps"):
        prep.execute(spec, current, _WORKSPACE, 29)
    assert len(frames) == 1


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("engine", ["sm80", "sm100", "sm107_d512", "sm120"])
@pytest.mark.parametrize("pair", [("dq", "dk"), ("dq", "dv"), ("dk", "dv")])
@pytest.mark.parametrize("raw_storage", [False, True])
def test_native_gradient_overlap_rejected_before_entry(engine, pair, raw_storage):
    spec, _, facts, geometry, frames = _fixture("sm100" if engine == "sm107_d512" else engine, features=False)
    spec = replace(spec, name="sdpa_bwd_" + engine)
    spec = replace(spec, native_binding=True)
    prep.execute(spec, facts, _WORKSPACE, 17, raw_storage=raw_storage, geometry=geometry)
    first, second = pair
    for shift in (0, 16, 64):
        bad = dict(facts)
        bad[second] = bad[second]._replace(ptr=bad[first].ptr + shift)
        with pytest.raises(ValueError, match=first + " overlaps " + second):
            prep.execute(spec, bad, _WORKSPACE, 17, raw_storage=raw_storage, geometry=geometry)
    assert len(frames) == 1, "invalid gradients must be rejected before any launch"
    prep.execute(spec, facts, _WORKSPACE, 29, raw_storage=raw_storage, geometry=geometry)
    assert len(frames) == 2


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("pair", [("dq", "dsink"), ("dk", "dsink"), ("dv", "dsink"), ("dq", "dbias"), ("dk", "dbias"), ("dv", "dbias"), ("dsink", "dbias")])
@pytest.mark.parametrize("raw_storage", [False, True])
def test_sm120_aux_output_overlap_rejected_before_entry(pair, raw_storage):
    spec, _, facts, geometry, frames = _fixture("sm120", features=True)
    spec = replace(spec, native_binding=True)
    prep.execute(spec, facts, _WORKSPACE, 17, raw_storage=raw_storage, geometry=geometry)
    first, second = pair
    for shift in (0, 4):
        bad = dict(facts)
        bad[second] = bad[second]._replace(ptr=bad[first].ptr + shift)
        with pytest.raises(ValueError, match=first + " overlaps " + second):
            prep.execute(spec, bad, _WORKSPACE, 17, raw_storage=raw_storage, geometry=geometry)
    assert len(frames) == 1, "overlapping auxiliary outputs must be rejected before any launch"
    prep.execute(spec, facts, _WORKSPACE, 29, raw_storage=raw_storage, geometry=geometry)
    assert len(frames) == 2


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("engine", ["sm80", "sm100", "sm107_d512", "sm120"])
@pytest.mark.parametrize("strides", [(96, 48, 16, 1), (192, 16, 64, 1), (256, 64, 16, 1), (176, 80, 24, 1), (128, 56, 24, 1), (160, 80, 24, 1)])
@pytest.mark.parametrize("second_layout", [None, ((2, 2, 3, 8), (176, 80, 24, 1)), ((2, 2, 3, 16), (176, 80, 24, 1))])
@pytest.mark.parametrize("pair", [("dq", "dk"), ("dq", "dv"), ("dk", "dv")])
def test_native_shared_gradient_storage_matches_address_oracle(engine, strides, second_layout, pair):
    from itertools import product

    spec, _, facts, _, frames = _fixture("sm100" if engine == "sm107_d512" else engine, features=False)
    spec = replace(spec, name="sdpa_bwd_" + engine)
    shape = (2, 2, 3, 8)
    addresses = []
    ops = list(spec.operands)
    for role, (dims, layout) in zip(pair, ((shape, strides), (shape, strides) if second_layout is None else second_layout)):
        offsets = {sum(i * s for i, s in zip(index, layout)) for index in product(*(range(n) for n in dims))}
        addresses.append(offsets)
        span = max(offsets) + 1
        i = spec.roles.index(role)
        ops[i] = replace(ops[i], shape=dims, strides=layout, span=span)
        facts[role] = facts[role]._replace(shape=dims, strides=layout, span=span)
    spec = replace(spec, operands=tuple(ops), native_binding=True)
    # Includes exact and shifted overlap, legal interleaved runs, and finite
    # disjoint layouts that cannot be separated by a stride-GCD check alone.
    # Head/batch gaps may be smaller than a row gap; mixed layouts and both
    # pointer orders must not inherit a shortcut for matching run starts.
    first, second = pair
    span = max(map(max, addresses)) + 1
    limit = (span + 15) // 8 * 8
    for delta in range(-limit, limit + 1, 8):
        current = dict(facts)
        current[second] = facts[second]._replace(ptr=facts[first].ptr + 2 * delta)
        overlap = not addresses[0].isdisjoint({x + delta for x in addresses[1]})
        if overlap:
            with pytest.raises(ValueError, match=first + " overlaps " + second):
                prep.bind(spec, current, _WORKSPACE, 17)
        else:
            frame = prep.bind(spec, current, _WORKSPACE, 17)
            assert frame[spec.roles.index(second)] == current[second].ptr
    assert not frames


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("offset", [252, 256, 280, 284, 288])
def test_sm120_dsink_at_padded_dq_boundary(offset):
    # Each BF16 row uses 256 of 288 bytes. Extra batch padding reduces the stride GCD
    # to 32 bytes, so only the exact address walk can prove separation.
    spec, _, facts, _, frames = _fixture("sm120", features=True)
    shape, strides = (2, 2, 128, 128), (36896, 18432, 144, 1)
    span = 1 + sum((n - 1) * st for n, st in zip(shape, strides))
    ops = list(spec.operands)
    i = spec.roles.index("dq")
    ops[i] = replace(ops[i], shape=shape, strides=strides, span=span)
    spec = replace(spec, operands=tuple(ops), native_binding=True)
    facts["dq"] = facts["dq"]._replace(shape=shape, strides=strides, span=span)
    facts["dsink"] = facts["dsink"]._replace(ptr=facts["dq"].ptr + offset)
    if 256 <= offset and offset + 8 <= 288:
        prep.execute(spec, facts, _WORKSPACE, 17, raw_storage=True)
        assert len(frames) == 1
    else:
        with pytest.raises(ValueError, match="dq overlaps dsink"):
            prep.execute(spec, facts, _WORKSPACE, 17, raw_storage=True)
        assert not frames


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("offset, head_stride, overlaps", [(16, 2, False), (16, 8, False), (24, 2, True), (12, 2, True), (32, 2, True), (64, 2, False)])
@pytest.mark.parametrize("observed_span", [-1, 24])
def test_composite_dsink_finite_pitch_gap(offset, head_stride, overlaps, observed_span, monkeypatch):
    """A finite dSink may fit between dQ's runs even when their strides have a smaller GCD."""
    from types import SimpleNamespace

    from cudnn.sdpa.bwd.dsink_pass import SinkGradLaunch
    from cudnn.sdpa.fwd import prepared as fwd_prep

    dq = prep.Operand("bfloat16", (2, 8), (16, 1), 24, 16, 2)
    dsink = prep.Operand("float32", (1, 2, 1, 1), (2 * head_stride, head_stride, 1, 1), head_stride + 1, 4, 4)
    base = 0x100000
    facts = (SimpleNamespace(ptr=base, span=observed_span), SimpleNamespace(ptr=base + offset, span=dsink.span))
    monkeypatch.setattr(fwd_prep, "facts_of_roles", lambda pack, indices: [facts[i] for i in indices])
    calls = []
    main = SimpleNamespace(execute=lambda *args: calls.append("main"))
    sink = SimpleNamespace(bind=lambda *args, **kwargs: (), spec=SimpleNamespace(workspace_bytes=16, fn=lambda *args: calls.append("sink")))
    launch = SinkGradLaunch(main, sink, 256, (("dq", 0, dq),), ("dsink", 1, dsink))
    pack = SimpleNamespace(index_of=lambda uid: uid)
    if overlaps:
        with pytest.raises(ValueError, match="dsink overlaps dq"):
            launch.execute(pack, _WORKSPACE, None, 17)
        assert not calls
    else:
        launch.execute(pack, _WORKSPACE, None, 17)
        assert calls == ["main", "sink"]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("engine", ["sm100", "sm107_d512"])
@pytest.mark.parametrize("shift", [16, 32])
@pytest.mark.parametrize("flat", [False, True])
def test_gradient_overlap_uses_declared_graph_addresses(engine, shift, flat):
    """A graph carrier supplies storage, not a replacement kernel layout."""
    spec, _, facts, _, frames = _fixture("sm100", features=False)
    shape, strides = (2, 2, 3, 8), (96, 48, 16, 1)
    ops = list(spec.operands)
    for role in ("dq", "dk"):
        i = spec.roles.index(role)
        ops[i] = replace(ops[i], shape=shape, strides=strides, span=184)
        facts[role] = facts[role]._replace(shape=shape, strides=strides, span=512)
    spec = replace(spec, name="sdpa_bwd_" + engine, operands=tuple(ops), native_binding=True)
    changed = dict(facts)
    # The strided carrier's own addressed elements overlap at shift=16, but
    # the compiled layout writes disjoint alternating 16-byte rows there.
    changed["dk"] = facts["dk"]._replace(ptr=facts["dq"].ptr + shift, shape=(512,) if flat else shape, strides=(1,) if flat else (128, 64, 8, 1))
    indices = tuple(range(len(spec.operands)))
    if shift == 16:
        spec.native.execute(_pack(spec, changed), indices, _WORKSPACE, 17, ())
        assert len(frames) == 1
    else:
        with pytest.raises(ValueError, match="dq overlaps dk"):
            spec.native.execute(_pack(spec, changed), indices, _WORKSPACE, 17, ())
        assert not frames
    # Explicit geometry overrides remain a different contract: this fixed
    # host cannot accept a different layout, even if storage is sufficient.
    with pytest.raises(ValueError, match="runtime geometry"):
        spec.native.execute(_pack(spec, changed), indices, _WORKSPACE, 17, (spec.roles.index("dk"),))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("native_binding", [False, True])
@pytest.mark.parametrize("token_stride", [16, 32])
@pytest.mark.parametrize("pair", [("dq", "dk"), ("dk", "dv")])
@pytest.mark.parametrize("bucketed", ["all", "first"])
def test_bucketed_gradients_are_checked_pairwise_on_every_row(native_binding, token_stride, pair, bucketed):
    """THD gradients bound below their declared capacity (``min_span``): pairs are compared by their bound extents and
    declared runs, on a row outside the native list. With one bucketed gradient, its full-span peers are compared too."""
    spec, _, facts, _, frames = _fixture("sm100", features=False)
    shape, strides, live = (1, 8, 2, 8), (8 * token_stride, token_stride, 8, 1), 3
    span, bound = 1 + 7 * token_stride + 15, 1 + (live - 1) * token_stride + 15
    ops = list(spec.operands)
    first, second = pair
    for role in ("dq", "dk", "dv"):
        i = spec.roles.index(role)
        tight = bucketed == "all" or role == first
        ops[i] = replace(ops[i], shape=shape, strides=strides, span=span, min_span=1 if tight else -1)
        rows = live if tight else 8
        facts[role] = facts[role]._replace(shape=(rows, 2, 8), strides=(token_stride, 8, 1), span=bound if tight else span)
    spec = replace(spec, name="sdpa_bwd_sm100_d128", operands=tuple(ops), native_binding=native_binding)
    itemsize = ops[spec.roles.index(first)].itemsize

    def bind(offset_bytes):
        current = dict(facts)
        current[second] = facts[second]._replace(ptr=facts[first].ptr + offset_bytes)
        return prep.bind(spec, current, _WORKSPACE, 17)

    # Right after the first gradient's bound rows, inside its declared capacity: legal for a bucketed caller.
    bind((bound * itemsize + 15) // 16 * 16)
    for shift in (0, 16, (bound - 16) * itemsize // 16 * 16):
        with pytest.raises(ValueError, match=first + " overlaps " + second):
            bind(shift)
    if token_stride == 32:
        # Interleaved [T, 2, H, D] rows: disjoint although the extents overlap.
        bind(16 * itemsize)
    assert not frames
