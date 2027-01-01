# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Native/Python binding contracts and bounded SM100 graph execution checks."""

import sdpa_binding_reference as binding_reference

import ast
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import cudnn
from cudnn.sdpa.fwd import prepared as prep

pytestmark = [pytest.mark.L0]


def _parts(cc):
    """The parts a GPU case declared for ``cc`` runs on. The SM100 cases (the (10, 0) default) run on SM103 too, which serves the same sm100
    bodies compiled for sm_103a; test_sdpa_native_arch_binding.py names its other cc 10.3 and cc 10.7 cases explicitly."""
    return ((10, 0), (10, 3)) if cc == (10, 0) else (cc,)


def _parts_label(cc):
    return " or ".join(f"SM{major}{minor}" for major, minor in _parts(cc))


def _fixture(dtype="bfloat16", paged=False, hnd=False, lse=True, lengths=True, d=128, sq=1, v_hnd=None, d_v=None):
    d_v = d if d_v is None else d_v
    s = prep.DenseLaunchSpec()
    s.b, s.qh, s.kh, s.d_qk, s.d_v = 4, 8, 2, d, d_v
    s.s_q_max, s.s_k_max, s.page_size, s.tile_n = sq, 128, 16, 128
    s.paged, s.paged_hnd, s.has_lse, s.has_sink = paged, hnd, lse, False
    s.paged_v_hnd = hnd if v_hnd is None else v_hnd
    s.seq_kv_present, s.seq_q_present = lengths, lengths
    s.device_index, s.split, s.window_right = 0, 1, 0
    s.ragged = s.fp32_partial = s.shape_fixed = s.lpt_grid_fixed = s.kv_tail_native = s.causal = s.causal_bottom_right = False
    s.gate_expect = s.quant = s.combine = None
    s.expect = dict.fromkeys(("q", "k", "v", "o"), dtype)
    host_name = "d512_f16_2x2/kernel.py" if d > 512 else "d256_f16_swap_ab/kernel.py" if d == 256 else "d128_f16_single_q/kernel.py"
    host_path = Path(prep.__file__).parent / "kernels/sm100" / host_name
    host = next(n for n in ast.parse(host_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_host")
    s.order = [arg.arg for arg in host.args.args if arg.annotation is None or "Constexpr" not in ast.unparse(arg.annotation)]
    s.index = {name: i for i, name in enumerate(s.order)}
    s.template = [None] * len(s.order)
    s.template[s.index["seq_q_lens_addr"]] = 0
    s.owner = object()
    frames = []
    s.fn = lambda *frame: frames.append(frame)
    facts = {}
    for i, (role, h, seq) in enumerate((("q", 8, sq), ("k", 2, 128), ("v", 2, 128), ("o", 8, sq))):
        width = d if role in ("q", "k") else d_v
        shape, strides = (4, h, seq, width), (seq * h * width, width, h * width, 1)
        if paged and role in ("k", "v"):
            shape = (32, h, 16, width)
            pool_hnd = s.paged_v_hnd if role == "v" else hnd
            strides = (16 * h * width, 16 * width, width, 1) if pool_hnd else (16 * h * width, width, h * width, 1)
        span = sum((n - 1) * st for n, st in zip(shape, strides)) + 1
        facts[role] = prep.BufferFacts(0x1000 * (i + 1), dtype, (2, 0), span, shape, strides)
    if lengths:
        for i, role in enumerate(("seq_q_lens", "seq_kv_lens")):
            facts[role] = prep.BufferFacts(0x10000 + i * 0x1000, "int32", (2, 0), 4, (4,), (1,))
    if lse:
        facts["lse"] = prep.BufferFacts(0x20000, "float32", (2, 0), 32 * sq, (4, 8, sq), (8 * sq, 1, 8))
    if paged:
        for i, role in enumerate(("block_table", "block_table_v")):
            facts[role] = prep.BufferFacts(0x30000 + i * 0x1000, "int32", (2, 0), 32, (4, 8), (8, 1))
    s.native_roles = prep._NATIVE_DENSE_ROLES
    s.native_indices = prep._NATIVE_DENSE_INDICES
    s.native = cudnn._pybind_module._SdpaDenseBinder(s)
    return s, facts, frames


def _pack(facts):
    pack = cudnn._pybind_module.VariantPackNative(len(prep._NATIVE_DENSE_ROLES))
    for i, role in enumerate(prep._NATIVE_DENSE_ROLES):
        prep._set_native_fact(pack, i, facts.get(role))
    return pack


def _native(s, facts, stream=17):
    return s.native.bind(_pack(facts), tuple(range(len(prep._NATIVE_DENSE_ROLES))), stream)


def _equal(s, facts, stream=17):
    actual = _native(s, facts, stream)
    assert list(actual) == binding_reference.bind_dense(s, facts, stream, stream)
    return actual


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("paged,hnd,v_hnd", [(False, False, False), (True, False, False), (True, True, True), (True, False, True), (True, True, False)])
@pytest.mark.parametrize("lse", [False, True])
@pytest.mark.parametrize("lengths", [False, True])
@pytest.mark.parametrize("d,sq", [(64, 1), (128, 1), (256, 1), (256, 4)])
def test_native_dense_matches_python_and_rebinds(dtype, paged, hnd, lse, lengths, d, sq, v_hnd):
    s, facts, _ = _fixture(dtype, paged, hnd, lse, lengths, d=d, sq=sq, v_hnd=v_hnd)
    first = _equal(s, facts)
    changed = {name: f._replace(ptr=f.ptr + 0x100000) for name, f in facts.items()}
    second = _equal(s, changed, stream=23)
    assert first[s.index["q_ptr"]] == facts["q"].ptr
    assert second[s.index["q_ptr"]] == changed["q"].ptr
    assert first[s.index["stream"]] == 17 and second[s.index["stream"]] == 23


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("role", ["q", "k", "v", "o", "lse", "seq_q_lens", "seq_kv_lens", "block_table", "block_table_v"])
@pytest.mark.parametrize("change", ["missing", "short", "misaligned", "wrong_device", "host", "wrong_dtype"])
@pytest.mark.parametrize("d,sq", [(128, 1), (64, 1), (256, 4)])
def test_native_dense_rechecks_current_storage_after_warmup(role, change, d, sq):
    s, facts, frames = _fixture(paged=True, d=d, sq=sq)
    _equal(s, facts)
    f = facts[role]
    updates = {
        "short": {"span": 0},
        "misaligned": {"ptr": f.ptr + 1},
        "wrong_device": {"device": (2, 1)},
        "host": {"device": (1, 0)},
        "wrong_dtype": {"dtype": "float32" if f.dtype != "float32" else "bfloat16"},
    }
    changed = dict(facts)
    if change == "missing":
        del changed[role]
    else:
        changed[role] = f._replace(**updates[change])
    with pytest.raises(ValueError):
        binding_reference.bind_dense(s, changed, 17, 17)
    with pytest.raises(ValueError):
        s.native.execute(_pack(changed), tuple(range(len(prep._NATIVE_DENSE_ROLES))), 17)
    assert frames == []


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "role,updates",
    [
        ("q", {"shape": (5, 8, 1, 128)}),
        ("q", {"shape": (4, 7, 1, 128)}),
        ("q", {"shape": (4, 8, 2, 128)}),
        ("q", {"strides": (1024, 129, 1024, 1)}),
        ("q", {"strides": (1024, 128, 1024, 2)}),
        ("q", {"strides": (-1024, 128, 1024, 1)}),
        ("o", {"shape": (2, 8, 1, 128)}),
        ("lse", {"strides": (1, 1, 1)}),
        ("lse", {"shape": (4, 7, 1)}),
        ("seq_q_lens", {"strides": (2,), "span": 7}),
        ("seq_kv_lens", {"shape": (3,), "span": 3}),
        ("k", {"shape": (31, 2, 16, 128)}),
        ("k", {"strides": (4096, 2048, 128, 1)}),
        ("k", {"strides": (4097, 128, 256, 1)}),
        ("block_table", {"ptr": 0}),
        ("block_table", {"strides": (8, -1)}),
        ("block_table_v", {"shape": (4, 7)}),
        ("block_table_v", {"shape": (3, 8)}),
    ],
)
def test_native_dense_geometry_errors_match_python(role, updates):
    s, facts, _ = _fixture(paged=True)
    _equal(s, facts)
    changed = dict(facts, **{role: facts[role]._replace(**updates)})
    with pytest.raises(ValueError):
        binding_reference.bind_dense(s, changed, 17, 17)
    with pytest.raises(ValueError):
        _native(s, changed)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d", [64, 128, 256])
def test_native_dense_wide_independent_tables_and_dynamic_geometry(d):
    s, facts, _ = _fixture(paged=True, d=d)
    for batch in (4, 2, 1, 4):
        changed = dict(facts)
        for role in ("q", "o"):
            f = facts[role]
            stride = 2**32 + 8 * d
            changed[role] = f._replace(shape=(batch, 8, 1, d), strides=(stride, d, 8 * d, 1), span=(batch - 1) * stride + 8 * d)
        changed["block_table"] = facts["block_table"]._replace(shape=(4, 1, 8, 1), strides=(2**33, 1, 3, 1), span=(batch - 1) * 2**33 + 22)
        changed["block_table_v"] = facts["block_table_v"]._replace(strides=(2**33, 3), span=(batch - 1) * 2**33 + 22)
        actual = _equal(s, changed)
        assert actual[s.index["table_strides"]] == (2**33, 3)
        assert actual[s.index["block_table_ptr"]] != actual[s.index["block_table_v_ptr"]]
        assert actual[s.index["problem_size"]][0] == batch


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fixed", [None, "shape_fixed", "lpt_grid_fixed"])
def test_native_decode_query_overrides_respect_plan_specialization(fixed):
    s, facts, _ = _fixture(d=256, sq=4)
    if fixed:
        setattr(s, fixed, True)
        s.native = cudnn._pybind_module._SdpaDenseBinder(s)
    _equal(s, facts)
    changed = dict(facts)
    for role in ("q", "o"):
        changed[role] = facts[role]._replace(shape=(4, 8, 2, 256))
    if fixed:
        with pytest.raises(ValueError):
            _native(s, changed)
        with pytest.raises(ValueError):
            binding_reference.bind_dense(s, changed, 17, 17)
    else:
        assert _equal(s, changed)[s.index["problem_size"]][3] == 2
    _equal(s, facts)


@pytest.mark.cpu_only_test
def test_native_standalone_scale_override_does_not_mutate_plan():
    s, facts, frames = _fixture(d=256, sq=4)
    s.template[s.index["scale_softmax_log2"]] = 0.5
    s.native = cudnn._pybind_module._SdpaDenseBinder(s)
    for scale in (0.25, 0.0, 0.5):
        s.native.execute(_pack(facts), prep._NATIVE_DENSE_INDICES, 17, scale)
        assert frames[-1][s.index["scale_softmax_log2"]] == scale
        assert s.template[s.index["scale_softmax_log2"]] == 0.5
    assert _equal(s, facts)[s.index["scale_softmax_log2"]] == 0.5


@pytest.mark.cpu_only_test
def test_native_dense_geometry_cache_never_caches_observations(monkeypatch):
    original = prep._dense_role_layout
    calls = []

    def observe(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(prep, "_dense_role_layout", observe)
    s, facts, _ = _fixture()
    _native(s, facts)
    initial_calls = len(calls)
    assert initial_calls > 0
    _native(s, {name: f._replace(ptr=f.ptr + 0x100000) for name, f in facts.items()})
    assert len(calls) == initial_calls
    with pytest.raises(ValueError):
        _native(s, dict(facts, q=facts["q"]._replace(span=1)))
    assert len(calls) == initial_calls
    changed = dict(facts)
    for role in ("q", "k", "v", "o"):
        changed[role] = facts[role]._replace(shape=(2, *facts[role].shape[1:]))
    assert _equal(s, changed)[s.index["problem_size"]][0] == 2
    assert _equal(s, facts)[s.index["problem_size"]][0] == 4


@pytest.mark.cpu_only_test
def test_native_dense_graph_hot_path_does_not_materialize_python_facts(monkeypatch):
    s, facts, frames = _fixture(paged=True)

    def operand(role):  # its uid is its slot in the native pack, so the graph's index_of is the identity
        return SimpleNamespace(get_uid=lambda: prep._NATIVE_DENSE_ROLES.index(role))

    binding = SimpleNamespace(
        **{role: operand(role) for role in ("q", "k", "v", "o")},
        stats=operand("lse"),
        paged_k_table=operand("block_table"),
        paged_v_table=operand("block_table_v"),
    )
    launch = prep.PreparedDenseLaunch(s, binding, seq_kv_src=operand("seq_kv_lens"), seq_q_src=operand("seq_q_lens"))
    monkeypatch.setattr(prep, "facts_of_roles", lambda *args: pytest.fail("native graph path rebuilt Python facts"))
    monkeypatch.setattr(prep, "bind_dense", lambda *args: pytest.fail("native graph path used Python binder"), raising=False)
    launch.execute(SimpleNamespace(native=_pack(facts), index_of=lambda uid: uid), 0, 17, 17)
    changed = dict(facts, q=facts["q"]._replace(span=1))
    with pytest.raises(ValueError):
        launch.execute(SimpleNamespace(native=_pack(changed), index_of=lambda uid: uid), 0, 23, 23)
    assert len(frames) == 1


@pytest.mark.cpu_only_test
def test_native_dense_frames_are_per_call():
    s, facts, frames = _fixture(paged=True)
    _native(s, facts)  # initialize pure geometry before concurrent entry

    def execute(i):
        changed = {name: f._replace(ptr=f.ptr + i * 0x100000) for name, f in facts.items()}
        s.native.execute(_pack(changed), tuple(range(len(prep._NATIVE_DENSE_ROLES))), 17 + i)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(execute, range(12)))
    assert {(f[s.index["q_ptr"]], f[s.index["stream"]]) for f in frames} == {(facts["q"].ptr + i * 0x100000, 17 + i) for i in range(12)}


@pytest.mark.cpu_only_test
def test_native_dense_optional_and_tail_contract():
    s, facts, _ = _fixture(lse=False, lengths=False)
    _equal(s, facts)
    extra = prep.BufferFacts(0x20000, "float32", (2, 0), 8, (8,), (1,))
    for role in ("lse", "sinks", "gate"):
        with pytest.raises(ValueError):
            _native(s, dict(facts, **{role: extra}))
        with pytest.raises(ValueError):
            binding_reference.bind_dense(s, dict(facts, **{role: extra}), 17, 17)
    changed = dict(facts)
    for role in ("k", "v"):
        changed[role] = facts[role]._replace(shape=(4, 2, 127, 128))
    with pytest.raises(ValueError):
        _native(s, changed)
    with pytest.raises(ValueError):
        binding_reference.bind_dense(s, changed, 17, 17)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("right", [-4, -1, 0, 1])
def test_native_dense_signed_causal_tail_contract(right):
    s, facts, _ = _fixture(lengths=False)
    s.causal, s.window_right = True, right
    s.native = cudnn._pybind_module._SdpaDenseBinder(s)
    for role in ("k", "v"):
        facts[role] = facts[role]._replace(shape=(4, 2, 127, 128))
    _equal(s, facts)


@pytest.mark.cpu_only_test
def test_native_dense_empty_geometry_and_observed_bytes():
    s, facts, _ = _fixture()
    changed = dict(facts, q=facts["q"]._replace(shape=(), strides=()))
    with pytest.raises(ValueError):
        _native(s, changed)
    with pytest.raises(ValueError):
        binding_reference.bind_dense(s, changed, 17, 17)
    pack = _pack(facts)
    q_index = prep._NATIVE_DENSE_ROLES.index("q")
    q = facts["q"]
    # The effective half descriptor must not turn a short producer byte span
    # into enough storage. Cache hits retain this distinction on every call.
    _equal(s, facts)
    pack.set_operand(q_index, q.ptr, q.shape, q.strides, 4, 16, 1, q.span * 2 - 1, 2, 0)
    with pytest.raises(ValueError, match="observed storage"):
        s.native.bind(pack, tuple(range(len(prep._NATIVE_DENSE_ROLES))), 17)


@pytest.mark.cpu_only_test
def test_native_dense_single_q_independent_table_strides():
    s, facts, _ = _fixture(paged=True)
    first = _equal(s, facts)
    changed = dict(facts, block_table_v=facts["block_table_v"]._replace(strides=(16, 2), span=63))
    second = _equal(s, changed)
    assert first[s.index["table_v_strides"]] == second[s.index["table_strides"]] == (8, 1)
    assert second[s.index["table_v_strides"]] == (16, 2)


@pytest.mark.cpu_only_test
def test_native_dense_shared_table_stride_host_contract():
    s, facts, _ = _fixture(paged=True, d=256)
    assert "table_v_strides" not in s.index
    _equal(s, facts)
    changed = dict(facts, block_table_v=facts["block_table_v"]._replace(strides=(16, 2), span=63))
    with pytest.raises(ValueError, match="matching K/V table strides"):
        _native(s, changed)
    with pytest.raises(ValueError, match="matching K/V table strides"):
        binding_reference.bind_dense(s, changed, 17, 17)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("d,sq", [(64, 1), (128, 1), (256, 1), (256, 4)])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_native_dense_graph_fresh_bindings_and_changed_replay(
    paged,
    d,
    sq,
    dtype_name,
    monkeypatch,
    request,
    wide_tables=False,
    splits=1,
    d_v=None,
    prefill=False,
    wide_output=False,
    has_sink=False,
    hnd=False,
    cc=(10, 0),
):
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _parts(cc):
        pytest.skip(f"native dense test requires {_parts_label(cc)}")
    from frost_test_utils import _dsl_installed
    from test_sdpa_fwd_decode_d128_sm100 import _SM100_ID, _gather_kv, _ref
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    if not _dsl_installed():
        pytest.skip("needs the supported CuTe DSL")
    d_v = d if d_v is None else d_v
    gen = torch.Generator(device="cuda").manual_seed(107)
    b, h, kh, sk, page = 2, 8, 2, 256 if d == 256 else 128, 128 if d == 256 else 16
    dtype = getattr(torch, dtype_name)
    q = torch.randn((b, sq, h, d), device="cuda", dtype=dtype, generator=gen).transpose(1, 2)
    if paged:
        pool_shape = (b * sk // page, page, kh, d)
        k = torch.randn(pool_shape, device="cuda", dtype=dtype, generator=gen).transpose(1, 2)
        v = torch.randn((*pool_shape[:-1], d_v), device="cuda", dtype=dtype, generator=gen).transpose(1, 2)
        if hnd:
            k, v = k.contiguous(), v.contiguous()
    else:
        k = torch.randn((b, sk, kh, d), device="cuda", dtype=dtype, generator=gen).transpose(1, 2)
        v = torch.randn((b, sk, kh, d_v), device="cuda", dtype=dtype, generator=gen).transpose(1, 2)

    # Padded output storage detects a wrong stride or an accidental compact store.
    def output_storage():
        shape = (b, h, sq, d_v + 16)
        strides = ((2**32 + 16384) if wide_output else sq * h * (d_v + 16), d_v + 16, h * (d_v + 16), 1)
        try:
            return torch.empty_strided(shape, strides, device="cuda", dtype=dtype)
        except torch.OutOfMemoryError:
            if wide_output:
                pytest.skip("insufficient free GPU memory for a physical wide-stride output")
            raise

    o_storage = output_storage()
    o = o_storage[..., :d_v]
    lse = torch.empty((b, h, sq, 1), device="cuda", dtype=torch.float32)
    q_lens = torch.full((b, 1, 1, 1), sq, device="cuda", dtype=torch.int32)
    kv_lens = torch.tensor([sk, 63], device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    use_lengths = splits == 1 or paged
    if not use_lengths:
        kv_lens.fill_(sk)
    tables = [torch.arange(b * sk // page, device="cuda", dtype=torch.int32).view(b, 1, sk // page, 1)]
    tables.append(tables[0].flip(2).clone())
    if wide_tables:
        # Two live batch rows force device address arithmetic to traverse the
        # wide stride. A singleton only checks the host argument's type.
        try:
            wide = [torch.empty_strided(t.shape, (2**32 + 32, 1, 1, 1), device="cuda", dtype=t.dtype) for t in tables]
        except torch.OutOfMemoryError:
            pytest.skip("insufficient free GPU memory for two physical wide-stride page tables")
        for dst, src in zip(wide, tables):
            dst.copy_(src)
        tables = wide
    inputs = [q, k, v, q_lens, kv_lens] + (tables if paged else [])
    if has_sink:
        inputs.append(torch.linspace(-2, 6, h, device="cuda", dtype=torch.float32).view(1, h, 1, 1))
    handle = cudnn.create_handle()
    request.addfinalizer(lambda: cudnn.destroy_handle(handle))
    graph = cudnn.pygraph(
        handle=handle,
        io_data_type=cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=True,
    )
    desc = [graph.tensor_like(t).set_uid(i + 1) for i, t in enumerate(inputs)]
    kwargs = dict(paged_attention_k_table=desc[5], paged_attention_v_table=desc[6], paged_attention_max_seq_len_kv=sk) if paged else {}
    if has_sink:
        kwargs["sink_token"] = desc[-1]
    out, stats = graph.sdpa(
        q=desc[0],
        k=desc[1],
        v=desc[2],
        generate_stats=True,
        attn_scale=d**-0.5,
        use_padding_mask=use_lengths,
        seq_len_q=desc[3] if use_lengths else None,
        seq_len_kv=desc[4] if use_lengths else None,
        **kwargs,
    )
    out.set_uid(100).set_output(True).set_dim(o.shape).set_stride(o.stride())
    stats.set_uid(101).set_output(True).set_dim(lse.shape).set_stride(lse.stride()).set_data_type(cudnn.data_type.FLOAT)
    graph.validate()
    graph.build_operation_graph()
    # Legacy rows below are replaced by the explicit body owners where split.
    engine_id = 20505 if cc[0] == 12 else (20515 if cc == (10, 7) else _SM100_ID)
    if cc[0] == 12:
        from cudnn.engines.manifest import MANIFEST
        from frost_test_utils import sm120_half_owner

        tile_m, tile_n, cga = 64, 32 if d > 256 else 64, 1
        # Native tiles and their padded envelopes have explicit owners.
        engine_id = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[sm120_half_owner(d, d_v, tile_m)]
    else:
        tile_m, tile_n, cga = 128, 128, 2 if prefill or d == 256 else 1
    if cc in ((10, 0), (10, 3)):
        from cudnn.sdpa.fwd.kernels.sm100.half_flavor_contract import padded_shape

        physical_shape = padded_shape(SimpleNamespace(d_qk=d, d_v=d_v))
        if physical_shape == (192, 128):
            engine_id = 20531
        elif physical_shape in ((32, 32), (64, 64), (128, 128)):
            # Preserve this fixture's native prefill/single-Q ABI. Short D64
            # packed rows use the separate quadrant body.
            engine_id = 20535 if prefill else 20532
            if not prefill and physical_shape[0] <= 64 and sq * (h // kh) <= 32:
                # The quadrant body admits 32 live rows in a physical M128 tile.
                engine_id, tile_m = 20536, 128
            elif not prefill and physical_shape == (128, 128) and paged and sq * (h // kh) <= 8:
                engine_id, tile_m = 20520, 16
        elif physical_shape == (256, 256):
            # Pin the same body this fixture exercised before the row split.
            # Its short packed Q rows used swap-AB even with the old CGA2 knob.
            engine_id, tile_m, cga = (20519, 128, 2) if prefill else (20520, 16, 1)
        elif physical_shape == (512, 512):
            # Preserve this native-binder fixture's original role-split ABI.
            engine_id, tile_m, cga = 20521, 128, 4
    elif cc == (10, 7):
        from cudnn.sdpa.fwd.kernels.sm107.half_flavor_contract import padded_shape

        physical_shape = padded_shape(SimpleNamespace(d_qk=d, d_v=d_v))
        # These callers exercise native multi-Q / role-split prefill, including
        # split-KV. Keep the same host ABI after the legacy Rubin row delegates.
        engine_id, cga = {
            (32, 32): (20559, 1),
            (64, 64): (20559, 2),
            (128, 128): (20559, 2),
            (192, 128): (20556, 2),
            (256, 256): (20557, 2),
            (512, 512): (20554, 4),
        }[physical_shape]
    graph.create_execution_plan(engine_id, SdpaFwdKnobs(sched_policy=0, tile_m=tile_m, tile_n=tile_n, cga=cga, pack_gqa=cc != (10, 7), split_kv=splits))
    graph.build_plan_at_index(0)
    launch = graph._compiled_plans[graph._plan_index]._prepared
    assert isinstance(launch, prep.PreparedDenseLaunch) and launch.spec.native is not None
    assert launch.spec.split == splits
    if paged:
        assert launch.spec.paged_hnd == hnd
    monkeypatch.setattr(prep, "facts_of_roles", lambda *args: pytest.fail("native graph rebuilt Python facts"))
    monkeypatch.setattr(prep, "bind_dense", lambda *args: pytest.fail("native graph used Python binding"), raising=False)
    monkeypatch.setattr(prep, "bind_dense_split", lambda *args: pytest.fail("native graph used Python split binding"), raising=False)
    workspace = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    uids = tuple(range(1, len(inputs) + 1)) + (100, 101)
    completions = []
    finish = graph._finish_ordered

    def complete(*args):
        completions.append(1)
        return finish(*args)

    monkeypatch.setattr(graph, "_finish_ordered", complete)

    def call(buffers=None, call_uids=None, call_workspace=None, **overrides):
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        graph.execute(
            (*inputs, o, lse) if buffers is None else buffers,
            workspace if call_workspace is None else call_workspace,
            handle=handle,
            tensor_uids=uids if call_uids is None else call_uids,
            **overrides,
        )

    def check(active_batch=b):
        torch.cuda.synchronize()
        for i in range(active_batch):
            keys, vals = inputs[1][i].transpose(0, 1), inputs[2][i].transpose(0, 1)
            length = int(inputs[4][i].item())
            if paged:
                keys = _gather_kv(inputs[1].transpose(1, 2), inputs[5][i].reshape(-1), length, False)
                vals = _gather_kv(inputs[2].transpose(1, 2), inputs[6][i].reshape(-1), length, False)
            expected_o, expected_lse = _ref(
                inputs[0][i].transpose(0, 1), keys[:length], vals[:length], int(inputs[3][i].item()), d**-0.5, sink=inputs[-1] if has_sink else None
            )
            torch.testing.assert_close(o[i].transpose(0, 1).float(), expected_o, atol=0.03, rtol=0.01)
            torch.testing.assert_close(lse[i, :, :, 0], expected_lse, atol=0.005, rtol=0.001)
        assert torch.all(o_storage[..., d_v:] == 123).item()

    def poison():
        o_storage.fill_(123)
        lse.fill_(float("nan"))
        if splits > 1:
            workspace.fill_(37)

    poison()
    torch.cuda.set_sync_debug_mode("error")
    try:
        call()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    check()
    assert not completions or splits > 1, "zero-scratch native ordered tensors rebuilt a Python VariantPack"
    completions.clear()

    class PythonBuffer:
        # A supported producer without the native exchange protocol must finish
        # the current observation before calling the same validated binder.
        def __init__(self, tensor):
            self.tensor = tensor
            self.shape, self.dtype, self.device = tensor.shape, tensor.dtype, tensor.device

        def data_ptr(self):
            return self.tensor.data_ptr()

        def stride(self):
            return self.tensor.stride()

        def element_size(self):
            return self.tensor.element_size()

    for wrap_workspace in (False, True):
        poison()
        if wrap_workspace:
            call(call_workspace=PythonBuffer(workspace))
        else:
            call(buffers=(PythonBuffer(inputs[0]), *inputs[1:], o, lse))
        check()
    assert len(completions) == 2
    completions.clear()

    # Even a zero-scratch plan validates a workspace supplied by the caller.
    # Both invalid calls otherwise have valid writable outputs, so poisoning
    # detects an accidental launch without risking an invalid device address.
    invalid_calls = ("duplicate_uid", "strided_workspace")
    if splits > 1:
        invalid_calls += ("null_workspace", "short_workspace", "cpu_workspace", "short_final_stats")
    if has_sink:
        invalid_calls += ("short_sink",)
    for invalid in invalid_calls:
        poison()
        with pytest.raises(ValueError):
            if invalid == "duplicate_uid":
                call(call_uids=(uids[1], *uids[1:]))
            elif invalid == "strided_workspace":
                call(call_workspace=torch.empty(8, device="cuda", dtype=torch.uint8)[::2])
            elif invalid == "null_workspace":
                call(call_workspace=0)
            elif invalid == "short_workspace":
                call(call_workspace=workspace[:-1])
            elif invalid == "cpu_workspace":
                call(call_workspace=torch.empty(workspace.numel(), dtype=torch.uint8, device="cpu"))
            elif invalid == "short_sink":
                call(buffers=(*inputs[:-1], inputs[-1].view(-1)[:1], o, lse))
            else:
                call(buffers=(*inputs, o, lse.view(-1)[:1]))
        torch.cuda.synchronize()
        assert torch.all(o_storage == 123).item()
        assert torch.isnan(lse).all().item()
        if splits > 1:
            assert torch.all(workspace == 37).item(), "invalid final outputs must reject before the partial kernel"
        call(buffers=tuple(reversed((*inputs, o, lse))), call_uids=tuple(reversed(uids)))
        check()
    completions.clear()

    # A smaller effective batch runs on the same artifact, split or not: the split partials of a smaller batch are a prefix of the
    # declared-size slab.
    smaller = tuple(t if (paged and i in (1, 2)) or (has_sink and i == len(inputs) - 1) else t[:1] for i, t in enumerate((*inputs, o, lse)))
    poison()
    # The length tensors ride the pack on every case but are graph operands only when the graph declares them.
    declared = [i for i in range(len(smaller)) if use_lengths or i not in (3, 4)]
    overrides = dict(
        buffers=smaller,
        override_uids=tuple(uids[i] for i in declared),
        override_shapes=tuple(tuple(smaller[i].shape) for i in declared),
        override_strides=tuple(tuple(smaller[i].stride()) for i in declared),
    )
    call(**overrides)
    check(active_batch=1)
    assert torch.all(o_storage[1:] == 123).item()
    call()
    check()
    assert not completions or splits > 1

    owners = (inputs, o_storage, lse, workspace)
    inputs = [t.clone() for t in inputs]
    o_storage = output_storage()
    o = o_storage[..., :d_v]
    lse, workspace = torch.empty_like(lse), torch.empty_like(workspace)
    poison()
    call()
    check()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    stream.synchronize()
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture, stream=stream):
            call()
        inputs[0].add_(0.17)
        inputs[1].mul_(0.9)
        if has_sink:
            inputs[-1].add_(2.0)
        if use_lengths:
            inputs[3][1].zero_()
        if paged:
            inputs[5].copy_(inputs[5].flip(2))
            inputs[6].copy_(inputs[6].flip(2))
        poison()
        capture.replay()
        check()
        assert not completions or splits > 1
    finally:
        capture.reset()
    del owners


@pytest.mark.parametrize("d,d_v,sq,prefill", [(40, 56, 1, False), (80, 112, 1, False), (176, 112, 129, True), (224, 224, 4, False), (384, 320, 129, True)])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_native_dense_envelope_owners_rebind_and_replay(d, d_v, sq, prefill, dtype_name, monkeypatch, request):
    test_native_dense_graph_fresh_bindings_and_changed_replay(False, d, sq, dtype_name, monkeypatch, request, d_v=d_v, prefill=prefill)


@pytest.mark.cpu_only_test
def test_native_dense_unknown_storage_contract_is_preserved():
    s, facts, _ = _fixture(paged=True)
    _equal(s, {name: f._replace(span=-1, device=(-1, -1)) for name, f in facts.items()})


@pytest.mark.parametrize("d,sq", [(64, 1), (128, 1), (256, 4)])
def test_native_decode_standalone_rebinds_scale_and_capture(d, sq, monkeypatch, splits=1, stats_mode="ln", d_v=None, prefill=False, has_sink=False, cc=(10, 0)):
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _parts(cc):
        pytest.skip(f"native standalone test requires {_parts_label(cc)}")
    from frost_test_utils import _dsl_installed

    if not _dsl_installed():
        pytest.skip("needs the supported CuTe DSL")
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100, SdpaFwdDslSm120

    d_v = d if d_v is None else d_v
    gen = torch.Generator(device="cuda").manual_seed(139)
    q = torch.randn((2, sq, 8, d), device="cuda", dtype=torch.bfloat16, generator=gen).transpose(1, 2)
    k = torch.randn((2, 128, 2, d), device="cuda", dtype=torch.bfloat16, generator=gen).transpose(1, 2)
    v = torch.randn((2, 128, 2, d_v), device="cuda", dtype=k.dtype, generator=gen).transpose(1, 2)
    o = torch.empty((2, sq, 8, d_v), device="cuda", dtype=q.dtype).transpose(1, 2)
    lse = torch.empty((2, 8, sq), device="cuda", dtype=torch.float32)
    q_lens = torch.full((2,), sq, device="cuda", dtype=torch.int32)
    kv_lens = torch.full((2,), 128, device="cuda", dtype=torch.int32)
    sinks = torch.linspace(-2, 6, 8, device="cuda", dtype=torch.float32).view(1, 8, 1, 1) if has_sink else None
    api_class = SdpaFwdDslSm120 if cc[0] == 12 else SdpaFwdDslSm100
    api = api_class(
        has_sink=has_sink,
        sample_q=q,
        sample_k=k,
        sample_v=v,
        sample_o=o,
        sample_lse=lse if stats_mode != "none" else None,
        stats_log2=stats_mode == "log2",
        split_kv=splits,
        pack_gqa=cc != (10, 7),
        cga=1 if cc[0] == 12 else (2 if prefill or d == 256 else 1),
        seq_q_lens_present=splits == 1,
        seq_kv_lens_present=splits == 1,
    )
    api.check_support()
    api.compile()
    assert api._dense_spec.native is not None
    if prefill and cc[0] != 12:
        assert api.kernel_template.startswith("prefill_")
    workspace = torch.empty(api.scratch_workspace_bytes(), device="cuda", dtype=torch.uint8) if splits > 1 else None
    observe = prep.facts_of_tensor

    def workspace_only(tensor):
        assert tensor is workspace, "standalone native path rebuilt Python operand facts"
        return observe(tensor)

    monkeypatch.setattr(prep, "facts_of_tensor", workspace_only)
    monkeypatch.setattr(prep, "bind_dense", lambda *args: pytest.fail("standalone native path used Python binding"), raising=False)
    monkeypatch.setattr(prep, "bind_dense_split", lambda *args: pytest.fail("standalone native path used Python split binding"), raising=False)

    def call(scale):
        api.execute(
            q,
            k,
            v,
            o,
            lse_tensor=lse if stats_mode != "none" else None,
            scale_softmax=scale,
            seq_q_lens=q_lens if splits == 1 else None,
            seq_kv_lens=kv_lens if splits == 1 else None,
            workspace=workspace,
            sinks=sinks,
        )

    def check(scale):
        scores = torch.matmul(q.double(), k.double().repeat_interleave(4, dim=1).transpose(-1, -2)) * scale
        if has_sink:
            scores = torch.cat((scores, sinks.double().view(1, 8, 1, 1).expand(2, 8, sq, 1)), dim=-1)
        probabilities = scores.softmax(-1)[..., :128]
        expected = torch.matmul(probabilities, v.double().repeat_interleave(4, dim=1))
        torch.testing.assert_close(o.float(), expected.float(), atol=0.005, rtol=0.01)
        if stats_mode != "none":
            expected_lse = scores.logsumexp(-1)
            if stats_mode == "log2":
                import math

                expected_lse *= math.log2(math.e)
            torch.testing.assert_close(lse.double(), expected_lse, atol=0.005, rtol=0.001)

    for scale in (d**-0.5, 0.5 * d**-0.5):
        o.fill_(float("nan"))
        lse.fill_(float("nan"))
        torch.cuda.set_sync_debug_mode("error")
        try:
            call(scale)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        check(scale)
        q, k, v = q.clone(), k.clone(), v.clone()
        if has_sink:
            sinks = sinks.clone().add_(0.5)
    if has_sink:
        valid_sink = sinks
        for sinks in (None, valid_sink.bfloat16(), valid_sink.view(-1)[:1], torch.empty(16, device="cuda")[::2]):
            o.fill_(123)
            with pytest.raises(ValueError, match="sink"):
                call(d**-0.5)
            torch.cuda.synchronize()
            assert torch.all(o == 123).item()
        sinks = valid_sink
    saved_lens = q_lens, kv_lens
    for role in (("q", "kv") if splits == 1 else ()):
        if cc[0] == 12:
            # SM120's existing pointer contract accepts capacity >= B, while
            # SM100's standalone adapter requires exactly B elements.
            index = 0 if role == "q" else 1
            oversized = torch.cat((saved_lens[index], saved_lens[index][:1]))
            q_lens, kv_lens = (oversized, saved_lens[1]) if role == "q" else (saved_lens[0], oversized)
            call(d**-0.5)
            check(d**-0.5)
            invalid = saved_lens[index][:1]
            message = "has too few elements for this plan"
        else:
            invalid = torch.ones((3,), device="cuda", dtype=torch.int32)
            message = "must have B"
        q_lens, kv_lens = (invalid, saved_lens[1]) if role == "q" else (saved_lens[0], invalid)
        with pytest.raises(ValueError, match=message):
            call(d**-0.5)
    q_lens, kv_lens = saved_lens
    if splits > 1:
        saved_workspace = workspace
        for workspace in (saved_workspace[:-1], saved_workspace[::2], torch.empty(saved_workspace.shape, dtype=torch.uint8, device="cpu")):
            o.fill_(123)
            with pytest.raises(ValueError, match="workspace"):
                call(d**-0.5)
            torch.cuda.synchronize()
            assert torch.all(o == 123).item()
        workspace = torch.empty_like(saved_workspace)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    scale = 0.75 * d**-0.5
    try:
        with torch.cuda.stream(stream):
            call(scale)
        stream.synchronize()
        with torch.cuda.graph(capture, stream=stream):
            call(scale)
        q.add_(0.25)
        v.mul_(0.5)
        if has_sink:
            sinks.add_(1.0)
        o.fill_(float("nan"))
        lse.fill_(float("nan"))
        capture.replay()
        check(scale)
    finally:
        capture.reset()


@pytest.mark.parametrize("d", [64, 256])
def test_native_decode_new_flavors_keep_int64_table_stride(d, monkeypatch, request):
    test_native_dense_graph_fresh_bindings_and_changed_replay(True, d, 1, "bfloat16", monkeypatch, request, wide_tables=True)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("paged,hnd,v_hnd", [(False, False, False), (True, False, True), (True, True, False)])
@pytest.mark.parametrize("d,d_v", [(576, 512), (576, 504), (568, 512), (520, 264)])
def test_native_d576_dense_binding(paged, hnd, v_hnd, d, d_v):
    # The binder preserves accepted native widths; architecture-specific
    # kernel eligibility is validated by the graph and adapter suites.
    spec, facts, frames = _fixture(d=d, d_v=d_v, paged=paged, hnd=hnd, v_hnd=v_hnd)
    _equal(spec, facts)
    assert not frames


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d,d_v", [(576, 576), (584, 512), (576, 256), (575, 512), (576, 510)])
def test_native_d576_binding_rejects_outside_envelope(d, d_v):
    with pytest.raises(ValueError, match="supported half attention head dimension pair"):
        _fixture(d=d, d_v=d_v)


@pytest.mark.parametrize("observed", [False, True])
def test_bi_merged_o_scratch_overlap_rejects_before_resetting_locks(observed, monkeypatch):
    fills = []
    monkeypatch.setattr(prep._buffers, "fill_word_async", lambda *args: fills.append(args))
    spec = SimpleNamespace(bi_om_bytes=4096, bi_om_lock_words=16, index={"o_partial_ptr": 0})
    # A (2, 1, 65, 4) int32 key mask: 520 words from 0x100000; a bare address carries span -1.
    mask = prep.BufferFacts(0x100000, "int32", (2, 0), 520 if observed else -1, (2, 1, 65, 4), (260, 260, 4, 1))
    frame = [None]
    with pytest.raises(ValueError, match="overlaps key_mask"):
        prep._bind_bi_om(spec, frame, {"key_mask": mask}, 0x100400, 17)
    assert fills == [] and frame == [None]
    prep._bind_bi_om(spec, frame, {"key_mask": mask}, 0x100000 + 520 * 4 + 16, 17)
    assert frame == [0x100000 + 520 * 4 + 16] and len(fills) == 1


@pytest.mark.cpu_only_test
def test_shape_fixed_paged_checks_table_capacity_not_equality():
    def _paged_case(s_k_max, page_size, max_pages, s_q_max=1):
        s, facts, _ = _fixture(paged=True, sq=1)
        s.s_q_max, s.s_k_max, s.page_size, s.shape_fixed = s_q_max, s_k_max, page_size, True
        k_strides = (page_size * 2 * 128, 128, 2 * 128, 1)
        for role in ("k", "v"):
            facts[role] = facts[role]._replace(shape=(32, 2, page_size, 128), strides=k_strides, span=32 * k_strides[0])
        for role in ("block_table", "block_table_v"):
            facts[role] = facts[role]._replace(shape=(4, max_pages), strides=(max_pages, 1), span=4 * max_pages)
        s.native = cudnn._pybind_module._SdpaDenseBinder(s)
        return s, facts

    def _assert_all_match(s, facts):
        actual = _equal(s, facts)
        assert list(actual) == prep.bind_dense(s, facts, 17, 17)
        return actual

    def _assert_all_reject(s, facts, match):
        for fn in (_native, lambda sp, f: binding_reference.bind_dense(sp, f, 17, 17), lambda sp, f: prep.bind_dense(sp, f, 17, 17)):
            with pytest.raises(ValueError, match=match):
                fn(s, facts)

    # Capacity above and equal to declared max pass, keeping the real table stride and capacity.
    for max_pages in (17, 16):
        s, facts = _paged_case(1024, 64, max_pages)
        frame = _assert_all_match(s, facts)
        assert frame[s.index["table_strides"]] == (max_pages, 1)
        assert frame[s.index["problem_size"]][4] == max_pages * 64

    # Capacity below declared max is rejected.
    _assert_all_reject(*_paged_case(1024, 64, 15), "page-table capacity must be at least 1024")

    # Non-page-multiple declared max: 4*16=64 >= 61 passes; 3*16=48 < 61 rejects.
    _assert_all_match(*_paged_case(61, 16, 4))
    _assert_all_reject(*_paged_case(61, 16, 3), "page-table capacity must be at least 61")

    # Query length remains exact even when paged table capacity covers s_k_max.
    _assert_all_reject(*_paged_case(1024, 64, 17, s_q_max=2), r"S_q=2, S_kv=1024 .* it does not serve \(1, 1088\)")

    # Non-paged fixed-shape plans keep exact S_kv equality.
    s, facts, _ = _fixture(paged=False, sq=1)
    s.shape_fixed = True
    s.native = cudnn._pybind_module._SdpaDenseBinder(s)
    shorter = dict(facts)
    for role in ("k", "v"):
        st = (64 * 2 * 128, 128, 2 * 128, 1)
        shorter[role] = facts[role]._replace(shape=(4, 2, 64, 128), strides=st, span=4 * st[0])
    _assert_all_reject(s, shorter, "lowered for exactly S_q=1, S_kv=128")
