# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Native split binding preserves both launch frames and final storage contracts."""

import sdpa_binding_reference as binding_reference

import pytest

import cudnn
from cudnn.sdpa.fwd import prepared as prep
from test_sdpa_native_dense_binding import _fixture, _pack

pytestmark = [pytest.mark.L0]


def _split_fixture(dtype="bfloat16", paged=False, hnd=False, lse=True, lengths=True, d=128, sq=1, splits=4):
    s, facts, frames = _fixture(dtype, paged, hnd, lse, lengths, d, sq)
    s.split, s.fp32_partial, s.has_lse = splits, True, True
    s.expect["o"] = "float32"
    rows, h = splits * s.b, s.qh
    o_size, lse_size = rows * h * sq * d, rows * h * sq
    combined = []
    s.combine = prep.SplitCombineSpec(
        lambda *args: combined.append(args),
        object(),
        prep.BufferFacts(0, "float32", (2, 0), o_size, (rows, h, sq, d), (sq * h * d, d, h * d, 1)),
        prep.BufferFacts(0, "float32", (2, 0), lse_size, (rows, h, sq), (h * sq, sq, 1)),
        o_size * 4,
        dtype,
        lse,
    )
    s.native = cudnn._pybind_module._SdpaDenseBinder(s)
    return s, facts, frames, combined


def _equal(s, facts, workspace=0x100000, stream=17):
    expected = binding_reference.bind_dense_split(s, facts, workspace, stream, stream)
    actual = s.native.bind_split(_pack(facts), prep._NATIVE_DENSE_INDICES, workspace, stream)
    assert list(actual[0]) == expected[0]
    assert actual[1] == expected[1]
    return actual


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("paged,hnd", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("lse,lengths", [(False, False), (True, True)])
@pytest.mark.parametrize("d,sq", [(64, 1), (128, 1), (256, 1), (256, 4)])
@pytest.mark.parametrize("splits", [2, 8])
def test_native_split_frames_match_python_and_rebind(dtype, paged, hnd, lse, lengths, d, sq, splits):
    s, facts, frames, combined = _split_fixture(dtype, paged, hnd, lse, lengths, d, sq, splits)
    first = _equal(s, facts)
    fresh = {role: f._replace(ptr=f.ptr + 0x200000) for role, f in facts.items()}
    second = _equal(s, fresh, workspace=0x400000, stream=29)
    assert first[1][0] == 0x100000 and second[1][0] == 0x400000
    s.native.execute(_pack(fresh), prep._NATIVE_DENSE_INDICES, 29, workspace=0x400000)
    assert frames == [second[0]] and combined == [second[1]]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("role", ["q", "k", "v", "o", "lse", "seq_q_lens", "seq_kv_lens", "block_table", "block_table_v"])
@pytest.mark.parametrize("change", ["short", "misaligned", "wrong_dtype", "wrong_device", "missing"])
def test_native_split_rejects_before_either_launch_after_warmup(role, change):
    s, facts, frames, combined = _split_fixture(paged=True)
    _equal(s, facts)
    f = facts[role]
    updates = {
        "short": {"span": 0},
        "misaligned": {"ptr": f.ptr + 1},
        "wrong_dtype": {"dtype": "float32" if f.dtype != "float32" else "bfloat16"},
        "wrong_device": {"device": (2, 1)},
    }
    changed = dict(facts)
    if change == "missing":
        del changed[role]
    else:
        changed[role] = f._replace(**updates[change])
    with pytest.raises(ValueError):
        binding_reference.bind_dense_split(s, changed, 0x100000, 17, 17)
    with pytest.raises(ValueError):
        s.native.execute(_pack(changed), prep._NATIVE_DENSE_INDICES, 17, workspace=0x100000)
    assert frames == combined == []


@pytest.mark.cpu_only_test
def test_native_split_strided_outputs_wide_tables_and_fixed_query_geometry():
    s, facts, frames, combined = _split_fixture(paged=True, d=256, sq=4)
    # The scalar combine accepts a half-aligned base and covering D-contiguous
    # final output even when its head stride is not TMA aligned.
    os = (2**33, 257, 8 * 257, 1)
    need = sum((n - 1) * st for n, st in zip(facts["o"].shape, os)) + 1
    facts["o"] = facts["o"]._replace(ptr=0x4002, strides=os, span=need)
    for role in ("block_table", "block_table_v"):
        f = facts[role]
        facts[role] = f._replace(strides=(2**33, 3), span=(s.b - 1) * 2**33 + 22)
    _equal(s, facts, workspace=2**48)
    for role in ("q", "o"):
        f = facts[role]
        changed = dict(facts, **{role: f._replace(shape=(s.b - 1, *f.shape[1:]))})
        with pytest.raises(ValueError):
            s.native.execute(_pack(changed), prep._NATIVE_DENSE_INDICES, 17, workspace=2**48)
    for workspace in (0, 0x100001, -16, 2**63 - 16):
        with pytest.raises(ValueError):
            s.native.execute(_pack(facts), prep._NATIVE_DENSE_INDICES, 17, workspace=workspace)
    assert frames == combined == []


@pytest.mark.cpu_only_test
def test_native_split_scale_override_is_call_local():
    s, facts, frames, combined = _split_fixture()
    original = tuple(s.template)
    for scale in (0.1, 0.25):
        s.native.execute(_pack(facts), prep._NATIVE_DENSE_INDICES, 17, scale, 0x100000)
        assert frames[-1][s.index["scale_softmax_log2"]] == scale
    assert tuple(s.template) == original
    assert len(frames) == len(combined) == 2


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("d,sq", [(64, 1), (128, 1), (256, 4)])
def test_native_split_graph_rebinds_workspace_and_replays(paged, dtype, d, sq, monkeypatch, request):
    from test_sdpa_native_dense_binding import test_native_dense_graph_fresh_bindings_and_changed_replay

    test_native_dense_graph_fresh_bindings_and_changed_replay(paged, d, sq, dtype, monkeypatch, request, splits=4)


@pytest.mark.parametrize("d", [64, 256])
def test_native_split_wide_live_tables(d, monkeypatch, request):
    from test_sdpa_native_dense_binding import test_native_dense_graph_fresh_bindings_and_changed_replay

    test_native_dense_graph_fresh_bindings_and_changed_replay(True, d, 1, "bfloat16", monkeypatch, request, wide_tables=True, splits=4)


@pytest.mark.parametrize("d,sq", [(64, 1), (128, 1), (256, 4)])
@pytest.mark.parametrize("stats_mode", ["none", "ln", "log2"])
def test_native_split_standalone_workspace_scale_and_stats(d, sq, stats_mode, monkeypatch):
    from test_sdpa_native_dense_binding import test_native_decode_standalone_rebinds_scale_and_capture

    test_native_decode_standalone_rebinds_scale_and_capture(d, sq, monkeypatch, splits=4, stats_mode=stats_mode)


@pytest.mark.parametrize("native", [False, True], ids=["python", "native"])
def test_standalone_split_requires_caller_workspace_without_allocating(native, monkeypatch):
    import inspect
    import torch
    from frost_test_utils import _dsl_installed
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100, sdpa_fwd_wrapper_dsl_sm100
    from cuda.bindings import driver

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)) or not _dsl_installed():
        pytest.skip("native split decode requires SM100 or SM103 and CuTe DSL")
    torch.manual_seed(19)
    q = torch.randn(2, 1, 8, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(2, 128, 2, 64, device="cuda", dtype=q.dtype).transpose(1, 2)
    v = torch.randn_like(k)
    o = torch.empty_like(q)
    lse = torch.empty(q.shape[:3], device="cuda", dtype=torch.float32)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, split_kv=4, pack_gqa=True, cga=1)
    api.check_support()
    api.compile()
    assert api._dense_spec.native is not None
    if not native:
        binding_reference.use_reference(api._dense_spec)
    original = api._execute_dense_prepared_on_stream
    calls = []

    def prepared(*args, **kwargs):
        bound = inspect.signature(original).bind(*args, **kwargs)
        calls.append(bound)
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "_execute_dense_prepared_on_stream", prepared)
    stream = torch.cuda.Stream()
    workspace = torch.empty(api.scratch_workspace_bytes(), device="cuda", dtype=torch.uint8)
    o.fill_(123)
    lse.fill_(456)
    stream.wait_stream(torch.cuda.current_stream())

    def no_allocate(*args, **kwargs):
        pytest.fail("execute allocated device scratch")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", no_allocate)
        with pytest.raises(ValueError, match="workspace"):
            api.execute(q, k, v, o, lse_tensor=lse, current_stream=driver.CUstream(stream.cuda_stream))
    stream.synchronize()
    assert torch.all(o == 123).item() and torch.all(lse == 456).item()
    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", no_allocate)
        api.execute(q, k, v, o, lse_tensor=lse, workspace=workspace, current_stream=driver.CUstream(stream.cuda_stream))
    stream.synchronize()
    assert calls[-1].arguments["workspace"] is workspace

    def check(output, stats):
        scores = q.double() @ k.double().repeat_interleave(4, 1).transpose(-1, -2) / 8
        expected = scores.softmax(-1) @ v.double().repeat_interleave(4, 1)
        torch.testing.assert_close(output.float(), expected.float(), atol=0.005, rtol=0.01)
        torch.testing.assert_close(stats, scores.logsumexp(-1).float(), atol=0.005, rtol=0.01)

    check(o, lse)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            with monkeypatch.context() as patch:
                patch.setattr(torch, "empty", no_allocate)
                api.execute(q, k, v, o, lse_tensor=lse, workspace=workspace)
        q.mul_(0.5)
        graph.replay()
        torch.cuda.synchronize()
        check(o, lse)

        # The public wrapper remains the allocation owner. Exercise its real body
        # with a split plan, and reject any allocation inside the actual execute.
        monkeypatch.setattr("cudnn.sdpa.fwd.api_dsl._get_or_create_api", lambda *a, **kw: api)
        execute = api.execute

        def execute_without_allocation(*args, **kwargs):
            assert kwargs["workspace"] is not None
            with monkeypatch.context() as patch:
                patch.setattr(torch, "empty", no_allocate)
                return execute(*args, **kwargs)

        monkeypatch.setattr(api, "execute", execute_without_allocation)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            result = sdpa_fwd_wrapper_dsl_sm100(q, k, v)
        stream.synchronize()
        check(result["o_tensor"], result["lse_tensor"])
    finally:
        graph.reset()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("role", ["q", "k", "v", "o", "lse", "seq_q_lens", "seq_kv_lens", "block_table", "block_table_v"])
@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("offset", [0, -16])
def test_native_split_workspace_alias_rejects_before_either_launch(role, observed, offset):
    spec, facts, frames, combined = _split_fixture(paged=True)
    # Leave each operand and its overlapping scratch interval isolated, so a
    # different role cannot mask a missing check for the selected operand.
    facts = {name: fact._replace(ptr=0x1000000 * (index + 1)) for index, (name, fact) in enumerate(facts.items())}
    _equal(spec, facts)
    if not observed:
        facts = {name: fact._replace(span=-1) for name, fact in facts.items()}
    workspace = facts[role].ptr + offset
    native_role = "lse_tensor" if role == "lse" else role
    with pytest.raises(ValueError, match=rf"workspace overlaps {native_role}$"):
        spec.native.execute(_pack(facts), prep._NATIVE_DENSE_INDICES, 17, workspace=workspace)
    with pytest.raises(ValueError, match=rf"workspace overlaps {role}$"):
        binding_reference.bind_dense_split(spec, facts, workspace, 17, 17)
    assert frames == combined == []


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("paged", [False, True])
def test_native_split_disjoint_slices_of_one_allocation(paged):
    import ctypes
    from cudnn.frost.buffers import DTYPE_ITEMSIZE

    spec, facts, frames, combined = _split_fixture(paged=paged)
    sizes = {role: fact.span * DTYPE_ITEMSIZE[fact.dtype] for role, fact in facts.items()}
    scratch = spec.combine.lse_offset + spec.combine.lse.numel * 4
    offsets, cursor = {}, 0
    for role, size in sizes.items():
        offsets[role] = cursor
        cursor += (size + 31) // 16 * 16
    workspace_offset = cursor
    owner = bytearray(cursor + scratch + 16)
    base = ctypes.addressof(ctypes.c_char.from_buffer(owner))
    origin = (-base) % 16
    # These are real slices of one host allocation; only metadata is bound,
    # and the fixture's entries record frames instead of launching a GPU kernel.
    views = {role: memoryview(owner)[origin + offset : origin + offset + sizes[role]] for role, offset in offsets.items()}
    facts = {role: fact._replace(ptr=ctypes.addressof(ctypes.c_char.from_buffer(views[role]))) for role, fact in facts.items()}
    workspace = base + origin + workspace_offset
    assert workspace + scratch <= base + len(owner)
    assert all(base <= fact.ptr < fact.ptr + sizes[role] <= workspace for role, fact in facts.items())
    _equal(spec, facts, workspace=workspace)
    spec.native.execute(_pack(facts), prep._NATIVE_DENSE_INDICES, 17, workspace=workspace)
    assert len(frames) == len(combined) == 1
