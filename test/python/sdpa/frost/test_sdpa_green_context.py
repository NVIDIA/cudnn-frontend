# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A FROST plan planned on a green-context stream sizes itself to that partition's SMs.

The device is split into two complementary green contexts, A and B. A THD prefill graph planned and run on A's stream
must launch its occupancy-sized persistent grid for A, not for the whole device, and must leave B free: a probe on B's stream, one CTA per SM, starts while the plan runs.
Exclusive GPU: another process's kernels run on B's SMs too and would delay the probe.
"""

import contextlib
import ctypes
import gc
import math

import pytest
import torch

import cudnn
from frost_test_utils import _SM, requires_dsl

pytestmark = [
    pytest.mark.L0,
    requires_dsl,
    pytest.mark.gpu_exclusive,
    pytest.mark.xdist_group(name="gpu_exclusive"),
    pytest.mark.skipif(_SM not in (100, 103), reason="SM100 THD prefill has the occupancy-sized grid"),
]

drv = pytest.importorskip("cuda.bindings.driver")
nvrtc = pytest.importorskip("cuda.bindings.nvrtc")

B, SEQ, HQ, HK, D = 8, 4096, 32, 8, 128


def _ck(result):
    err, *rest = result
    assert int(err) == 0, f"CUDA driver error {err}"
    return rest[0] if len(rest) == 1 else rest


def _complementary_partitions(device: int):
    """Two green contexts covering disjoint SMs: about half the device, and the remainder. Returns [(stream, sm_count)]."""
    if not hasattr(drv, "cuGreenCtxCreate"):
        pytest.skip("driver bindings without green contexts")
    dev = _ck(drv.cuDeviceGet(device))
    whole = _ck(drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))
    groups, _, rest = _ck(drv.cuDevSmResourceSplitByCount(1, whole, 0, whole.sm.smCount // 2))
    out = []
    for resource in (groups[0], rest):
        desc = _ck(drv.cuDevResourceGenerateDesc([resource], 1))
        green = _ck(drv.cuGreenCtxCreate(desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM))
        stream = _ck(drv.cuGreenCtxStreamCreate(green, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0))
        out.append((green, torch.cuda.ExternalStream(int(stream)), int(resource.sm.smCount)))
    return out


_PROBE = r"""
extern "C" __global__ void stamp(unsigned long long* t) {
  extern __shared__ char s[];
  if (threadIdx.x == 0) { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); t[blockIdx.x] = g; s[0] = 1; }
}
extern "C" __global__ void mark(unsigned long long* t) {
  if (threadIdx.x == 0) { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); *t = g; }
}
"""


def _probe_kernel():
    """`stamp`: each CTA takes a whole SM's opt-in shared memory and records its start time. `mark`: records the time once."""
    major, minor = torch.cuda.get_device_capability()
    prog = _ck(nvrtc.nvrtcCreateProgram(_PROBE.encode(), b"probe.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
    assert int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) == 0
    cubin = b" " * _ck(nvrtc.nvrtcGetCUBINSize(prog))
    _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
    module = _ck(drv.cuModuleLoadData(cubin))
    fn, mark = (_ck(drv.cuModuleGetFunction(module, name)) for name in (b"stamp", b"mark"))
    smem = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    _ck(drv.cuFuncSetAttribute(fn, drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
    return fn, mark, smem


def _thd_graph():
    dt = cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=dt, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = g.tensor(dim=[B, HQ, SEQ, D], stride=[SEQ * HQ * D, D, HQ * D, 1], data_type=dt, name="q")
    tk = g.tensor(dim=[B, HK, SEQ, D], stride=[SEQ * HK * D, D, HK * D, 1], data_type=dt, name="k")
    tv = g.tensor(dim=[B, HK, SEQ, D], stride=[SEQ * HK * D, D, HK * D, 1], data_type=dt, name="v")
    i32 = cudnn.data_type.INT32
    ints = {n: g.tensor(dim=[B + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=i32, name=n) for n in ("cu_q", "cu_kv", "off_q", "off_kv", "off_lse")}
    tq.set_ragged_offset(ints["off_q"])
    tk.set_ragged_offset(ints["off_kv"])
    tv.set_ragged_offset(ints["off_kv"])
    to, ts = g.sdpa(
        q=tq,
        k=tk,
        v=tv,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(D),
        use_causal_mask=True,
        use_padding_mask=True,
        cu_seq_len_q=ints["cu_q"],
        cu_seq_len_kv=ints["cu_kv"],
        max_total_seq_len_q=B * SEQ,
        max_total_seq_len_kv=B * SEQ,
    )
    to.set_output(True).set_dim([B, HQ, SEQ, D]).set_stride([SEQ * HQ * D, D, HQ * D, 1]).set_ragged_offset(ints["off_q"])
    ts.set_output(True).set_dim([B, HQ, SEQ, 1]).set_stride([SEQ * HQ, 1, HQ, 1]).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(ints["off_lse"])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    index = next((i for i, n in enumerate(names) if n.startswith("sdpa_fwd_sm100_d128_multi_q")), None)
    if index is None:
        pytest.skip(f"no SM100 d128 multi-Q THD plan offered: {names}")
    g.select_plan(index)
    g.build_plans()
    dev = "cuda"
    cu = torch.arange(0, B + 1, device=dev, dtype=torch.int32) * SEQ
    data = {
        tq: torch.randn(B * SEQ, HQ, D, device=dev, dtype=torch.bfloat16),
        tk: torch.randn(B * SEQ, HK, D, device=dev, dtype=torch.bfloat16),
        tv: torch.randn(B * SEQ, HK, D, device=dev, dtype=torch.bfloat16),
        to: torch.empty(B * SEQ, HQ, D, device=dev, dtype=torch.bfloat16),
        ts: torch.empty(B * SEQ, HQ, device=dev, dtype=torch.float32),
        ints["cu_q"]: cu,
        ints["cu_kv"]: cu.clone(),
        ints["off_q"]: (cu * HQ * D).int(),
        ints["off_kv"]: (cu * HK * D).int(),
        ints["off_lse"]: (cu * HQ).int(),
    }
    workspace = torch.empty(max(1, g.get_workspace_size()), device=dev, dtype=torch.uint8)
    return g, data, workspace


def _persistent_ctas(g, data, workspace):
    from launch_records import kernel_records

    records = kernel_records(lambda: g.execute(data, workspace))
    if not records:
        pytest.skip("the profiler recorded no kernel (no CUPTI)")
    main = max(records, key=lambda r: r.shared_memory or 0)
    return math.prod(main.grid)


def _run_on_a(stream_a, stream_b, sms_b):
    """Plan and run on A with the probe on B. Returns (grid CTAs, plan start, plan end, probe CTA starts)."""
    with torch.cuda.stream(stream_a):
        g, data, ws = _thd_graph()
        ctas = _persistent_ctas(g, data, ws)
        fn, mark, smem = _probe_kernel()
        marks = torch.zeros(2, dtype=torch.int64, device="cuda")
        starts = torch.zeros(sms_b, dtype=torch.int64, device="cuda")
        stamp_time = lambda ptr: _ck(drv.cuLaunchKernel(mark, 1, 1, 1, 32, 1, 1, 0, stream_a.cuda_stream, ((ptr,), (ctypes.c_void_p,)), 0))
        stamp_time(marks.data_ptr())
        began = torch.cuda.Event()
        began.record(stream_a)
        g.execute(data, ws)
        stamp_time(marks.data_ptr() + 8)
        stream_b.wait_event(began)
        _ck(drv.cuLaunchKernel(fn, sms_b, 1, 1, 32, 1, 1, smem, stream_b.cuda_stream, ((starts.data_ptr(),), (ctypes.c_void_p,)), 0))
        torch.cuda.synchronize()
        return ctas, *marks.tolist(), starts.tolist()


def test_a_plan_planned_in_a_green_context_sizes_itself_to_the_partition():
    torch.cuda.init()
    device = torch.cuda.current_device()
    device_sms = torch.cuda.get_device_properties(device).multi_processor_count
    (green_a, stream_a, sms_a), (green_b, stream_b, sms_b) = partitions = _complementary_partitions(device)
    try:
        assert sms_a + sms_b <= device_sms and sms_a < device_sms
        whole_ctas = _persistent_ctas(*_thd_graph())  # whole device: the baseline grid
        assert whole_ctas > sms_a
        ctas, t0, t1, starts = _run_on_a(stream_a, stream_b, sms_b)
    finally:
        # The allocator synchronizes a cached block's stream when it releases the block, so A's blocks go before A does.
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        for green, _, _ in partitions:
            _ck(drv.cuGreenCtxDestroy(green))
    assert ctas <= sms_a < whole_ctas
    # B stays free: every probe CTA (one per SM of B) starts before the plan on A ends.
    late = [s for s in starts if s >= t1]
    assert not late, f"{len(late)} of {sms_b} probe CTAs on the other partition waited for the plan ({(t1 - t0) / 1e3:.0f} us)"


def _dense_graph():
    dt = cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=dt, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    b, h, s = 2, 8, 1024
    q, k, v = (g.tensor(dim=[b, h, s, D], stride=[s * h * D, D, h * D, 1], data_type=dt, name=n) for n in "qkv")
    o, _ = g.sdpa(q=q, k=k, v=v, generate_stats=False, attn_scale=1.0 / math.sqrt(D), use_causal_mask=True)
    o.set_output(True).set_dim([b, h, s, D]).set_stride([s * h * D, D, h * D, 1])
    return g


def _spy_ranked_sm_counts(monkeypatch):
    """The SM count every heuristics call ranks with, in call order."""
    from cudnn.engines import manifest

    seen = []
    resolve = manifest.resolve_heuristics

    def spying(family):
        recommend = resolve(family)
        if recommend is None:
            return None

        def recorded(kind, facts, offered):
            seen.append(facts.device_sm_count)
            return recommend(kind, facts, offered)

        return recorded

    monkeypatch.setattr(manifest, "resolve_heuristics", spying)
    return seen


def _plan(g):
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    return g


def test_a_failed_scope_setup_does_not_leak_into_the_next_graph(monkeypatch):
    """One planning attempt whose partition query raises; the next handleless graph on A still ranks with A's SMs."""
    import cudnn._device as device_mod

    class Injected(Exception):
        pass

    query = device_mod.execution_partition
    calls = []

    def failing_once(stream, device):
        calls.append(stream)
        if len(calls) == 1:
            raise Injected("injected scope-setup failure")
        return query(stream, device)

    torch.cuda.init()
    partitions = _complementary_partitions(torch.cuda.current_device())
    _, stream_a, sms_a = partitions[0]
    try:
        with torch.cuda.stream(stream_a):
            monkeypatch.setattr(device_mod, "execution_partition", failing_once)
            with contextlib.suppress(Injected):  # raised, or absorbed by a caller as a decline: either way it happened
                _plan(_dense_graph())
            assert calls, "the injected failure never ran"
            seen = _spy_ranked_sm_counts(monkeypatch)
            assert len(_plan(_dense_graph()).plans) > 0
    finally:
        torch.cuda.synchronize()
        for green, _, _ in partitions:
            _ck(drv.cuGreenCtxDestroy(green))
    assert seen and set(seen) == {sms_a}


@pytest.mark.parametrize("key_first", ["no_key", "key_in_partition", "key_on_whole_device"])
def test_the_ranking_sees_the_partition_whatever_reached_the_facts_first(monkeypatch, key_first):
    """``key()`` lowers the graph, and the backend guards read the family facts there: the ranking on A must still see A's SMs."""
    seen = _spy_ranked_sm_counts(monkeypatch)
    torch.cuda.init()
    partitions = _complementary_partitions(torch.cuda.current_device())
    _, stream_a, sms_a = partitions[0]
    try:
        g = _dense_graph()
        g.validate()
        if key_first == "key_on_whole_device":
            g.key()
        with torch.cuda.stream(stream_a):
            if key_first == "key_in_partition":
                g.key()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A])
        assert len(g.plans) > 0
    finally:
        torch.cuda.synchronize()
        for green, _, _ in partitions:
            _ck(drv.cuGreenCtxDestroy(green))
    assert seen and set(seen) == {sms_a}
