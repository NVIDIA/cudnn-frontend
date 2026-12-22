# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cudnn

dt = cudnn.data_type
pytestmark = pytest.mark.L0


def _graph():
    return cudnn.pygraph(compute_data_type=dt.FLOAT, intermediate_data_type=dt.FLOAT)


def _isolate_pdl_state(monkeypatch):
    from cudnn.frost import pdl

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv(pdl.ENV_DISABLE, raising=False)
    return pdl


@pytest.mark.cpu_only_test
def test_tensor_scale_multiplication_cannot_be_reassociated():
    graph = _graph()
    a = graph.tensor([4, 32], data_type=dt.FP8_E4M3)
    b = graph.tensor([32, 16], data_type=dt.FP8_E4M3)
    sa, sb = [graph.tensor([1], data_type=dt.FLOAT) for _ in range(2)]
    # Rounding (acc * sa) * sb can differ from acc * (sa * sb).
    out = graph.mul(a=graph.mul(a=graph.matmul(a, b), b=sa), b=sb)
    out.set_output(True).set_data_type(dt.BFLOAT16)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_gemm"):
        graph.create_execution_plans()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_matmul_pdl_requires_batch_invariant_mixed_projection(batch_invariant):
    graph = _graph()
    a = graph.tensor([4, 32], data_type=dt.BFLOAT16)
    b = graph.tensor([32, 16], data_type=dt.BFLOAT16)
    graph.matmul(a, b, enable_pdl=True).set_output(True).set_data_type(dt.BFLOAT16)
    if batch_invariant:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="PDL|enable_pdl"):
        graph.create_execution_plans()


def test_swizzled_scale_checks_physical_capacity_dtype_and_layout(gemm_device, monkeypatch):
    from cudnn.gemm.batch_invariant import quantized

    launched = []

    class Kernel:
        workspace_bytes = 0

        def execute(self, *args):
            launched.append(args)

    monkeypatch.setattr(quantized, "build", lambda op, device: Kernel())
    g = _graph()
    m, n, k = 4, 8, 128
    a = g.tensor([m, k], data_type=dt.FP8_E4M3)
    b = g.tensor([k, n], stride=[1, k], data_type=dt.FP8_E4M3)
    sf = dict(data_type=dt.FP8_E8M0, reordering_type=cudnn.tensor_reordering.F8_128x4)
    sa = g.tensor([128, 4], stride=[4, 1], **sf)
    sb = g.tensor([4, 128], stride=[1, 4], **sf)
    qa = g.block_scale_dequantize(a, sa, block_size=[1, 32])
    qb = g.block_scale_dequantize(b, sb, block_size=[32, 1])
    out = g.matmul(qa, qb).set_output(True).set_data_type(dt.BFLOAT16)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.build()
    assert g.selected_engine.name == "batch_invariant_gemm"
    storage = torch.empty(1024, device=gemm_device, dtype=torch.uint8)
    buffers = {
        a: torch.empty((m, k), device=gemm_device, dtype=torch.float8_e4m3fn),
        b: torch.empty((n, k), device=gemm_device, dtype=torch.float8_e4m3fn).T,
        sa: storage[:512],
        sb: storage[512:],
        out: torch.empty((m, n), device=gemm_device, dtype=torch.bfloat16),
    }
    g.execute(buffers, None)
    assert launched[0][3] == storage.data_ptr()
    for invalid, reason in (
        (storage[:511], "requires 512 bytes"),
        (storage.view(torch.float16), "dtype"),
        (storage[::2], "dense buffer"),
    ):
        with pytest.raises(ValueError, match=reason):
            g.execute({**buffers, sa: invalid}, None)
    assert len(launched) == 1


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("raw_pointer", [False, True])
def test_mixed_weight_alignment_is_checked_before_launch(gemm_device, monkeypatch, cc, raw_pointer):
    from cudnn.gemm.batch_invariant import engine, quantized
    from cudnn.gemm.batch_invariant._quantized import config
    from .quantized_matmul import make_case, quantized_graph

    launched = []

    class Kernel:
        workspace_bytes = 0

        def execute(self, *args):
            launched.append(args)

    monkeypatch.setattr(engine.devices, "compute_capability", lambda device: cc)
    monkeypatch.setattr(config, "schedule_for", lambda op, device: None)
    monkeypatch.setattr(quantized, "build", lambda op, device: Kernel())
    case = make_case("mxfp8_mxfp4", gemm_device, m=8, n=128, k=256)
    inputs = case.inputs()
    out = torch.full((8, 128), 17, device=gemm_device, dtype=torch.bfloat16)
    g, bindings = quantized_graph(case, inputs, out)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.build()
    assert g.selected_engine.name == "batch_invariant_gemm"
    weight_desc = next(t for t, value in bindings.items() if value is inputs[1])
    storage = torch.empty(case.weight.numel() + 128, device=gemm_device, dtype=torch.uint8)
    assert storage.data_ptr() % 32 == 0
    for offset in (0, 32, 64, 96, 16, 48, 8):
        weight = storage[offset : offset + case.weight.numel()].view_as(case.weight).T
        pack = {**bindings, weight_desc: weight.data_ptr() if raw_pointer else weight}
        before = len(launched)
        alignment = 16 if cc == (10, 7) else 32
        if offset % alignment:
            with pytest.raises(ValueError, match=f"{alignment}-byte aligned"):
                g.execute(pack, None)
            assert len(launched) == before
        else:
            g.execute(pack, None)
            assert len(launched) == before + 1
            assert launched[-1][1] == weight.data_ptr()
    assert torch.equal(out, torch.full_like(out, 17))


def _sm120_host(monkeypatch, cc=(12, 0), sms=188):
    """Substitute only the device probe and kernel compilation; selection uses the shipped manifest."""
    import contextlib
    from types import SimpleNamespace

    import cudnn._pygraph as _pygraph_module
    from cudnn._pygraph import pygraph
    from cudnn.engines import manifest
    from cudnn.engines.base import CompiledPlan
    from cudnn.gemm.batch_invariant import engine

    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)
    monkeypatch.setattr(engine.devices, "current_device", lambda: 0)
    monkeypatch.setattr(engine.devices, "compute_capability", lambda device: cc)
    monkeypatch.setattr(engine.devices, "multiprocessor_count", lambda device: sms)
    monkeypatch.setattr(engine, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(engine, "cutedsl_requirement_error", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "cutedsl_arch_requirement_error", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine.BatchInvariantGemmEngine, "build_plan", lambda self, graph, plan, ctx=None: CompiledPlan())
    monkeypatch.setattr(pygraph, "_resolve_stream", lambda self, handle, device=None: 0)
    # Stub the driver-backed device facts used by planning and the workspace cap.
    monkeypatch.setattr(_pygraph_module, "_device_scope", lambda handle, stream=None: contextlib.nullcontext())
    monkeypatch.setattr(
        _pygraph_module,
        "device_info",
        lambda ordinal: SimpleNamespace(ordinal=int(ordinal), compute_capability=cc, sm_count=sms, total_memory=2**38),
    )


def _nvfp4_graph(m, n, k, out_dtype=dt.BFLOAT16, with_alpha=False, lda=None, enable_pdl=False):
    if lda is None:
        lda = k
    groups = ((k // 16 + 3) // 4) * 4
    scale_m = ((m + 127) // 128) * 128
    scale_n = ((n + 127) // 128) * 128
    graph = cudnn.pygraph(compute_data_type=dt.FLOAT, intermediate_data_type=dt.FLOAT)
    a = graph.tensor([m, k], stride=[lda, 1], data_type=dt.FP4_E2M1)
    b = graph.tensor([k, n], stride=[1, k], data_type=dt.FP4_E2M1)
    scales = {"data_type": dt.FP8_E4M3, "reordering_type": cudnn.tensor_reordering.F8_128x4}
    sa = graph.tensor([scale_m, groups], stride=[groups, 1], **scales)
    sb = graph.tensor([groups, scale_n], stride=[1, groups], **scales)
    qa = graph.block_scale_dequantize(a, sa, block_size=[1, 16])
    qb = graph.block_scale_dequantize(b, sb, block_size=[16, 1])
    mm = graph.matmul(qa, qb, enable_pdl=True) if enable_pdl else graph.matmul(qa, qb)
    if with_alpha:
        alpha = graph.tensor([1], data_type=dt.FLOAT)
        mm = graph.mul(a=mm, b=alpha)
    mm.set_output(True).set_data_type(out_dtype)
    return graph


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("with_alpha", [False, True], ids=["no-alpha", "with-alpha"])
@pytest.mark.parametrize(
    "n,k,chunks,out_fmt,expected_out_fmt,pdl_disabled",
    [
        (128, 512, 1, "bf16", "bf16", False),
        (128, 512, 1, "fp16", "f16", False),
        (128, 4096, 2, "bf16", "bf16", False),
        (128, 8192, 4, "fp16", "f16", True),
    ],
    ids=["unsplit-bf16", "unsplit-fp16", "split-c2-bf16", "split-c4-fp16-pdl-off"],
)
def test_sm120_quantized_build_is_device_free(monkeypatch, n, k, chunks, out_fmt, expected_out_fmt, with_alpha, pdl_disabled):
    import contextlib
    from types import SimpleNamespace

    from cudnn.gemm.batch_invariant import quantized
    from cudnn.gemm.batch_invariant._sm120 import launch, schedule

    pdl = _isolate_pdl_state(monkeypatch)
    if pdl_disabled:
        monkeypatch.setenv(pdl.ENV_DISABLE, "1")
    monkeypatch.setattr(quantized, "device_info", lambda device: SimpleNamespace(compute_capability=(12, 0)))
    m, lda, device = 128, k + 32, 3
    monkeypatch.setattr(schedule.devices, "multiprocessor_count", lambda device: 188)
    cfg = schedule.sm120_schedule(m, n, k, device)
    assert cfg.chunks == chunks
    assert cfg.max_active_ctas == 188
    monkeypatch.setattr(launch, "device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(launch.cute.runtime, "make_fake_stream", lambda **kwargs: None)
    compiled = []

    def compile_cached(gemm, *args, **kwargs):
        compiled.append((gemm, kwargs))
        return object()

    monkeypatch.setattr(launch, "compile_cached", compile_cached)
    real_build = launch.build
    builds = []

    def build_sm120(*args):
        builds.append(args)
        return real_build(*args)

    monkeypatch.setattr(launch, "build", build_sm120)
    op = SimpleNamespace(m=m, n=n, k=k, batch=1, lda=lda, out_fmt=out_fmt, alpha=object() if with_alpha else None)
    result = quantized.build(op, device)

    assert builds == [(m, n, k, lda, chunks, 10, 188, device, expected_out_fmt, with_alpha)]
    assert result.args == (m, n, k, lda, 0)
    assert result.workspace_bytes == (chunks * m * n * 4 if chunks > 1 else 0)
    assert len(compiled) == 1
    gemm, kwargs = compiled[0]
    expected_pdl = chunks > 1 and not pdl_disabled
    assert gemm.chunks == chunks
    assert gemm.out_dtype is launch.OUT_DTYPES[expected_out_fmt]
    assert gemm.has_alpha == with_alpha
    assert gemm.pdl is expected_pdl
    assert kwargs["cache_key"] == (f"batch_invariant_sm120_nvfp4_v1_{chunks}_{expected_out_fmt}_{int(with_alpha)}_10_188_{int(expected_pdl)}")


@pytest.mark.cpu_only_test
def test_sm120_admits_nvfp4_graphs(monkeypatch):
    _sm120_host(monkeypatch)
    shapes = [(128, 128, 8192, None), (128, 4096, 4096, None), (128, 128, 96, None), (128, 128, 256, 288)]
    for out_dtype in (dt.BFLOAT16, dt.HALF):
        for with_alpha in (True, False):
            for m, n, k, lda in shapes:
                graph = _nvfp4_graph(m, n, k, out_dtype=out_dtype, with_alpha=with_alpha, lda=lda)
                graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
                graph.create_execution_plans()
                graph.check_support()
                graph.build_plans()
                assert graph.selected_engine.name == "batch_invariant_gemm"


def _dense_graph(m, n, k, data_type):
    graph = cudnn.pygraph(compute_data_type=dt.FLOAT, intermediate_data_type=dt.FLOAT)
    a = graph.tensor([m, k], stride=[k, 1], data_type=data_type)
    b = graph.tensor([k, n], stride=[1, k], data_type=data_type)
    graph.matmul(a, b).set_output(True).set_data_type(dt.BFLOAT16)
    return graph


def _per_tensor_fp8_graph(m, n, k):
    graph = cudnn.pygraph(compute_data_type=dt.FLOAT, intermediate_data_type=dt.FLOAT)
    a = graph.tensor([m, k], stride=[k, 1], data_type=dt.FP8_E4M3)
    b = graph.tensor([k, n], stride=[1, k], data_type=dt.FP8_E4M3)
    sa, sb = [graph.tensor([1], data_type=dt.FLOAT) for _ in range(2)]
    out = graph.mul(a=graph.matmul(a, b), b=graph.mul(a=sa, b=sb))
    out.set_output(True).set_data_type(dt.BFLOAT16)
    return graph


def _block_scaled_graph(m, n, k, a_dtype, b_dtype, scale_dtype, block_a, block_b, groupwise=False):
    graph = cudnn.pygraph(compute_data_type=dt.FLOAT, intermediate_data_type=dt.FLOAT)
    a = graph.tensor([m, k], stride=[k, 1], data_type=a_dtype)
    b = graph.tensor([k, n], stride=[1, k], data_type=b_dtype)
    if groupwise:
        ks = k // 128
        sa = graph.tensor([m, ks], stride=[ks, 1], data_type=scale_dtype)
        sb = graph.tensor([ks, (n + 127) // 128], stride=[1, ks], data_type=scale_dtype)
    else:
        groups = ((k // 32 + 3) // 4) * 4
        scale_m = ((m + 127) // 128) * 128
        scale_n = ((n + 127) // 128) * 128
        scales = {"data_type": scale_dtype, "reordering_type": cudnn.tensor_reordering.F8_128x4}
        sa = graph.tensor([scale_m, groups], stride=[groups, 1], **scales)
        sb = graph.tensor([groups, scale_n], stride=[1, groups], **scales)
    qa = graph.block_scale_dequantize(a, sa, block_size=block_a)
    qb = graph.block_scale_dequantize(b, sb, block_size=block_b)
    graph.matmul(qa, qb).set_output(True).set_data_type(dt.BFLOAT16)
    return graph


@pytest.mark.cpu_only_test
def test_sm120_declines_non_nvfp4_formats(monkeypatch):
    _sm120_host(monkeypatch)
    graphs = [
        _dense_graph(128, 128, 256, dt.BFLOAT16),
        _dense_graph(128, 128, 256, dt.FLOAT),
        _per_tensor_fp8_graph(128, 128, 256),
        _block_scaled_graph(128, 128, 256, dt.FP8_E4M3, dt.FP8_E4M3, dt.FLOAT, [1, 128], [128, 128], groupwise=True),
        _block_scaled_graph(128, 128, 256, dt.FP8_E4M3, dt.FP8_E4M3, dt.FP8_E8M0, [1, 32], [32, 1]),
        _block_scaled_graph(128, 128, 256, dt.FP4_E2M1, dt.FP4_E2M1, dt.FP8_E8M0, [1, 32], [32, 1]),
        _block_scaled_graph(128, 128, 256, dt.FP8_E4M3, dt.FP4_E2M1, dt.FP8_E8M0, [1, 32], [32, 1]),
    ]
    for graph in graphs:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_gemm.*SM120.*NVFP4"):
            graph.create_execution_plans()


@pytest.mark.cpu_only_test
def test_sm120_declines_cc_12_1_and_invalid_shapes(monkeypatch):
    _isolate_pdl_state(monkeypatch)
    _sm120_host(monkeypatch, cc=(12, 1))
    graph = _nvfp4_graph(128, 128, 256)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as exc:
        graph.create_execution_plans()
    assert "batch_invariant_gemm requires SM90, SM100, SM103, SM107 or SM120 (cc 12.0), got (12, 1)" in str(exc.value)
    _sm120_host(monkeypatch, cc=(12, 0))
    for kwargs, reason in (
        (
            {"m": 128, "n": 12, "k": 256},
            "batch_invariant_gemm requires matching positive int32 matrix dimensions and N aligned to 8",
        ),
        (
            {"m": 128, "n": 128, "k": 48},
            "batch_invariant_gemm requires aligned K and row-major A with 16-byte aligned rows",
        ),
        (
            {"m": 128, "n": 128, "k": 256, "enable_pdl": True},
            "batch_invariant_gemm requires PDL on the mixed MXFP8/MXFP4 kernel",
        ),
    ):
        graph = _nvfp4_graph(**kwargs)
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        with pytest.raises(cudnn.cudnnGraphNotSupportedError) as exc:
            graph.create_execution_plans()
        assert reason in str(exc.value)


@pytest.mark.cpu_only_test
def test_sm120_schedule_rejects_invalid_shapes(monkeypatch):
    from cudnn.gemm.batch_invariant._sm120 import schedule

    for m, n, k, reason in (
        (0, 128, 256, "batch_invariant_gemm requires positive int32 dimensions"),
        (128, 12, 256, "batch_invariant_gemm NVFP4 on SM120 requires N divisible by 8 and K divisible by 32"),
        (128, 128, 48, "batch_invariant_gemm NVFP4 on SM120 requires N divisible by 8 and K divisible by 32"),
        (2**31, 128, 256, "batch_invariant_gemm requires positive int32 dimensions"),
    ):
        with pytest.raises(NotImplementedError) as exc:
            schedule.sm120_schedule(m, n, k, 0)
        assert str(exc.value) == reason

    monkeypatch.setattr(schedule, "chunks_for", lambda n, k, fmt: 2)
    with pytest.raises(NotImplementedError) as exc:
        schedule.sm120_schedule(128, 128, 96, 0)
    assert str(exc.value) == "batch_invariant_gemm: K=96 does not divide into 2 chunks"


@pytest.mark.cpu_only_test
def test_sm120_schedule_rejects_padded_overflow(monkeypatch):
    from cudnn.gemm.batch_invariant._sm120 import schedule

    monkeypatch.setattr(schedule.devices, "multiprocessor_count", lambda device: 188)
    for m, n, k in ((2**31 - 127, 128, 32), (2**31 - 1, 2**31 - 8, 2**31 - 32)):
        with pytest.raises(NotImplementedError) as exc:
            schedule.sm120_schedule(m, n, k, 0)
        assert str(exc.value) == "batch_invariant_gemm padded geometry exceeds the kernel's int32 extents"


@pytest.mark.cpu_only_test
def test_sm120_launch_geometry_guards_before_compile(monkeypatch):
    import contextlib

    from cudnn.gemm.batch_invariant._sm120 import launch

    compiles = []

    def fake_compile(*args, **kwargs):
        compiles.append((args, kwargs))
        return object()

    monkeypatch.setattr(launch, "compile_cached", fake_compile)
    monkeypatch.setattr(launch, "device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(launch.cute.runtime, "make_fake_stream", lambda **kwargs: None)
    with pytest.raises(NotImplementedError) as exc:
        launch.build(2**30, 256, 2**31 - 8192, 2**31 - 8192, 128, 10, 188, 0)
    assert str(exc.value) == "batch_invariant_gemm matrix geometry exceeds the persistent scheduler's int32 counters"
    assert not compiles

    result = launch.build(2**31 - 128, 128, 32, 32, 1, 10, 188, 0)
    assert result.workspace_bytes == 0
    assert len(compiles) == 1

    with pytest.raises(NotImplementedError) as exc:
        launch.build(128, 128, 256, 256, 2, 11, 188, 0)
    assert str(exc.value) == "batch_invariant_gemm requires ab_stage within the SM120 SMEM budget"
    assert len(compiles) == 1


@pytest.mark.cpu_only_test
def test_sm120_schedule_is_m_independent_and_respects_smem_budget(monkeypatch):
    from cudnn.gemm.batch_invariant._sm120 import schedule

    monkeypatch.setattr(schedule.devices, "multiprocessor_count", lambda device: 188)
    for n, k in ((128, 4096), (4096, 4096), (64, 16640), (128, 96)):
        first = schedule.sm120_schedule(1, n, k, 0)
        for m in (16, 63, 64, 65, 2048):
            current = schedule.sm120_schedule(m, n, k, 0)
            assert current.chunks == first.chunks
            assert current.ab_stage == first.ab_stage
    assert schedule.shared_storage_bytes(10) == 93184
    assert schedule.shared_storage_bytes(10) <= schedule.SMEM_BUDGET_BYTES
    assert schedule.shared_storage_bytes(11) > schedule.SMEM_BUDGET_BYTES
    assert schedule.max_pipeline_stages() == 10
