# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays
from .matmul import native_matmul
from .quantized_matmul import FORMATS, TENSOR_SCALE, build_quantized, make_case, quantized_graph

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("m", [8, 300])
def test_mixed_weight_aligned_views_preserve_output_bits(gemm_device, m):
    import cudnn

    case = make_case("mxfp8_mxfp4", gemm_device, m=m, n=128, k=512)
    inputs = case.inputs()
    out = torch.empty((m, 128), device=gemm_device, dtype=torch.bfloat16)
    graph, bindings = quantized_graph(case, inputs, out)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    assert graph.selected_engine.name == "batch_invariant_gemm"
    workspace = torch.empty(graph.get_workspace_size(), device=gemm_device, dtype=torch.uint8)
    graph.execute(bindings, workspace)
    expected = out.clone()
    x, w = case.decoded()
    torch.testing.assert_close(expected, ((x @ w.T) * case.alpha).to(out.dtype), rtol=0.008, atol=0.002)
    weight_desc = next(t for t, value in bindings.items() if value is inputs[1])
    storage = torch.empty(case.weight.numel() + 128, device=gemm_device, dtype=torch.uint8)
    assert storage.data_ptr() % 32 == 0
    offsets = (16, 32, 48, 64, 96) if torch.cuda.get_device_capability(gemm_device) == (10, 7) else (32, 64, 96)
    for offset in offsets:
        weight = storage[offset : offset + case.weight.numel()].view_as(case.weight)
        weight.copy_(case.weight)
        graph.execute({**bindings, weight_desc: weight.T}, workspace)
        assert_bitwise({"out": out}, {"out": expected}, f"weight byte offset {offset}")


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_quantized_golden(quantized_device, fmt, dtype):
    case = make_case(fmt, quantized_device, exact=True)
    out = assert_replays(build_quantized(case, dtype), repeats=2)
    x, w = case.decoded()
    ref = x @ w.transpose(-2, -1)
    if case.alpha is not None:
        ref *= case.alpha
    assert_bitwise(out, {"out": ref.to(dtype)}, "independent FP64 reference")
    a, b, sa, sb = case.inputs()
    inputs = {"a": a, "b": b, "sa": sa, "sb": sb}
    if case.alpha is not None:
        inputs["alpha"] = case.alpha
    name = f"batch_invariant_{fmt}_{'bf16' if dtype == torch.bfloat16 else 'fp16'}"
    assert_golden(name, inputs, out, baseline_dir=Path(__file__).with_name("goldens"))


@pytest.mark.parametrize("fmt", ["e4m3"])
@pytest.mark.parametrize("n,k", [(128, 8192), (4096, 1024)], ids=["split-router", "dense"])
def test_tensor_scaled_rows_across_batch_sizes(quantized_device, fmt, n, k):
    # One row's bits under decode, mid and prefill launches; the router weight takes the K-split class.
    case = make_case(fmt, quantized_device, m=300, n=n, k=k, batch=1)
    full = build_quantized(case, torch.bfloat16)()["out"]
    for indices in ([299], [5, 0, 5], list(range(17, 81)), list(range(300))[::-1]):
        actual = build_quantized(case.select_rows(indices), torch.bfloat16)()
        assert_bitwise(actual, {"out": full[..., indices, :]}, f"{len(indices)} rows of the 300-row launch")


@pytest.mark.parametrize("fmt", ["e4m3"])
@pytest.mark.parametrize("n,k", [(128, 8192), (512, 1024)], ids=["split-router", "unsplit"])
def test_tensor_scaled_cuda_graph_reads_device_scales(quantized_device, fmt, n, k):
    case = make_case(fmt, quantized_device, m=33, n=n, k=k, batch=1)
    run = build_quantized(case, torch.bfloat16)
    eager = {"out": run()["out"].clone()}
    stream = torch.cuda.Stream(quantized_device)
    stream.wait_stream(torch.cuda.current_stream(quantized_device))
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(cuda_graph, stream=stream):
            captured = run()
    torch.cuda.current_stream(quantized_device).wait_stream(stream)
    cuda_graph.replay()
    assert_bitwise(captured, eager, "CUDA graph replay")
    # The scales are read on the device at launch, so the captured graph follows an in-place update.
    case.sa.fill_(0.25)
    case.sb.fill_(2.0)
    cuda_graph.replay()
    replayed = {"out": captured["out"].clone()}
    assert_bitwise(replayed, run(), "CUDA graph replay after a scale update")
    torch.testing.assert_close(replayed["out"], (eager["out"].float() * (0.25 * 2.0 / (0.75 * 0.5))).to(torch.bfloat16), rtol=0.008, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_quantized_direct_training_preserves_rows(quantized_device, fmt):
    case = make_case(fmt, quantized_device, m=257, n=264, k=512)
    training = build_quantized(case, torch.float16)()["out"]
    indices = [256, 0, 256, 17]
    rows = case.select_rows(indices)
    actual = build_quantized(rows, torch.float16)()
    assert_bitwise(actual, {"out": training[..., indices, :]}, "repacked and repeated training rows")


def test_mixed_decode_rows_match_prefill_at_partial_k_block(gemm_device):
    # K = 384 is not a multiple of the 256-element k-block: decode and prefill must still run the same padded K-steps
    case = make_case("mxfp8_mxfp4", gemm_device, m=257, n=256, k=384)
    prefill = build_quantized(case, torch.bfloat16)()["out"]
    x, w = case.decoded()
    torch.testing.assert_close(prefill, ((x @ w.transpose(-2, -1)) * case.alpha).to(prefill.dtype), rtol=0.008, atol=0.002)
    for indices in ([256], [0, 17, 256, 17]):
        decode = build_quantized(case.select_rows(indices), torch.bfloat16)()
        assert_bitwise(decode, {"out": prefill[..., indices, :]}, f"decode rows {indices}")


def test_groupwise_k_scale_staging_preserves_rows(gemm_device):
    # K-contiguous scales: the multi-wave launch and the few-row launch stage them differently.
    case = make_case("groupwise", gemm_device, m=4096, n=4096, k=512)
    full = build_quantized(case, torch.bfloat16)()["out"]
    indices = [4095, 0, 1717]
    actual = build_quantized(case.select_rows(indices), torch.bfloat16)()
    assert_bitwise(actual, {"out": full[..., indices, :]}, "rows of the multi-wave launch")


@pytest.mark.parametrize("chunks", [2, 4])
def test_quantized_cluster_split_matches_workspace(gemm_device, monkeypatch, chunks):
    from cudnn.gemm.batch_invariant import _schedule
    from cudnn.gemm.batch_invariant._knobs import Knobs

    m, n, k = 257, 128, 2048 * chunks
    case = make_case("mxfp8", gemm_device, m=m, n=n, k=k)
    # Pin the placement while keeping the device's instruction, chunk rule and legality checks.
    # The normal schedule cache keys both placements by the same problem and device.
    monkeypatch.setattr(_schedule, "_schedule_for_profile", _schedule._schedule_for_profile.__wrapped__)

    def build(cluster_k, workspace_bytes):
        knobs = Knobs(mma_tiler_mn=(128, 64), cluster_shape_mn=(1, 1), use_2cta_instrs=False, cluster_k=cluster_k)
        monkeypatch.setattr(_schedule, "knob_product", lambda **kwargs: (knobs,))
        return build_quantized(case, torch.bfloat16, expected_workspace_bytes=workspace_bytes)

    # The workspace fixup folds the same FP32 partials in ascending K-chunk order.
    workspace_run = build(cluster_k=1, workspace_bytes=chunks * m * n * 4)
    cluster_run = build(cluster_k=chunks, workspace_bytes=0)
    expected = assert_replays(workspace_run)
    actual = assert_replays(cluster_run)
    assert_bitwise(actual, expected, f"cluster_k={chunks} vs workspace split")


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_quantized_forward_with_native_linear_backward(quantized_device, fmt, dtype):
    case = make_case(fmt, quantized_device, n=128, m=8, exact=True)
    y = build_quantized(case, dtype)()["out"]
    x, w = case.decoded()
    # Differentiate the linear projection in its effective (dequantized) operands.
    # The FP32 alpha multiplies the upstream gradient as well.
    dy = y * (1 / 128)
    if case.alpha is not None:
        dy *= case.alpha
    if dy.ndim == 2:
        dy = dy.unsqueeze(0)
    x = x.reshape(-1, x.size(-2), x.size(-1)).to(dtype)
    w = w.reshape(-1, w.size(-2), w.size(-1)).to(dtype)
    dx = native_matmul(dy, w)
    dw = native_matmul(dy.transpose(-1, -2), x)
    for got, expected in [(dx, dy.double() @ w.double()), (dw, dy.double().transpose(-1, -2) @ x.double())]:
        torch.testing.assert_close(got, expected.to(dtype), rtol=0.008 if dtype == torch.bfloat16 else 0.001, atol=0.002)


def _flashinfer_call(case, dtype, original):
    import flashinfer.gemm
    from flashinfer.gemm.batch_invariant import api

    a, b, sa, sb = case.inputs()
    kwargs = {}
    if case.fmt in TENSOR_SCALE:
        name = "bmm_fp8"
        kwargs["dtype"] = dtype
    else:
        kwargs["out_dtype"] = dtype
        if case.fmt == "groupwise":
            name, b = "gemm_fp8_nt_groupwise", b.T
            kwargs["scale_major_mode"] = "K"
        elif case.fmt == "mxfp8":
            name = "mm_mxfp8"
        elif case.fmt == "mxfp8_mxfp4":
            name = "mm_mxfp8_mxfp4"
            kwargs["alpha"] = case.alpha
        else:
            name = "mm_fp4"
            kwargs.update(block_size=case.block, use_nvfp4=case.fmt == "nvfp4", alpha=case.alpha)
    if original:
        entry = getattr(api, name + "_batch_invariant")
    else:
        entry = getattr(flashinfer.gemm, name)
        kwargs["batch_invariant"] = True
        if name != "mm_mxfp8_mxfp4":
            kwargs["backend"] = "auto"
    return entry(a, b, sa, sb, **kwargs)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype,k", [(torch.bfloat16, 512), (torch.float16, 8192)], ids=["bf16-k512", "fp16-k8192"])
def test_quantized_flashinfer_rollout_matches_training(gemm_device, fmt, dtype, k):
    try:
        import flashinfer
    except ModuleNotFoundError as exc:
        if exc.name != "flashinfer":
            raise
        pytest.skip("FlashInfer is required for the rollout integration tests")
    case = make_case(fmt, gemm_device, m=135, n=128, k=k)
    training = build_quantized(case, dtype)()["out"]
    rows = [130, 0, 130, 7]
    for indices in ([130], rows):
        rollout_case = case.select_rows(indices)
        rollout = {"out": _flashinfer_call(rollout_case, dtype, original=False)}
        assert_bitwise(rollout, {"out": training[..., indices, :]}, "rollout vs direct cuDNN training rows")
        assert_bitwise(rollout, {"out": _flashinfer_call(rollout_case, dtype, original=True)}, "rollout vs original FlashInfer kernel")


@pytest.mark.parametrize("fmt", ["e4m3", "groupwise", "mxfp8", "nvfp4", "mxfp4", "mxfp8_mxfp4"])
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_quantized_pipeline_refill(quantized_device, fmt):
    from cudnn.gemm.batch_invariant._quantized.config import schedule_for
    from cudnn.gemm.batch_invariant._sm90.schedule import sm90_schedule
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    m, n, k = 1024, 4096, 8192
    case = make_case(fmt, quantized_device, m=m, n=n, k=k, batch=1, exact=True)
    x, w = case.decoded()
    expected = x @ w.transpose(-1, -2)
    if case.alpha is not None:
        expected *= case.alpha
    run = build_quantized(case, torch.bfloat16)
    outputs = run()
    props = torch.cuda.get_device_properties(quantized_device)
    if torch.cuda.get_device_capability(quantized_device) == (9, 0):
        schedule = sm90_schedule(m, n, k, quantized_device.index, fmt)
        cluster_size, rows_per_block = 1, schedule.tile.rows
        thread_blocks = min(props.multi_processor_count, -(-n // schedule.tile.rows) * -(-m // schedule.tile.tokens))
    else:
        in_fmt = {"groupwise": "e4m3_block128", "mxfp8_mxfp4": "mxfp4w8a"}.get(fmt, fmt)
        op = SimpleNamespace(m=m, n=n, k=k, batch=1, in_fmt=in_fmt, b_major="k")
        schedule = schedule_for(op, quantized_device.index)
        cluster_size = schedule.knobs.cluster_m * schedule.knobs.cluster_n
        rows_per_block = schedule.knobs.inst_m // (2 if schedule.knobs.use_2cta_instrs else 1)
        thread_blocks = schedule.resident_clusters * cluster_size
    assert schedule.chunks == 1
    # Even if A alone occupied all opt-in shared memory, its stages would wrap.
    bytes_per_k = rows_per_block * case.x.element_size() * case.x.size(-1) // k
    resident_k = props.shared_memory_per_block_optin // bytes_per_k
    assert_warm_stress(
        StressCase(
            f"batch_invariant_{fmt}_pipeline",
            run,
            outputs,
            thread_blocks=thread_blocks,
            refills_per_launch=(k - 1) // resident_k,
            reference={"out": expected.to(torch.bfloat16)},
        ),
        validation=stress_validation(quantized_device, cluster=cluster_size),
    )


TMEM_WAIT_PROBE = """
import sys

import torch

from gemm.batch_invariant.quantized_matmul import build_quantized, make_case

build_quantized(make_case(sys.argv[1], "cuda", m=64, n=256, k=512, batch=1), torch.bfloat16)()
torch.cuda.synchronize()
"""


@pytest.mark.parametrize("fmt", ["mxfp8", "groupwise"], ids=["blockscaled", "blockwise_fp8"])
def test_tmem_alloc_wait_is_a_subset_barrier(gemm_device, fmt, tmp_path):
    """The TMA warp skips the TMEM-allocation wait, so only the unaligned ``barrier.sync`` may name that barrier: the aligned
    ``bar.sync`` promises that every thread of the CTA executes it.

    Compiled in a fresh process, so no cache skips the compile."""
    import os
    import re
    import subprocess
    import sys

    from cudnn.gemm.batch_invariant._quantized.operands import BAR_TMEM_ALLOC

    env = dict(
        os.environ,
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    proc = subprocess.run([sys.executable, "-c", TMEM_WAIT_PROBE, fmt], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    ptx = "".join(path.read_text() for path in tmp_path.rglob("*.ptx"))
    forms = re.findall(rf"^\s*(?:@!?%\w+\s+)?(bar\.sync|barrier\.sync(?:\.aligned)?)\s+{BAR_TMEM_ALLOC}\s*,", ptx, re.M)
    assert forms and set(forms) == {"barrier.sync"}, forms
