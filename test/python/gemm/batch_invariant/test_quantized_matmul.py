# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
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
    if fmt == "nvfp4" and torch.cuda.get_device_capability(quantized_device) == (12, 0):
        error = ((out["out"].double() - ref).norm() / ref.norm().clamp_min(1e-30)).item()
        assert error <= 0.02, f"FP64 relative L2 {error} for NVFP4 {fmt} {dtype}"
    else:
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
    initial = run()
    torch.cuda.synchronize(quantized_device)
    eager = {"out": initial["out"].clone()}
    stream = torch.cuda.Stream(quantized_device)
    stream.wait_stream(torch.cuda.current_stream(quantized_device))
    cuda_graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            run()
            stream.synchronize()
            with torch.cuda.graph(cuda_graph, stream=stream):
                captured = run()
        torch.cuda.current_stream(quantized_device).wait_stream(stream)
        torch.cuda.synchronize(quantized_device)
        cuda_graph.replay()
        torch.cuda.synchronize(quantized_device)
        assert_bitwise(captured, eager, "CUDA graph replay")
        # The scales are read on the device at launch, so the captured graph follows an in-place update.
        case.sa.fill_(0.25)
        case.sb.fill_(2.0)
        torch.cuda.synchronize(quantized_device)
        stream.wait_stream(torch.cuda.current_stream(quantized_device))
        cuda_graph.replay()
        torch.cuda.current_stream(quantized_device).wait_stream(stream)
        torch.cuda.synchronize(quantized_device)
        replayed = {"out": captured["out"].clone()}
        fresh = run()
        torch.cuda.synchronize(quantized_device)
        assert_bitwise(replayed, fresh, "CUDA graph replay after a scale update")
        torch.testing.assert_close(replayed["out"], (eager["out"].float() * (0.25 * 2.0 / (0.75 * 0.5))).to(torch.bfloat16), rtol=0.008, atol=0)
    finally:
        original_error = sys.exc_info()
        try:
            try:
                torch.cuda.synchronize(quantized_device)
                stream.synchronize()
            finally:
                cuda_graph.reset()
        except Exception:
            if original_error[0] is None:
                raise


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
    cc = torch.cuda.get_device_capability(quantized_device)
    if fmt == "nvfp4" and cc == (12, 0):
        reason = "SM120 warm stress unverified: the production one-CTA/SM grid cannot exceed two blocks/SM and this case has no independent reference"
        if os.environ.get("SM120_BIT_EXACTNESS_STRICT") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    from cudnn.gemm.batch_invariant._quantized.config import schedule_for
    from cudnn.gemm.batch_invariant._sm90.schedule import sm90_schedule
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    m, n, k = 1024, 4096, 8192
    case = make_case(fmt, quantized_device, m=m, n=n, k=k, batch=1, exact=True)
    x, w = case.decoded()
    expected = x @ w.transpose(-1, -2)
    if case.alpha is not None:
        expected *= case.alpha
    independent_reference = {"out": expected.to(torch.bfloat16)}
    run = build_quantized(case, torch.bfloat16)
    outputs = run()
    props = torch.cuda.get_device_properties(quantized_device)
    if cc == (9, 0):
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
    # A-only capacity makes this a conservative lower bound on ring refills, not an exact count.
    bytes_per_k = rows_per_block * case.x.element_size() * case.x.size(-1) // k
    resident_k = props.shared_memory_per_block_optin // bytes_per_k
    assert_warm_stress(
        StressCase(
            f"batch_invariant_{fmt}_pipeline",
            run,
            outputs,
            thread_blocks=thread_blocks,
            refills_per_launch=(k - 1) // resident_k,
            reference=independent_reference,
        ),
        validation=stress_validation(quantized_device, cluster=cluster_size),
    )


TMEM_WAIT_PROBE = """
import sys
from pathlib import Path

source_root = Path(sys.argv[2]).resolve()
test_root = Path(sys.argv[3]).resolve()
module_root = Path(sys.argv[4]).resolve()
package_root = module_root.parent

sys.meta_path[:] = [finder for finder in sys.meta_path if "editable" not in str(finder).lower()]
sys.path[:0] = [str(package_root), str(test_root), str(source_root), str(module_root)]

import torch
import cudnn

assert Path(cudnn.__file__).resolve().parent.parent == source_root

from batch_invariant import quantized_matmul

assert quantized_matmul.__name__ == "batch_invariant.quantized_matmul", quantized_matmul.__name__
assert quantized_matmul.cudnn is cudnn
assert Path(quantized_matmul.__file__).resolve() == (module_root / "quantized_matmul.py").resolve()

build_quantized = quantized_matmul.build_quantized
make_case = quantized_matmul.make_case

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

    import cudnn
    from cudnn.gemm.batch_invariant._quantized.operands import BAR_TMEM_ALLOC

    source_root = Path(cudnn.__file__).resolve().parent.parent
    test_root = Path(__file__).resolve().parents[2]
    module_root = Path(__file__).resolve().parent
    env = dict(
        os.environ,
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
    )
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", TMEM_WAIT_PROBE, fmt, str(source_root), str(test_root), str(module_root)],
        cwd=tmp_path,
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    ptx = "".join(path.read_text() for path in tmp_path.rglob("*.ptx"))
    forms = re.findall(rf"^\s*(?:@!?%\w+\s+)?(bar\.sync|barrier\.sync(?:\.aligned)?)\s+{BAR_TMEM_ALLOC}\s*,", ptx, re.M)
    assert forms and set(forms) == {"barrier.sync"}, forms


@pytest.mark.parametrize("fmt", ["nvfp4"])
@pytest.mark.parametrize(
    "n,k",
    [(128, 8192), (128, 4096), (4096, 1024), (128, 96)],
    ids=["split-router", "split", "dense", "partial-k-tail"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("with_alpha", [True, False])
def test_nvfp4_rows_across_batch_sizes_and_shapes(quantized_device, fmt, n, k, dtype, with_alpha):
    case = make_case(fmt, quantized_device, m=300, n=n, k=k, batch=1)
    if not with_alpha:
        case.alpha = None
    full = build_quantized(case, dtype)()["out"]
    for indices in ([299], [5, 0, 5], list(range(17, 81)), list(range(300))[::-1]):
        actual = build_quantized(case.select_rows(indices), dtype)()
        assert_bitwise(actual, {"out": full[..., indices, :]}, f"{len(indices)} rows of the 300-row launch")
    x, w = case.decoded()
    ref = x @ w.transpose(-2, -1)
    if case.alpha is not None:
        ref = ref * case.alpha.to(torch.float64)
    rel_l2 = ((full.to(torch.float64) - ref).norm() / ref.norm()).item()
    assert rel_l2 <= 0.02, f"FP64 rel_l2 {rel_l2} for n={n} k={k} dtype={dtype} with_alpha={with_alpha}"


def _build_quantized_lda(case, dtype, a_strided, lda):
    import cudnn

    _, b, sa, sb = case.inputs()
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    bindings = {}

    def bind(desc, value):
        bindings[desc] = value
        return desc

    def bind_like(value):
        return bind(graph.tensor_like(value), value)

    def matrix_desc(rows, cols, transpose, **kwargs):
        dims, strides = ((cols, rows), (1, cols)) if transpose else ((rows, cols), (cols, 1))
        return graph.tensor(dim=dims, stride=strides, **kwargs)

    a_desc = bind(
        graph.tensor(dim=(a_strided.size(-2), case.k), stride=(lda, 1), data_type=cudnn.data_type.FP4_E2M1),
        a_strided,
    )
    b_desc = bind(matrix_desc(b.size(-1), case.k, True, data_type=cudnn.data_type.FP4_E2M1), b)

    def scaled(desc, scale, rows, transpose):
        r = (rows + 127) // 128 * 128
        blocks_k = (case.k // case.block + 3) // 4 * 4
        sdesc = bind(
            matrix_desc(
                r,
                blocks_k,
                transpose,
                data_type=cudnn.data_type.FP8_E4M3,
                reordering_type=cudnn.tensor_reordering.F8_128x4,
            ),
            scale,
        )
        blocks = [case.block, 1] if transpose else [1, case.block]
        return graph.block_scale_dequantize(input=desc, descale=sdesc, block_size=blocks)

    y = graph.matmul(
        A=scaled(a_desc, sa, a_strided.size(-2), False),
        B=scaled(b_desc, sb, b.size(-1), True),
    )
    if case.alpha is not None:
        y = graph.mul(a=y, b=bind_like(case.alpha))
    out = torch.empty((a_strided.size(-2), b.size(-1)), device=a_strided.device, dtype=dtype)
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF)
    bindings[y] = out
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    assert graph.selected_engine.name == "batch_invariant_gemm"
    work = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=a_strided.device)

    def run():
        graph.execute(bindings, work)
        return {"out": out}

    return run


@pytest.mark.parametrize("fmt", ["nvfp4"])
@pytest.mark.parametrize("n,k", [(128, 8192), (512, 1024)], ids=["split-router", "unsplit"])
def test_nvfp4_strided_lda_matches_compact(quantized_device, fmt, n, k):
    case = make_case(fmt, quantized_device, m=64, n=n, k=k, batch=1)
    compact = build_quantized(case, torch.bfloat16)()["out"].clone()
    a, _, _, _ = case.inputs()
    lda = k + 64
    storage = torch.full((a.size(-2), lda // 2), 0xFF, device=quantized_device, dtype=torch.uint8)
    storage[:, : a.size(-1)] = a
    a_strided = storage[:, : a.size(-1)]
    padded = _build_quantized_lda(case, torch.bfloat16, a_strided, lda)()["out"]
    assert_bitwise({"out": padded}, {"out": compact}, f"strided lda={lda} vs compact lda={k}")


@pytest.mark.parametrize("fmt", ["nvfp4"])
@pytest.mark.parametrize("n,k", [(128, 8192), (512, 1024)], ids=["split", "unsplit"])
def test_nvfp4_cuda_graph_alpha_update_no_sync_no_alloc(quantized_device, fmt, n, k):
    case = make_case(fmt, quantized_device, m=33, n=n, k=k, batch=1)
    run = build_quantized(case, torch.bfloat16)
    initial = run()
    torch.cuda.synchronize(quantized_device)
    eager = {"out": initial["out"].clone()}
    stream = torch.cuda.Stream(quantized_device)
    stream.wait_stream(torch.cuda.current_stream(quantized_device))
    cuda_graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            run()
            torch.cuda.synchronize(quantized_device)
            with torch.cuda.graph(cuda_graph, stream=stream):
                previous_sync_debug_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    captured = run()
                finally:
                    torch.cuda.set_sync_debug_mode(previous_sync_debug_mode)
        torch.cuda.current_stream(quantized_device).wait_stream(stream)
        torch.cuda.synchronize(quantized_device)
        cuda_graph.replay()
        torch.cuda.synchronize(quantized_device)
        assert_bitwise(captured, eager, "CUDA graph replay")
        case.alpha.fill_(0.25)
        torch.cuda.synchronize(quantized_device)
        stream.wait_stream(torch.cuda.current_stream(quantized_device))
        cuda_graph.replay()
        torch.cuda.current_stream(quantized_device).wait_stream(stream)
        torch.cuda.synchronize(quantized_device)
        replayed = {"out": captured["out"].clone()}
        fresh = run()
        torch.cuda.synchronize(quantized_device)
        assert_bitwise(replayed, fresh, "CUDA graph replay after an alpha update")
        x, w = case.decoded()
        reference = (x @ w.transpose(-1, -2)) * 0.25
        torch.testing.assert_close(replayed["out"], reference.to(torch.bfloat16), rtol=0.02, atol=0.002)
        run()
        torch.cuda.synchronize(quantized_device)
        allocated_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        previous_sync_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for _ in range(3):
                run()
        finally:
            torch.cuda.set_sync_debug_mode(previous_sync_debug_mode)
        torch.cuda.synchronize(quantized_device)
        allocated_after = torch.cuda.memory_stats()["allocation.all.allocated"]
        assert allocated_after == allocated_before, f"warm executes allocated {allocated_after - allocated_before} bytes"
    finally:
        original_error = sys.exc_info()
        try:
            try:
                torch.cuda.synchronize(quantized_device)
                stream.synchronize()
            finally:
                cuda_graph.reset()
        except Exception:
            if original_error[0] is None:
                raise


@pytest.mark.parametrize("fmt", ["nvfp4"])
def test_nvfp4_disable_pdl_matches_default_bits(quantized_device, fmt, monkeypatch):
    if torch.cuda.get_device_capability(quantized_device) != (12, 0):
        if os.environ.get("SM120_BIT_EXACTNESS_STRICT") == "1":
            pytest.fail("strict SM120 validation requires cc (12, 0)")
        pytest.skip("SM120 PDL parity requires cc (12, 0)")
    from cudnn.frost import pdl

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_PDL", raising=False)
    case = make_case(fmt, quantized_device, m=64, n=128, k=4096, batch=1)
    default_run = build_quantized(case, torch.bfloat16)
    default_initial = default_run()
    torch.cuda.synchronize(quantized_device)
    default_out = default_initial["out"].clone()
    monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_PDL", "1")
    monkeypatch.setattr(pdl, "_SEEN", set())
    disabled = build_quantized(case, torch.bfloat16)()
    assert_bitwise(disabled, {"out": default_out}, "PDL disabled vs default")
