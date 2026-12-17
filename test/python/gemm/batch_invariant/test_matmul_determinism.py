# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, assert_golden, assert_replays

from .matmul import build_matmul, execute_native, native_matmul

pytestmark = pytest.mark.L0


@pytest.mark.parametrize(
    "n,k,biased,out_dtype",
    [(72, 264, False, torch.bfloat16), (128, 8192, True, torch.bfloat16), (72, 264, True, torch.float32), (128, 8192, True, torch.float32)],
    ids=["kfold-tail", "four-chunks-bias", "kfold-tail-bias-fp32", "four-chunks-bias-fp32"],
)
def test_batch_invariant_rows_and_replays(bf16_gemm_device, n, k, biased, out_dtype):
    rng = torch.Generator(device=bf16_gemm_device).manual_seed(981)
    x = torch.randn((135, k), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng)
    b = (torch.randn((n, k), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng) * k**-0.5).T
    bias = torch.randn((1, n), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng) if biased else None
    out = assert_replays(build_matmul(x, b, bias, out_dtype))["out"]
    assert out.dtype == out_dtype
    ref = x.double() @ b.double()
    if biased:
        ref += bias.double()
    tol = 1e-4 if out_dtype == torch.float32 else 0.01
    torch.testing.assert_close(out.double(), ref, atol=tol, rtol=tol)
    if out_dtype == torch.float32:
        # The BF16 output rounds exactly the value the FP32 output stores.
        assert_bitwise(build_matmul(x, b, bias)(), {"out": out.bfloat16()}, "bf16 output is the rounded fp32 output")

    rows = [129, 0, 129, 134, 17]
    assert_bitwise(build_matmul(x[rows], b.contiguous(), bias, out_dtype)(), {"out": out[rows]}, "reorder and duplicate")
    assert_bitwise(build_matmul(x[129:130], b, bias, out_dtype)(), {"out": out[129:130]}, "rollout row")


def test_batch_invariant_decode_rows_match_the_batch(gemm_device):
    """Decode token counts load a short A box (8, 16, 32 rows); their rows equal the full batch's."""
    rng = torch.Generator(device=gemm_device).manual_seed(77)
    x = torch.randn((80, 2048), device=gemm_device, dtype=torch.bfloat16, generator=rng)
    w = torch.randn((8192, 2048), device=gemm_device, dtype=torch.bfloat16, generator=rng) * 2048**-0.5
    out = build_matmul(x, w.T)()["out"]
    torch.testing.assert_close(out.double(), x.double() @ w.double().T, atol=0.01, rtol=0.01)
    for m in (1, 9, 17, 33):
        assert_bitwise(build_matmul(x[80 - m :], w.T)(), {"out": out[80 - m :]}, f"tokens {m}")


@pytest.mark.parametrize("n,k", [(64, 2048), (128, 4096), (256, 7168)], ids=["experts64", "experts128", "experts256"])
def test_batch_invariant_fp32_router_logits(bf16_gemm_device, n, k):
    """Router GEMM: tokens x hidden against an (experts, hidden) weight, FP32 logits.

    The three weights take two, two and four K chunks."""
    rng = torch.Generator(device=bf16_gemm_device).manual_seed(4242)
    x = torch.randn((1000, k), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng)
    w = torch.randn((n, k), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng) * k**-0.5
    logits = assert_replays(build_matmul(x, w.T, out_dtype=torch.float32))["out"]
    ref = x.double() @ w.double().T
    torch.testing.assert_close(logits.double(), ref, atol=1e-4, rtol=1e-4)
    rounded = build_matmul(x, w.T)()["out"]
    assert_bitwise({"out": rounded}, {"out": logits.bfloat16()}, "bf16 output is the rounded fp32 output")
    assert (logits.double() - ref).abs().max() * 16 < (rounded.double() - ref).abs().max()

    for lo, hi in ((0, 1), (1, 8), (8, 41), (41, 1000)):
        assert_bitwise(build_matmul(x[lo:hi], w.T, out_dtype=torch.float32)(), {"out": logits[lo:hi]}, f"tokens {lo}:{hi}")
    rows = [999, 0, 3, 3, 512, 17, 128]
    assert_bitwise(build_matmul(x[rows], w.T, out_dtype=torch.float32)(), {"out": logits[rows]}, "reorder and duplicate")


@pytest.mark.parametrize(
    "n,k,out_dtype",
    [(200, 4096, torch.float32), (1536, 1024, torch.bfloat16)],
    ids=["router-two-chunks-fp32", "dense-bf16"],
)
def test_batch_invariant_batch_edits_and_cuda_graph(bf16_gemm_device, n, k, out_dtype):
    """Batch split, insertion, removal and reorder across batch sizes that take different token tiles and persistent waves;
    partial weight-row tiles; replay of a captured CUDA graph on fresh inputs."""
    rng = torch.Generator(device=bf16_gemm_device).manual_seed(5150)
    x = torch.randn((2100, k), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng)
    extra = torch.randn((9, k), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng)
    w = (torch.randn((n, k), device=bf16_gemm_device, dtype=torch.bfloat16, generator=rng) * k**-0.5).T
    out = assert_replays(build_matmul(x, w, out_dtype=out_dtype))["out"]
    ref = x.double() @ w.double()
    tol = 1e-4 if out_dtype == torch.float32 else 0.01
    torch.testing.assert_close(out.double(), ref, atol=tol, rtol=tol)

    for lo, hi in ((0, 1), (1, 3), (3, 20), (20, 100), (100, 400), (400, 2100)):
        assert_bitwise(build_matmul(x[lo:hi], w, out_dtype=out_dtype)(), {"out": out[lo:hi]}, f"tokens {lo}:{hi}")
    inserted = torch.cat((x[:40], extra, x[40:70]))
    got = build_matmul(inserted, w, out_dtype=out_dtype)()["out"]
    assert_bitwise({"out": torch.cat((got[:40], got[49:]))}, {"out": out[:70]}, "insertion")
    kept = torch.cat((torch.arange(0, 500), torch.arange(900, 2100))).to(bf16_gemm_device)
    assert_bitwise(build_matmul(x[kept], w, out_dtype=out_dtype)(), {"out": out[kept]}, "removal")
    order = torch.randperm(2100, generator=torch.Generator().manual_seed(9)).to(bf16_gemm_device)[:777]
    assert_bitwise(build_matmul(x[order], w, out_dtype=out_dtype)(), {"out": out[order]}, "reorder")

    rows = torch.empty((37, k), device=bf16_gemm_device, dtype=torch.bfloat16)
    run = build_matmul(rows, w, out_dtype=out_dtype)
    captured = torch.empty((37, n), device=bf16_gemm_device, dtype=out_dtype)
    stream = torch.cuda.Stream(bf16_gemm_device)
    with torch.cuda.stream(stream):
        run(captured)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run(captured)
    for lo in (0, 1000, 2063):
        rows.copy_(x[lo : lo + 37])
        graph.replay()
        torch.cuda.synchronize(bf16_gemm_device)
        assert_bitwise({"out": captured}, {"out": out[lo : lo + 37]}, f"graph replay rows {lo}")


@pytest.mark.parametrize(
    "chunks,biased,out_dtype,weight_dtype",
    [
        (2, True, torch.bfloat16, torch.bfloat16),
        (4, False, torch.float32, torch.bfloat16),
        (8, True, torch.float32, torch.bfloat16),
        (4, False, torch.float32, torch.float32),
    ],
    ids=["two-bias-bf16", "four-fp32", "eight-bias-fp32", "four-tf32"],
)
def test_batch_invariant_cluster_fold_matches_workspace_and_cta_fold(gemm_device, monkeypatch, chunks, biased, out_dtype, weight_dtype):
    """The three folds of one chunk count produce the same bytes; partial M and N tiles, a single row; for tf32 (BF16
    activation widened in the kernel) also every k-tile width."""
    from cudnn.gemm.batch_invariant import _schedule
    from cudnn.gemm.batch_invariant._knobs import Knobs

    rng = torch.Generator(device=gemm_device).manual_seed(77)
    m, n, k = 37, 264, 896 * chunks
    x = torch.randn((m, k), device=gemm_device, dtype=torch.bfloat16, generator=rng)
    w = (torch.randn((n, k), device=gemm_device, dtype=torch.bfloat16, generator=rng) * k**-0.5).T
    bias = torch.randn((1, n), device=gemm_device, dtype=torch.bfloat16, generator=rng) if biased else None
    # Pin the chunk count and the placement; the schedule cache would otherwise key both placements alike.
    monkeypatch.setattr(_schedule, "_schedule_for_profile", _schedule._schedule_for_profile.__wrapped__)
    monkeypatch.setattr(_schedule, "chunks_for", lambda N, K, fmt="bf16": chunks)
    monkeypatch.setattr(_schedule, "widen_in_kernel", lambda *shape: True)  # tf32: the converter warps' ring and k-tiles
    w = w.to(weight_dtype)

    def build(rows, **fold):
        knobs = Knobs(mma_tiler_mn=(64, 32), cluster_shape_mn=(1, 1), use_2cta_instrs=False, **fold)
        monkeypatch.setattr(_schedule, "knob_product", lambda **kwargs: (knobs,))
        return build_matmul(x[rows], w, bias, out_dtype)

    expected = assert_replays(build(slice(None)))
    ref = x.double() @ _tf32(w).double() + (bias.double() if biased else 0)
    tol = 1e-4 if out_dtype == torch.float32 else 0.01
    torch.testing.assert_close(expected["out"].double(), ref, atol=tol, rtol=tol)
    assert_bitwise(assert_replays(build(slice(None), cta_chunks=True)), expected, "in-CTA fold vs workspace split")
    assert_bitwise(assert_replays(build(slice(None), cluster_k=chunks)), expected, "in-cluster fold vs workspace split")
    assert_bitwise(build(slice(29, 30), cluster_k=chunks)(), {"out": expected["out"][29:30]}, "in-cluster fold, one row")
    if weight_dtype == torch.float32:
        # the wider k-tiles: the same fold, and the one-row operand on the box-row A ring
        for k_block in (64, 128):
            assert_bitwise(assert_replays(build(slice(None), k_block=k_block)), expected, f"k-tile {k_block} vs 32")
            assert_bitwise(build(slice(29, 30), cluster_k=chunks, k_block=k_block)(), {"out": expected["out"][29:30]}, f"k-tile {k_block}, one row")


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize(
    "weight_dtype,widen,mnk",
    [
        (torch.bfloat16, None, (2048, 2048, 2048)),
        (torch.float32, "kernel", (2048, 2048, 2048)),
        (torch.float32, "tmem", (2048, 2048, 2048)),
        (torch.float32, "tmem", (4096, 64, 4096)),
    ],
    ids=["bf16", "tf32", "tf32-tmem", "tf32-tmem-pair"],
)
def test_batch_invariant_matmul_pipeline_refill(gemm_device, monkeypatch, weight_dtype, widen, mnk):
    """tf32: the converter warps read each landed BF16 stage before the TMA refills it (widened into shared memory, or into
    tensor memory one stage per pass or, on a 64-wide tile, two)."""
    from cudnn.gemm.batch_invariant import _schedule
    from cudnn.gemm.batch_invariant._quantized.widen import TMEM_WIDEN_PAIR_MAX_TN
    from cudnn.gemm.batch_invariant._schedule import select_schedule
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    m, n, k = mnk
    widened = weight_dtype == torch.float32
    if widened:
        monkeypatch.setattr(_schedule, "_schedule_for_profile", _schedule._schedule_for_profile.__wrapped__)
        monkeypatch.setattr(_schedule, "_place_widen", lambda *shape: widen)
    schedule = select_schedule(m, n, k, "k" if widened else "n", gemm_device.index, in_fmt="tf32" if widened else "bf16", widen_a=widened)
    pair = widen == "tmem" and n <= TMEM_WIDEN_PAIR_MAX_TN
    if pair:
        assert schedule.widen == "tmem" and schedule.knobs.tile_n <= TMEM_WIDEN_PAIR_MAX_TN, schedule
    rng = torch.Generator().manual_seed(83)
    a = torch.randint(-4, 5, (m, k), generator=rng).to(device=gemm_device, dtype=torch.bfloat16)
    # tf32 takes a K-major (N, K) weight
    b = torch.randint(-4, 5, (n, k), generator=rng).to(device=gemm_device, dtype=weight_dtype).T if widened else None
    if not widened:
        b = torch.randint(-4, 5, (k, n), generator=rng).to(device=gemm_device, dtype=torch.bfloat16)
    out_dtype = torch.float32 if widened else torch.bfloat16
    run = build_matmul(a, b, out_dtype=out_dtype)
    out = torch.empty((m, n), dtype=out_dtype, device=gemm_device)
    expected = (a.double() @ b.double()).to(out_dtype)
    cluster_size = schedule.knobs.cluster_m * schedule.knobs.cluster_n
    # Even if A alone occupied all opt-in shared memory, the pipeline would wrap (the smem-widened A stage holds 4-byte
    # elements; the tensor-memory widen keeps only the 2-byte landing stage in shared memory).
    a_bytes = 4 if widen == "kernel" else 2
    resident_k = torch.cuda.get_device_properties(gemm_device).shared_memory_per_block_optin // (a_bytes * schedule.knobs.cta_tile_mn[0])
    assert_warm_stress(
        StressCase(
            f"batch_invariant_{'tf32' if widened else 'bf16'}{'_tmem' if widen == 'tmem' else ''}{'_pair' if pair else ''}_pipeline",
            lambda: run(out),
            {"out": out},
            thread_blocks=schedule.resident_clusters * cluster_size,
            refills_per_launch=(k // schedule.chunks - 1) // resident_k,
            reference={"out": expected},
        ),
        validation=stress_validation(gemm_device, cluster=cluster_size),
    )


def test_batch_invariant_forward_with_native_cudnn_linear_backward(gemm_device):
    rng = torch.Generator(device=gemm_device).manual_seed(101)
    x = torch.randn((136, 256), device=gemm_device, dtype=torch.bfloat16, generator=rng) * 0.125
    weight = torch.randn((64, 256), device=gemm_device, dtype=torch.bfloat16, generator=rng) * 0.125
    bias = torch.randn((1, 64), device=gemm_device, dtype=torch.bfloat16, generator=rng) * 0.125
    y = build_matmul(x, weight.T, bias)()["out"]
    dy = y * 0.5  # gradient of sum(y ** 2) / 4
    dy3 = dy.unsqueeze(0)
    dx = native_matmul(dy3, weight.unsqueeze(0))
    dw = native_matmul(dy3.transpose(-1, -2), x.unsqueeze(0))
    torch.testing.assert_close(dx[0].double(), dy.double() @ weight.double(), atol=0.008, rtol=0.008)
    torch.testing.assert_close(dw[0].double(), dy.double().T @ x.double(), atol=0.008, rtol=0.008)

    g = cudnn.pygraph(compute_data_type=cudnn.data_type.FLOAT)
    d = g.tensor_like(dy3)
    db = g.reduction(d, mode=cudnn.reduction_mode.ADD, out_dims=[1, 1, dy.shape[-1]])
    db.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    result = torch.empty((1, 1, dy.shape[-1]), dtype=torch.float32, device=gemm_device)
    execute_native(g, {d: dy3, db: result}, gemm_device)
    torch.testing.assert_close(result.flatten().double(), dy.double().sum(0))


@pytest.mark.parametrize("n,k", [(64, 120), (16, 1024)], ids=["kfold", "kchunk"])
def test_batch_invariant_forward_golden(bf16_gemm_device, n, k):
    # Exact dyadic values make the reference independent of the reference GEMM's reduction order.
    rng = torch.Generator().manual_seed(43)
    a, b, bias = [(torch.randint(-8, 9, shape, generator=rng).to(device=bf16_gemm_device, dtype=torch.bfloat16) / 8) for shape in ((5, k), (k, n), (1, n))]
    output = assert_replays(build_matmul(a, b, bias), repeats=2)
    expected = (a.double() @ b.double() + bias.double()).bfloat16()
    assert_bitwise(output, {"out": expected})
    exact = (a.double() @ b.double() + bias.double()).float()
    assert_bitwise(assert_replays(build_matmul(a, b, bias, torch.float32), repeats=2), {"out": exact}, "fp32 output")
    assert_golden(f"batch_invariant_bf16_matmul_n{n}_k{k}_bias", {"a": a, "b": b, "bias": bias}, output, baseline_dir=Path(__file__).with_name("goldens"))


def _tf32(t):
    """The value the MMA reads: binary32 rounded to TF32 (10 mantissa bits), to nearest, ties to even."""
    i = t.float().view(torch.int32).long()
    return ((i + 0xFFF + ((i >> 13) & 1)) & ~0x1FFF).to(torch.int32).view(torch.float32)


@pytest.mark.parametrize(
    "n,k,a_dtype",
    [(72, 264, torch.bfloat16), (64, 8192, torch.bfloat16), (520, 8704, torch.bfloat16), (4096, 1024, torch.float32)],
    ids=["kfold-tail-bf16x", "router-chunks-bf16x", "router-16-chunks-tail-bf16x", "lm-head-fp32x"],
)
def test_batch_invariant_tf32_rows_and_replays(gemm_device, n, k, a_dtype):
    """FP32 weight read as TF32 against a BF16 or FP32 activation, FP32 output: rows of any batch are the batch's rows."""
    rng = torch.Generator(device=gemm_device).manual_seed(3217)
    x = torch.randn((135, k), device=gemm_device, dtype=torch.float32, generator=rng).to(a_dtype)
    w = torch.randn((n, k), device=gemm_device, dtype=torch.float32, generator=rng) * k**-0.5
    b = w.T
    out = assert_replays(build_matmul(x, b, out_dtype=torch.float32))["out"]
    torch.testing.assert_close(out.double(), _tf32(x).double() @ _tf32(b).double(), atol=1e-4, rtol=1e-4)
    assert_bitwise(build_matmul(x, b)(), {"out": out.bfloat16()}, "bf16 output is the rounded fp32 output")
    if a_dtype == torch.bfloat16:
        assert_bitwise(build_matmul(x.float(), b, out_dtype=torch.float32)(), {"out": out}, "the bf16 activation widens exactly")
    for lo, hi in ((0, 1), (1, 10), (10, 43), (43, 135)):
        assert_bitwise(build_matmul(x[lo:hi], b, out_dtype=torch.float32)(), {"out": out[lo:hi]}, f"tokens {lo}:{hi}")
    rows = [129, 0, 129, 134, 17]
    assert_bitwise(build_matmul(x[rows], b, out_dtype=torch.float32)(), {"out": out[rows]}, "reorder and duplicate")


@pytest.mark.parametrize("edge", ["decode", "tmem"])
def test_batch_invariant_tf32_rows_across_the_widen_choice(gemm_device, edge):
    """The BF16 activation is widened in shared memory, in tensor memory or by a separate pass, chosen by M and K; the token
    counts on each side of a choice give the same row bytes as the full batch."""
    from cudnn.gemm.batch_invariant import _schedule as S
    from cudnn.gemm.batch_invariant._schedule import select_schedule

    n, k = 2048, 2048
    tmem_m = max(S.TF32_WIDEN_TMEM_MIN_M, -(-S.TF32_WIDEN_TMEM_WIDE_MIN_MK // k))  # n >= TF32_WIDEN_TMEM_WIDE_N
    first = S.TF32_WIDEN_KERNEL_DECODE_M if edge == "decode" else tmem_m - 1
    ms = (first, first + 1)
    placed = [select_schedule(m, n, k, "k", gemm_device.index, in_fmt="tf32", widen_a=True).widen for m in ms]
    assert placed[0] != placed[1], f"token counts {ms} must straddle a widen choice, got {placed}"
    rng = torch.Generator(device=gemm_device).manual_seed(5150)
    x = torch.randn((1100, k), device=gemm_device, dtype=torch.bfloat16, generator=rng)
    b = (torch.randn((n, k), device=gemm_device, dtype=torch.float32, generator=rng) * k**-0.5).T
    out = assert_replays(build_matmul(x, b, out_dtype=torch.float32))["out"]
    torch.testing.assert_close(out.double(), x.double() @ _tf32(b).double(), atol=1e-4, rtol=1e-4)
    for m in ms:
        assert_bitwise(build_matmul(x[:m], b, out_dtype=torch.float32)(), {"out": out[:m]}, f"first {m} tokens")
        assert_bitwise(build_matmul(x[1100 - m :], b, out_dtype=torch.float32)(), {"out": out[1100 - m :]}, f"last {m} tokens")


@pytest.mark.parametrize("n,k", [(512, 2048), (2048, 1024)], ids=["two-chunks", "one-chunk"])
def test_batch_invariant_tf32_every_widen_gives_the_batch_rows(gemm_device, n, k):
    """A_WIDEN is a performance knob: each place to widen a BF16 activation (cast pass, shared memory, tensor memory) gives
    the default plan's row bytes, and those are the FP32 activation's, for ragged token counts and partial tiles."""
    rng = torch.Generator(device=gemm_device).manual_seed(6262)
    x = torch.randn((1100, k), device=gemm_device, dtype=torch.bfloat16, generator=rng)
    b = (torch.randn((n, k), device=gemm_device, dtype=torch.float32, generator=rng) * k**-0.5).T
    out = assert_replays(build_matmul(x, b, out_dtype=torch.float32))["out"]
    torch.testing.assert_close(out.double(), x.double() @ _tf32(b).double(), atol=1e-4, rtol=1e-4)
    assert_bitwise(build_matmul(x.float(), b, out_dtype=torch.float32)(), {"out": out}, "the FP32 activation")
    for widen in (0, 1, 2):
        knobs = {cudnn.knob_type.A_WIDEN: widen}
        assert_bitwise(assert_replays(build_matmul(x, b, out_dtype=torch.float32, knobs=knobs)), {"out": out}, f"A_WIDEN={widen}")
        for lo, hi in ((0, 1), (37, 300), (513, 1100)):
            run = build_matmul(x[lo:hi], b, out_dtype=torch.float32, knobs=knobs)
            assert_bitwise(run(), {"out": out[lo:hi]}, f"A_WIDEN={widen}, tokens {lo}:{hi}")


def test_batch_invariant_a_widen_declines_without_a_widened_activation(gemm_device):
    """A_WIDEN applies to a BF16 activation of an FP32 weight; elsewhere the pinned record is declined, never rewritten."""
    x = torch.randn((64, 1024), device=gemm_device, dtype=torch.bfloat16)
    for b in (torch.randn((1024, 256), device=gemm_device, dtype=torch.bfloat16), torch.randn((256, 1024), device=gemm_device).T):
        a = x if b.dtype == torch.bfloat16 else x.float()
        with pytest.raises((cudnn.cudnnGraphNotSupportedError, NotImplementedError), match="A_WIDEN"):
            build_matmul(a, b, out_dtype=torch.float32, knobs={cudnn.knob_type.A_WIDEN: 2})


def _router_profile(device):
    from cudnn.gemm.batch_invariant._schedule import _hardware

    part, _, _, capacity = _hardware(device.index)
    if part.family != "sm_103" or capacity[1] < 128:
        pytest.skip("the two TF32 decode placements require SM103 with at least 128 single-block clusters")


@pytest.mark.parametrize("k,chunks", [(4352, 8), (4608, 8), (8704, 16), (9216, 16)])
def test_batch_invariant_tf32_router_decode(gemm_device, k, chunks):
    """Compare a padded BF16 input against the same rows cast explicitly. Include both sides of each placement change."""
    from cudnn.gemm.batch_invariant._schedule import select_schedule

    _router_profile(gemm_device)
    rng = torch.Generator(device=gemm_device).manual_seed(5301)
    x = torch.randn((513, k + 8), device=gemm_device, dtype=torch.bfloat16, generator=rng)
    x[:, k:] = torch.nan
    x = x[:, :k]
    w = torch.randn((512, k), device=gemm_device, dtype=torch.float32, generator=rng) * k**-0.5
    # Ordered FP32 summation gives 1, while a tree of adjacent pairs gives 0.
    cols = torch.arange(4, device=gemm_device) * (k // chunks)
    x[:, cols] = 1
    w[0].zero_()
    w[0, cols] = torch.tensor([2**27, 1, -(2**27), 1], dtype=w.dtype, device=gemm_device)
    expected = build_matmul(x.float(), w.T, out_dtype=torch.float32)()["out"]
    assert torch.all(expected[:, 0] == 1)
    edge = 128 // chunks
    for m in (1, edge, edge + 1, 128, 256, 384, 512, 513):
        cfg = select_schedule(m, 512, k, "k", gemm_device.index, in_fmt="tf32", widen_a=True)
        assert cfg.chunks == chunks
        # past 512 tokens the prefill placement (``_place_widen``) takes over, also widening in tensor memory
        assert cfg.widen == ("resident" if m <= edge else "tmem")
        if cfg.widen == "resident":
            assert cfg.total_clusters == cfg.resident_clusters == 128
        got = build_matmul(x[-m:], w.T, out_dtype=torch.float32)
        assert_bitwise(assert_replays(got), {"out": expected[-m:]}, f"{cfg.widen}, last {m} tokens")


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("m", [128, 512])
def test_batch_invariant_tf32_router_refill(gemm_device, m):
    """The A producer refills each shared stage while the converters are writing another stage to TMEM."""
    from cudnn.gemm.batch_invariant._schedule import select_schedule
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    _router_profile(gemm_device)
    n, k = 512, 8704
    cfg = select_schedule(m, n, k, "k", gemm_device.index, in_fmt="tf32", widen_a=True)
    assert cfg.widen == "tmem"
    rng = torch.Generator().manual_seed(851)
    a = torch.randint(-4, 5, (m, k), generator=rng).to(device=gemm_device, dtype=torch.bfloat16)
    b = torch.randint(-4, 5, (n, k), generator=rng).to(device=gemm_device, dtype=torch.float32).T
    run = build_matmul(a, b, out_dtype=torch.float32)
    out = torch.empty((m, n), dtype=torch.float32, device=gemm_device)
    # A and B have equally deep rings. Bound their combined capacity without counting the epilogue or barriers.
    stage_row_bytes = 2 * cfg.knobs.tile_m + 4 * cfg.knobs.tile_n
    max_k = torch.cuda.get_device_properties(gemm_device).shared_memory_per_block_optin // stage_row_bytes
    assert_warm_stress(
        StressCase(
            "batch_invariant_tf32_router_tmem",
            lambda: run(out),
            {"out": out},
            thread_blocks=cfg.resident_clusters,
            refills_per_launch=(k // cfg.chunks - 1) // max_k,
            reference={"out": (a.double() @ b.double()).float()},
        ),
        validation=stress_validation(gemm_device, cluster=1),
    )


def test_batch_invariant_tf32_rounds_weight_to_nearest(gemm_device):
    """The MMA rounds the weight to TF32, to nearest: dyadic values exact in TF32, plus 3/4 of a TF32 ulp, read one ulp up."""
    rng = torch.Generator().manual_seed(11)
    a = (torch.randint(-8, 9, (5, 256), generator=rng) / 8).to(device=gemm_device, dtype=torch.bfloat16)
    w = (torch.randint(-8, 9, (64, 256), generator=rng) / 8).to(device=gemm_device, dtype=torch.float32).T
    dirty = w + w.abs() * 0.75 * 2.0**-10
    assert not torch.equal(_tf32(dirty), w)
    exact = (a.double() @ _tf32(dirty).double()).float()
    assert_bitwise(assert_replays(build_matmul(a, dirty, out_dtype=torch.float32), repeats=2), {"out": exact})


def test_batch_invariant_tf32_declines_n_major_weight(gemm_device):
    x = torch.randn((4, 256), device=gemm_device, dtype=torch.bfloat16)
    w = torch.randn((256, 64), device=gemm_device, dtype=torch.float32)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        build_matmul(x, w, out_dtype=torch.float32)


def test_batch_invariant_tf32_cuda_graph(gemm_device):
    x = torch.randn((9, 1024), device=gemm_device, dtype=torch.bfloat16)
    w = torch.randn((2048, 1024), device=gemm_device, dtype=torch.float32) * 1024**-0.5
    run = build_matmul(x, w.T, out_dtype=torch.float32)
    out = torch.empty((9, 2048), device=gemm_device, dtype=torch.float32)
    expected = run()["out"]
    run(out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert_bitwise({"out": out}, {"out": expected}, "graph replay")


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_batch_invariant_note_rejects_fp16_matmul(bf16_gemm_device, out_dtype):
    a = torch.ones((1, 32, 128), device=bf16_gemm_device, dtype=torch.float16)
    b = torch.ones((1, 128, 64), device=bf16_gemm_device, dtype=torch.float16)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        build_matmul(a, b, out_dtype=out_dtype)
