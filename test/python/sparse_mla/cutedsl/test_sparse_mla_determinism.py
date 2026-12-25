# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward-only sparse MLA. The API has no backward or gradient outputs."""

from pathlib import Path

import pytest
import torch

import cudnn
from cudnn.frost import buffers, cutedsl_runtime_available
from determinism_utils import assert_bitwise, assert_golden, assert_replays

from . import _cases

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3), (10, 7)) or not cutedsl_runtime_available(cc):
        pytest.skip("requires SM100/103/107 and a compatible CuTe DSL")
    if error := buffers.cutedsl_compiler_requirement_error(cc):
        pytest.skip(error)
    return torch.device("cuda", torch.cuda.current_device())


def _call(q, kv, ids, lengths, **kwargs):
    return cudnn.ops.sparse_mla_forward(q, kv, ids, lengths, batch_invariant=True, softmax_scale=kwargs.pop("softmax_scale", 0.0625), **kwargs)


def _inputs(device, dtype, dim, heads, rows=257, width=2051):
    gen = torch.Generator().manual_seed(702)

    def data(*shape):
        return (torch.randint(-16, 17, shape, generator=gen).float() / 8).to(device=device, dtype=dtype)

    q = data(rows, heads, dim)
    kv = data(width + 7, dim)
    order = torch.randperm(width + 7, generator=gen, dtype=torch.int32)[:width]
    lengths = torch.arange(rows, dtype=torch.int32) * 8 % (width + 1)
    lengths[:5] = torch.tensor([0, 1, 127, 129, width], dtype=torch.int32)
    # Pitched list with a repeated key, an empty row and a partial final tile.
    ids = torch.full((rows, width + 5), -1, dtype=torch.int32, device=device)[:, :width]
    ids.copy_(order.expand(rows, width))
    ids[4, 1] = ids[4, 0]
    lengths = lengths.to(device)
    ids.masked_fill_(torch.arange(width, device=device)[None, :] >= lengths[:, None], -1)
    return q, kv, ids, lengths


def _reference(inputs, outputs, scale=0.0625, multiplier=1.0):
    q, kv, ids, lengths = inputs
    assert outputs["output"].dtype == BF16 and outputs["lse"].dtype == torch.float32
    empty = lengths == 0
    assert outputs["output"][empty].count_nonzero() == 0
    assert torch.equal(outputs["lse"].isneginf(), empty[:, None].expand_as(outputs["lse"]))
    assert torch.isfinite(outputs["lse"][~empty]).all() and torch.isfinite(outputs["output"]).all()
    cache = kv.double()
    for i in (1, 2, 3, 4, len(q) - 1):
        length = int(lengths[i])
        if not length:
            continue
        keys = cache.index_select(0, ids[i, :length])
        scores = q[i].double() @ keys.T * scale
        expected = scores.softmax(-1) @ keys[:, :512] * multiplier
        error = torch.linalg.vector_norm(outputs["output"][i].double() - expected) / torch.linalg.vector_norm(expected)
        assert error < (0.05 if q.dtype == FP8 else 0.01), (i, error)
        torch.testing.assert_close(outputs["lse"][i].double(), scores.logsumexp(-1), atol=1e-3, rtol=0)


@pytest.mark.parametrize("case", _cases.DIGEST_CASES, ids=[f"fprop-{c[0]}" for c in _cases.DIGEST_CASES])
@pytest.mark.L0
def test_flashinfer_bytes(device, case):
    expected = {k: v for k, v in _cases.DIGESTS.items() if k.startswith(case[0] + ".")}
    assert len(expected) == 13
    actual = _cases.run_digest_cases(case, device)
    assert actual == expected


_shapes = pytest.mark.parametrize(
    "dtype,dim,heads",
    [(BF16, 576, 8), (FP8, 576, 8), (BF16, 512, 16), (FP8, 512, 16)],
    ids=["fprop-bf16-d576-h8", "fprop-fp8-d576-h8", "fprop-bf16-d512-h16", "fprop-fp8-d512-h16"],
)


@_shapes
@pytest.mark.L0
def test_reference_replay_and_placements(device, dtype, dim, heads, monkeypatch):
    inputs = _inputs(device, dtype, dim, heads)
    q, kv, ids, lengths = inputs
    saved = [x.clone() for x in inputs]
    expected = assert_replays(lambda: _call(*inputs))
    _reference(inputs, expected)
    import cutlass.cute as cute

    monkeypatch.setattr(cute, "compile", None)
    for start, end in [(0, 1), (1, 2), (2, 4), (4, 256), (256, 257)]:
        part = slice(start, end)
        width = max(1, int(lengths[part].max()))
        actual = _call(q[part], kv, ids[part, :width], lengths[part])
        assert_bitwise(actual, {k: v[part] for k, v in expected.items()}, "chunk")
    # Reorder, duplicate, insert and remove rows, and move every cache row.
    pos = torch.tensor([256, 4, 0, 2, 1, 4, 147, 3], device=device)
    shifted = torch.cat((kv[:7], kv))
    selection = ids.index_select(0, pos)
    selection = torch.where(selection >= 0, selection + 7, selection)
    actual = _call(q.index_select(0, pos), shifted, selection, lengths.index_select(0, pos))
    assert_bitwise(actual, {k: v.index_select(0, pos) for k, v in expected.items()}, "repacked rows")
    assert_bitwise(_call(q, kv, ids, torch.full_like(lengths, ids.shape[1])), expected, "-1 suffix")
    changed = q.clone()
    changed[4].zero_()
    neighbors = _call(changed, kv, ids, lengths)
    assert not torch.equal(neighbors["output"][4], expected["output"][4])
    for keep in (slice(None, 4), slice(5, None)):
        assert_bitwise({k: v[keep] for k, v in neighbors.items()}, {k: v[keep] for k, v in expected.items()}, "other queries")
    for x, y in zip(inputs, saved, strict=True):
        assert torch.equal(x.contiguous().view(torch.uint8), y.view(torch.uint8))


@pytest.mark.L0
def test_fp8_d512_h128_staged_output_across_waves(device):
    # Each two-CTA cluster reuses its BF16 staging buffer one grid stride later.
    stride = torch.cuda.get_device_properties(device).multi_processor_count // 2
    inputs = _inputs(device, FP8, 512, 128, rows=max(257, 2 * stride + 1), width=257)
    q, kv, ids, lengths = inputs
    row = torch.arange(len(q), device=device)
    key = torch.arange(ids.size(1), device=device)
    live = torch.tensor([1, 127, 128, 129, 257], dtype=torch.int32, device=device)
    # Flip each cluster's empty/nonempty assignment even when the stride is even.
    mask = (row % stride + row // stride) % 2 == 0
    for empty in (mask, ~mask):
        lengths.copy_(torch.where(empty, 0, live[row % len(live)]))
        ids.copy_(torch.where(key < lengths[:, None], (row[:, None] + key) % len(kv), -1))
        batched = assert_replays(lambda: _call(*inputs), repeats=3)
        single = [_call(q[i : i + 1], kv, ids[i : i + 1], lengths[i : i + 1]) for i in range(len(q))]
        assert_bitwise(batched, {k: torch.cat([result[k] for result in single]) for k in batched}, "multi-wave vs single-row")
        _reference(inputs, batched)


@_shapes
@pytest.mark.L0
def test_golden(device, dtype, dim, heads):
    # A missing runtime-specific golden must not skip the placement or FP64 checks.
    inputs = _inputs(device, dtype, dim, heads)
    expected = assert_replays(lambda: _call(*inputs), repeats=2)
    _reference(inputs, expected)
    assert_golden(
        f"sparse_mla_fprop_{'bf16' if dtype==BF16 else 'e4m3'}_d{dim}",
        dict(zip(("query", "cache", "indices", "lengths"), inputs, strict=True)),
        expected,
        baseline_dir=Path(__file__).with_name("goldens"),
    )


@pytest.mark.parametrize("dtype", [BF16, FP8], ids=["fprop-bf16-d576-h8", "fprop-fp8-d576-h8"])
@pytest.mark.L0
def test_capture_rebinds_device_scales_and_lengths(device, dtype):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        inputs = _inputs(device, dtype, 576, 8, rows=9, width=257)
        scales = torch.tensor([0.0625, 1.0], device=device)

        def run(**kwargs):
            return _call(*inputs, softmax_scale=scales[0], output_scale=scales[1:], **kwargs)

        original = run()
        dest = {k: torch.empty_like(v) for k, v in original.items()}
        graph = torch.cuda.CUDAGraph()
        mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            before = torch.cuda.memory_allocated(device)
            result = run(**dest)
            assert torch.cuda.memory_allocated(device) == before
        finally:
            torch.cuda.set_sync_debug_mode(mode)
        assert all(result[k] is v for k, v in dest.items())
        assert_bitwise(dest, original)
        with torch.cuda.graph(graph, stream=stream):
            run(**dest)
        scales.mul_(0.5)
        inputs[3][3] = 63
        inputs[2][3, 63:] = -1
        inputs[0][1].zero_()
        expected = _call(*inputs, softmax_scale=0.03125, output_scale=0.5)
        _reference(inputs, expected, 0.03125, 0.5)
        for value in dest.values():
            value.fill_(float("nan"))
        graph.replay()
        assert_bitwise(dest, expected, "changed inputs")
    torch.cuda.current_stream(device).wait_stream(stream)


@pytest.mark.parametrize("dtype", [BF16, FP8], ids=["fprop-bf16-d576-h8", "fprop-fp8-d576-h8"])
@pytest.mark.L0
def test_warm_stress(device, dtype):
    import warm_stress

    inputs = _inputs(device, dtype, 576, 8, rows=161, width=2048)
    inputs[2].copy_(torch.arange(2048, device=device, dtype=torch.int32))
    inputs[3].fill_(2048)
    dest = dict(_call(*inputs))
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    # CLC issues a cluster per BF16 row. FP8 uses a persistent grid.
    blocks = 2 * len(inputs[0]) if dtype == BF16 else min(2 * len(inputs[0]), 2 * (sm_count // 2))
    case = warm_stress.StressCase(
        name=f"sparse_mla_{dtype}", launch=lambda: _call(*inputs, **dest), outputs=dest, thread_blocks=blocks, refills_per_launch=16 - 7
    )
    warm_stress.assert_warm_stress(case, validation=warm_stress.stress_validation(device, cluster=2))


@pytest.mark.L0
def test_contract(device, monkeypatch):
    q, kv, ids, lengths = _inputs(device, BF16, 512, 16, rows=6, width=129)
    with pytest.raises(ValueError, match="batch_invariant"):
        cudnn.ops.sparse_mla_forward(q, kv, ids, lengths, softmax_scale=1.0)
    with pytest.raises(ValueError, match="query"):
        _call(q.half(), kv, ids, lengths)
    with pytest.raises(ValueError, match="query"):
        _call(torch._neg_view(q), kv, ids, lengths)
    with pytest.raises(ValueError, match="kv_cache"):
        _call(q, kv.half(), ids, lengths)
    with pytest.raises(ValueError, match="indices"):
        _call(q, kv, ids[:, ::2], lengths)
    with pytest.raises(ValueError, match="lengths"):
        _call(q, kv, ids, lengths[:-1])
    with pytest.raises(ValueError, match="overlap"):
        _call(q, kv, ids, lengths, output=q)
    with pytest.raises(ValueError, match="overlap"):
        _call(q, kv, ids, lengths, lse=ids.view(torch.float32)[0, :96].view(6, 16))
    with pytest.raises(ValueError, match="output_scale"):
        _call(q, kv, ids, lengths, output_scale=0)
    with pytest.raises(ValueError, match="softmax_scale"):
        _call(q, kv, ids, lengths, softmax_scale=lengths[:1])
    result = _call(q[:0], kv, ids[:0], lengths[:0])
    assert result[0].shape == (0, 16, 512) and result[1].shape == (0, 16)
    with monkeypatch.context() as patch:
        patch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.7.0")))
        with pytest.raises(RuntimeError, match="4.7.0"):
            _call(q, kv, ids, lengths)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 7))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    with pytest.raises(RuntimeError, match="sm_107a"):
        _call(q, kv, ids, lengths)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (12, 9))
    with pytest.raises(RuntimeError, match="13.4"):
        _call(q, kv, ids, lengths)


@pytest.mark.L1
@pytest.mark.parametrize(
    "dtype,heads,dim",
    # Only the full FP8 D512 tile stages BF16 output through shared memory.
    [(BF16, 1, 576), (BF16, 128, 576), (FP8, 1, 576), (FP8, 128, 576), (FP8, 128, 512)],
    ids=["fprop-bf16-h1", "fprop-bf16-h128", "fprop-fp8-h1", "fprop-fp8-h128", "fprop-fp8-h128-d512"],
)
def test_head_limits_and_mixed_scales(device, dtype, heads, dim):
    inputs = _inputs(device, dtype, dim, heads, rows=6, width=257)
    scale = torch.tensor([0.0625], device=device)
    multiplier = torch.tensor(0.5, device=device)
    expected = _call(*inputs, softmax_scale=scale, output_scale=0.5)
    _reference(inputs, expected, 0.0625, 0.5)
    actual = _call(*inputs, softmax_scale=0.0625, output_scale=multiplier)
    assert_bitwise(actual, expected, "mixed scale operands")
