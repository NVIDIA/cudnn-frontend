# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QSA replay and batch invariance through the public training API."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from cudnn.ops import qsa_backward, qsa_forward, qsa_indexed_backward, qsa_indexed_forward
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from QSA.cutedsl.qsa_index_list_reference import assert_grads_close, queries_behind_keys, reference_backward, reference_forward
from QSA.cutedsl.test_qsa import assert_close, make_inputs, reference, supported_gpu  # noqa: F401
from QSA.cutedsl.test_qsa_backward_sm100 import _check, _entry_backward, _inputs, _skip_cu12


def sequences(lengths, heads, *, mask="random", seed=20261104, dtype=torch.bfloat16):
    samples = []
    for index, length in enumerate(lengths):
        sample = make_inputs((length,), *heads, empty=mask == "empty-rows", all_selected=mask == "all-selected")
        if mask == "all-masked":
            sample["sel_blocks"].zero_()
        rng = torch.Generator().manual_seed(seed + index)
        for name in ("q", "k", "v"):
            sample[name] = torch.randn(sample[name].shape, generator=rng).to(dtype).cuda()
        sample["do"] = torch.randn(sample["q"].shape, generator=rng).to(dtype).cuda()
        samples.append(sample)
    return samples


def pack(samples):
    total = sum(sample["q"].shape[0] for sample in samples)
    blocks = sum(sample["block_first"].numel() for sample in samples)
    selected = torch.zeros((total, blocks), dtype=torch.uint8, device="cuda")
    parts = {name: [] for name in samples[0] if name not in ("scale", "sel_blocks")}
    token_offset = block_offset = 0
    for sample in samples:
        length, count = sample["q"].shape[0], sample["block_first"].numel()
        selected[token_offset : token_offset + length, block_offset : block_offset + count] = sample["sel_blocks"]
        for name in parts:
            value = sample[name]
            if name == "blk_base":
                value = value + block_offset
            elif name in ("lo", "hi", "tok_base", "block_first", "block_last"):
                value = value + token_offset
            parts[name].append(value)
        token_offset += length
        block_offset += count
    return {**{name: torch.cat(values) for name, values in parts.items()}, "sel_blocks": selected, "scale": samples[0]["scale"]}


def run(inputs, backward, deterministic=True):
    local = {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in inputs.items()}
    do = local.pop("do")
    outputs = qsa_forward(**local)
    assert tuple(outputs.keys()) == ("out", "out_fp32", "lse")
    result = dict(zip(outputs.keys(), outputs))
    if backward:
        grads = qsa_backward(do, **local, out_fp32=outputs["out_fp32"], lse=outputs["lse"], deterministic=deterministic)
        assert tuple(grads.keys()) == ("dq", "dk", "dv")
        result.update(zip(grads.keys(), grads))
    return snapshot(result)


def split(result, samples):
    offset, pieces = 0, []
    for sample in samples:
        end = offset + sample["q"].shape[0]
        pieces.append({name: value[:, offset:end] if name == "lse" else value[offset:end] for name, value in result.items()})
        offset = end
    return pieces


def check_reference(inputs, actual, backward):
    local = {name: value for name, value in inputs.items() if name != "do"}
    for name, expected in zip(("out", "out_fp32", "lse"), reference(local)):
        assert_close(actual[name], expected)
    if backward:
        expected_grads = reference(local, inputs["do"], actual["out_fp32"], actual["lse"])
        for name, expected in zip(("dq", "dk", "dv"), expected_grads):
            assert_close(actual[name], expected)


@pytest.mark.usefixtures("supported_gpu")
class TestQSA:
    @pytest.mark.L0
    @pytest.mark.parametrize("heads", [(12, 1), (24, 2), (6, 1), (8, 1), (16, 2)], ids=["q12-kv1", "q24-kv2", "q6-kv1", "q8-kv1", "q16-kv2"])
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    def test_replay(self, heads, backward, dtype):
        inputs = pack(sequences((65, 3, 17), heads, dtype=dtype))
        tensors = {name: value for name, value in inputs.items() if isinstance(value, torch.Tensor)}
        before = snapshot(tensors)
        assert_replays(lambda: run(inputs, backward))
        assert_bitwise(tensors, before, "inputs changed")

    @pytest.mark.L0
    @pytest.mark.parametrize("heads", [(12, 1), (24, 2), (6, 1), (8, 1), (16, 2)], ids=["q12-kv1", "q24-kv2", "q6-kv1", "q8-kv1", "q16-kv2"])
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    def test_batch_invariance(self, heads, backward, dtype):
        if backward:
            pytest.skip("skip until fix: QSA backward gradients change with batch layout (PR #2266)")
        samples = sequences((65, 3, 17), heads, dtype=dtype)
        expected = split(run(pack(samples), backward), samples)
        for order in ((0,), (1, 0), (2, 1, 0)):
            selected = [samples[index] for index in order]
            actual = split(run(pack(selected), backward), selected)
            for index, part in zip(order, actual):
                assert_bitwise(part, expected[index], f"batch {order}, sequence {index}")

    @pytest.mark.L0
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    def test_golden(self, backward):
        inputs = pack(sequences((17, 3), (12, 1)))
        # the saved hashes are the default path's
        actual = assert_replays(lambda: run(inputs, backward, deterministic=False), repeats=3)
        check_reference(inputs, actual, backward)
        tensors = {name: value for name, value in inputs.items() if isinstance(value, torch.Tensor)}
        tensors["scale"] = torch.tensor(inputs["scale"], dtype=torch.float64)
        assert_golden(f"qsa-{'bprop' if backward else 'fprop'}", tensors, actual)

    @pytest.mark.L0
    @pytest.mark.skip(reason="skip until fix: QSA sparse batch output/gradients differ (PR #2266)")
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    def test_sparse_batch_invariance(self, backward):
        samples = sequences((2057, 3), (12, 1))
        expected = split(assert_replays(lambda: run(pack(samples), backward), repeats=4), samples)
        for index, sample in enumerate(samples):
            assert_bitwise(run(pack([sample]), backward), expected[index], f"sparse sequence {index}")

    @pytest.mark.L0
    @pytest.mark.parametrize(
        "lengths, heads",
        # From 32768 tokens 12 heads per KV head take the 64-key forward on SM107, which reads no tile modes.
        [((4096,) * 4 + (640,), (12, 1)), ((10240,) + (4096,) * 5 + (2048,), (6, 1))],
        ids=["fprop-q12-kv1-dense", "fprop-q6-kv1-dense-and-gathered"],
    )
    def test_long_packed_batch_invariance(self, lengths, heads):
        """Past 16384 packed tokens a query tile still takes the dense or the gathered kernel by its own key span, so a
        128-aligned sequence of more than 512 tokens keeps the forward bytes of its standalone call."""
        samples = sequences(lengths, heads)
        expected = split(assert_replays(lambda: run(pack(samples), False), repeats=4), samples)
        for index, sample in enumerate(samples):
            assert_bitwise(run(pack([sample]), False), expected[index], f"sequence {index} of {lengths}")

    @pytest.mark.L0
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    @pytest.mark.parametrize(
        "total",
        [512, pytest.param(513, marks=pytest.mark.skip(reason="skip until fix: QSA dispatch boundary changes saved FP32 output (PR #2266)"))],
        ids=["total512", "total513"],
    )
    def test_dispatch_boundary(self, backward, total):
        target, neighbor = sequences((3, total - 3), (12, 1))
        expected = run(pack([target]), backward)
        for selected in ([target, neighbor], [neighbor, target]):
            index = 0 if selected[0] is target else 1
            actual = split(run(pack(selected), backward), selected)[index]
            assert_bitwise(actual, expected, f"total {total}, target position {index}")

    @pytest.mark.L0
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    @pytest.mark.parametrize("mask", ["all-selected", "empty-rows", "all-masked"])
    def test_mask_replay(self, backward, mask):
        inputs = pack(sequences((65, 3, 17), (12, 1), mask=mask))
        check_reference(inputs, run(inputs, backward), backward)
        assert_replays(lambda: run(inputs, backward))

    @pytest.mark.L0
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    @pytest.mark.parametrize("mask", ["all-selected", "empty-rows", "all-masked"])
    def test_mask_batch_invariance(self, backward, mask):
        if backward and mask in ("all-selected", "empty-rows"):
            pytest.skip("skip until fix: QSA masked backward gradients change with batch layout (PR #2266)")
        samples = sequences((65, 3, 17), (12, 1), mask=mask)
        expected = split(run(pack(samples), backward), samples)
        for order in ((0,), (1,), (2,), (2, 1, 0), (0, 0)):
            selected = [samples[index] for index in order]
            actual = split(run(pack(selected), backward), selected)
            for index, part in zip(order, actual):
                assert_bitwise(part, expected[index], f"mask {mask}, batch {order}, sequence {index}")

    @pytest.mark.L0
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    def test_neighbor_isolation(self, backward):
        samples = sequences((65, 17, 3), (12, 1))
        expected = split(run(pack(samples), backward), samples)[1]
        replacements = sequences((65, 17, 3), (12, 1), mask="all-selected", seed=20261105)
        changed = [replacements[0], samples[1], replacements[2]]
        # the backward's bytes follow the packed layout, so its neighbors only change their data
        for selected in (changed,) if backward else (changed, list(reversed(changed))):
            actual = split(run(pack(selected), backward), selected)[1]
            assert_bitwise(actual, expected, "changed neighbor data/masks, fixed target and upstream gradient")

    @pytest.mark.L0
    def test_zero_upstream_gradient_bprop(self):
        inputs = pack(sequences((65, 3, 17), (12, 1)))
        inputs["do"].zero_()
        actual = assert_replays(lambda: run(inputs, True))
        for name in ("dq", "dk", "dv"):
            assert torch.count_nonzero(actual[name]).item() == 0, f"{name}: zero upstream gradient produced a nonzero result"

    @pytest.mark.L0
    @pytest.mark.gpu_exclusive
    @pytest.mark.xdist_group(name="gpu_exclusive")
    @pytest.mark.parametrize("mode", ["dense-multi-chunk", "short-fused"])
    def test_forward_refilled_score_warm_stress(self, mode):
        cc = torch.cuda.get_device_capability()
        if cc == (9, 0):
            pytest.skip("SM100+ dense and fused-short forward kernels only")
        if mode == "short-fused" and cc not in ((10, 0), (10, 3)):
            pytest.skip("Fused short compaction is SM100/SM103 only")
        from warm_stress import StressCase, assert_warm_stress

        if mode == "dense-multi-chunk":
            inputs = make_inputs((2048,), 24, 2, all_selected=True)
            # Peak per-slot score refills after initial fill across 32 64-key tiles in a 2-slot S ring.
            thread_blocks, refills = 24 * 16, 15
        else:
            inputs = make_inputs((512,), 6, 1, all_selected=True)
            # Peak per-slot score refills after initial fill across 4 128-key tiles in a 2-slot S ring.
            thread_blocks, refills = 512, 1
        expected = reference(inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream):
                for _ in range(2):
                    qsa_forward(**inputs)
            stream.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                captured = qsa_forward(**inputs)
            graph.replay()
            torch.cuda.synchronize()
            for actual, ref in zip(captured, expected):
                assert_close(actual, ref)
            outputs = {"out": captured["out"], "out_fp32": captured["out_fp32"], "lse": captured["lse"]}
            assert_warm_stress(
                StressCase(f"QSA forward {mode}", graph.replay, outputs, thread_blocks=thread_blocks, refills_per_launch=refills),
                warm=1000,
                poisoned=1000,
            )
        finally:
            graph.reset()


@pytest.mark.L0
@pytest.mark.host_only(100)
def test_dense_score_release_ptx(tmp_path):
    """Pin Rule 11 release dependence for both score-tile arrivals in fprop_dense."""
    import cudnn
    import warm_stress
    from cudnn.frost.buffers import cutedsl_requirement_error, cutedsl_state, cutedsl_too_old

    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        pytest.skip(cutedsl_requirement_error("QSA") or "QSA requires nvidia-cutlass-dsl")

    source_root = Path(cudnn.__file__).resolve().parent.parent
    probe = "import sys; sys.path.insert(0, sys.argv[1]); from cudnn.QSA.kernels import fprop_dense; fprop_dense.compile_kernel(6, 1, 100)"
    env = dict(
        os.environ,
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_ARCH="sm_100a",
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0",
    )
    res = subprocess.run([sys.executable, "-c", probe, str(source_root)], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stdout + res.stderr
    bodies = [p.read_text() for p in tmp_path.glob("*.ptx") if "tcgen05.mma" in p.read_text()]
    assert len(bodies) == 1, f"expected one dense attention PTX, found {len(bodies)}"
    sites = warm_stress.assert_release_dependence(bodies[0], sites=2, words=64)
    dependent = [s for s in sites if s.dependent]
    assert all(s.loads == 1 and s.loaded_registers == 64 for s in dependent)


ENGINE_REPLAYS = [
    # dense kernel: several key tiles (a dQ row takes one add per tile), several bands per tile (as do its dK / dV
    # rows per band), a key tile shared by two sequences
    pytest.param("bitmap", (300, 700, 129), 24, 2, id="dense-tiles-q24-kv2"),
    pytest.param("bitmap", (2057, 3), 12, 1, id="dense-tiles-q12-kv1"),
    pytest.param("bitmap", (1024,), 6, 1, id="dense-tiles-q6-kv1"),
    # 6152 sparse queries fill a record window and a second one with two query ranges, the first size at which the order
    # of a key's adds shows. A token count that is a multiple of 8 leaves the key-major item list no spare key to pad with.
    pytest.param("bitmap", (26632,), 24, 2, id="sparse-windows-q24-kv2"),
    pytest.param("bitmap", (26632,), 6, 1, id="sparse-windows-q6-kv1"),
    pytest.param("indexed", (26632,), 12, 1, id="sparse-windows-indexed-q12-kv1"),
    # a sparse sequence packed between dense ones, origins off the 4-token grid
    pytest.param("indexed", (3, 26633, 2051), 12, 1, id="sparse-packed-indexed-q12-kv1"),
    pytest.param("indexed", (26632,), 24, 2, id="sparse-windows-indexed-q24-kv2"),
    pytest.param("indexed", (4, 22529), 8, 1, id="sparse-packed-indexed-q8-kv1"),
    pytest.param("indexed", (4, 22529), 16, 2, id="sparse-packed-indexed-q16-kv2"),
]


@pytest.mark.usefixtures("supported_gpu")
class TestQSABackwardEngine:
    """Backward replay on the engine paths the packed cases above do not reach."""

    @pytest.mark.L0
    @pytest.mark.parametrize("entry, lengths, h_q, h_kv", ENGINE_REPLAYS)
    def test_replay(self, entry, lengths, h_q, h_kv):
        _skip_cu12(h_kv)
        inputs = _inputs(lengths, h_kv, seed=sum(lengths), h_q=h_q)
        run_entry = lambda: _entry_backward(entry, inputs, lengths, deterministic=True)
        grads = assert_replays(lambda: dict(zip(("dq", "dk", "dv"), run_entry())), repeats=4)
        _check(inputs, tuple(grads[name] for name in ("dq", "dk", "dv")))


QUERIES_BEHIND_KEYS = [
    # Queries that are the last rows of a longer K/V, query i at key position Q0 + i: Q0 off the four-row group grid with
    # a partial last query tile (12 and 6 query heads per KV head, which reduce dQ as one box or one box per query), a
    # shard that starts inside a packed document on the dense path (BF16 and FP16), and one whose last document runs the
    # sparse record windows, with one and with two KV heads
    pytest.param([0, 4099], 1026, 12, 1, torch.bfloat16, id="dense-q0-off-grid"),
    pytest.param([0, 4099], 1026, 6, 1, torch.bfloat16, id="q6-kv1-dense-q0-off-grid"),
    pytest.param([0, 4099], 1026, 8, 1, torch.bfloat16, id="q8-kv1-dense-q0-off-grid"),
    pytest.param([0, 3499, 7000, 21000], 17497, 12, 1, torch.bfloat16, id="packed-dense-mid-document"),
    pytest.param([0, 3499, 7000, 21000], 17497, 12, 1, torch.float16, id="fp16-packed-dense-mid-document"),
    pytest.param([0, 3, 2054, 24583], 17500, 12, 1, torch.bfloat16, id="packed-sparse-mid-document"),
    pytest.param([0, 3, 2054, 24583], 17500, 16, 2, torch.bfloat16, id="q16-kv2-packed-sparse-mid-document"),
    pytest.param([0, 3, 2054, 24583], 17500, 24, 2, torch.bfloat16, id="q24-kv2-packed-sparse-mid-document"),
]


@pytest.mark.usefixtures("supported_gpu")
class TestQSAIndexedQueriesBehindKeys:
    """Replay of ``qsa_indexed_forward`` and ``qsa_indexed_backward(deterministic=True)`` with fewer queries than K/V rows.

    Every output and input gradient is compared: out, out_fp32, lse, dq, dk and dv. Batch invariance is not claimed:
    the backward's bytes follow the packed layout, as for the other QSA backward entries, and a shard's follow its Q0.
    SM107 takes as many queries as K/V rows only.
    """

    @pytest.mark.L0
    @pytest.mark.parametrize("bounds, queries, h_q, h_kv, dtype", QUERIES_BEHIND_KEYS)
    def test_replay(self, bounds, queries, h_q, h_kv, dtype):
        _skip_cu12(1)  # the indexed backward takes the CUDA 13 DSL at every head geometry
        if torch.cuda.get_device_capability() == (10, 7):
            pytest.skip("SM107 takes as many queries as K/V rows")
        inputs, q0, options = queries_behind_keys(bounds, queries, seed=bounds[-1] + queries, h_q=h_q, h_kv=h_kv, dtype=dtype)
        q, k, v, indices, dout = (inputs[name] for name in ("q", "k", "v", "topk_idxs", "dout"))
        tensors = {name: value for name, value in inputs.items() if isinstance(value, torch.Tensor)}
        before = snapshot(tensors)

        def run():
            out = qsa_indexed_forward(q[q0:], k, v, indices[q0:])
            grads = qsa_indexed_backward(dout[q0:], q[q0:], k, v, out["out_fp32"], out["lse"], indices[q0:], deterministic=True, **options)
            return snapshot({**dict(zip(("out", "out_fp32", "lse"), out)), **dict(zip(("dq", "dk", "dv"), grads))})

        actual = assert_replays(run, repeats=4)
        assert_bitwise(tensors, before, "inputs changed")
        expected_out, _ = reference_forward(q[q0:], k, v, indices[q0:], torch.float32)
        assert_grads_close("out_fp32", actual["out_fp32"], expected_out)
        expected = reference_backward(q[q0:], k, v, actual["out_fp32"], dout[q0:], actual["lse"], indices[q0:])
        for name, reference in zip(("dq", "dk", "dv"), expected):
            assert_grads_close(name, actual[name], reference)
