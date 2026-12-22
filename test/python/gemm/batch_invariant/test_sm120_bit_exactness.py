# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone SM120 NVFP4 bit-exactness and batch-invariance checks."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from . import sm120_bit_exactness_oracle as oracle
from . import sm120_bit_exactness_support as support

pytestmark = pytest.mark.L0
cpu_test = pytest.mark.cpu_only_test
_DIGEST_TAG = "SM120_DIGEST="


@pytest.fixture
def sm120_device():
    strict = os.environ.get("SM120_BIT_EXACTNESS_STRICT") == "1"
    if not torch.cuda.is_available():
        message = "SM120 bit-exactness requires a CUDA device"
        if strict:
            pytest.fail(message)
        pytest.skip(message)
    capability = torch.cuda.get_device_capability()
    if capability != (12, 0):
        message = f"SM120 bit-exactness requires cc (12, 0), got {capability}"
        if strict:
            pytest.fail(message)
        pytest.skip(message)
    return torch.device("cuda", torch.cuda.current_device())


@cpu_test
@pytest.mark.parametrize("rows,k", [(1, 96), (17, 128), (130, 512)])
def test_pack_and_scale_layout_roundtrip(rows, k):
    case = support.make_case(rows, 3, k)
    for scales in (case.sa, case.sb):
        flat = support.swizzle_scales(scales, k)
        assert torch.equal(support.unswizzle_scales(flat, scales.shape[0], k), scales)
        padded = scales.new_full((((scales.shape[0] + 127) // 128) * 128, ((scales.shape[1] + 3) // 4) * 4), support.UNIT_SCALE_CODE)
        padded[: scales.shape[0], : scales.shape[1]] = scales
        reference = padded.view(padded.shape[0] // 128, 4, 32, padded.shape[1] // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
        assert torch.equal(flat, reference)


@cpu_test
def test_append_tail_uses_finite_scale_padding():
    finite_scale = torch.tensor([support.FINITE_TAIL_SCALE_CODE], dtype=torch.uint8).view(torch.float8_e4m3fn)
    assert bool(torch.isfinite(finite_scale.float()).all())
    case = support.make_case(1, 1, 64, alpha=None)
    tail = support.append_tail(case, 32, support.UNIT_SCALE_CODE, scale_pad_code=support.FINITE_TAIL_SCALE_CODE)
    assert tail.k == 96
    for scales, flat in zip((tail.sa, tail.sb), tail.inputs()[2:]):
        assert torch.equal(support.unswizzle_scales(flat, scales.shape[0], tail.k), scales)
        occupied = torch.zeros_like(flat, dtype=torch.bool)
        for row in range(scales.shape[0]):
            for block in range(scales.shape[1]):
                occupied[support.scale_offset(row, block, tail.k)] = True
        assert bool((flat[~occupied] == support.FINITE_TAIL_SCALE_CODE).all())


@cpu_test
def test_oracle_hand_derived_fold_and_epilogue():
    two_m24 = 2.0**-24
    two_m23 = 2.0**-23
    sequential = oracle.fold_f32([1.0, two_m24, two_m24, two_m24])
    chunked = oracle.fold_f32([oracle.fold_f32([1.0, two_m24]), oracle.fold_f32([two_m24, two_m24])])
    assert oracle.bits_f32(sequential) == 0x3F800000
    assert oracle.bits_f32(chunked) == 0x3F800001
    assert oracle.fixup_bits([1.0, two_m23], None, "bf16") == 0x3F80
    assert oracle.epilogue_bits(1.0, 1.0 + 2.0**-8, "bf16") == 0x3F80
    assert oracle.cvt_rn(-0.0, "bf16") == 0x8000
    assert oracle.zero_tail_preserves(-0.0) is False
    assert oracle.zero_tail_preserves(0.0) is True
    for value in (1.0, -1.0, 2.0**-30, 2.0**-130):
        assert oracle.zero_tail_preserves(value) is True
    assert oracle.bits_f32(oracle.fold_f32([-0.0])) == 0x00000000
    assert oracle.bits_f32(oracle.fold_f32([-0.0, -0.0])) == 0x00000000
    assert oracle.fixup_bits([-0.0], None, "bf16") == 0x0000
    assert oracle.fixup_bits([-0.0], -1.0, "bf16") == 0x8000


@cpu_test
def test_oracle_special_values_and_chunk_ranges():
    assert oracle.cvt_rn(float("nan"), "f16") == 0x7E00
    assert oracle.cvt_rn(float("inf"), "bf16") == 0x7F80
    assert oracle.cvt_rn(float("-inf"), "f16") == 0xFC00
    assert oracle.cvt_rn(70000.0, "f16") == 0x7C00
    assert oracle.bits_f32(oracle.add_f32(-0.0, -0.0)) == 0x80000000
    assert oracle.chunk_k_ranges(4096, 2) == [(0, 2048), (2048, 4096)]
    assert oracle.chunk_k_ranges(96, 1) == [(0, 96)]
    with pytest.raises(ValueError):
        oracle.chunk_k_ranges(4096, 3)
    with pytest.raises(ValueError):
        oracle.chunk_k_ranges(4128, 2)


@cpu_test
def test_frontend_chunk_rule_anchors():
    expected = {
        (4096, 4096): 1,
        (128, 4096): 2,
        (128, 8192): 4,
        (64, 8192): 8,
        (128, 16384): 8,
        (64, 16640): 4,
        (64, 4224): 2,
        (64, 8256): 1,
    }
    for (n, k), chunks in expected.items():
        assert support.chunk_count(n, k) == chunks


@pytest.mark.parametrize("n,k", [(128, 64), (128, 512), (128, 4096), (128, 8192)], ids=["c1-k64", "c1-k512", "c2-k4096", "c4-k8192"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("with_alpha", [True, False], ids=["alpha", "no-alpha"])
def test_exact_integer_cases_match_independent_bits(sm120_device, n, k, dtype, with_alpha):
    case = support.make_case(4, n, k, exact=True, device=sm120_device, alpha=0.75 if with_alpha else None)
    run = support.build_run(case, dtype)
    actual = support.execute_and_sync(run).clone()
    expected = support.exact_integer_reference(case, dtype)
    support.assert_bitwise(actual, expected, f"exact integer n={n} k={k} dtype={dtype} alpha={with_alpha}")


@pytest.mark.parametrize("n,k,chunks", [(128, 4096, 2), (128, 8192, 4), (64, 16640, 4)], ids=["c2", "c4", "c4-wide-k"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("with_alpha", [True, False], ids=["alpha", "no-alpha"])
def test_split_workspace_matches_post_mma_oracle(sm120_device, n, k, chunks, dtype, with_alpha):
    assert support.chunk_count(n, k) == chunks
    case = support.make_case(8, n, k, device=sm120_device, alpha=0.75 if with_alpha else None)
    run = support.build_run(case, dtype)
    support.poison_workspace(run, chunks)
    run.out.fill_(float("nan"))
    actual = support.execute_and_sync(run)
    support.assert_workspace_written(run, chunks)
    partials = support.workspace_partials(run, chunks).cpu()
    bits = support.output_bits_16(actual).cpu()
    alpha = None if case.alpha is None else float(case.alpha.cpu().reshape(-1)[0])
    fmt = "bf16" if dtype == torch.bfloat16 else "f16"
    for row in range(run.out.shape[0]):
        for col in range(run.out.shape[1]):
            expected = oracle.fixup_bits([float(partials[row, col, chunk]) for chunk in range(chunks)], alpha, fmt)
            assert int(bits[row, col]) == expected, f"row={row} col={col}: output {int(bits[row, col]):#06x}, oracle {expected:#06x}"


@pytest.mark.parametrize("n,k", [(128, 512), (128, 4096), (4096, 1024)], ids=["unsplit-small", "split", "wide-unsplit"])
def test_general_cases_match_independent_fp64_accuracy(sm120_device, n, k):
    case = support.make_case(32, n, k, device=sm120_device)
    run = support.build_run(case, torch.bfloat16)
    actual = support.execute_and_sync(run)
    x, weight = case.decoded()
    reference = x @ weight.transpose(0, 1)
    if case.alpha is not None:
        reference = reference * case.alpha.cpu().double()
    assert torch.isfinite(actual).all()
    assert support.relative_l2(actual, reference) <= 0.02


@pytest.mark.parametrize("n,k", [(128, 4096), (4096, 1024)], ids=["split", "unsplit"])
def test_rows_across_batch_sizes_positions_and_repeats(sm120_device, n, k):
    case = support.make_case(257, n, k, device=sm120_device)
    full_run = support.build_run(case, torch.bfloat16)
    full = support.execute_and_sync(full_run).clone()
    selections = [list(range(m)) for m in (1, 16, 63, 64, 65, 129, 257)]
    selections += [[5, 0, 5], list(range(63, -1, -1)), list(range(17, 81))]
    for indices in selections:
        selected = case.select_rows(indices)
        run = support.build_run(selected, torch.bfloat16)
        actual = support.execute_and_sync(run)
        index = torch.tensor(indices, dtype=torch.long, device=sm120_device)
        expected = full.index_select(0, index)
        support.assert_bitwise(actual, expected, f"n={n} k={k} rows={len(indices)}")


@pytest.mark.parametrize("n,k", [(128, 4096), (4096, 1024)], ids=["split", "unsplit"])
def test_repeat_side_stream_and_cuda_graph_replay(sm120_device, n, k):
    case = support.make_case(64, n, k, device=sm120_device)
    run = support.build_run(case, torch.bfloat16)
    chunks = support.chunk_count(n, k)
    first = support.execute_and_sync(run).clone()
    second = support.execute_and_sync(run).clone()
    support.assert_bitwise(second, first, "repeat")
    side = torch.cuda.Stream(sm120_device)
    side.wait_stream(torch.cuda.current_stream(sm120_device))
    with torch.cuda.stream(side):
        on_side = support.execute_and_sync(run).clone()
    torch.cuda.current_stream(sm120_device).wait_stream(side)
    support.assert_bitwise(on_side, first, "side stream")
    stream = torch.cuda.Stream(sm120_device)
    stream.wait_stream(torch.cuda.current_stream(sm120_device))
    cuda_graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            run.execute()
            stream.synchronize()
            with torch.cuda.graph(cuda_graph, stream=stream):
                run.execute()
        stream.synchronize()
        torch.cuda.current_stream(sm120_device).wait_stream(stream)
        run.out.fill_(float("nan"))
        if chunks > 1:
            support.poison_workspace(run, chunks)
        torch.cuda.synchronize(sm120_device)
        cuda_graph.replay()
        torch.cuda.synchronize(sm120_device)
        support.assert_bitwise(run.out, first, "CUDA graph replay")
        if chunks > 1:
            support.assert_workspace_written(run, chunks)
    finally:
        original_error = sys.exc_info()
        try:
            try:
                torch.cuda.synchronize(sm120_device)
                stream.synchronize()
            finally:
                cuda_graph.reset()
        except Exception:
            if original_error[0] is None:
                raise


@pytest.mark.parametrize("n,k", [(128, 4096), (512, 1024)], ids=["split", "unsplit"])
def test_strided_lda_matches_compact(sm120_device, n, k):
    case = support.make_case(64, n, k, device=sm120_device)
    compact = support.build_run(case, torch.bfloat16)
    expected = support.execute_and_sync(compact).clone()
    padded = support.build_run(case, torch.bfloat16, lda=k + 64)
    actual = support.execute_and_sync(padded)
    support.assert_bitwise(actual, expected, f"lda={k + 64} vs compact")


def test_pdl_opt_out_matches_default_bits(sm120_device, monkeypatch):
    from cudnn.frost import pdl

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_PDL", raising=False)
    case = support.make_case(64, 128, 4096, device=sm120_device)
    default = support.build_run(case, torch.bfloat16)
    expected = support.execute_and_sync(default).clone()
    monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_PDL", "1")
    monkeypatch.setattr(pdl, "_SEEN", set())
    disabled = support.build_run(case, torch.bfloat16)
    actual = support.execute_and_sync(disabled)
    support.assert_bitwise(actual, expected, "PDL disabled vs default")


@pytest.mark.parametrize("base_k,tail_k,whole_k", [(64, 96, 128), (4096, 4128, 4160)], ids=["k96", "k4128"])
@pytest.mark.parametrize("scale_code", [support.UNIT_SCALE_CODE, support.FINITE_TAIL_SCALE_CODE], ids=["unit-scale", "finite-scale"])
def test_zero_extended_tail_matches_whole_step(sm120_device, base_k, tail_k, whole_k, scale_code):
    base = support.make_case(8, 128, base_k, device=sm120_device)
    tail_case = support.append_tail(base, tail_k - base_k, scale_code)
    whole_case = support.append_tail(base, whole_k - base_k, scale_code)
    tail_run = support.build_run(tail_case, torch.bfloat16)
    whole_run = support.build_run(whole_case, torch.bfloat16)
    tail = support.execute_and_sync(tail_run).clone()
    whole = support.execute_and_sync(whole_run)
    assert torch.count_nonzero(tail.view(torch.uint8)) > 0
    support.assert_bitwise(tail, whole, f"K={tail_k} vs zero-extended K={whole_k}, scale={scale_code:#x}")


def test_signed_zero_tail_is_deterministic(sm120_device):
    m, n = 64, 128
    control_k = 64
    tail_k = 96
    a_codes = torch.zeros((m, control_k), dtype=torch.uint8)
    b_codes = torch.full((n, control_k), 9, dtype=torch.uint8)
    control_case = support.NVFP4Case(
        support.pack_fp4(a_codes).to(sm120_device),
        support.pack_fp4(b_codes).to(sm120_device),
        torch.full((m, control_k // 16), support.UNIT_SCALE_CODE, dtype=torch.uint8, device=sm120_device),
        torch.full((n, control_k // 16), support.UNIT_SCALE_CODE, dtype=torch.uint8, device=sm120_device),
        torch.tensor([support.ALPHA], dtype=torch.float32, device=sm120_device),
    )
    control_run = support.build_run(control_case, torch.bfloat16)
    control = support.execute_and_sync(control_run).clone()
    control_bits = support.output_bits_16(control).flatten()
    assert bool((control_bits == control_bits[0]).all()), "the signed-zero control elements do not share one bit pattern"
    pattern = int(control_bits[0])
    assert pattern in (0x0000, 0x8000), f"the control output is not a signed zero: {pattern:#06x}"
    rule = "-0" if pattern & 0x8000 else "+0"

    again = support.execute_and_sync(control_run).clone()
    support.assert_bitwise(again, control, "signed-zero control repeat")
    side = torch.cuda.Stream(sm120_device)
    side.wait_stream(torch.cuda.current_stream(sm120_device))
    with torch.cuda.stream(side):
        on_side = support.execute_and_sync(control_run).clone()
    torch.cuda.current_stream(sm120_device).wait_stream(side)
    support.assert_bitwise(on_side, control, "signed-zero control side stream")

    tail_case = support.append_tail(
        control_case,
        tail_k - control_k,
        support.UNIT_SCALE_CODE,
        scale_pad_code=support.FINITE_TAIL_SCALE_CODE,
    )
    assert tail_case.k == tail_k
    tail_run = support.build_run(tail_case, torch.bfloat16)
    tail = support.execute_and_sync(tail_run).clone()
    tail_bits = support.output_bits_16(tail).flatten()
    assert bool((tail_bits == tail_bits[0]).all()), "the signed-zero tail elements do not share one bit pattern"
    measured = int(tail_bits[0])
    control_acc = -0.0 if rule == "-0" else 0.0
    predicted = oracle.epilogue_bits(oracle.add_f32(control_acc, 0.0), support.ALPHA, "bf16")
    assert measured == predicted, (
        f"D-J: the zero-filled tail step broke the IEEE rule; control={rule} ({pattern:#06x}), "
        f"measured tail={measured:#06x}, predicted={predicted:#06x}; "
        f"add_f32({control_acc}, +0.0) and zero_tail_preserves={oracle.zero_tail_preserves(control_acc)}"
    )
    print(
        f"signed-zero control (K={control_k}, every product a signed zero): measured {rule} "
        f"({pattern:#06x}), deterministic across repeats and a side stream; "
        f"tail (K={tail_k}, finite scale padding): measured {measured:#06x}, "
        f"oracle predicted {predicted:#06x}"
    )


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_cross_process_digest(sm120_device, monkeypatch, tmp_path):
    import cudnn
    import cudnn._compiled_module as native
    from cudnn.frost import pdl
    from cudnn.gemm.batch_invariant._sm120 import launch as sm120_launch

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_PDL", raising=False)
    test_root = Path(__file__).resolve().parents[2]
    cudnn_path = Path(cudnn.__file__).resolve()
    python_root = cudnn_path.parent.parent
    support_path = Path(support.__file__).resolve()
    launch_path = Path(sm120_launch.__file__).resolve()
    native_path = Path(native.__file__).resolve()
    expected_cudnn_path = python_root / "cudnn" / "__init__.py"
    expected_support_path = test_root / "gemm" / "batch_invariant" / "sm120_bit_exactness_support.py"
    expected_launch_path = python_root / "cudnn" / "gemm" / "batch_invariant" / "_sm120" / "launch.py"
    expected_native_path = python_root / "cudnn" / native_path.name
    assert cudnn_path == expected_cudnn_path, (cudnn_path, expected_cudnn_path)
    assert support_path == expected_support_path, (support_path, expected_support_path)
    assert launch_path == expected_launch_path, (launch_path, expected_launch_path)
    assert native_path == expected_native_path, (native_path, expected_native_path)

    capability = torch.cuda.get_device_capability(sm120_device)
    assert capability == (12, 0), capability
    case = support.make_case(64, 128, 4096, device=sm120_device)
    run = support.build_run(case, torch.bfloat16)
    expected = support.bits_digest(support.execute_and_sync(run))
    child_source = f"""
import sys
from pathlib import Path

(
    python_root,
    test_root,
    expected_cudnn,
    expected_support,
    expected_launch,
    expected_native,
    device_index,
    major,
    minor,
) = sys.argv[1:]
python_root = Path(python_root).resolve()
test_root = Path(test_root).resolve()
expected_cudnn = Path(expected_cudnn).resolve()
expected_support = Path(expected_support).resolve()
expected_launch = Path(expected_launch).resolve()
expected_native = Path(expected_native).resolve()
module_root = Path(expected_support).parent
package_root = module_root.parent
device_index = int(device_index)
expected_cc = (int(major), int(minor))
tag = {_DIGEST_TAG!r}

sys.meta_path[:] = [finder for finder in sys.meta_path if "editable" not in str(finder).lower()]
sys.path[:0] = [str(package_root), str(test_root), str(python_root), str(module_root)]

import torch
import cudnn
import cudnn._compiled_module as native
from cudnn.frost import pdl
from cudnn.gemm.batch_invariant._sm120 import launch as sm120_launch
from batch_invariant import sm120_bit_exactness_support as support

assert Path(cudnn.__file__).resolve() == expected_cudnn, (cudnn.__file__, expected_cudnn)
assert Path(pdl.__file__).resolve() == python_root / "cudnn" / "frost" / "pdl.py"
assert support.__name__ == "batch_invariant.sm120_bit_exactness_support", support.__name__
assert Path(support.__file__).resolve() == expected_support, (support.__file__, expected_support)
assert Path(sm120_launch.__file__).resolve() == expected_launch, (sm120_launch.__file__, expected_launch)
assert Path(native.__file__).resolve() == expected_native, (native.__file__, expected_native)
pdl._SEEN.clear()
assert torch.cuda.is_available(), "child requires CUDA"
torch.cuda.set_device(device_index)
assert torch.cuda.current_device() == device_index
assert expected_cc == (12, 0), expected_cc
assert torch.cuda.get_device_capability(device_index) == expected_cc
device = torch.device("cuda", device_index)
case = support.make_case(64, 128, 4096, device=device)
run = support.build_run(case, torch.bfloat16)
print(tag + support.bits_digest(support.execute_and_sync(run)))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["CUTE_DSL_ARCH"] = "sm_120a"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env.pop("CUDNN_FRONTEND_DISABLE_PDL", None)
    child_args = [
        str(python_root),
        str(test_root),
        str(cudnn_path),
        str(support_path),
        str(launch_path),
        str(native_path),
        str(sm120_device.index),
        str(capability[0]),
        str(capability[1]),
    ]
    digest_pattern = re.compile(re.escape(_DIGEST_TAG) + r"([0-9a-f]{64})")
    digests = [expected]
    for _ in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", child_source, *child_args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr[-4000:]
        tagged = [line for line in proc.stdout.splitlines() if line.startswith(_DIGEST_TAG)]
        assert len(tagged) == 1, proc.stdout[-2000:]
        match = digest_pattern.fullmatch(tagged[0])
        assert match is not None, proc.stdout[-2000:]
        digests.append(match.group(1))
    assert digests[0] == digests[1] == digests[2], digests
