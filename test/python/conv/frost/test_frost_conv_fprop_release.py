# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule 11 PTX rendering and warm-refill stress coverage for SM100 FROST conv_fprop TMEM release."""

from __future__ import annotations

import cudnn
import cutlass
import cutlass.utils as cutlass_utils
import pytest
import torch
from cuda.bindings import driver as cuda_drv

from cudnn.conv.frost.templates import sm100_conv_fprop
from cudnn.conv.frost.tile_config import by_name

from utils import (
    _active_sm,
    dump_compiled_ptx,
    make_input,
    requires_dense_cutedsl,
    requires_frost_conv_sm,
    select_and_build_frost_plan,
)
from warm_stress import StressCase, assert_release_dependence, assert_warm_stress, stress_validation

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

_CTA_RELEASE_ARRIVE_OPCODES = (
    "mbarrier.arrive.release.cta.shared::cluster.b64",
    "mbarrier.arrive.shared::cluster.b64",
)


def _conv3d_exact_reference(image: torch.Tensor, weight: torch.Tensor, pre_padding: tuple[int, int, int], post_padding: tuple[int, int, int]) -> torch.Tensor:
    with torch.backends.cudnn.flags(allow_tf32=False):
        pad = (pre_padding[2], post_padding[2], pre_padding[1], post_padding[1], pre_padding[0], post_padding[0])
        padded = torch.nn.functional.pad(image.float(), pad) if any(pad) else image.float()
        return torch.nn.functional.conv3d(padded, weight.float()).to(image.dtype)


def _assert_tmem_release_order(ptx: str, *, sites: int, words: int) -> list:
    """Verify data dependence plus per-site tcgen05 load -> wait -> fence -> arrive and acquire -> fence -> mma order."""
    lines = ptx.splitlines()
    dependent = sorted((s for s in assert_release_dependence(ptx, sites=sites, words=words) if s.dependent), key=lambda s: s.line)

    prev_line = 0
    for site in dependent:
        window = range(prev_line + 1, site.line)
        load_lines = [i for i in window if "tcgen05.ld." in lines[i - 1]]
        assert load_lines, f"no tcgen05.ld preceding dependent arrive at PTX line {site.line}"
        load_line = load_lines[-1]

        for i in range(load_line + 1, site.line):
            stripped = lines[i - 1].strip()
            assert not stripped.endswith(":") and not stripped.startswith(
                ("bra", "@")
            ), f"unexpected control flow at PTX line {i} between tcgen05.ld (L{load_line}) and arrive (L{site.line}): {stripped}"

        wait_lines = [i for i in range(load_line + 1, site.line) if "tcgen05.wait::ld.sync.aligned;" in lines[i - 1]]
        assert wait_lines, f"no tcgen05.wait::ld between tcgen05.ld (L{load_line}) and dependent arrive (L{site.line})"
        wait_line = wait_lines[0]

        fence_lines = [i for i in range(wait_line + 1, site.line) if "tcgen05.fence::before_thread_sync;" in lines[i - 1]]
        assert fence_lines, f"no tcgen05.fence::before_thread_sync between tcgen05.wait::ld (L{wait_line}) and dependent arrive (L{site.line})"
        prev_line = site.line

    mma_lines = [i for i, line in enumerate(lines, 1) if "tcgen05.mma." in line]
    assert mma_lines, "no tcgen05.mma instruction found in PTX"
    first_mma = mma_lines[0]
    after_fences = [i for i in range(1, first_mma) if "tcgen05.fence::after_thread_sync;" in lines[i - 1]]
    assert after_fences, f"no tcgen05.fence::after_thread_sync before first tcgen05.mma (L{first_mma})"
    after_fence = after_fences[-1]
    assert any(
        "mbarrier.try_wait.parity" in lines[i - 1] for i in range(1, after_fence)
    ), f"no mbarrier.try_wait.parity before tcgen05.fence::after_thread_sync (L{after_fence})"
    return dependent


def _move_line_past(ptx: str, token: str, anchor_line: int, *, occurrence: int = 0) -> str:
    """Mutate captured PTX by moving one matching instruction line immediately after ``anchor_line`` (1-based)."""
    lines = ptx.splitlines()
    matches = [i for i, line in enumerate(lines) if token in line]
    assert len(matches) > occurrence, f"token {token!r} occurrence {occurrence} not found in PTX"
    src_idx = matches[occurrence]
    dst_idx = anchor_line - 1
    assert src_idx < dst_idx, f"expected {token!r} (L{src_idx + 1}) before anchor L{anchor_line}"
    moved = lines.pop(src_idx)
    lines.insert(dst_idx, moved)
    return "\n".join(lines) + "\n"


@pytest.mark.host_only(100)
def test_frost_fprop_release_rendering(tmp_path) -> None:
    """Verify PTX data dependence and tcgen05 ordering on 1-CTA local, 2-CTA peer, and C96 four-output arrivals."""
    # 1-CTA local arrival (32x32b LDTM -> 32 words).
    local_dir = tmp_path / "cta1_128x128"
    local_dir.mkdir()
    local_ptx = dump_compiled_ptx(
        local_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"))',
    )
    local_sites = _assert_tmem_release_order(local_ptx, sites=1, words=32)
    assert "shared::cluster" not in local_sites[0].text

    # 1-CTA half-row-split local arrival (16x32bx2 LDTM -> 16 words per subtile).
    half_dir = tmp_path / "cta1_64x64"
    half_dir.mkdir()
    half_ptx = dump_compiled_ptx(
        half_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_64x64x128_64x64x32_cluster1x1_1ctamma"))',
    )
    half_sites = _assert_tmem_release_order(half_ptx, sites=2, words=16)
    assert all("shared::cluster" not in s.text for s in half_sites)

    # 2-CTA peer arrival (32x32b LDTM -> 32 words, CTA-scope release on peer, relaxed TMEM dealloc).
    peer_dir = tmp_path / "cta2_128x128"
    peer_dir.mkdir()
    peer_ptx = dump_compiled_ptx(
        peer_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma"))',
    )
    peer_sites = _assert_tmem_release_order(peer_ptx, sites=1, words=32)
    # PTX defaults an unqualified mbarrier.arrive to release.cta.
    assert peer_sites[0].text.split()[0] in _CTA_RELEASE_ARRIVE_OPCODES, peer_sites[0].text
    assert "mbarrier.arrive.release.cluster.shared::cluster.b64" not in peer_ptx
    assert "mbarrier.arrive.relaxed.cluster.shared::cluster.b64" in peer_ptx

    # C96 four-output schedule (m_tiles_per_work == 4 -> 4 adjacent accumulator slots).
    c96_dir = tmp_path / "c96_4out"
    c96_dir.mkdir()
    c96_ptx = dump_compiled_ptx(
        c96_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        "compile(ncdhw=(1, 96, 4, 16, 16), ktrs=(96, 3, 3, 3), lower_padding_dhw=(2, 1, 1), upper_padding_dhw=(0, 1, 1))",
    )
    c96_sites = _assert_tmem_release_order(c96_ptx, sites=4, words=32)
    assert all(s.text.split()[0] in _CTA_RELEASE_ARRIVE_OPCODES for s in c96_sites)
    assert "mbarrier.arrive.release.cluster.shared::cluster.b64" not in c96_ptx

    # Negative controls on captured PTX (no unsafe kernel execution): moving any
    # wait or fence past its paired arrive / MMA must fail the order check.
    with pytest.raises(AssertionError, match="tcgen05.fence::before_thread_sync"):
        _assert_tmem_release_order(_move_line_past(peer_ptx, "tcgen05.fence::before_thread_sync;", peer_sites[0].line), sites=1, words=32)
    with pytest.raises(AssertionError, match="tcgen05.wait::ld"):
        _assert_tmem_release_order(_move_line_past(local_ptx, "tcgen05.wait::ld.sync.aligned;", local_sites[0].line), sites=1, words=32)
    with pytest.raises(AssertionError, match="tcgen05.fence::before_thread_sync"):
        _assert_tmem_release_order(_move_line_past(half_ptx, "tcgen05.fence::before_thread_sync;", half_sites[1].line, occurrence=1), sites=2, words=16)
    with pytest.raises(AssertionError, match="tcgen05.fence::before_thread_sync"):
        _assert_tmem_release_order(_move_line_past(c96_ptx, "tcgen05.fence::before_thread_sync;", c96_sites[2].line, occurrence=2), sites=4, words=32)
    first_mma_line = next(i for i, line in enumerate(peer_ptx.splitlines(), 1) if "tcgen05.mma." in line)
    with pytest.raises(AssertionError, match="tcgen05.fence::after_thread_sync"):
        _assert_tmem_release_order(_move_line_past(peer_ptx, "tcgen05.fence::after_thread_sync;", first_mma_line), sites=1, words=32)


@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("group", (1, 2), ids=("cta1", "cta2"))
def test_frost_fprop_warm_refill(group: int) -> None:
    """Exercise persistent TMEM accumulator slot reuse across both 1-CTA local and 2-CTA peer layouts."""
    # M = 4 * 24 * 32 * 32 = 98304 (768 M-tiles of 128; 384 2-CTA clusters) with K=64 -> 1 N-tile.
    # Every active persistent CTA/cluster processes multiple tiles, refilling the 2-stage TMEM ring within one launch.
    ncdhw = (4, 64, 24, 32, 32)
    ktrs = (64, 1, 3, 3)
    pad = (0, 1, 1)
    stride = (1, 1, 1)
    dilation = (1, 1, 1)
    tile = by_name(f"CONFIG_sm100_128x64x128_128x64x32_cluster{group}x1_{group}ctamma")

    image = make_input(ncdhw, torch.bfloat16, seed=101 + group)
    weight = make_input((ktrs[0], ncdhw[1], *ktrs[1:]), torch.bfloat16, seed=202 + group)
    output = torch.empty((ncdhw[0], ktrs[0], *ncdhw[2:]), dtype=torch.bfloat16, device="cuda", memory_format=torch.channels_last_3d)
    want = _conv3d_exact_reference(image, weight, pad, pad).permute(0, 2, 3, 4, 1).contiguous()

    compiled = sm100_conv_fprop.compile(
        ncdhw=ncdhw,
        ktrs=ktrs,
        upper_padding_dhw=pad,
        lower_padding_dhw=pad,
        stride_dhw=stride,
        dilation_dhw=dilation,
        ab_dtype=cutlass.BFloat16,
        c_dtype=cutlass.BFloat16,
        tile_config=tile,
    )
    a_view = image.permute(0, 2, 3, 4, 1)
    b_view = weight.permute(0, 2, 3, 4, 1)
    c_view = output.permute(0, 2, 3, 4, 1)
    conv_params = tuple(tuple(cutlass.Int32(v) for v in vals) for vals in (pad, pad, stride, dilation))
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)

    max_clusters = cutlass_utils.HardwareInfo().get_max_active_clusters(group)
    work_items = (ncdhw[0] * ncdhw[2] * ncdhw[3] * ncdhw[4]) // (tile.cta_tile_m * group)
    refills = max(1, work_items // max_clusters - 2)

    assert_warm_stress(
        StressCase(
            f"frost_conv_fprop_bf16_group{group}",
            lambda: compiled(a_view, b_view, c_view, stream, *conv_params),
            {"y": c_view},
            min(work_items, max_clusters) * group,
            refills,
            {"y": want},
        ),
        validation=stress_validation(cluster=group),
    )


@pytest.mark.gpu_exclusive
@pytest.mark.skipif(_active_sm() != 100, reason="BF16 C96 causal convolution is qualified only on SM100")
def test_frost_fprop_c96_four_output_warm_refill(monkeypatch) -> None:
    """Exercise the C96 four-output schedule (4 adjacent TMEM accumulator slots) under persistent warm refill."""
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    # M = 2 * 4 * 128 * 160 = 163840 -> 160 work items of 1024 rows (4 adjacent 256-row outputs each).
    # Across 74 active 2-CTA clusters on SM100, every cluster runs >= 2 work items and refills all 4 slots.
    ncdhw = (2, 96, 4, 128, 160)
    ktrs = (96, 3, 3, 3)
    pre_pad = (2, 1, 1)
    post_pad = (0, 1, 1)

    image = make_input(ncdhw, torch.bfloat16, seed=303)
    weight = make_input((ktrs[0], ncdhw[1], *ktrs[1:]), torch.bfloat16, seed=404)
    output = torch.empty((ncdhw[0], ktrs[0], *ncdhw[2:]), dtype=torch.bfloat16, device="cuda", memory_format=torch.channels_last_3d)
    want = _conv3d_exact_reference(image, weight, pre_pad, post_pad).permute(0, 2, 3, 4, 1).contiguous()

    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    x = graph.tensor_like(image, name="image")
    w = graph.tensor_like(weight, name="weight")
    y = graph.conv_fprop(x, w, name="conv", pre_padding=pre_pad, post_padding=post_pad, stride=(1, 1, 1), dilation=(1, 1, 1))
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(output.shape).set_stride(output.stride())
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    pack = {x: image, w: weight, y: output}

    max_clusters = cutlass_utils.HardwareInfo().get_max_active_clusters(2)
    work_items = (ncdhw[0] * ncdhw[2] * ncdhw[3] * ncdhw[4]) // (128 * 2 * 4)
    refills = max(1, (work_items // max_clusters - 1) * 4)

    assert_warm_stress(
        StressCase(
            "frost_conv_fprop_c96_four_output",
            lambda: graph.execute(pack, workspace),
            {"y": output.permute(0, 2, 3, 4, 1)},
            min(work_items, max_clusters) * 2,
            refills,
            {"y": want},
        ),
        validation=stress_validation(cluster=2),
    )


@pytest.mark.gpu_exclusive
def test_frost_fprop_beta_source_warm_refill() -> None:
    """Exercise persistent sC_in 2-stage TMA load/release hand-back under warm refill (Rule 11)."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
    from cudnn.conv.frost.templates.epilogue import get_unary_epilogue_op
    from cudnn.frost.device import build_target, device_context

    ncdhw = (4, 64, 24, 32, 32)
    ktrs = (128, 1, 3, 3)
    pad = (0, 1, 1)
    stride = (1, 1, 1)
    dilation = (1, 1, 1)
    tile = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")

    image = make_input(ncdhw, torch.bfloat16, seed=505)
    weight = make_input((ktrs[0], ncdhw[1], *ktrs[1:]), torch.bfloat16, seed=606)
    source = make_input((ncdhw[0], ktrs[0], *ncdhw[2:]), torch.bfloat16, seed=707)
    output = torch.empty((ncdhw[0], ktrs[0], *ncdhw[2:]), dtype=torch.bfloat16, device="cuda", memory_format=torch.channels_last_3d)

    with torch.backends.cudnn.flags(allow_tf32=False):
        pad_3d = (pad[2], pad[2], pad[1], pad[1], pad[0], pad[0])
        padded = torch.nn.functional.pad(image.float(), pad_3d)
        acc = torch.nn.functional.conv3d(padded, weight.float())
        want = (2.0 * acc - 0.5 * source.float()).to(torch.bfloat16).permute(0, 2, 3, 4, 1).contiguous()

    device, gpu_arch = build_target()
    with device_context(device):
        kernel = sm100_conv_fprop._FpropKernel(cutlass.Float32, tile)
        fake_n = cute.sym_int()
        fake_c = cute.sym_int(divisibility=tile.cta_tile_k(cutlass.BFloat16.width))
        fake_k = cute.sym_int(divisibility=128 // cutlass.BFloat16.width)
        fake_a = make_fake_compact_tensor(
            cutlass.BFloat16, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        fake_b = make_fake_compact_tensor(
            cutlass.BFloat16, (fake_k, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        fake_c_out = make_fake_compact_tensor(
            cutlass.BFloat16, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_k), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        fake_c_in = make_fake_compact_tensor(
            cutlass.BFloat16, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_k), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        geom = (cutlass.Int32(0),) * 3
        max_clusters = cutlass_utils.HardwareInfo().get_max_active_clusters(2)
        compiled = cute.compile(
            kernel,
            fake_a,
            fake_b,
            fake_c_out,
            max_clusters,
            make_fake_stream(),
            geom,
            geom,
            geom,
            geom,
            get_unary_epilogue_op("identity", ()),
            None,
            cutlass.Float32(1.0),
            cutlass.Float32(0.0),
            fake_c_in,
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )

    a_view = image.permute(0, 2, 3, 4, 1)
    b_view = weight.permute(0, 2, 3, 4, 1)
    c_view = output.permute(0, 2, 3, 4, 1)
    src_view = source.permute(0, 2, 3, 4, 1)
    conv_params = tuple(tuple(cutlass.Int32(v) for v in vals) for vals in (pad, pad, stride, dilation))
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)

    work_items = (ncdhw[0] * ncdhw[2] * ncdhw[3] * ncdhw[4]) // (tile.cta_tile_m * 2)
    subtiles_per_item = tile.cta_tile_n // 32
    refills = max(1, (work_items // max_clusters) * subtiles_per_item - 2)

    assert_warm_stress(
        StressCase(
            "frost_conv_fprop_bf16_beta_source_group2",
            lambda: compiled(a_view, b_view, c_view, stream, *conv_params, None, cutlass.Float32(2.0), cutlass.Float32(-0.5), src_view),
            {"y": c_view},
            min(work_items, max_clusters) * 2,
            refills,
            {"y": want},
        ),
        validation=stress_validation(cluster=2),
    )
