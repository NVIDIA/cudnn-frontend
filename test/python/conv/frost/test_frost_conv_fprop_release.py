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


def _conv3d_exact_reference(image: torch.Tensor, weight: torch.Tensor, pre_padding: tuple[int, int, int], post_padding: tuple[int, int, int]) -> torch.Tensor:
    with torch.backends.cudnn.flags(allow_tf32=False):
        pad = (pre_padding[2], post_padding[2], pre_padding[1], post_padding[1], pre_padding[0], post_padding[0])
        padded = torch.nn.functional.pad(image.float(), pad) if any(pad) else image.float()
        return torch.nn.functional.conv3d(padded, weight.float()).to(image.dtype)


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
    local_sites = [s for s in assert_release_dependence(local_ptx, sites=1, words=32) if s.dependent]
    assert "shared::cluster" not in local_sites[0].text
    assert "tcgen05.wait::ld.sync.aligned;" in local_ptx
    assert "tcgen05.fence::before_thread_sync;" in local_ptx
    assert "tcgen05.fence::after_thread_sync;" in local_ptx

    # 1-CTA half-row-split local arrival (16x32bx2 LDTM -> 16 words per subtile).
    half_dir = tmp_path / "cta1_64x64"
    half_dir.mkdir()
    half_ptx = dump_compiled_ptx(
        half_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_64x64x128_64x64x32_cluster1x1_1ctamma"))',
    )
    half_sites = [s for s in assert_release_dependence(half_ptx, sites=2, words=16) if s.dependent]
    assert all("shared::cluster" not in s.text for s in half_sites)

    # 2-CTA peer arrival (32x32b LDTM -> 32 words, CTA-scope release on peer, relaxed TMEM dealloc).
    peer_dir = tmp_path / "cta2_128x128"
    peer_dir.mkdir()
    peer_ptx = dump_compiled_ptx(
        peer_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma"))',
    )
    peer_sites = [s for s in assert_release_dependence(peer_ptx, sites=1, words=32) if s.dependent]
    assert "mbarrier.arrive.release.cta.shared::cluster.b64" in peer_sites[0].text
    assert "mbarrier.arrive.release.cluster.shared::cluster.b64" not in peer_ptx
    assert "mbarrier.arrive.relaxed.cluster.shared::cluster.b64" in peer_ptx
    assert "tcgen05.wait::ld.sync.aligned;" in peer_ptx
    assert "tcgen05.fence::before_thread_sync;" in peer_ptx
    assert "tcgen05.fence::after_thread_sync;" in peer_ptx

    # C96 four-output schedule (m_tiles_per_work == 4 -> 4 adjacent accumulator slots).
    c96_dir = tmp_path / "c96_4out"
    c96_dir.mkdir()
    c96_ptx = dump_compiled_ptx(
        c96_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        "compile(ncdhw=(1, 96, 4, 16, 16), ktrs=(96, 3, 3, 3), lower_padding_dhw=(2, 1, 1), upper_padding_dhw=(0, 1, 1))",
    )
    c96_sites = [s for s in assert_release_dependence(c96_ptx, sites=4, words=32) if s.dependent]
    assert all("mbarrier.arrive.release.cta.shared::cluster.b64" in s.text for s in c96_sites)
    assert "mbarrier.arrive.release.cluster.shared::cluster.b64" not in c96_ptx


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
