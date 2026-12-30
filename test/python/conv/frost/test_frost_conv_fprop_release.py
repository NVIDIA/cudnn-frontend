# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule 11 PTX rendering and warm-refill stress coverage for SM100 FROST conv_fprop TMEM and source-stage releases."""

from __future__ import annotations

import re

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
from warm_stress import StressCase, assert_release_dependence, assert_warm_stress, release_dependence, stress_validation

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

_CTA_RELEASE_ARRIVE_OPCODES = (
    "mbarrier.arrive.release.cta.shared::cluster.b64",
    "mbarrier.arrive.shared::cluster.b64",
)
_PTX_REG = re.compile(r"%[a-z]+\d+")
_EPI_BARRIER_RE = re.compile(r"\bbarrier\.sync\s+2,\s*128\s*;")
_NO_RESULT_OPCODES = ("st.", "fence", "bar.", "barrier.", "bra", "ret", "exit", "cp.", "tcgen05.wait", "tcgen05.fence", "tcgen05.mma", "tcgen05.commit")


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


def _parse_ptx_instruction(raw: str) -> tuple[str, list[str], list[str]] | None:
    """Parse one PTX line into ``(opcode, result_regs, source_regs)``, ignoring directives/labels."""
    text = raw.strip()
    if not text or text.startswith(("//", ".", "$", "{", "}")) or text.endswith(":"):
        return None
    text = text.rstrip(";").strip()
    predicate = ""
    if text.startswith("@"):
        head, _, text = text.partition(" ")
        predicate = head.lstrip("@!")
        text = text.strip()
    opcode, _, operands = text.expandtabs(1).partition(" ")
    opcode = opcode.strip()
    operands = operands.strip()
    results: list[str] = []
    rest = operands
    if not opcode.startswith(_NO_RESULT_OPCODES):
        if operands.startswith("{"):
            group, _, rest = operands.partition("}")
            results = _PTX_REG.findall(group)
        else:
            first, _, rest = operands.partition(",")
            results = _PTX_REG.findall(first) if first.strip().startswith("%") else []
            if not results:
                rest = operands
    sources = _PTX_REG.findall(rest) + ([predicate] if predicate.startswith("%") else [])
    return opcode, results, sources


def _assert_source_stage_release_order(ptx: str, *, sites: int, loaded_words: int) -> list:
    """Verify Rule 11 sC_in release ordering: acquire -> ld.shared -> dependent st.shared -> fence.proxy.async -> barrier.sync 2, 128 -> arrive."""
    lines = ptx.splitlines()
    all_arrives = sorted(release_dependence(ptx), key=lambda s: s.line)
    source_arrives = [s for s in all_arrives if not s.dependent and "mbarrier.arrive.relaxed.cluster.shared::cluster.b64" not in s.text]
    assert len(source_arrives) == sites, f"expected {sites} sC_in release arrive site(s), found {len(source_arrives)}: {source_arrives}"
    for site in source_arrives:
        assert "shared::cluster" not in site.text, f"expected CTA-local sC_in release arrive at L{site.line}, got: {site.text}"

    all_arrive_lines = [s.line for s in all_arrives]
    for site in source_arrives:
        prior_arrives = [ln for ln in all_arrive_lines if ln < site.line]
        window_start = prior_arrives[-1] + 1 if prior_arrives else 1

        try_waits = [i for i in range(window_start, site.line) if "mbarrier.try_wait.parity" in lines[i - 1]]
        assert try_waits, f"no mbarrier.try_wait.parity acquiring sC_in before release arrive at PTX line {site.line}"
        acq_line = try_waits[-1]

        ld_sites: list[tuple[int, list[str]]] = []
        for i in range(acq_line + 1, site.line):
            parsed = _parse_ptx_instruction(lines[i - 1])
            if parsed is not None and parsed[0].startswith("ld.shared."):
                ld_sites.append((i, parsed[1]))
        assert ld_sites, f"no ld.shared reading sC_in between acquire (L{acq_line}) and release arrive (L{site.line})"
        first_ld = ld_sites[0][0]
        last_ld = ld_sites[-1][0]
        loaded_regs = [(ln, reg) for ln, regs in ld_sites for reg in regs]
        assert len(loaded_regs) >= loaded_words, (
            f"expected at least {loaded_words} loaded sC_in registers before release arrive (L{site.line}), " f"found {len(loaded_regs)}"
        )

        fence_lines = [i for i in range(acq_line + 1, site.line) if "fence.proxy.async.shared::cta;" in lines[i - 1]]
        assert fence_lines, f"no fence.proxy.async.shared::cta between sC_in acquire (L{acq_line}) and release arrive (L{site.line})"
        fence_line = fence_lines[-1]
        assert last_ld < fence_line, f"sC_in load at L{last_ld} is not before fence.proxy.async.shared::cta at L{fence_line}"

        bar_lines = [i for i in range(acq_line + 1, site.line) if _EPI_BARRIER_RE.search(lines[i - 1])]
        assert bar_lines, f"no epilogue barrier.sync 2, 128 between fence (L{fence_line}) and sC_in release arrive (L{site.line})"
        bar_line = bar_lines[-1]
        assert fence_line < bar_line < site.line, (
            f"expected fence.proxy.async.shared::cta (L{fence_line}) < barrier.sync 2, 128 (L{bar_line}) " f"< sC_in release arrive (L{site.line})"
        )

        # Every epilogue warp/lane must execute all sC_in loads, dependent stores,
        # and the async-proxy fence straight through to barrier.sync 2, 128.
        for i in range(first_ld + 1, bar_line):
            stripped = lines[i - 1].strip()
            assert not stripped.endswith(":") and not stripped.startswith(
                ("bra", "@")
            ), f"unexpected control flow at PTX line {i} between sC_in load (L{first_ld}) and epilogue barrier (L{bar_line}): {stripped}"

        # Build the def-use graph in [first_ld, fence_line) and prove every loaded
        # sC_in destination register feeds a st.shared store before the proxy fence.
        defs: dict[str, list[tuple[int, str, list[str]]]] = {}
        store_value_regs: list[str] = []
        for i in range(first_ld, fence_line):
            parsed = _parse_ptx_instruction(lines[i - 1])
            if parsed is None:
                continue
            opcode, results, sources = parsed
            for reg in results:
                defs.setdefault(reg, []).append((i, opcode, sources))
            if opcode.startswith("st.shared."):
                # Extract stored value registers (after the closing address bracket ']',
                # excluding the address register inside '[...]').
                _, sep, rhs = lines[i - 1].partition("]")
                assert sep, f"unexpected st.shared syntax at PTX line {i}: {lines[i - 1]}"
                store_value_regs.extend(_PTX_REG.findall(rhs))
        assert store_value_regs, f"no st.shared consuming sC_in loads before fence.proxy.async.shared::cta (L{fence_line})"

        consumed: set[str] = set()
        visited_regs: set[str] = set()
        worklist = list(store_value_regs)
        while worklist:
            reg = worklist.pop()
            if reg in visited_regs:
                continue
            visited_regs.add(reg)
            for _ln, opcode, sources in defs.get(reg, ()):
                if opcode.startswith("ld.shared."):
                    consumed.add(reg)
                    continue
                worklist.extend(sources)

        unconsumed = [(ln, reg) for ln, reg in loaded_regs if reg not in consumed]
        assert not unconsumed, (
            f"sC_in load destination register(s) not consumed by a st.shared store before " f"fence.proxy.async.shared::cta (L{fence_line}): {unconsumed}"
        )

    return source_arrives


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


def _delete_line(ptx: str, token: str, *, occurrence: int = 0) -> str:
    """Mutate captured PTX by deleting one matching instruction line."""
    lines = ptx.splitlines()
    matches = [i for i, line in enumerate(lines) if token in line]
    assert len(matches) > occurrence, f"token {token!r} occurrence {occurrence} not found in PTX"
    lines.pop(matches[occurrence])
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


@pytest.mark.host_only(100)
def test_frost_fprop_beta_source_release_rendering(tmp_path) -> None:
    """Verify Rule 11 sC_in load->store->fence->barrier->arrive ordering on beta-enabled kernels, including split-band cfgC."""
    # cfgA: 1-CTA local (warp 4x1, 32x32b LDTM -> 32 TMEM words, 4 x ld.shared.v4.b32 = 16 BF16x2 source words).
    local_dir = tmp_path / "cta1_128x128_beta"
    local_dir.mkdir()
    local_ptx = dump_compiled_ptx(
        local_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), has_beta=True)',
    )
    _assert_tmem_release_order(local_ptx, sites=1, words=32)
    _assert_source_stage_release_order(local_ptx, sites=1, loaded_words=16)

    # cfgB: 1-CTA half-row split (warp 4x1, 16x32bx2 LDTM -> 16 TMEM words, 2 x ld.shared.v4.b32 = 8 source words).
    half_dir = tmp_path / "cta1_64x64_beta"
    half_dir.mkdir()
    half_ptx = dump_compiled_ptx(
        half_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_64x64x128_64x64x32_cluster1x1_1ctamma"), has_beta=True)',
    )
    _assert_tmem_release_order(half_ptx, sites=1, words=16)
    _assert_source_stage_release_order(half_ptx, sites=1, loaded_words=8)

    # cfgC: 2-CTA split-band datapath (warp 2x2: warps 0/1 band 0, warps 2/3 band 1; all 4 warps synchronize before warp 0 arrives).
    split_dir = tmp_path / "cta2_64x128_beta_split_band"
    split_dir.mkdir()
    split_ptx = dump_compiled_ptx(
        split_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        'from cudnn.conv.frost.tile_config import by_name; compile(tile_config=by_name("CONFIG_sm100_64x128x128_64x128x32_cluster2x1_2ctamma"), has_alpha=True, has_beta=True)',
    )
    split_tmem = _assert_tmem_release_order(split_ptx, sites=1, words=32)
    assert split_tmem[0].text.split()[0] in _CTA_RELEASE_ARRIVE_OPCODES, split_tmem[0].text
    split_src = _assert_source_stage_release_order(split_ptx, sites=1, loaded_words=16)
    # Split-band producer (warp 6) issues two im2col source TMA loads per expect_tx (one per N-band).
    assert split_ptx.count("cp.async.bulk.tensor.5d.shared::cta.global.im2col") >= 2

    # C96 four-output schedule with beta (4 TMEM releases + 4 sC_in source releases).
    c96_dir = tmp_path / "c96_4out_beta"
    c96_dir.mkdir()
    c96_ptx = dump_compiled_ptx(
        c96_dir,
        "cudnn.conv.frost.templates.sm100_conv_fprop",
        "compile(ncdhw=(1, 96, 4, 16, 16), ktrs=(96, 3, 3, 3), lower_padding_dhw=(2, 1, 1), upper_padding_dhw=(0, 1, 1), has_beta=True)",
    )
    _assert_tmem_release_order(c96_ptx, sites=4, words=32)
    c96_src = _assert_source_stage_release_order(c96_ptx, sites=4, loaded_words=16)

    # Negative controls on captured split-band and C96 PTX: breaking consumption,
    # proxy fence, or 4-warp epilogue barrier ordering before sC_in arrive must fail.
    split_lines = split_ptx.splitlines()
    split_fence_line = next(i for i, line in enumerate(split_lines, 1) if "fence.proxy.async.shared::cta;" in line)
    split_bar_line = next(i for i in range(split_fence_line + 1, split_src[0].line) if _EPI_BARRIER_RE.search(split_lines[i - 1]))
    with pytest.raises(AssertionError, match="fence.proxy.async.shared::cta"):
        _assert_source_stage_release_order(_move_line_past(split_ptx, "fence.proxy.async.shared::cta;", split_bar_line), sites=1, loaded_words=16)
    with pytest.raises(AssertionError, match="barrier.sync 2, 128"):
        _assert_source_stage_release_order(_move_line_past(split_ptx, split_lines[split_bar_line - 1].strip(), split_src[0].line), sites=1, loaded_words=16)
    with pytest.raises(AssertionError, match="not before fence.proxy.async.shared::cta"):
        _assert_source_stage_release_order(_move_line_past(split_ptx, "ld.shared.v4.b32", split_fence_line), sites=1, loaded_words=16)
    with pytest.raises(AssertionError, match="not consumed by a st.shared store"):
        _assert_source_stage_release_order(_delete_line(split_ptx, "st.shared.v4.b32"), sites=1, loaded_words=16)
    with pytest.raises(AssertionError, match="fence.proxy.async.shared::cta"):
        _assert_source_stage_release_order(_move_line_past(c96_ptx, "fence.proxy.async.shared::cta;", c96_src[2].line, occurrence=2), sites=4, loaded_words=16)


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
            lambda: compiled(a_view, b_view, c_view, stream, *conv_params, None, None, None, None),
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
