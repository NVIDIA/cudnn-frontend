# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile SM120 general forward kernels and check warpgroup register release, and TMA fences."""

import json
import os
import pathlib
import re
import subprocess
import sys

import pytest
from frost_test_utils import arch_known_to_the_dsl, nvdisasm_candidates, requires_dsl
from service_register_release_checks import _assert_service_guard

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.cpu_only_test]

_ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+(\S+)\s*\(")
_SETMAXNREG_RE = re.compile(r"\bsetmaxnreg\.(inc|dec)\.sync\.aligned\.u32\s+(\d+)\s*;")
_ARRIVE_RE = re.compile(r"^\s*(?:@!?%\w+\s+)?(?:bar|barrier)\.(?:cta\.)?arrive(?:\.aligned)?\s+(2|3),\s*(\d+)\s*;", re.M)
_ASYNC_FENCE_RE = re.compile(r"^\s*fence\.proxy\.async\.shared::cta\s*;", re.M)
_VOLATILE_STORE_RE = re.compile(r"\bst\.volatile\.shared\.b32\b")
_SHARED_LOAD_RE = re.compile(r"\b(?:ldmatrix\.|ld\.shared\b)")
_SASS_SECTION_RE = re.compile(r"^\s*\.section\s+\.text\.", re.M)
_SASS_DEALLOC_RE = re.compile(r"\bUSETMAXREG\.DEALLOC(?:\.\w+)*\b")
_SASS_TRY_ALLOC_RE = re.compile(r"\bUSETMAXREG\.TRY_ALLOC(?:\.\w+)*\b")
_SASS_ADDR_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/")
_SASS_LABEL_RE = re.compile(r"^\s*(\.L_\w+):")
_SASS_BRA_RE = re.compile(r"\bBRA(?:\.\w+)*\b[^;]*?(?:\(\s*(\.L_\w+)\s*\)|0x([0-9a-fA-F]+))")


def _check_tma_stage_arrivals(body, threads, *, expect_fence):
    """Every K/V stage arrival (barriers 2 and 3) must follow a fence (TMA) or volatile store (cp.async) after the last shared load."""
    arrivals = list(_ARRIVE_RE.finditer(body))
    assert arrivals, "missing bar_k_consumed / bar_v_consumed arrivals"
    seen = {int(match.group(1)) for match in arrivals}
    assert seen == {2, 3}, f"expected arrivals on barriers 2 and 3, got {seen}"
    prev_end = 0
    for match in arrivals:
        assert int(match.group(2)) == threads, match.group()
        segment = body[prev_end : match.start()]
        loads = list(_SHARED_LOAD_RE.finditer(segment))
        assert loads, f"missing shared load before {match.group().strip()}"
        last_load = loads[-1].start()
        if expect_fence:
            assert _ASYNC_FENCE_RE.search(segment, last_load), f"missing fence.proxy.async.shared::cta after final shared load before {match.group().strip()}"
        else:
            assert _VOLATILE_STORE_RE.search(segment, last_load), f"missing st.volatile.shared.b32 after final shared load before {match.group().strip()}"
        prev_end = match.end()


def _check_sass_register_release_outside_loops(section):
    """The common service release must precede all backward branch loops."""
    deallocs = list(_SASS_DEALLOC_RE.finditer(section))
    try_allocs = list(_SASS_TRY_ALLOC_RE.finditer(section))
    assert len(deallocs) == 1, f"expected 1 USETMAXREG.DEALLOC, found {len(deallocs)}"
    assert len(try_allocs) == 1, f"expected 1 USETMAXREG.TRY_ALLOC, found {len(try_allocs)}"
    labels = {}
    pending = []
    lines = section.splitlines()
    for line in lines:
        label_m = _SASS_LABEL_RE.search(line)
        if label_m:
            pending.append(label_m.group(1))
        addr_m = _SASS_ADDR_RE.search(line)
        if addr_m:
            addr = int(addr_m.group(1), 16)
            labels.update((label, addr) for label in pending)
            pending.clear()
    loops = []
    for line in lines:
        addr_m = _SASS_ADDR_RE.search(line)
        if not addr_m or not re.search(r"\bBRA(?:\.\w+)*\b", line):
            continue
        bra_m = _SASS_BRA_RE.search(line)
        assert bra_m, f"unrecognized SASS branch: {line}"
        target = labels[bra_m.group(1)] if bra_m.group(1) else int(bra_m.group(2), 16)
        addr = int(addr_m.group(1), 16)
        if target < addr:
            loops.append((target, addr))
    assert loops, "no SASS loop back-edge found"
    match = deallocs[0]
    line_start = section.rfind("\n", 0, match.start()) + 1
    line_end = section.find("\n", match.end())
    line = section[line_start : len(section) if line_end < 0 else line_end]
    addr_m = _SASS_ADDR_RE.search(line)
    assert addr_m, f"missing SASS offset for DEALLOC: {line}"
    addr = int(addr_m.group(1), 16)
    assert not any(lo <= addr <= hi for lo, hi in loops), f"USETMAXREG.DEALLOC at {hex(addr)} lies inside a loop back-edge: {loops}"


def _check_sass_tma_fences(section):
    """Check the assembled instructions retain the fence before each TMA credit."""
    last_load = last_fence = -1
    arrivals = 0
    for index, line in enumerate(section.splitlines()):
        if re.search(r"\b(?:LDS|LDSM)(?:\.|\s)", line):
            last_load = index
        if "FENCE.VIEW.ASYNC.S" in line:
            last_fence = index
        if re.search(r"\bBAR\.ARV\s+0x[23]\b", line):
            arrivals += 1
            assert 0 <= last_load < last_fence, f"stage credit without a fence after the last shared load: {line}"
    assert arrivals, "missing K/V stage credits in SASS"


_PROBE = r"""
import json, sys
from cudnn.sdpa.fwd.api_dsl import _load_kernel_template
from cudnn.sdpa.fwd.config_sm120 import TemplateParams, register_budgets

template, kwargs = sys.argv[1], json.loads(sys.argv[2])
params = TemplateParams(**kwargs)
mod = _load_kernel_template(template, params, tag="sm120_fwd_barriers")
mod.compile((12, 0))
load_regs, compute_regs = register_budgets(params.q_tile)
print("META", json.dumps({"load_regs": load_regs, "compute_regs": compute_regs}))
"""

_CASES = [
    pytest.param("sm120/f16_general/kernel.py", dict(dtype_qkv=2, dtype_o=2, q_tile=128, kv_tile=128), id="f16-dense-q128"),
    pytest.param("sm120/f16_general/kernel.py", dict(dtype_qkv=2, dtype_o=2, q_tile=64, kv_tile=128), id="f16-dense-q64"),
    pytest.param(
        "sm120/f16_general/kernel.py", dict(dtype_qkv=2, dtype_o=2, q_tile=128, kv_tile=128, thd_varlen=True, seq_kv_lens_present=True), id="f16-thd-q128"
    ),
    pytest.param("sm120/f16_general/kernel.py", dict(dtype_qkv=2, dtype_o=2, q_tile=128, kv_tile=128, page_size=16), id="f16-paged-q128"),
    pytest.param("sm120/fp8_general/kernel.py", dict(dtype_qkv=0, dtype_o=1, q_tile=128, kv_tile=128), id="fp8-dense-q128"),
    pytest.param("sm120/fp8_general/kernel.py", dict(dtype_qkv=0, dtype_o=1, q_tile=64, kv_tile=128), id="fp8-dense-q64"),
    pytest.param(
        "sm120/fp8_general/kernel.py", dict(dtype_qkv=0, dtype_o=1, q_tile=128, kv_tile=128, thd_varlen=True, seq_kv_lens_present=True), id="fp8-thd-q128"
    ),
    pytest.param("sm120/fp8_general/kernel.py", dict(dtype_qkv=0, dtype_o=1, q_tile=128, kv_tile=128, page_size=16), id="fp8-paged-q128"),
    pytest.param("sm120/mxfp8_general/kernel.py", dict(dtype_qkv=0, dtype_o=1, q_tile=128, kv_tile=128), id="mxfp8-dense-q128"),
    pytest.param("sm120/mxfp8_general/kernel.py", dict(dtype_qkv=0, dtype_o=1, q_tile=64, kv_tile=128), id="mxfp8-dense-q64"),
    pytest.param(
        "sm120/mxfp8_general/kernel.py", dict(dtype_qkv=0, dtype_o=1, q_tile=128, kv_tile=128, thd_varlen=True, seq_kv_lens_present=True), id="mxfp8-thd-q128"
    ),
]


@pytest.mark.host_only(120)
@pytest.mark.parametrize("template,kwargs", _CASES)
def test_sm120_fwd_register_release_and_tma_fences(template, kwargs, tmp_path):
    """Compile without a GPU or caches. Verify Rule S13, common service release, and Rule 11 stage releases."""
    if not arch_known_to_the_dsl("sm_120a"):
        pytest.skip("sm_120a not supported by installed CuTe DSL")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        CUTE_DSL_ARCH="sm_120a",
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP_PTX="1",
        CUTE_DSL_KEEP_CUBIN="1",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    proc = subprocess.run([sys.executable, "-c", _PROBE, template, json.dumps(kwargs)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    meta_line = next(line for line in proc.stdout.splitlines() if line.startswith("META "))
    meta = json.loads(meta_line[5:])
    load_regs = str(meta["load_regs"])
    compute_regs = str(meta["compute_regs"])

    q_tile = kwargs["q_tile"]
    load_warp_id = 8 if q_tile == 128 else 4
    num_warps = 12 if q_tile == 128 else 8
    is_f16_paged = "f16_general" in template and kwargs.get("page_size", 0) > 0
    num_load_warps = 4 if is_f16_paged else 1
    threads_kv_pipeline = (load_warp_id + num_load_warps) * 32

    ptx_files = sorted(pathlib.Path(tmp_path).glob("*.ptx"))
    assert ptx_files, f"no PTX emitted in {tmp_path}"
    entries = {}
    for path in ptx_files:
        text = path.read_text(encoding="utf-8")
        matches = list(_ENTRY_RE.finditer(text))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            entries[match.group(1)] = text[match.end() : end]

    (body,) = [body for name, body in entries.items() if "SM120Fused" in name]
    assert _SETMAXNREG_RE.findall(body) == [("dec", load_regs), ("inc", compute_regs)], _SETMAXNREG_RE.findall(body)
    _assert_service_guard(body, first_warp=load_warp_id, n_warps=num_warps)
    _check_tma_stage_arrivals(body, threads_kv_pipeline, expect_fence=not is_f16_paged)

    cubin_files = sorted(pathlib.Path(tmp_path).glob("*.cubin"))
    assert cubin_files, f"no cubin emitted in {tmp_path}"
    disasm = nvdisasm_candidates()
    if disasm:
        sections = []
        for path in cubin_files:
            sass = subprocess.run([disasm[0], str(path)], capture_output=True, text=True, check=True).stdout
            sections.extend(section for section in _SASS_SECTION_RE.split(sass)[1:] if "SM120Fused" in section.splitlines()[0])
        (fused,) = sections
        _check_sass_register_release_outside_loops(fused)
        if not is_f16_paged:
            _check_sass_tma_fences(fused)
