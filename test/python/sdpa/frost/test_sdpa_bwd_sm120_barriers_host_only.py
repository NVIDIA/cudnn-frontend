# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile the SM120 backward chain and inspect the cross-warp barriers and register release."""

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
_BARRIER_RE = re.compile(r"^\s*(@!?%\w+\s+)?(bar|barrier)\.(?:cta\.)?(sync|arrive)(\.aligned)?\s+(\d+),\s*(\d+)\s*;", re.M)
_ASYNC_FENCE_RE = re.compile(r"^\s*fence\.proxy\.async\.shared::cta\s*;", re.M)
_SETMAXNREG_RE = re.compile(r"\bsetmaxnreg\.(inc|dec)\.sync\.aligned\.u32\s+(\d+)\s*;")
_SASS_SECTION_RE = re.compile(r"^\s*\.section\s+\.text\.", re.M)
_SASS_DEALLOC_RE = re.compile(r"\bUSETMAXREG\.DEALLOC(?:\.\w+)*\b")
_SASS_TRY_ALLOC_RE = re.compile(r"\bUSETMAXREG\.TRY_ALLOC(?:\.\w+)*\b")


def _check_pipeline(body, stages, threads, *, aligned=(), double_buffered=False):
    """Each cross-role sync has one producer and one consumer site in the generated loop."""
    sites = {stage: [] for stage in stages}
    compute = set()
    for match in _BARRIER_RE.finditer(body):
        pred, op, action, modifier, number, count = match.groups()
        number = int(number)
        if op == "bar" or modifier:
            compute.add((number, int(count)))
            continue
        assert not pred and action == "sync" and number in sites and int(count) == threads, match.group()
        sites[number].append(match.start())
    assert compute == {(number, 256) for number in aligned}
    assert all(len(pair) == 2 for pair in sites.values()), sites

    # The producer loop precedes the compute loop. Single-buffer credits follow
    # the last load. Double buffers are released at the next loop header.
    top = sites[stages[0]][1]
    assert all(pair[0] < top for pair in sites.values()), sites
    start = top
    for stage in stages[1:]:
        end = sites[stage][1]
        _check_release(body[start:end])
        start = end
    if double_buffered:
        # The dS store wait can branch around a warp-specific block before the sync.
        headers = set(re.findall(r"^([\w$]+):", body[sites[stages[0]][0] : top], re.M))
        branches = re.finditer(r"\bbra(?:\.uni)?\s+([\w$]+)\s*;", body[top:])
        back = next((branch for branch in branches if branch[1] in headers), None)
        assert back, "missing compute loop back-edge"
        _check_release(body[start : top + back.start()])


def _check_release(segment):
    load = segment.rfind("ldmatrix.")
    assert load >= 0 and _ASYNC_FENCE_RE.search(segment, load), "missing fence after the final matrix load"


_PROBE = r"""
import os, sys
import cudnn.sdpa.bwd.api_dsl as bwd_api
from cudnn.frost.template_loader import load_template
from cudnn.sdpa.bwd.config_sm120 import DTYPE_BF16, DTYPE_FP16, TemplateParams

d, mode = int(sys.argv[1]), sys.argv[2]
path = os.path.join(os.path.dirname(bwd_api.__file__), "kernels", bwd_api._SM120_KERNEL_FILE)
params = TemplateParams(
    dtype_qkv=DTYPE_FP16 if mode == "relay" else DTYPE_BF16,
    is_causal=True,
    causal_top_left=True,
    deterministic=mode != "atomic",
    det_2kernel=mode == "split",
)
mod = load_template(path, params, tag="sm120_bwd_barriers")
dv = 128 if mode == "split" and d == 192 else d
mod.compile((12, 0), b=1, qh=32, sq=1024, skv=1024, d_qk=d, d_v=dv, kvh=8)
"""


@pytest.mark.host_only(120)
@pytest.mark.parametrize(
    "d,mode",
    [(d, "atomic") for d in (32, 64, 128, 192, 256)] + [(128, "relay"), (256, "relay"), (128, "split"), (192, "split"), (256, "split")],
)
def test_sm120_bwd_subset_barriers_and_async_fences(d, mode, tmp_path):
    """Compile without a GPU or caches. Check the two roles and each stage they share."""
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
    proc = subprocess.run([sys.executable, "-c", _PROBE, str(d), mode], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]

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
    # With the default tiles D256 single-buffers both inputs. Smaller heads
    # double-buffer Q, and the two-kernel variant also double-buffers dO.
    stages = [3, 4, 5] if d == 256 else [3] if mode == "split" else [3, 4]
    _check_pipeline(body, stages, 288, aligned=[1, 2, 6] if mode != "atomic" else [1, 2], double_buffered=len(stages) < 3)
    if mode == "split":
        # Inspect the dQ entry compiled by the shipping host, including D128's eight compute warps.
        (dq,) = [body for name, body in entries.items() if "SM120DetDq" in name]
        threads = 288 if d == 128 else 160
        _check_pipeline(dq, [2], threads, double_buffered=True)
        # Negative controls on the emitted entry: one missing participant site,
        # an arrive without waiting, and a fence before the loads.
        for bad in (
            _BARRIER_RE.sub("", dq, count=1),
            _BARRIER_RE.sub(f"barrier.arrive 2, {threads};", dq, count=1),
            "fence.proxy.async.shared::cta;\n" + _ASYNC_FENCE_RE.sub("", dq),
        ):
            with pytest.raises(AssertionError):
                _check_pipeline(bad, [2], threads, double_buffered=True)
    assert _SETMAXNREG_RE.findall(body) == [("dec", "24"), ("inc", "240")]
    _assert_service_guard(body, first_warp=8, n_warps=12)

    cubin_files = sorted(pathlib.Path(tmp_path).glob("*.cubin"))
    assert cubin_files, f"no cubin emitted in {tmp_path}"
    disasm = nvdisasm_candidates()
    if disasm:
        sections = []
        for path in cubin_files:
            sass = subprocess.run([disasm[0], str(path)], capture_output=True, text=True, check=True).stdout
            sections.extend(section for section in _SASS_SECTION_RE.split(sass)[1:] if "SM120Fused" in section.splitlines()[0])
        (fused,) = sections
        assert len(_SASS_DEALLOC_RE.findall(fused)) == 1
        assert len(_SASS_TRY_ALLOC_RE.findall(fused)) == 1
