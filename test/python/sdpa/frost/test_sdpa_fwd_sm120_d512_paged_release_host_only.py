# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rule 11 proof for the SM120 d512_paired paged K/V stages that several warps refill (the D576/V512 flavor, whose Q does not
ride the K/V slab): compile each rendering without a GPU and check, in its disassembly, that every matrix load of a stage is
read before the barrier that lets the load warps refill it."""

import os
import pathlib
import subprocess
import sys

import pytest
from frost_test_utils import arch_known_to_the_dsl, nvdisasm_candidates, requires_dsl, unread_matrix_loads

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.cpu_only_test]

_PROBE = r"""
import json, os, sys
import cudnn
from cudnn.frost.template_loader import load_template
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_FP16
from cudnn.sdpa.fwd.config_sm120 import TemplateParams

spec = json.loads(sys.argv[1])
dtype = DTYPE_FP16 if spec["dtype"] == "fp16" else DTYPE_BF16
params = TemplateParams(
    dtype_qkv=dtype,
    dtype_o=dtype,
    window_right=0,
    bottom_right=True,
    window_left=spec.get("window_left"),
    has_sink=spec.get("sink", False),
    seq_kv_lens_present=True,
    q_tile=64,
    kv_tile=32,
    pack_gqa=spec["pack"],
    split_kv=spec["split"],
    page_size=64,
)
path = os.path.join(os.path.dirname(cudnn.__file__), "sdpa/fwd/kernels/sm120/d512_f16_paired/kernel.py")
mod = load_template(path, params, tag="sm120_d512_paged_release")
qh = 128 if spec["pack"] else 4
mod.compile((12, 0), b=1, qh=qh, kh=1, sq=1, skv=4096, d_qk=spec["d"][0], d_v=spec["d"][1], has_lse=spec["split"] > 1, prepared=True)
"""

_RENDERINGS = [
    dict(dtype="bf16", d=(576, 512), split=1, pack=True),
    dict(dtype="bf16", d=(576, 512), split=3, pack=True),
    dict(dtype="fp16", d=(576, 512), split=1, pack=False),
    dict(dtype="bf16", d=(576, 512), split=1, pack=True, window_left=21, sink=True),
    dict(dtype="fp16", d=(568, 504), split=3, pack=True),
]


def _sass(tmp_path, spec):
    import json

    if not arch_known_to_the_dsl("sm_120a"):
        pytest.skip("sm_120a not supported by installed CuTe DSL")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        CUTE_DSL_ARCH="sm_120a",
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP_CUBIN="1",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    proc = subprocess.run([sys.executable, "-c", _PROBE, json.dumps(spec)], env=env, capture_output=True, text=True, timeout=1500)
    assert proc.returncode == 0, proc.stderr[-4000:]
    cubins = sorted(pathlib.Path(tmp_path).glob("*.cubin"))
    assert cubins, f"no cubin emitted in {tmp_path}"
    for tool in nvdisasm_candidates():
        dis = subprocess.run([tool, "-c", str(cubins[-1])], capture_output=True, text=True, timeout=300)
        if dis.returncode == 0 and "LDSM" in dis.stdout:
            return dis.stdout.splitlines()
    pytest.skip("no nvdisasm decodes sm_120a: the release order is unverified here")


@pytest.mark.host_only(120)
@pytest.mark.parametrize(
    "spec",
    _RENDERINGS,
    ids=lambda s: f"{s['dtype']}-d{s['d'][0]}-split{s['split']}-{'pack' if s['pack'] else 'unpacked'}" + ("-swa-sink" if s.get("sink") else ""),
)
def test_paged_kv_stage_loads_read_before_release(spec, tmp_path):
    """The load warps refill a K or V stage after the consumed barrier (``bar_k_consumed`` / ``bar_v_consumed``; the shared-K/V
    tile's slot after ``bar_k_consumed`` behind PV), so every ``ldmatrix`` of the stage must have fed its MMA in front of that
    barrier on every path."""
    sass = _sass(tmp_path, spec)
    loads = sum(1 for line in sass if "LDSM" in line)
    assert loads >= 64, f"expected the QK and PV matrix loads, found {loads}"
    assert "LDGSTS" in "\n".join(sass), "expected the paged cp.async copies in the rendering"
    if tuple(spec["d"]) == (576, 512):
        # Exact D576/V512 also compiles the shared-K/V tile, which the host picks per call: both are checked.
        sections = sum(1 for line in sass if ".section" in line and ".text.cudnn_sdpa_fwd_sm120_d512_paired" in line)
        assert sections == 2, f"expected the separate-V and shared-K/V renderings, found {sections}"
    unread = unread_matrix_loads(sass)
    assert not unread, f"{len(unread)} of {loads} matrix loads are not read before a release:\n" + "\n".join(f"  {i} :: {r}" for i, r in unread[:20])


def test_detector_flags_a_load_left_unread_across_a_barrier():
    """Negative controls on hand-written disassembly: a barrier, an overwrite and a branch before the read."""
    load = "        /*0010*/                   LDSM.16.M88.4 R12, [R2] ;"
    use = "        /*0030*/                   HMMA.16816.F32.BF16 R20, R4, R14, R20 ;"
    use_a = "        /*0040*/                   HMMA.16816.F32.BF16 R24, R4, R12, R24 ;"
    bar = "        /*0020*/                   BAR.ARV 0x2, 0x100 ;"
    clobber = "        /*0020*/                   IMAD.MOV.U32 R13, RZ, RZ, 0x1 ;"
    branch = "        /*0020*/                   BRA `(.L_x_1) ;"
    assert unread_matrix_loads([load, use, use_a, bar]) == []
    for middle in (bar, clobber, branch):
        assert unread_matrix_loads([load, middle, use, use_a]), middle
    assert unread_matrix_loads([load, use, bar, use_a]), "R12/R13 read only after the barrier"
