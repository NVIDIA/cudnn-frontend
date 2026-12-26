# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rule 11 proof for the SM120 d512_paired paged K/V stages that several warps refill (the D576/V512 flavor, whose Q does not
ride the K/V slab): compile each rendering without a GPU and check, in its disassembly, that every matrix load of a stage is
read before the barrier that lets the load warps refill it."""

import hashlib
import os
import pathlib
import re
import subprocess
import sys

import pytest
from frost_test_utils import arch_known_to_the_dsl, nvdisasm_candidates, requires_dsl, unread_matrix_loads

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.cpu_only_test]

_PROBE = r"""
import json, os, sys
import cudnn
from cudnn.frost.template_loader import load_template
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2, DTYPE_FP16
from cudnn.sdpa.fwd.config_sm120 import TemplateParams

spec = json.loads(sys.argv[1])
dtype = DTYPE_FP16 if spec["dtype"] == "fp16" else DTYPE_BF16
params = TemplateParams(
    dtype_qkv=dtype,
    dtype_o=dtype,
    window_right=0 if spec.get("causal", True) else None,
    bottom_right=spec.get("causal", True),
    window_left=spec.get("window_left"),
    has_sink=spec.get("sink", False),
    seq_kv_lens_present=spec.get("paged", True),
    q_tile=64,
    kv_tile=32,
    pack_gqa=spec["pack"],
    split_kv=spec["split"],
    page_size=64 if spec.get("paged", True) else 0,
    dtype_kv={"e4m3": DTYPE_E4M3, "e5m2": DTYPE_E5M2}.get(spec.get("kv"), -1),
    negate_scores=spec.get("neg", False),
)
path = os.path.join(os.path.dirname(cudnn.__file__), "sdpa/fwd/kernels/sm120/d512_f16_paired/kernel.py")
mod = load_template(path, params, tag=spec["tag"])
qh = 128 if spec["pack"] else 4
mod.compile(
    (12, 0),
    b=1,
    qh=qh,
    kh=1,
    sq=1 if spec.get("paged", True) else 128,
    skv=4096,
    d_qk=spec["d"][0],
    d_v=spec["d"][1],
    has_lse=spec["split"] > 1,
    prepared=True,
)
"""

_RENDERINGS = [
    dict(dtype="bf16", d=(576, 512), split=1, pack=True),
    dict(dtype="bf16", d=(576, 512), split=3, pack=True),
    dict(dtype="fp16", d=(576, 512), split=1, pack=False),
    dict(dtype="bf16", d=(576, 512), split=1, pack=True, window_left=21, sink=True),
    dict(dtype="fp16", d=(568, 504), split=3, pack=True),
    dict(dtype="bf16", d=(576, 512), split=1, pack=True, causal=False),
    dict(dtype="fp16", d=(576, 512), split=3, pack=False, causal=False),
    # FP8 K/V pages are widened through registers and shared-memory stores, not cp.async.
    dict(dtype="fp16", d=(576, 512), split=1, pack=True, kv="e4m3"),
    dict(dtype="bf16", d=(576, 512), split=3, pack=True, kv="e5m2"),
    # D512 loads Q by TMA into the K/V slab before handing it to K/V copies (Rule 11).
    dict(dtype="bf16", d=(512, 512), split=1, pack=True),
    dict(dtype="fp16", d=(512, 512), split=3, pack=True),
    dict(dtype="bf16", d=(512, 512), split=1, pack=False),
    dict(dtype="bf16", d=(512, 512), split=1, pack=True, window_left=21, sink=True),
    dict(dtype="fp16", d=(512, 512), split=3, pack=False, causal=False),
    dict(dtype="bf16", d=(512, 512), split=1, pack=True, kv="e4m3"),
    dict(dtype="bf16", d=(512, 512), split=3, pack=True, kv="e5m2"),
    dict(dtype="bf16", d=(512, 512), split=1, pack=True, neg=True),
    dict(dtype="bf16", d=(512, 512), split=1, pack=True, paged=False),
    dict(dtype="fp16", d=(512, 512), split=1, pack=False, paged=False),
    dict(dtype="bf16", d=(512, 512), split=1, pack=True, paged=False, neg=True),
]


def _sass(tmp_path, spec):
    """The disassembly of the d512_paired kernel's own cubin for ``spec``. Skips only where no nvdisasm decodes sm_120a."""
    import json

    if not arch_known_to_the_dsl("sm_120a"):
        pytest.skip("sm_120a not supported by installed CuTe DSL")
    # Short: the dumped cubin's name keeps only the head of the template tag.
    tag = "rel" + hashlib.md5(_id(spec).encode()).hexdigest()[:5]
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
    proc = subprocess.run([sys.executable, "-c", _PROBE, json.dumps({**spec, "tag": tag})], env=env, capture_output=True, text=True, timeout=1500)
    assert proc.returncode == 0, proc.stderr[-4000:]
    # The paged pointer or dense host of this rendering's template: one cubin, named for both.
    host_kind = "paged_host" if spec.get("paged", True) else "cutlass_host"
    cubins = [path for path in pathlib.Path(tmp_path).glob("*.cubin") if host_kind in path.name and tag in path.name]
    assert len(cubins) == 1, f"expected one {host_kind} cubin for {tag}, found {sorted(p.name for p in pathlib.Path(tmp_path).glob('*.cubin'))}"
    rejected = []
    for tool in nvdisasm_candidates():
        dis = subprocess.run([tool, "-c", str(cubins[0])], capture_output=True, text=True, timeout=300)
        if dis.returncode == 0 and dis.stdout.strip():
            sass = dis.stdout.splitlines()
            assert any(".text.cudnn_sdpa_fwd_sm120_d512_paired" in line for line in sass), f"{tool} decoded {cubins[0].name} without the kernel's text"
            return sass
        rejected.append(f"{tool}: {(dis.stderr.strip().splitlines() or [str(dis.returncode)])[-1]}")
    pytest.skip(f"no nvdisasm decodes sm_120a, so the release order is unverified here: {rejected}")


def _id(spec):
    name = f"{spec['dtype']}-d{spec['d'][0]}v{spec['d'][1]}-split{spec['split']}-{'pack' if spec['pack'] else 'unpacked'}"
    name += "-dense" if not spec.get("paged", True) else ""
    name += "-neg" if spec.get("neg") else ""
    name += f"-kv{spec['kv']}" if spec.get("kv") else ""
    return name + ("-swa-sink" if spec.get("sink") else "") + ("" if spec.get("causal", True) else "-noncausal")


@pytest.mark.host_only(120)
@pytest.mark.parametrize("spec", _RENDERINGS, ids=_id)
def test_paged_kv_stage_loads_read_before_release(spec, tmp_path):
    """The load warps refill a K or V stage after the consumed barrier (``bar_k_consumed`` / ``bar_v_consumed``; the shared-K/V
    tile's slot after ``bar_k_consumed`` behind PV), and D512 hands the Q-bearing slab to K/V after ``bar_compute_sync``, so
    every ``ldmatrix`` must have fed a consumer before that barrier on every path."""
    sass = _sass(tmp_path, spec)
    loads = sum(1 for line in sass if "LDSM" in line)
    assert loads >= 64, f"expected the QK and PV matrix loads, found {loads}"
    if spec.get("paged", True):
        if spec.get("kv"):
            assert any(re.search(r"\bSTS(\.|\s)", line) for line in sass), "expected the widened FP8 pages' shared-memory stores"
        else:
            assert "LDGSTS" in "\n".join(sass), "expected the paged cp.async copies in the rendering"
    else:
        assert "UTMALDG" in "\n".join(sass), "expected dense TMA loads in the rendering"
    if tuple(spec["d"]) == (576, 512) and not spec.get("kv"):
        # Exact D576/V512 over half K/V also compiles the shared-K/V tile, which the host picks per call: both are checked.
        sections = [line for line in sass if ".section" in line and ".text.cudnn_sdpa_fwd_sm120_d512_paired" in line]
        assert len(sections) == 2, f"expected the separate-V and shared-K/V renderings, found {len(sections)}"
        assert sum("SM120SharedKVForward" in line for line in sections) == 1, "expected one shared-K/V symbol"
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
    # A consumer under a predicate the load does not carry leaves the load unread on the predicate-false path.
    guarded_use, guarded_use_a = (line.replace("HMMA", "@P0 HMMA") for line in (use, use_a))
    assert unread_matrix_loads([load, guarded_use, guarded_use_a, bar]), "predicated consumers"
    guarded_load = load.replace("LDSM", "@P0 LDSM")
    assert unread_matrix_loads([guarded_load, guarded_use, guarded_use_a, bar]) == [], "load and consumers under one predicate"
    for rewrite in ("ISETP.NE.AND P0, PT, R2, RZ, PT", "IADD3 R30, P0, PT, R30, 0x1, RZ", "R2P PR, R30, 0x7f"):
        line = f"        /*0020*/                   {rewrite} ;"
        assert unread_matrix_loads([guarded_load, line, guarded_use, guarded_use_a, bar]), f"predicate rewritten by {rewrite}"
    reads_p0 = "        /*0020*/                   SEL R30, R31, RZ, P0 ;"
    assert unread_matrix_loads([guarded_load, reads_p0, guarded_use, guarded_use_a, bar]) == [], "a predicate source is not a write"
    # An address operand reads only the register it names, never the vector width of the access.
    for address_only in ("STS.128 [R12], R20", "LDS.128 R40, [R12]"):
        line = f"        /*0020*/                   {address_only} ;"
        assert unread_matrix_loads([load, line, bar, use, use_a]), address_only
