# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rule 11 and async-proxy release proof for SM120 d512_fp8_paired and d512_mxfp8_paired."""

import hashlib
import json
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
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2
from cudnn.sdpa.fwd.config_sm120 import TemplateParams

spec = json.loads(sys.argv[1])
in_dt = DTYPE_E4M3 if spec["dtype"] == "e4m3" else DTYPE_E5M2
out_dt = {"bf16": DTYPE_BF16, "e4m3": DTYPE_E4M3, "e5m2": DTYPE_E5M2}[spec["out"]]
params = TemplateParams(
    dtype_qkv=in_dt,
    dtype_o=out_dt,
    window_right=0 if spec.get("causal", True) else None,
    bottom_right=spec.get("causal", True),
    window_left=spec.get("window_left"),
    has_sink=spec.get("sink", False),
    seq_kv_lens_present=spec.get("padded", False) or spec.get("thd", False),
    thd_varlen=spec.get("thd", False),
    q_tile=64,
    kv_tile=64,
    pack_gqa=spec.get("pack", False),
    split_kv=spec.get("split", 1),
    negate_scores=spec.get("negate", False),
)
rel = "sdpa/fwd/kernels/sm120/d512_fp8_paired/kernel.py" if spec["body"] == "fp8" else "sdpa/fwd/kernels/sm120/d512_mxfp8_paired/kernel.py"
mod = load_template(os.path.join(os.path.dirname(cudnn.__file__), rel), params, tag=spec["tag"])
qh = 4 if spec.get("pack") else 2
kh = 1 if spec.get("pack") else 2
mod.compile(
    (12, 0),
    b=2 if spec.get("thd") else 1,
    qh=qh,
    kh=kh,
    sq=128 if spec.get("thd") else 1,
    skv=1,
    d_qk=spec["d"][0],
    d_v=spec["d"][1],
    has_lse=spec.get("split", 1) > 1 or True,
    prepared=True,
)
"""

_RENDERINGS = [
    dict(body="fp8", dtype="e4m3", out="bf16", d=(512, 512), causal=True),
    dict(body="fp8", dtype="e5m2", out="e4m3", d=(512, 512), causal=False, negate=True),
    dict(body="fp8", dtype="e4m3", out="bf16", d=(384, 320), causal=True, pack=True, split=3),
    dict(body="fp8", dtype="e4m3", out="bf16", d=(512, 512), causal=True, window_left=21, sink=True, padded=True),
    dict(body="fp8", dtype="e4m3", out="bf16", d=(512, 512), causal=True, thd=True),
    dict(body="mxfp8", dtype="e4m3", out="bf16", d=(512, 512), causal=True),
    dict(body="mxfp8", dtype="e5m2", out="e5m2", d=(512, 512), causal=False, negate=True),
    dict(body="mxfp8", dtype="e4m3", out="bf16", d=(384, 320), causal=True, pack=True, split=3),
    dict(body="mxfp8", dtype="e4m3", out="bf16", d=(512, 512), causal=True, window_left=21, sink=True, padded=True),
    dict(body="mxfp8", dtype="e4m3", out="bf16", d=(512, 512), causal=True, thd=True),
]


def _id(spec):
    parts = [spec["body"], spec["dtype"], spec["out"], f"d{spec['d'][0]}v{spec['d'][1]}"]
    if not spec.get("causal", True):
        parts.append("noncausal")
    if spec.get("pack"):
        parts.append("pack")
    if spec.get("split", 1) > 1:
        parts.append(f"split{spec['split']}")
    if spec.get("negate"):
        parts.append("neg")
    if spec.get("window_left") is not None:
        parts.append(f"w{spec['window_left']}")
    if spec.get("sink"):
        parts.append("sink")
    if spec.get("padded"):
        parts.append("pad")
    if spec.get("thd"):
        parts.append("thd")
    return "-".join(parts)


def unfenced_stage_releases(sass_lines) -> list:
    """Return ``(block_idx, bar_id, last_load)`` for stage release barriers reachable from an unfenced shared load.

    Tracks CFG reachability across labels and ``BRA`` targets within each main kernel section, and ignores
    always-false scheduling ops (``@!PT`` / ``@!UPT``) and epilogue ``LDS.128`` reads.
    """
    sections = []
    cur = None
    for idx, line in enumerate(sass_lines):
        if ".section" in line:
            if cur is not None:
                sections.append(cur)
            cur = [] if "SM120FusedMultiHeadAttentionForward" in line else None
            continue
        if cur is None:
            continue
        stripped = line.strip()
        lbl = re.match(r"^(\.L[\w.]+):$", stripped)
        if lbl:
            cur.append(("label", idx, lbl.group(1)))
            continue
        m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
        if not m:
            continue
        body = m.group(1).strip()
        g = re.match(r"^(@!?U?P[T\d]+)\s+(.*)$", body)
        guard, ins = (g.group(1), g.group(2)) if g else (None, body)
        if guard in ("@!PT", "@!UPT"):
            continue
        cur.append(("ins", idx, None if guard in ("@PT", "@UPT") else guard, ins))
    if cur is not None:
        sections.append(cur)

    found = []
    for items in sections:
        # Build basic blocks split at labels and branches/exits.
        blocks = []
        label_to_bb = {}
        cur_bb = []

        for item in items:
            if item[0] == "label":
                if cur_bb:
                    blocks.append(cur_bb)
                    cur_bb = []
                label_to_bb[item[2]] = len(blocks)
            else:
                cur_bb.append(item)
                op = item[3].partition(" ")[0]
                if op.startswith(("BRA", "EXIT", "RET")):
                    blocks.append(cur_bb)
                    cur_bb = []
        if cur_bb:
            blocks.append(cur_bb)
        if not blocks:
            continue

        # Build successor edges.
        succ = [[] for _ in blocks]
        for bi, bb in enumerate(blocks):
            _, _, guard, last_ins = bb[-1]
            op, _, rest = last_ins.partition(" ")
            if op.startswith(("EXIT", "RET")):
                continue
            if op.startswith("BRA"):
                tm = re.search(r"(\.L[\w.]+)", rest)
                if tm and tm.group(1) in label_to_bb:
                    succ[bi].append(label_to_bb[tm.group(1)])
                if guard is not None and bi + 1 < len(blocks):
                    succ[bi].append(bi + 1)
            elif bi + 1 < len(blocks):
                succ[bi].append(bi + 1)

        # Dataflow: state is None (clean) or (idx, op) of an unfenced load reaching entry/exit.
        in_state = [None] * len(blocks)
        work = [0]
        seen_out = [None] * len(blocks)
        while work:
            bi = work.pop()
            st = in_state[bi]
            for _, idx, _, ins in blocks[bi]:
                op = ins.partition(" ")[0]
                if op.startswith("LDSM") or (op.startswith(("LDS.", "LDS")) and ".128" not in op):
                    st = (idx, op)
                elif op.startswith("FENCE.VIEW.ASYNC"):
                    st = None
            if st is not None and seen_out[bi] is None:
                seen_out[bi] = st
                for nb in succ[bi]:
                    if in_state[nb] is None:
                        in_state[nb] = st
                        work.append(nb)

        for bi, bb in enumerate(blocks):
            st = in_state[bi]
            for _, idx, _, ins in bb:
                op, _, rest = ins.partition(" ")
                if op.startswith("LDSM") or (op.startswith(("LDS.", "LDS")) and ".128" not in op):
                    st = (idx, op)
                elif op.startswith("FENCE.VIEW.ASYNC"):
                    st = None
                elif op.startswith(("BAR.SYNC", "BAR.ARV")):
                    bar_id = rest.split(",", 1)[0].strip()
                    if bar_id in ("0x1", "0x2", "0x3") and st is not None:
                        found.append((idx, bar_id, st))
    return found


def _sass(tmp_path, spec):
    if not arch_known_to_the_dsl("sm_120a"):
        pytest.skip("sm_120a not supported by installed CuTe DSL")
    tag = "r11" + hashlib.md5(_id(spec).encode()).hexdigest()[:5]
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
    want_host = "fp8_host" if spec["body"] == "fp8" else "host"
    cubins = [path for path in pathlib.Path(tmp_path).glob("*.cubin") if want_host in path.name]
    assert len(cubins) == 1, f"expected one cubin for {tag}, found {sorted(p.name for p in pathlib.Path(tmp_path).glob('*.cubin'))}"
    rejected = []
    marker = f".text.cudnn_sdpa_fwd_sm120_d512_{spec['body']}_paired"
    for tool in nvdisasm_candidates():
        dis = subprocess.run([tool, "-c", str(cubins[0])], capture_output=True, text=True, timeout=300)
        if dis.returncode == 0 and dis.stdout.strip():
            sass = dis.stdout.splitlines()
            assert any(marker in line for line in sass), f"{tool} decoded {cubins[0].name} without {marker}"
            return sass
        rejected.append(f"{tool}: {(dis.stderr.strip().splitlines() or [str(dis.returncode)])[-1]}")
    pytest.skip(f"no nvdisasm decodes sm_120a, so the release order is unverified here: {rejected}")


@pytest.mark.host_only(120)
@pytest.mark.parametrize("spec", _RENDERINGS, ids=_id)
def test_d512_fp8_mxfp8_loads_consumed_and_fenced_before_release(spec, tmp_path):
    sass = _sass(tmp_path, spec)
    loads = sum(1 for line in sass if "LDSM" in line)
    assert loads >= 32, f"expected QK/PV matrix loads, found {loads}"
    unread = unread_matrix_loads(sass)
    assert not unread, f"{len(unread)} of {loads} matrix loads unread before release:\n" + "\n".join(f"  {i} :: {r}" for i, r in unread[:20])
    unfenced = unfenced_stage_releases(sass)
    assert not unfenced, f"{len(unfenced)} stage release barriers lack FENCE.VIEW.ASYNC.S: {unfenced[:10]}"


def test_qmma_and_async_fence_detectors():
    """Negative controls for QMMA.16832 / QMMA.SF.16832 operand widths and missing async-proxy fences."""
    ld_q = "        /*0010*/                   LDSM.16.M88.4 R52, [R2] ;"
    qmma = "        /*0020*/                   QMMA.16832.F32.E4M3.E4M3 R16, R52, R12, RZ ;"
    qmma_sf = "        /*0020*/                   QMMA.SF.16832.F32.E4M3.E4M3.E8 R16, R52, R12, RZ, R0, R51, URZ ;"
    fence = "        /*0030*/                   FENCE.VIEW.ASYNC.S ;"
    bar = "        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x1, 0x100 ;"
    assert unread_matrix_loads([ld_q, qmma, fence, bar]) == []
    assert unread_matrix_loads([ld_q, qmma_sf, fence, bar]) == []
    assert unread_matrix_loads([ld_q, bar, qmma])
    assert unread_matrix_loads([ld_q, bar, qmma_sf])
    sec = ".section .text.cudnn_sdpa_fwd_sm120_d512_fp8_paired_kernel_SM120FusedMultiHeadAttentionForward"
    assert unfenced_stage_releases([sec, ld_q, qmma, fence, bar]) == []
    assert unfenced_stage_releases([sec, ld_q, qmma, bar]) == [(3, "0x1", (1, "LDSM.16.M88.4"))]
    lds_sf = "        /*0010*/                   LDS.U8 R4, [R6] ;"
    bar_v = "        /*0040*/                   BAR.ARV 0x3, 0x100 ;"
    assert unfenced_stage_releases([sec, lds_sf, bar_v]) == [(2, "0x3", (1, "LDS.U8"))]
    assert unfenced_stage_releases([sec, lds_sf, fence, bar_v]) == []
    lds_o = "        /*0010*/                   LDS.128 R4, [R6] ;"
    assert unfenced_stage_releases([sec, lds_o, bar]) == []
    dead_lds = "        /*0010*/              @!PT LDS RZ, [RZ] ;"
    assert unfenced_stage_releases([sec, dead_lds, bar_v]) == []
    # Warp 0's branch-local LDS after the fence must not taint the branch target carrying BAR.ARV.
    branch_around = [
        sec,
        ld_q,
        fence,
        "        /*0035*/               @P0 BRA `(.L_x_arv) ;",
        "        /*0036*/                   BAR.SYNC.DEFER_BLOCKING 0x2, 0x100 ;",
        "        /*0037*/                   LDS R4, [R6] ;",
        "        /*0038*/                   BRA `(.L_x_done) ;",
        ".L_x_arv:",
        "        /*0039*/                   BAR.ARV 0x2, 0x100 ;",
        ".L_x_done:",
        "        /*0040*/                   EXIT ;",
    ]
    assert unfenced_stage_releases(branch_around) == []
    # Conversely, an unfenced load before the branch reaches both BAR.SYNC and BAR.ARV.
    unfenced_branch = [branch_around[0], branch_around[1]] + branch_around[3:]
    assert [b for _, b, _ in unfenced_stage_releases(unfenced_branch)] == ["0x2", "0x2"]
