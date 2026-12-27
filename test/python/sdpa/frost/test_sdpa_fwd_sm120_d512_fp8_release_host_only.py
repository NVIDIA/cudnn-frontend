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
    has_lse=True,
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


def _parse_kernel_sections(sass_lines, *, allow_unsectioned: bool = False):
    sections = []
    cur = None
    saw_section = False
    for idx, line in enumerate(sass_lines):
        if ".section" in line:
            saw_section = True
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
    if allow_unsectioned and not saw_section:
        items = []
        for idx, line in enumerate(sass_lines):
            stripped = line.strip()
            lbl = re.match(r"^(\.L[\w.]+):$", stripped)
            if lbl:
                items.append(("label", idx, lbl.group(1)))
                continue
            m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
            if not m:
                continue
            body = m.group(1).strip()
            g = re.match(r"^(@!?U?P[T\d]+)\s+(.*)$", body)
            guard, ins = (g.group(1), g.group(2)) if g else (None, body)
            if guard in ("@!PT", "@!UPT"):
                continue
            items.append(("ins", idx, None if guard in ("@PT", "@UPT") else guard, ins))
        if items:
            sections.append(items)
    return sections


def _build_cfg(items):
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
    succ = [[] for _ in blocks]
    for bi, bb in enumerate(blocks):
        _, _, guard, last_ins = bb[-1]
        op, _, rest = last_ins.partition(" ")
        if op.startswith(("EXIT", "RET")):
            if guard is not None and bi + 1 < len(blocks):
                succ[bi].append(bi + 1)
            continue
        if op.startswith("BRA"):
            tm = re.search(r"(\.L[\w.]+)", rest)
            if tm and tm.group(1) in label_to_bb:
                succ[bi].append(label_to_bb[tm.group(1)])
            # Predicated BRA or conditional BRA.U UPx, (.L_target) can fall through.
            if (guard is not None or "," in rest) and bi + 1 < len(blocks):
                succ[bi].append(bi + 1)
        elif bi + 1 < len(blocks):
            succ[bi].append(bi + 1)
    return blocks, succ


def unfenced_stage_releases(sass_lines, stats: dict | None = None) -> list:
    """Return ``(idx, bar_id, kinds)`` for stage release barriers reachable from an unfenced shared load.

    Tracks CFG reachability across labels, predicated ``EXIT``/``RET``/``BRA``, and conditional ``BRA.U``
    within each main kernel section. Unpredicated ``FENCE.VIEW.ASYNC`` clears both ``ldsm`` and ``lds``;
    barrier ``0x1`` requires ``ldsm`` fenced (so epilogue ``LDS.128`` and THD ``_slot`` loads do not
    false-positive), while ``0x2`` and ``0x3`` require both fenced. When ``stats`` is given, populates
    ``stats["sections"]`` and ``stats["bar_counts"]`` for reachable barriers.
    """
    if stats is not None:
        stats.setdefault("sections", 0)
        stats.setdefault("bar_counts", {})
    sections = _parse_kernel_sections(sass_lines)

    def _step(st, guard, ins):
        op = ins.partition(" ")[0]
        if op.startswith("LDSM"):
            return st | {"ldsm"}
        if op.startswith("LDS"):
            return st | {"lds"}
        if op.startswith("FENCE.VIEW.ASYNC") and guard is None:
            return frozenset()
        return st

    found = []
    for items in sections:
        blocks, succ = _build_cfg(items)
        if not blocks:
            continue
        if stats is not None:
            stats["sections"] += 1

        # Monotone union fixpoint over reachable blocks starting with clean block 0.
        in_state = [None] * len(blocks)
        in_state[0] = frozenset()
        work = [0]
        while work:
            bi = work.pop()
            st = in_state[bi]
            for _, _, guard, ins in blocks[bi]:
                st = _step(st, guard, ins)
            for nb in succ[bi]:
                prev = in_state[nb]
                nxt = st if prev is None else (prev | st)
                if prev is None or nxt != prev:
                    in_state[nb] = nxt
                    work.append(nb)

        for bi, bb in enumerate(blocks):
            st = in_state[bi]
            if st is None:
                continue
            for _, idx, guard, ins in bb:
                op, _, rest = ins.partition(" ")
                if op.startswith(("BAR.SYNC", "BAR.ARV")):
                    bar_id = rest.split(",", 1)[0].strip()
                    if stats is not None and bar_id in ("0x1", "0x2", "0x3"):
                        stats["bar_counts"][bar_id] = stats["bar_counts"].get(bar_id, 0) + 1
                    hit = st & {"ldsm"} if bar_id == "0x1" else st if bar_id in ("0x2", "0x3") else frozenset()
                    if hit:
                        found.append((idx, bar_id, tuple(sorted(hit))))
                else:
                    st = _step(st, guard, ins)
    return found


def unread_pair_lds_loads(sass_lines) -> list:
    """Return ``(idx, reason)`` for any ``LDS`` destination register still unread at a 0x40 pair barrier.

    Tracks ``(reg, load_guard)`` pairs across CFG branches without clearing on overwrite, so both
    branch-bypass and clobber-before-read paths fail conservatively. A predicated read only clears
    a pending register loaded under the exact same guard while that predicate remains unmodified.
    """
    sections = _parse_kernel_sections(sass_lines, allow_unsectioned=True)

    def _pred_reg(guard):
        return guard.lstrip("@!") if guard else None

    def _written_preds(op, ops):
        if op.startswith(("FSEL", "SEL", "ST", "RED", "ATOM", "BAR", "BRA", "EXIT", "RET", "BSYNC", "WARPSYNC")):
            return set()
        if op.startswith("R2P"):
            return {"P0", "P1", "P2", "P3", "P4", "P5", "P6"}
        out = set()
        for o in ops[:2]:
            out.update(re.findall(r"\bU?P\d+\b", o))
        return out

    def _step_lds(pending, guard, ins):
        op, _, rest = ins.partition(" ")
        ops = [o.strip() for o in rest.split(",")]
        nd = 0 if op.startswith(("ST", "RED", "ATOM")) else 1
        wide = re.search(r"\.(64|128)\b", op)
        op_width = {None: 1, "64": 2, "128": 4}[wide.group(1) if wide else None]

        def cover(k):
            if k >= len(ops):
                return set()
            w = 1 if "[" in ops[k] else op_width
            return {int(r) + d for r in re.findall(r"\bR(\d+)\b", ops[k]) for d in range(w)}

        if pending:
            read_regs = set().union(set(), *(cover(k) for k in range(nd, len(ops))))
            if read_regs:
                if guard is None:
                    pending = frozenset((r, g) for r, g in pending if r not in read_regs)
                else:
                    pending = frozenset((r, g) for r, g in pending if not (r in read_regs and g == guard))
            wpreds = _written_preds(op, ops)
            if wpreds:
                # Once a load's guard predicate is modified, require an unpredicated read.
                pending = frozenset((r, None if _pred_reg(g) in wpreds else g) for r, g in pending)
        m = re.match(r"(LDS(?:\.\S*)?)\s+R(\d+),", ins)
        if m:
            op_name = m.group(1)
            width = 4 if ".128" in op_name else 2 if ".64" in op_name else 1
            pending = pending | frozenset((int(m.group(2)) + d, guard) for d in range(width))
        return pending

    found = []
    for items in sections:
        blocks, succ = _build_cfg(items)
        if not blocks:
            continue
        in_state = [None] * len(blocks)
        in_state[0] = frozenset()
        work = [0]
        while work:
            bi = work.pop()
            st = in_state[bi]
            for _, _, guard, ins in blocks[bi]:
                st = _step_lds(st, guard, ins)
            for nb in succ[bi]:
                prev = in_state[nb]
                nxt = st if prev is None else (prev | st)
                if prev is None or nxt != prev:
                    in_state[nb] = nxt
                    work.append(nb)
        for bi, bb in enumerate(blocks):
            st = in_state[bi]
            if st is None:
                continue
            for _, idx, guard, ins in bb:
                op, _, rest = ins.partition(" ")
                if op.startswith("BAR") and re.search(r",\s*0x40\b", rest) and st:
                    found.append((idx, f"R{sorted({r for r, _ in st})} unread at {ins}"))
                else:
                    st = _step_lds(st, guard, ins)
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
    unread_pair = unread_pair_lds_loads(sass)
    assert not unread_pair, f"{len(unread_pair)} LDS loads unread before 0x40 pair barrier:\n" + "\n".join(f"  {i} :: {r}" for i, r in unread_pair[:20])
    stats = {}
    unfenced = unfenced_stage_releases(sass, stats=stats)
    assert stats["sections"] >= 1, "no SM120FusedMultiHeadAttentionForward section matched in disassembly"
    assert stats["bar_counts"].get("0x2", 0) >= 1, f"K release barrier 0x2 not visited: {stats}"
    assert stats["bar_counts"].get("0x3", 0) >= 1, f"V release barrier 0x3 not visited: {stats}"
    if not spec.get("thd"):
        assert stats["bar_counts"].get("0x1", 0) >= 1, f"dense TMA-Q handoff barrier 0x1 not visited: {stats}"
    assert not unfenced, f"{len(unfenced)} stage release barriers lack FENCE.VIEW.ASYNC.S: {unfenced[:10]}"


def test_qmma_and_async_fence_detectors():
    """Negative controls for QMMA.16832 / QMMA.SF.16832, MT1616, pair LDS.128, and CFG fence tracking."""
    ld_q = "        /*0010*/                   LDSM.16.M88.4 R52, [R2] ;"
    qmma = "        /*0020*/                   QMMA.16832.F32.E4M3.E4M3 R16, R52, R12, RZ ;"
    qmma_sf = "        /*0020*/                   QMMA.SF.16832.F32.E4M3.E4M3.E8 R16, R52, R12, RZ, R0, R51, URZ ;"
    fence = "        /*0030*/                   FENCE.VIEW.ASYNC.S ;"
    bar = "        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x1, 0x100 ;"
    assert unread_matrix_loads([ld_q, qmma, fence, bar]) == []
    assert unread_matrix_loads([ld_q, qmma_sf, fence, bar]) == []
    assert unread_matrix_loads([ld_q, bar, qmma])
    assert unread_matrix_loads([ld_q, bar, qmma_sf])
    # LDSM.8.MT1616.2 writes four registers (R52..R55); reading only R52..R53 must still fail.
    ld_mt = "        /*0010*/                   LDSM.8.MT1616.2 R52, [R2] ;"
    read_half = "        /*0020*/                   IADD3 R10, R52, R53, RZ ;"
    read_all = "        /*0020*/                   QMMA.16832.F32.E4M3.E4M3 R16, R52, R12, RZ ;"
    assert unread_matrix_loads([ld_mt, read_half, bar])
    assert unread_matrix_loads([ld_mt, read_all, bar]) == []
    # Pair barrier LDS.128 consumption check.
    lds_pair = "        /*0010*/                   LDS.128 R4, [R6] ;"
    bar_pair = "        /*0040*/                   BAR.SYNC R20, 0x40 ;"
    assert unread_pair_lds_loads([lds_pair, bar_pair])
    read_3 = (
        "        /*0020*/                   FADD R30, R30, R4 ;\n"
        "        /*0024*/                   FADD R31, R31, R5 ;\n"
        "        /*0028*/                   FADD R32, R32, R6 ;"
    ).splitlines()
    assert unread_pair_lds_loads([lds_pair, *read_3, bar_pair])
    read_4 = [*read_3, "        /*002c*/                   FADD R33, R33, R7 ;"]
    assert unread_pair_lds_loads([lds_pair, *read_4, bar_pair]) == []
    # Branch bypass: taken edge skips fallthrough reads and reaches pair barrier with R4..R7 unread.
    branch_bypass = [
        lds_pair,
        "        /*0018*/               @P0 BRA `(.L_pair) ;",
        *read_4,
        ".L_pair:",
        bar_pair,
    ]
    assert unread_pair_lds_loads(branch_bypass)
    # Overwrite without reading must stay flagged.
    assert unread_pair_lds_loads([lds_pair, "        /*0018*/                   MOV R4, RZ ;", *read_4[1:], bar_pair])
    # Same-guard predicated load/store clears only while the guard predicate is unmodified.
    p_lds = "        /*0010*/              @!P3 LDS.128 R4, [R6] ;"
    p_stg = "        /*0020*/              @!P3 STG.E.128 [R8.64], R4 ;"
    p_clob = "        /*0018*/                   ISETP.GT.AND P3, PT, R1, RZ, PT ;"
    p_other = "        /*0020*/              @!P2 STG.E.128 [R8.64], R4 ;"
    assert unread_pair_lds_loads([p_lds, p_stg, bar_pair]) == []
    assert unread_pair_lds_loads([p_lds, p_clob, p_stg, bar_pair])
    assert unread_pair_lds_loads([p_lds, p_other, bar_pair])
    sec = ".section .text.cudnn_sdpa_fwd_sm120_d512_fp8_paired_kernel_SM120FusedMultiHeadAttentionForward"
    # Renamed section must report zero matched sections instead of silently passing.
    renamed_stats = {}
    assert unfenced_stage_releases([".section .text.renamed_kernel", ld_q, qmma, bar], stats=renamed_stats) == []
    assert renamed_stats["sections"] == 0
    assert unfenced_stage_releases([sec, ld_q, qmma, fence, bar]) == []
    assert unfenced_stage_releases([sec, ld_q, qmma, bar]) == [(3, "0x1", ("ldsm",))]
    lds_sf = "        /*0010*/                   LDS.U8 R4, [R6] ;"
    bar_v = "        /*0040*/                   BAR.ARV 0x3, 0x100 ;"
    assert unfenced_stage_releases([sec, lds_sf, bar_v]) == [(2, "0x3", ("lds",))]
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
    # Clean prologue block 0 -> predicated EXIT -> BRA.U UP1, (.L_skip) -> predicated fence -> BAR.SYNC must fail.
    prologue_cfg = [
        sec,
        "        /*0000*/              @!P1 EXIT ;",
        "        /*0004*/                   BRA.U UP1, `(.L_x_skip) ;",
        ".L_x_body:",
        ld_q,
        "        /*0028*/               @P0 FENCE.VIEW.ASYNC.S ;",
        "        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x1, 0x100 ;",
        ".L_x_skip:",
        "        /*0040*/                   EXIT ;",
    ]
    assert [(b, k) for _, b, k in unfenced_stage_releases(prologue_cfg)] == [("0x1", ("ldsm",))]
