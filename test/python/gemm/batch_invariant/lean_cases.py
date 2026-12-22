# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate ``lean/BIGemm/Cases.lean``: the batch-invariant GEMM schedule's records, checked against the Lean model.

For every part family, operand format and weight shape of a small grid, at several batch sizes, the file lists the plan the
schedule selects and every record the kernel admits for the class it selects (``_schedule.candidates_for``), projected
on what reaches the arithmetic: instruction format, chunk count, in-CTA fold, in-cluster fold and k-tile. ``lake build``
decides ``PlanOK`` on every entry with kernel ``decide``, the hypothesis of ``Kernel.rowOut_eq_classFold``: the format and
chunk count are ``Schedule.classOf`` (which takes no batch size), and the record runs the class's padded step count. The
per-format tables (``MMA_K_OF``, ``ELEM_BITS_OF``, ``chunk_unit``) are checked the same way.

    python gemm/batch_invariant/lean_cases.py     # from test/python: rewrite lean/BIGemm/Cases.lean
"""

import os

LEAN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lean")
CASES_PATH = os.path.join(LEAN_DIR, "BIGemm", "Cases.lean")

FAMILIES = ("sm_100", "sm_103", "sm_107")
IN_FMTS = ("bf16", "tf32", "e4m3", "e5m2", "e4m3_block128", "mxfp8", "nvfp4", "mxfp4", "mxfp4w8a")
NS = (64, 256, 2048, 8192)
KS = (96, 384, 4096, 32768)
MS = (1, 64, 4096)
BLOCK = 120  # entries per decided theorem
SM120_ANCHORS = (
    (128, 8192),
    (512, 1024),
    (128, 4096),
    (4096, 4096),
    (64, 16640),
    (128, 96),
)


def _modules():
    from cudnn.gemm.batch_invariant import _formats, _heuristic, _schedule

    return _formats, _heuristic, _schedule


def _schedules():
    """Every grid point with the schedule's result: ``(shape, m, (plan_tuple, records) or None)``; None where it declines."""
    _formats, _heuristic, _schedule = _modules()
    for family in FAMILIES:
        part = _heuristic.PART_TABLE[family]
        for in_fmt in IN_FMTS:
            for widen in (False, True) if in_fmt == "tf32" else (False,):
                # the engine takes an FP32 (TF32) weight K-major only (`engine.py`)
                for b_major in ("k",) if in_fmt == "tf32" else ("k", "n"):
                    for n in NS:
                        for k in KS:
                            for m in MS:
                                shape = (family, in_fmt, widen, b_major, n, k)
                                try:
                                    g = _schedule._schedule_for_profile(m, n, k, b_major, in_fmt, 1, part, part.sm_count, part.l2_bytes, part.capacity, widen)
                                except NotImplementedError:
                                    yield shape, m, None
                                    continue
                                records = [g.knobs] + _schedule.candidates_for(m, n, k, b_major, g.fmt, g.chunks, part.sm_count, g.widen == "kernel")
                                yield shape, m, (g, records)


def plans():
    """``(N, K, plan)`` triples, sorted and deduplicated; ``plan`` is the tuple of ``BIGemm.Plan``'s fields."""
    _formats, _, _ = _modules()
    out = set()
    for (family, in_fmt, _, _, n, k), _, result in _schedules():
        if result is None:
            continue
        g, records = result
        for r in records:
            kt = r.k_block or 1024 // _formats.ELEM_BITS_OF[g.fmt]
            out.add((n, k, (in_fmt, family, g.fmt, g.chunks, r.cta_chunks, r.cluster_k, kt)))
    out.update(sm120_plan_rows())
    return sorted(out)


def partially_declined():
    """Shapes the schedule serves at some batch sizes of ``MS`` and declines at others: the plans above drop M, so a
    shape that loses its decode plans would otherwise still look covered by its prefill records."""
    served = {}
    for shape, m, result in _schedules():
        served.setdefault(shape, {})[m] = result is not None
    return sorted(shape for shape, by_m in served.items() if any(by_m.values()) and not all(by_m.values()))


def tables():
    _formats, _, _ = _modules()
    return [(f, _formats.MMA_K_OF[f], _formats.ELEM_BITS_OF[f], _formats.chunk_unit(f)) for f in _formats.MMA_K_OF]


def sm120_format_table():
    from cudnn.gemm.batch_invariant._sm120.schedule import STEP_K

    _formats, _, _ = _modules()
    return [("nvfp4_sm120", STEP_K, _formats.ELEM_BITS_OF["nvfp4"], _formats.chunk_unit("nvfp4"))]


def sm120_plans():
    """``(N, K, chunks, steps)`` for the SM120 NVFP4 class on ``NS × KS`` plus ``SM120_ANCHORS``, via ``sm120_class``."""
    from cudnn.gemm.batch_invariant._sm120.schedule import sm120_class

    shapes = {(n, k) for n in NS for k in KS}
    shapes.update(SM120_ANCHORS)
    out = set()
    for n, k in shapes:
        chunks, steps = sm120_class(n, k)
        out.add((n, k, chunks, steps))
    return sorted(out)


def sm120_plan_rows():
    """Full generic plans for SM120's direct or workspace-split register fold."""
    from cudnn.gemm.batch_invariant._sm120.schedule import STEP_K

    return [(n, k, ("nvfp4", "sm_120", "nvfp4_sm120", chunks, False, 1, STEP_K)) for n, k, chunks, _ in sm120_plans()]


def _plan(p):
    in_fmt, family, fmt, chunks, cta, ck, kt = p
    return (
        f"{{ inFmt := .{in_fmt}, fam := .{family}, fmt := .{fmt}, chunks := {chunks}, ctaChunks := {str(cta).lower()}, " f"clusterK := {ck}, kTile := {kt} }}"
    )


def render() -> str:
    cases = plans()
    lines = [
        "-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "-- SPDX-License-Identifier: Apache-2.0",
        "-- GENERATED by test/python/gemm/batch_invariant/lean_cases.py from the Python schedule; do not edit.",
        "",
        "import BIGemm.Kernel",
        "",
        "/-! The schedule's records on a grid of shapes and batch sizes (`lean_cases.plans`), each decided `PlanOK` by the",
        "kernel, and the per-format tables. -/",
        "namespace BIGemm",
        "",
        "theorem format_tables : (["
        + ", ".join(f"(Fmt.{f}, {k}, {e}, {u})" for f, k, e, u in tables() + sm120_format_table())
        + "] : List (Fmt × Nat × Nat × Nat)).all",
        "    (fun (f, k, e, u) => mmaK f == k && elemBits f == e && chunkUnit f == u) = true := by decide",
    ]
    for i in range(0, len(cases), BLOCK):
        block = cases[i : i + BLOCK]
        lines += [
            "",
            f"def plans{i // BLOCK} : List (Nat × Nat × Plan) := [",
            ",\n".join(f"  ({n}, {k}, {_plan(p)})" for n, k, p in block),
            "]",
            "",
            f"theorem plans{i // BLOCK}_ok : plans{i // BLOCK}.all (fun (N, K, p) => PlanOK N K p) = true := by decide",
        ]
    lines += [
        "",
        "def sm120Plans : List (Nat × Nat × Nat × Nat) := [",
        ",\n".join(f"  ({n}, {k}, {c}, {s})" for n, k, c, s in sm120_plans()),
        "]",
        "",
        "theorem sm120Plans_ok : sm120Plans.all (fun (N, K, C, s) => sm120PlanOK N K C s) = true := by decide",
    ]
    lines += ["", "end BIGemm", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    with open(CASES_PATH, "w") as f:
        f.write(render())
    print(f"wrote {CASES_PATH}: {len(plans())} records")
