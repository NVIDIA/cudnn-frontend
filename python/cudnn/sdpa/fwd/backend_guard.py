# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graphs the SDPA-forward family keeps away from the cuDNN backend's planner
(``cudnn.engines.manifest.EngineFamily.backend_guard``), and backend engines it keeps off a graph
(``EngineFamily.backend_engine_guard``).

Four documented defects.  The second (wrong single-query per-tensor FP8 output on cc 10.0 / 10.3) is described at
``FP8_SQ1_WRONG_O_FIXED_IN`` below, the third (wrong dense shape-override output on cc 8.x, 9.0 and 10.x) at
``DENSE_OVERRIDE_WRONG_O_FIXED_IN``, the fourth (keys dropped by per-tensor FP8 THD one-token decode at d <= 64 on cc 10.x) at
``FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN``.  The first: on cc 10.7 the backend kills the process while planning or building a block-scale MXFP8
(``sdpa_mxfp8``) forward graph with a single query row and no sink token.  Measured on cuDNN 9.26.0.51 and 9.27.0.28
over the 21-contract trigger matrix of the detector named below: the heuristics SIGSEGV on every d128 contract (dense
BSHD and BHSD, THD (ragged) queries, Stats on or off, batch 1 / 2 / 4 and one head, KV length 128 / 2048 / 4096, no
mask or a causal top-left / bottom-right band, bf16 / f16 / E4M3 / E5M2 O, E4M3 and E5M2 inputs), while the d192x128 /
d256 / d512 contracts never reach the crash (the backend's engine-config step declines them with "No valid engine
configs" and the row plans alone).  On cuDNN 9.28.0 (the cc 10.7 CI lane) the heuristics plan every contract, and
building the backend's plan for the BHSD single-query graph killed the test process instead -- the crash moved from
the first stage of the backend's lifecycle to the last, so no build is clean yet.  Every head dim is treated alike,
and a sink token makes the backend plan and build (three plans).  The process
dies inside the C++ plan creation -- the ``create_execution_plans`` heuristics query, and equally the explicit
``create_execution_plan(engine_id, knobs)`` engine-config path when a backend record is replayed onto such a graph
(rc 139 before any check_support or build, 9.26.0.51) -- after the lowering, the C++ validate and
build_operation_graph all completed, so no exception can be caught: the FROST row serves these graphs, planning
records this reason as the backend's decline instead of asking, and an explicit backend pin raises it as a typed
decline (``_pygraph._refuse_guarded_backend``), below the first version shown not to crash.  Paged MXFP8 is
outside the domain on purpose: the backend's own C++ validate rejects paged MXFP8 before any heuristics run, and
its decline text must stay the one the user reads.

Import-light on purpose (no torch, no cutlass; ``cudnn`` is imported inside the function): planning consults it
for every SDPA-forward graph, twice.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# First backend version shown NOT to crash at any stage, or None while every known build crashes.  Measured:
# 9.26.0.51 and 9.27.0.28 crash in the heuristics on 18 of the 21 contracts of the detector's trigger matrix (every
# d128 contract; the three larger head dims are declined by the backend's engine-config step before the crash --
# 216-SM cc 10.7 board, 2026-10-08).  cuDNN 9.28.0 is NOT clean either, only later: on the cc 10.7 CI lane its
# heuristics planned all 21 contracts (a first detector revision that stopped at planning therefore reported
# "record 92800"), and the same run lost its xdist worker to a process crash while check_support / build_plans ran the
# backend's plan for the BHSD single-query graph (job 476641257, 2026-10-08).  (9.28.0.16 could not be loaded on the
# measurement board itself: CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED at the first descriptor finalize.)  Set this only
# from a measured run of the trigger matrix that is crash-free through planning AND building -- never a guessed
# ceiling, which would re-arm the crash on the next build.
#
# Re-measure procedure (the constant is a measurement, so it is kept current by a detector rather than by memory):
# test/python/sdpa/graph/test_mhas_v2.py::test_sdpa_mxfp8_cc107_backend_planning_crash_guard_is_current_L0 walks, on a
# cc 10.7 device, the 21-contract trigger matrix (_P1_CRASH_MATRIX: dense BSHD / BHSD and THD at s_q == 1, Stats on
# and off, batch 1 / 2 / 4, KV 128 / 2048 / 4096, no mask / causal top-left / bottom-right, bf16 / f16 / E4M3 / E5M2 O,
# E4M3 and E5M2 inputs, d128 / d192x128 / d256 / d512; plus the sink contract as the control the backend plans and
# builds) in a child interpreter with this constant set to 0 inside it -- the guard disabled, the installed backend
# asked through the ordinary [A, FALLBACK] walk, then, with the FROST row barred, its own plan taken through
# check_support and build_plans (nothing executes) -- restarting the child after every crash so every contract reports
# its stage (crash@plan / crash@support / crash@build, built, planned-but-declined, declined).  While this constant says
# the installed backend crashes, at least one contract must take its child down; a backend that gets every contract
# through planning and building cleanly FAILS the detector with the version to record here.  At or above a recorded
# version no contract may crash, and the per-contract record is printed under "measured" in the run's terminal summary
# (the CI job log).  Record a version only after the whole matrix is clean on it, and leave the graphs the row serves
# on the row: this constant lifts the GUARD, not the placement verdict (``placement._place_sm107_mxfp8``).
#
# Recorded: the backend fix is in cuDNN 9.29.0, which runs the whole matrix clean through planning and building on
# cc 10.0 and cc 10.7.
SQ1_MXFP8_PLANNING_CRASH_FIXED_IN: Optional[int] = 92900

# The devices the crash is measured on.  cc 10.0 and 10.3 build the plan through the SM100 decode emitter and segfault in
# it (emit_code_native_sdpa_decode_sm100, which has no MXFP8 scale-factor path) for a dense d128 graph on every build
# tried: 9.23.1.3, 9.26.0.51, 9.27.0.42, 9.28.0.38 and the 9.30.0.2 nightly (148-SM cc 10.0, cc 10.3 B300, 2026-11-10).
# The backend fix routes single-query MXFP8 graphs to the prefill kernel, so one FIXED_IN covers all three.
SQ1_MXFP8_CRASH_DEVICES = frozenset({(10, 0), (10, 3), (10, 7)})

# On cc 10.0 / 10.3 the backend returns O = 0 and an infinite Stats row for a dense, unpadded per-tensor FP8 (``sdpa_fp8``)
# forward graph with one query row when every score of the row lies far below zero (Q = -8, K = 2, V = 1, so the right O
# is 1; Q = 0 is the control).  Measured on a 68-SM cc 10.0 board, d 64 / 128, batch 2, 4 heads, BSHD, E4M3, bf16 O
# (2026-11-16): engine 3 is wrong on every build from 9.21.1.3 through 9.25.0.15 at s_kv 129, 255, 257, 385, 511, 513 and
# 1000 with Stats requested (the Stats-free graphs there fail the backend's compile and the walk moves on), and at 2048, 4096,
# 8192 and 16384 with or without Stats, causal top-left / bottom-right bands included (9.24.0.43 for the bands and for 2048,
# 8192, 16384).  s_kv 128, 256, 384 and 512 come back right, so every KV length and mask is guarded; s_q 2 / 4 and padded
# graphs are right.  The 148-SM cc 10.0 board and cc 10.3 (B300) reproduce it on 9.24.0.43 (engine 3), and the 148-SM board
# on 9.25.0.15 with engine 10, so a per-engine guard would miss it.  9.25.1.1 is right on all three.  d256 is outside: the
# backend plans no single-query FP8 graph there.  With the guard armed on 9.24.0.43 the default walk served all 112 graphs
# tried with a FROST plan and the right O and Stats (d 64 / 128, s_kv 1 to 16384, Stats on / off, no mask / top-left /
# bottom-right, bf16 / f16 / E4M3 O, E4M3 / E5M2 inputs, 4/4, 8/2 and 1/1 heads).
FP8_SQ1_WRONG_O_FIXED_IN = 92501
FP8_SQ1_WRONG_O_DEVICES = frozenset({(10, 0), (10, 3)})
FP8_SQ1_WRONG_O_HEAD_DIMS = (64, 128)


def _fp8_sq1_wrong_o(facts) -> Optional[str]:
    import cudnn

    if facts.device_cc not in FP8_SQ1_WRONG_O_DEVICES or facts.s_q != 1 or facts.padded or facts.has_paged_kv:
        return None
    if facts.d_qk not in FP8_SQ1_WRONG_O_HEAD_DIMS or facts.d_v != facts.d_qk or cudnn.backend_version() >= FP8_SQ1_WRONG_O_FIXED_IN:
        return None
    return (
        f"cuDNN {cudnn.backend_version_string()} backend returns a wrong O and Stats for single-query per-tensor FP8 SDPA forward on "
        f"cc 10.0 / 10.3 (d 64 / 128, unpadded) when every score of a row is far below zero (measured 9.21.1.3 through 9.25.0.15, "
        f"fixed in 9.25.1.1); the backend is not consulted for this graph"
    )


# On cc 10.0 / 10.7 the backend drops keys for a per-tensor FP8 (``sdpa_fp8``) forward graph with THD queries of one token per
# sequence, d_qk <= 64 and no GQA: the decode kernel writes the Q rows of its 128-row tile 128 bytes apart, a 64-byte FP8 row
# overflows the Q buffer into the first K tile, and the even-numbered keys among the first 128 of every sequence are ignored in
# O and Stats. GQA graphs already run the prefill kernel. Measured with one key planted per sequence (O must be 1), E4M3,
# bf16 O, b 4, s_kv 256, Stats on, on B200 (cc 10.0; 9.29.0.40, 9.30.0.38, 9.30.0.39) and cc 10.7 (9.30.0.38, 9.30.0.39):
# before 9.30.0.39 every backend plan (engine 10; engines 10 and 18 on cc 10.7) loses the key at positions 2 and 64 (odd
# position 3 and position 130 are right) for d 32 / 48 / 64, heads 8/8 and 1/1, nonpaged and paged K/V (pages of 32 / 64);
# 9.30.0.39 is right on all of them. GQA 8/2, dense queries and d 96 / 128 are right on every version. No FROST row serves
# these graphs, so the guard declines them. cc 10.3 is guarded on the ground that it runs the same decode kernel (not
# measured). Every 9.30.0 build reports 93000, so the bound is the next version: 9.30.0.39 carries the fix but cannot be told
# from 9.30.0.38 and stays guarded.
FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN: Optional[int] = 93001
FP8_THD_SQ1_SMALL_D_WRONG_O_DEVICES = frozenset({(10, 0), (10, 3), (10, 7)})
FP8_THD_SQ1_SMALL_D_WRONG_O_MAX_D = 64


def _fp8_thd_sq1_small_d_wrong_o(facts) -> Optional[str]:
    import cudnn

    if facts.device_cc not in FP8_THD_SQ1_SMALL_D_WRONG_O_DEVICES or facts.s_q != 1 or not facts.thd:
        return None
    if facts.d_qk > FP8_THD_SQ1_SMALL_D_WRONG_O_MAX_D or facts.h_q != facts.h_kv:
        return None
    if FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN is not None and cudnn.backend_version() >= FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN:
        return None
    return (
        f"cuDNN {cudnn.backend_version_string()} backend ignores keys for per-tensor FP8 SDPA forward with THD queries of one token "
        f"per sequence, d_qk <= 64 and no GQA on cc 10.0 / 10.3 / 10.7 (wrong O and Stats on 9.29 and 9.30.0.38, fixed in 9.30.0.39, "
        f"which reports the same version 9.30.0 and so stays guarded), and no frontend engine serves this graph: use a cuDNN newer "
        f"than 9.30.0, d_qk >= 96, or grouped KV heads; the backend is not consulted for this graph"
    )


# The backend serves a dense half-precision forward graph with execute-time shape overrides wrongly when a run is shorter
# than the declaration: every engine reads the unused Q/K/V rows past the live extent and writes O over the whole
# declaration, so a non-finite tail (a fresh torch.empty) turns live O rows into NaN. Finite tail values change live O
# rows too wherever keys past the live S_kv are left visible: mask-free off the KV tile, and top-left causal with S_q >
# S_kv on engines 9 / 10. Fixed in the 9.30.0.38 release. Measured with declaration-sized buffers, BF16 GQA 8/2, D64 /
# D128, no mask and causal top-left / bottom-right, NaN and zero / random / large finite tails, on A100 and L40S (engine
# 8), H100 (engines 9, 8) and B200 (engines 10, 8): 9.24.0.43, 9.29.0.40 and 9.30.0.26 are wrong, 9.30.0.38 (and
# 9.30.0.39 on H100 / B200) right on every run and tail. cc 8.6 / 8.7 / 10.3 run the same engines and are guarded on that ground, not measured.
# On cc 8.x the K-prefetch body serves these graphs on its head dims (engines._sm80_dense_override_decline); elsewhere
# the graph is declined. On cc 10.x only causal graphs are guarded: FROST declines mask-free override graphs there.
# Every 9.30.0 build reports 93000, so 9.30.0 development builds before .38 (still wrong) pass this bound too.
DENSE_OVERRIDE_WRONG_O_FIXED_IN: Optional[int] = 93000
DENSE_OVERRIDE_WRONG_O_DEVICES = frozenset({(8, 0), (8, 6), (8, 7), (8, 9), (9, 0), (10, 0), (10, 3)})
DENSE_OVERRIDE_WRONG_O_CAUSAL_ONLY = frozenset({(10, 0), (10, 3)})


def _dense_override_wrong_o(facts) -> Optional[str]:
    import cudnn

    if not facts.shape_overrides or facts.device_cc not in DENSE_OVERRIDE_WRONG_O_DEVICES:
        return None
    if facts.device_cc in DENSE_OVERRIDE_WRONG_O_CAUSAL_ONLY and not facts.causal:
        return None
    if facts.thd or facts.padded or facts.has_paged_kv or facts.window_left is not None or facts.right_bound not in (None, 0):
        return None
    if facts.has_bias or facts.has_dropout or facts.has_alibi or facts.has_score_mod or facts.has_sink:
        return None
    if DENSE_OVERRIDE_WRONG_O_FIXED_IN is not None and cudnn.backend_version() >= DENSE_OVERRIDE_WRONG_O_FIXED_IN:
        return None
    cc = "{}.{}".format(*facts.device_cc)
    return (
        f"cuDNN {cudnn.backend_version_string()} backend returns a wrong O for dense SDPA forward graphs with execute-time shape "
        f"overrides on cc {cc} when a run is shorter than the declaration (its engines read Q/K/V rows and write O past the live "
        f"extent; fixed in the 9.30.0.38 release): use cuDNN 9.30.0.38 or later, or build the graph at the run's shape without "
        f"overrides; the backend is not consulted for this graph"
    )


def backend_guard(graph, facts) -> Optional[str]:
    """The reason the backend must not be consulted for ``graph`` (its SDPA facts), or None."""
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return None
    if not (facts.is_fp8 or facts.is_mxfp8):
        return _dense_override_wrong_o(facts)
    if facts.is_fp8:
        return _fp8_sq1_wrong_o(facts) or _fp8_thd_sq1_small_d_wrong_o(facts)
    if facts.device_cc not in SQ1_MXFP8_CRASH_DEVICES or facts.s_q != 1 or facts.has_sink or facts.has_paged_kv:
        return None
    if SQ1_MXFP8_PLANNING_CRASH_FIXED_IN is not None and cudnn.backend_version() >= SQ1_MXFP8_PLANNING_CRASH_FIXED_IN:
        return None
    return (
        f"cuDNN {cudnn.backend_version_string()} backend crashes the process while planning or building single-query MXFP8 SDPA graphs "
        f"on cc 10.0 / 10.3 / 10.7 without a sink token (cc 10.7: heuristics on 9.26.0.51 and 9.27.0.28, plan build on 9.28.0; "
        f"cc 10.0 / 10.3: plan build on 9.23.1 through 9.28; dense and THD, Stats on or off); "
        f"the backend is not consulted for this graph"
    )


# The native SM100 / SM107 forward engines (global ids 10 and 18) build O from the K buffer when d_qk <= 128 < d_v: their
# P.V matmul's V descriptor names smem_K while V is staged in smem_V, and nothing raises (NVIDIA/cudnn-frontend#2401).
# Measured on cc 10.0, dense causal 128/256, GQA 16/4, S 1024, the backend's default plan against torch's fp32 SDPA: max
# |O - ref| 4.60 on 9.23.1.3, 9.24.0.43, 9.25.1.1 and 9.27.0.42, 0.0086 on 9.18.1.3, 9.21.1.3, 9.22.0.52 and 9.23.0.39.
# On 9.30.0.2 engines 10 and 18 are off by 0.49-0.67 against engine 8 on cc 10.0 and cc 10.7 alike, for dense 128/256 and
# 64/256 and paged 128/256 (cc 10.7 against torch: 4.88).  The backend's SM80 engine (8) is right, so these graphs keep
# the backend and lose engines 10 and 18 only.
WIDE_V_WRONG_O_SINCE = 92301
# First backend version shown to return the right O on these engines, or None while every build since 9.23.1 is wrong.
# A measurement, re-taken by test_sdpa_backend_guard.py::test_wide_v_engine_guard_is_current on a cc 10.x device (the
# engines run with the guard lifted); record a version only from that detector, never a guessed release.
# Recorded: the backend fix is in cuDNN 9.29.0, which returns the right O for the detector's graph on engine 10
# (cc 10.0) and on engines 10 and 18 (cc 10.7).
WIDE_V_WRONG_O_FIXED_IN: Optional[int] = 92900
WIDE_V_WRONG_O_ENGINES = (10, 18)

# Actual cuDNN 9.24.0.43 on Hopper leaves O / Stats unwritten for live query
# rows whose per-batch KV length is zero (NaN when the output was poisoned).
# Dense, ragged and paged graphs reproduce this with engine 9; engine 8 is
# correct. The same defect is present in 9.23.2.1: 9.24 is the serving-stack
# qualification target, not an introduction boundary. Without an established
# unaffected earlier release, retain this exclusion below the verified fix.
# 9.25.0.15 and 9.25.1.1 pass the
# saved FP16/BF16 repros with and without Stats. This is a data-dependent
# defect: a positive-length launch does not qualify the same graph for a
# later empty-KV launch. Device lengths cannot be inspected while planning.
# Keep the backend's other engines and FROST candidates, and do not add an
# execute-time synchronization or output-repair kernel.
SM90_ZERO_KV_WRONG_O_FIXED_IN = 92500


# The native SM100 / SM107 forward engines (global ids 10 and 18) return an incorrect O for paged-KV d128 f16 / bf16 SDPA
# forward with THD (ragged) queries of one token per sequence (declared S_q = 1). Setting the KV slots no sequence owns to a
# finite value changes their O, while engine 8's O does not change by one bit. Measured bottom-right causal, page 64 / 128,
# against a per-sequence fp32 reference: max |O - ref| 0.08-0.85 for batch 1 / 4 / 16 / 100, MHA and GQA 2 / 4, KV
# 130-9500, on cuDNN 9.28.1 and later versions up to the current development build (9.26 / 9.27 fail to compile the plan,
# so it is never offered there). Engine 10 on cc 10.0 / 10.3; engines 18 and 10 on cc 10.7. The same engines are right once
# any sequence has two queries, at d64, and when every KV length fits one page. A wrong engine is the first plan the
# heuristics offer for this graph on each device; engine 8 and FROST serve it.
# The same defect (a page-id ring one slot short for the K / V producer, which has three tiles in flight) is in the dense-Q
# decode graph, S_q = 1, once the kernel gets fewer than three KV smem stages: a GQA ratio of 17 or more (query tile 32 / 64)
# at d 65..128 and more than two KV tiles (s_kv > 256).  Measured on cc 10.0 with 32 / 1 heads, d128, page 64, KV 300 and 700,
# max |O - ref| 0.45 and 0.27 on 9.28.1.4 and 9.29.0.35 development (dead KV slots set to 100.0 move O by 35 and 13); ratio 16,
# d64 and KV 130 are right.  Engines 10 (cc 10.0 / 10.3) and 18 (cc 10.7) share the code; cc 10.3 / 10.7 were not run.
PAGED_THD_SQ1_WRONG_O_ENGINES = {(10, 0): (10,), (10, 3): (10,), (10, 7): (18, 10)}
# First backend version shown to return the right O, or None while every measured build is wrong. A measurement, re-taken
# by test_sdpa_backend_guard.py::test_paged_thd_decode_engine_guard_is_current on a cc 10.x device.
PAGED_THD_SQ1_WRONG_O_FIXED_IN: Optional[int] = None
# Device-specific cutoffs let verified architectures lift the guard independently; unlisted devices use the shared cutoff.
# Cutoffs use only runtime-version boundaries that distinguish the fixed and unfixed backend builds. cc 10.7: engines 10
# and 18 are right on 9.30.0.26 but wrong on the 9.30.0.22 development build, which reports the same 9.30.0, so the guard
# stays on through 9.30.x and lifts from 9.31.
PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE: Dict[Tuple[int, int], int] = {(10, 0): 93100, (10, 3): 93100, (10, 7): 93100}
PAGED_THD_SQ1_WRONG_O_DEVICES = frozenset(PAGED_THD_SQ1_WRONG_O_ENGINES)
PAGED_THD_SQ1_WRONG_O_HEAD_DIMS = (128,)
PAGED_DENSE_DECODE_WRONG_O_MIN_GQA = 17
PAGED_DENSE_DECODE_WRONG_O_MIN_KV = 256  # more than two 128-row KV tiles
# A second defect in the same engines: dense-Q paged decode (S_q = 1) with page size 1 returns a wrong O at
# every GQA ratio measured (4, 16). Max |O - ref| / rms(ref) 2.8-6.9 on cc 10.7 (engines 10 and 18; cuDNN 9.26.0.51,
# 9.28.1.4, 9.30.0.26) and 4.1-5.4 on cc 10.0 (engine 10; 9.26.0.51, 9.30.0.26 and a 9.31 development build), d64 and d128,
# KV 1024-4096; page size 2 / 4 / 16 and engine 8 are right on the same tensors. cc 10.3 was not run. It has its own
# cutoff: the THD / GQA >= 17 fix above does not cover it. Fixed in the 9.30.0.38 release. Every 9.30.0 build reports
# 93000, so 9.30.0 development builds, earlier or later (still wrong), pass this bound too.
PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN: Optional[int] = 93000


def _paged_thd_sq1_fixed_in(device_cc: Tuple[int, int]) -> Optional[int]:
    return PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE.get(device_cc, PAGED_THD_SQ1_WRONG_O_FIXED_IN)


def _paged_thd_sq1_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return {}
    if facts.device_cc not in PAGED_THD_SQ1_WRONG_O_DEVICES or not facts.has_paged_kv or facts.s_q != 1:
        return {}
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    cc = "{}.{}".format(*facts.device_cc)
    page1_fixed = PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN is not None and cudnn.backend_version() >= PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN
    if not facts.thd and facts.page_size == 1 and not page1_fixed:
        return {
            engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns a wrong O for dense-Q paged SDPA forward "
            f"decode with page size 1 on cc {cc}; the backend's other engines serve this graph"
            for engine in PAGED_THD_SQ1_WRONG_O_ENGINES[facts.device_cc]
        }
    if facts.thd:
        if facts.d_qk not in PAGED_THD_SQ1_WRONG_O_HEAD_DIMS:
            return {}
    elif not (
        facts.h_kv > 0
        and facts.h_q // facts.h_kv >= PAGED_DENSE_DECODE_WRONG_O_MIN_GQA
        and 64 < facts.d_qk <= 128
        and facts.s_kv > PAGED_DENSE_DECODE_WRONG_O_MIN_KV
    ):
        return {}
    fixed_in = _paged_thd_sq1_fixed_in(facts.device_cc)
    if fixed_in is not None and cudnn.backend_version() >= fixed_in:
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns a wrong O for paged SDPA forward decode with one "
        f"token per sequence (THD d128, or dense GQA ratio >= {PAGED_DENSE_DECODE_WRONG_O_MIN_GQA} at d 65..128 over more than "
        f"{PAGED_DENSE_DECODE_WRONG_O_MIN_KV} KV) on cc {cc} (observed from 9.28.1); the backend's other engines serve this graph"
        for engine in PAGED_THD_SQ1_WRONG_O_ENGINES[facts.device_cc]
    }


# The native SM100 / SM107 forward engines and their composite counterparts return a wrong O, without raising, for a
# scattered and run-varying subset of the sequences of a non-paged GQA f16 / bf16 decode graph (declared S_q = 1) whose
# Q / O are dense while K / V are ragged (packed, int32 offsets). The backend decides raggedness from Q alone, so the graph
# takes the static grid while K and V load through the ragged path. Measured with 24 / 64 sequences, 32 / 8 heads,
# KV 900-4096, against a per-sequence fp64 reference: up to 26 of 64 sequences wrong per run, max |O - ref| up to 0.15, on
# cuDNN 9.28.1 and later versions up to the current development build (fewer per run on the newest); on cc 10.0 / 10.3
# some of these plans also stall instead of returning (engine 10 on 9.28.1 and the current development build, engine 3 on
# 9.29). d128 is wrong on every listed engine, d64 on engine 3 (cc 10.3). The all-ragged graph, MHA and S_q = 2 are
# right. Engine 8 (composite: engine 1) serves this graph. int64 offsets are declined by the backend for this graph.
MIXED_RAGGED_DECODE_WRONG_O_ENGINES = {(10, 0): (10, 3), (10, 3): (10, 3), (10, 7): (18, 10, 16, 3)}
# First backend version shown to return the right O, or None while every measured build is wrong. A measurement, re-taken
# by test_sdpa_backend_guard.py::test_mixed_ragged_decode_engine_guard_is_current on a cc 10.x device. Fixed in the 9.30.0.38
# release. Every 9.30.0 build reports 93000, so 9.30.0 development builds, earlier or later (still wrong), pass this bound too.
MIXED_RAGGED_DECODE_FIXED_IN: Optional[int] = 93000
MIXED_RAGGED_DECODE_WRONG_O_DEVICES = frozenset(MIXED_RAGGED_DECODE_WRONG_O_ENGINES)


def _mixed_ragged_decode_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return {}
    if facts.device_cc not in MIXED_RAGGED_DECODE_WRONG_O_DEVICES or facts.thd or not facts.mixed_qkv_ragged or facts.s_q != 1:
        return {}
    if facts.h_q == facts.h_kv or facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if MIXED_RAGGED_DECODE_FIXED_IN is not None and cudnn.backend_version() >= MIXED_RAGGED_DECODE_FIXED_IN:
        return {}
    cc = "{}.{}".format(*facts.device_cc)
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns a wrong O for GQA SDPA forward decode with "
        f"dense Q / O and ragged K / V on cc {cc}; the backend's other engines serve this graph"
        for engine in MIXED_RAGGED_DECODE_WRONG_O_ENGINES[facts.device_cc]
    }


# On cc 10.0 / 10.3 the backend's per-tensor FP8 paged decode plan writes a wrong O, without raising, when O is BF16
# (NVIDIA/cudnn-frontend#3303): E4M3 Q / K / V, d128, one query row per sequence, dense padded Q over a paged cache. Engine 3 on
# 9.24.0.43 and engine 10 on 9.25.0.15 return byte-identical errors (rel_rms 10-161 against an fp32 reference; GQA 8/1 to 32/8,
# KV 2k-128k, pages 16 / 64); FP16 and E4M3 O are right on both. Bisected over the pinned 9.24.0.43-9.30 builds on a B300: right
# from the 9.25.0.23 development build and on every release from 9.25.1.1. The 148-SM cc 10.0 board agrees on 9.24.0.43.
# THD queries, s_q > 1 and other head dims were not measured.
FP8_PAGED_SQ1_BF16_O_WRONG_ENGINES = (3, 10)
FP8_PAGED_SQ1_BF16_O_FIXED_IN = 92501
FP8_PAGED_SQ1_BF16_O_DEVICES = frozenset({(10, 0), (10, 3)})


def _fp8_paged_sq1_bf16_o_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return {}
    if facts.device_cc not in FP8_PAGED_SQ1_BF16_O_DEVICES or not facts.has_paged_kv or facts.s_q != 1 or facts.thd:
        return {}
    if not facts.is_fp8 or facts.is_mxfp8 or facts.dtype_o != cudnn.data_type.BFLOAT16 or (facts.d_qk, facts.d_v) != (128, 128):
        return {}
    if cudnn.backend_version() >= FP8_PAGED_SQ1_BF16_O_FIXED_IN:
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns a wrong O for per-tensor FP8 paged SDPA forward decode "
        f"(d128, one query per sequence) with a BF16 O on cc 10.0 / 10.3 (9.24.0.43 engine 3, 9.25.0.15 engine 10; fixed in 9.25.1.1); "
        f"FROST serves this graph"
        for engine in FP8_PAGED_SQ1_BF16_O_WRONG_ENGINES
    }


# The native forward engines of cc 9.0 (global id 9) and cc 10.x (10, and 18 on cc 10.7) return a non-finite O and Stats
# for f16 / bf16 SDPA forward with attn_scale <= 0 wherever a score is masked: a causal band, or a sequence that ends
# inside a key tile. Engine 8 serves those graphs. A device-resident attn_scale has no value while planning, so its sign
# is unknown and the engines are kept off every such graph (engine 10 on cc 10.0 and engine 9 on cc 9.0 were measured
# non-finite with a device value <= 0 on 9.24.0.43 through 9.30.0.39). A pass-by-value runtime scale is checked at
# execute (``graph_analyzer.read_runtime_scale``) and is not guarded here.
NONPOSITIVE_SCALE_NAN_ENGINES = {(9, 0): (9,), (10, 0): (10,), (10, 3): (10,), (10, 7): (18, 10)}
# First backend version that returns a finite O on these engines; None while no such version is known. The detector is
# test_sdpa_backend_guard.py::test_nonpositive_scale_engine_guard_is_current.
NONPOSITIVE_SCALE_NAN_FIXED_IN: Optional[int] = None


def _nonpositive_scale_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward or facts.is_fp8 or facts.is_mxfp8:
        return {}
    if facts.device_cc not in NONPOSITIVE_SCALE_NAN_ENGINES:
        return {}
    if facts.dynamic_scale:
        from ..graph_analyzer import device_scale

        if not device_scale(facts):
            return {}
        what = "a device-resident attn_scale, whose sign is unknown while planning (non-finite O at a value <= 0 where a score is masked)"
    elif facts.scale is None or facts.scale > 0:
        return {}
    else:
        what = "attn_scale <= 0 where a score is masked"
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if NONPOSITIVE_SCALE_NAN_FIXED_IN is not None and cudnn.backend_version() >= NONPOSITIVE_SCALE_NAN_FIXED_IN:
        return {}
    cc = "{}.{}".format(*facts.device_cc)
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns a non-finite O for SDPA forward with {what} on cc {cc}; "
        f"the backend's other engines serve this graph"
        for engine in NONPOSITIVE_SCALE_NAN_ENGINES[facts.device_cc]
    }


def nonpositive_scale_guarded(facts) -> bool:
    """True while the guard above drops the backend's native engine for ``facts``; placement keys FROST's lead on it."""
    return bool(_nonpositive_scale_engine_guard(None, facts))


# The backend's per-tensor FP8 (``sdpa_fp8``) forward hangs the GPU on cc 10.0 / 10.7 for packed graphs (THD: ragged Q, K
# and V, no page table) at d_qk 192 / d_v 128, in the unified engines and their composite counterparts (reported by the
# backend team for every build up to 9.30.0.38, fixed in 9.30.0.39). The planner lists these engines first for such graphs
# (prefill, MTP and GQA alike); it lists none at one query token per sequence. FROST serves the graph where it accepts it; a
# graph it declines (one that requests Amax_S, for example) has no plan left and raises a typed decline instead. cc 10.3 is guarded
# with the same engines as cc 10.0 on the ground that it runs the same kernels. Every 9.30.0 build reports 93000, so the
# bound is the next version: 9.30.0.39 carries the fix but cannot be told from 9.30.0.38 and stays guarded.
FP8_THD_D192_HANG_ENGINES = {(10, 0): (10, 3), (10, 3): (10, 3), (10, 7): (18, 10, 16, 3)}
FP8_THD_D192_HANG_FIXED_IN: Optional[int] = 93001
FP8_THD_D192_HANG_DEVICES = frozenset(FP8_THD_D192_HANG_ENGINES)


def _fp8_thd_d192_hang_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward or not facts.is_fp8 or facts.is_mxfp8:
        return {}
    if facts.device_cc not in FP8_THD_D192_HANG_DEVICES or not facts.thd or facts.has_paged_kv or facts.mixed_qkv_ragged:
        return {}
    if (facts.d_qk, facts.d_v) != (192, 128):
        return {}
    if FP8_THD_D192_HANG_FIXED_IN is not None and cudnn.backend_version() >= FP8_THD_D192_HANG_FIXED_IN:
        return {}
    cc = "{}.{}".format(*facts.device_cc)
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} hangs the GPU on per-tensor FP8 SDPA forward with packed (THD) "
        f"Q / K / V at d_qk 192 / d_v 128 on cc {cc} (every build up to 9.30.0.38; fixed in 9.30.0.39, which reports the same version 9.30.0 "
        f"and so stays guarded); FROST serves this graph where it accepts it, otherwise the graph is declined"
        for engine in FP8_THD_D192_HANG_ENGINES[facts.device_cc]
    }


# The native SM90 forward engine (global id 9; 2 under implementation=COMPOSITE) can return a wrong O for f16 / bf16 SDPA
# with dropout while other work occupies the GPU (reported by the backend team for 9.29 and 9.30.0 builds up to 9.30.0.41,
# fixed in 9.30.0.42; not reproduced here under a concurrent GEMM load). Engine 8 (composite: engine 1) serves these graphs
# up to LARGE_BATCH_LAUNCH_MAX sequences; past it no backend engine is left and the graph is declined.
# Every 9.30.0 build reports 93000, so the bound is the next version and 9.30.0.42 stays guarded.
SM90_DROPOUT_WRONG_O_ENGINES = {(9, 0): (9, 2)}
# First backend version without the defect. test_sdpa_dropout_backend_guard.py::test_sm90_dropout_guard_is_current (opt-in)
# re-measures it.
SM90_DROPOUT_WRONG_O_FIXED_IN: Optional[int] = 93001


def _sm90_dropout_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward or not facts.has_dropout:
        return {}
    if facts.device_cc not in SM90_DROPOUT_WRONG_O_ENGINES or facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if SM90_DROPOUT_WRONG_O_FIXED_IN is not None and cudnn.backend_version() >= SM90_DROPOUT_WRONG_O_FIXED_IN:
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} can return a wrong O for SDPA forward with dropout on cc 9.0 while "
        "the GPU runs other work (fixed in 9.30.0.42, which reports the same version 9.30.0 and so stays guarded); engine 8 "
        f"(composite: engine 1) serves this graph up to {LARGE_BATCH_LAUNCH_MAX} sequences"
        for engine in SM90_DROPOUT_WRONG_O_ENGINES[facts.device_cc]
    }


# The backend's SM80-generation forward engine (global id 8; 1 under implementation=COMPOSITE) and engine 12 put the batch in
# a grid dimension capped at 65535: with more sequences the plan builds and execute fails at launch. Measured for engines 8 and
# 1 on cc 8.0 / 8.9 / 9.0 / 10.0, dense and packed, in 9.24.0.43 and 9.30.0.42; engine 12 is listed on the backend team's
# report. The native engines and FROST run such graphs where they accept them.
LARGE_BATCH_LAUNCH_MAX = 65535
LARGE_BATCH_LAUNCH_ENGINES = (8, 1, 12)
# First backend version that runs more than LARGE_BATCH_LAUNCH_MAX sequences on these engines, or None.
# test_sdpa_thd_batch_guard.py::test_large_batch_limit_is_current re-measures it.
LARGE_BATCH_LAUNCH_FIXED_IN: Optional[int] = None


def _large_batch_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward or facts.b <= LARGE_BATCH_LAUNCH_MAX:
        return {}
    if LARGE_BATCH_LAUNCH_FIXED_IN is not None and cudnn.backend_version() >= LARGE_BATCH_LAUNCH_FIXED_IN:
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} fails at launch for SDPA forward with more than "
        f"{LARGE_BATCH_LAUNCH_MAX} sequences, this one has {facts.b}; another engine has to serve it"
        for engine in LARGE_BATCH_LAUNCH_ENGINES
    }


def backend_engine_guard(graph, facts) -> Dict[int, str]:
    """Backend engines (global ids) that must not run ``graph`` (its SDPA facts), each with the reason."""
    excluded = _wide_v_engine_guard(graph, facts)
    for engine, reason in _nonpositive_scale_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _paged_thd_sq1_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _mixed_ragged_decode_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _zero_kv_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _sm120_empty_q_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _sm90_ragged_score_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _fp8_paged_sq1_bf16_o_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _fp8_thd_d192_hang_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _thd_remap_batch_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _sm90_dropout_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    for engine, reason in _large_batch_engine_guard(graph, facts).items():
        excluded.setdefault(engine, reason)
    return excluded


# The native SM100 forward engine (global id 10, and 3 for implementation=COMPOSITE) refuses a ragged graph with more sequences
# than its batch remap step holds. The plan builds; only execute fails ("b > REMAP_MAX_BATCH"), so the engine has to be kept off
# the graph at planning.
THD_REMAP_MAX_BATCH = 4096
THD_REMAP_BATCH_ENGINES = {(10, 0): (10, 3), (10, 3): (10, 3)}
THD_REMAP_BATCH_SINCE = 92500
# First backend version without the limit. Fixed in 9.30.0.42; every 9.30.0 build reports 93000, so the bound is the next
# version and later 9.30.0 builds stay guarded. test_sdpa_thd_batch_guard.py::test_limit_is_current re-measures it.
THD_REMAP_BATCH_FIXED_IN: Optional[int] = 93001


def _thd_remap_batch_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward or not facts.thd or facts.is_fp8 or facts.is_mxfp8:
        return {}
    if facts.shape_overrides or facts.has_paged_kv:  # the declared batch does not say how many sequences a call runs; paged K/V is not known to be limited
        return {}
    if facts.s_q == 1 and facts.h_q == facts.h_kv:  # runs past the limit; grouped heads are not known to
        return {}
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16) or facts.b <= THD_REMAP_MAX_BATCH:
        return {}
    version = cudnn.backend_version()
    if version < THD_REMAP_BATCH_SINCE or (THD_REMAP_BATCH_FIXED_IN is not None and version >= THD_REMAP_BATCH_FIXED_IN):
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} runs at most {THD_REMAP_MAX_BATCH} sequences of a ragged SDPA forward graph, "
        f"this one has {facts.b} (NVIDIA/cudnn-frontend#4147); another engine has to serve it"
        for engine in THD_REMAP_BATCH_ENGINES.get(facts.device_cc, ())
    }


# The native SM90 forward engine (global id 9, the backend's engine 2) generates a kernel that fails NVRTC at plan finalize for f16 / bf16 SDPA with ragged (THD)
# Q/K/V/O and a score_max and / or score_sum_exp output (undefined registers at the output stores), so auto-build falls
# back to the SM80 engine (global 8, backend 1); every plan of that engine is affected (NVIDIA/cudnn-frontend#3085). Dense graphs and ragged
# graphs without those outputs build. Measured on an H100 at d64, d128 and d192 x 128: 9.19.0.56 builds and runs it, 9.20.0.48
# through 9.29.0.40 fail, 9.30.0 builds every plan (the 9.30.0.38 release; also .22, .26 and .32). Every 9.30.0 build reports
# 93000, so earlier 9.30.0 development builds (9.30.0.17, still failing) pass this bound too.
SM90_RAGGED_SCORE_NVRTC_ENGINE = 9
# A graph lowered as COMPOSITE lists the backend's own engine ids, where the same engine is 2.
SM90_RAGGED_SCORE_NVRTC_COMPOSITE_ENGINE = 2
SM90_RAGGED_SCORE_NVRTC_SINCE = 92000
# First backend version whose engine-9 plans build this graph. Re-taken by
# test_sdpa_backend_guard.py::test_sm90_ragged_score_engine_guard_is_current on a cc 9.0 device.
SM90_RAGGED_SCORE_NVRTC_FIXED_IN: Optional[int] = 93000


# The unified SDPA node takes score_max / score_sum_exp outputs only from this effective version (the lower of the
# backend and the version the extension was built against; ``sdpa_support_surface.h``). Below it AUTO lowers as COMPOSITE.
UNIFIED_SCORE_OUTPUTS_SINCE = 92100


def _composite_implementation(graph) -> bool:
    """Whether the graph lowers as COMPOSITE: requested, or AUTO on a backend / build whose unified node refuses the score
    outputs. AUTO graphs that the unified node refuses for another reason are not detected; for those the failing engine
    stays listed and auto-build falls through it as before."""
    import cudnn
    from cudnn import _pybind_module
    from ..graph_analyzer import _single_sdpa_node

    node = None if graph is None else _single_sdpa_node(graph)
    impl = None if node is None else node.params.get("implementation")
    if impl == cudnn.attention_implementation.COMPOSITE:
        return True
    if impl not in (None, cudnn.attention_implementation.AUTO):
        return False
    compiled = getattr(_pybind_module, "_compiled_cudnn_version", cudnn.backend_version())
    return min(cudnn.backend_version(), compiled) < UNIFIED_SCORE_OUTPUTS_SINCE


def _sm90_ragged_score_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return {}
    if facts.device_cc != (9, 0) or not facts.thd or not (facts.has_score_max or facts.has_score_sum_exp):
        return {}
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    version = cudnn.backend_version()
    if version < SM90_RAGGED_SCORE_NVRTC_SINCE or (SM90_RAGGED_SCORE_NVRTC_FIXED_IN is not None and version >= SM90_RAGGED_SCORE_NVRTC_FIXED_IN):
        return {}
    engine = SM90_RAGGED_SCORE_NVRTC_COMPOSITE_ENGINE if _composite_implementation(graph) else SM90_RAGGED_SCORE_NVRTC_ENGINE
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} cannot compile ragged SDPA forward with "
        f"score_max / score_sum_exp outputs on cc 9.0 (NVIDIA/cudnn-frontend#3085); the backend's other engines serve this graph"
    }


def sm90_ragged_score_guarded(facts) -> bool:
    """True while the guard above drops the backend's SM90 plans for ``facts``; placement keys FROST's lead on it."""
    return bool(_sm90_ragged_score_engine_guard(None, facts))


def _zero_kv_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return {}
    if facts.device_cc != (9, 0) or not facts.padded or facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if cudnn.backend_version() >= SM90_ZERO_KV_WRONG_O_FIXED_IN:
        return {}
    return {
        9: f"cuDNN {cudnn.backend_version_string()} engine 9 leaves O and Stats unwritten for zero-length KV in padded Hopper SDPA forward "
        f"(dense, ragged or paged; reproduced in 9.23.2.1 and 9.24.0.43, fixed in 9.25.0.15); the backend's other engines serve this graph"
    }


# Real 9.23.2.1 / 9.24.0.43 / 9.25.0.15 / 9.25.1.1 execute engine 11
# with an illegal instruction on a cold compact THD request containing an
# empty query sequence and 0xff-initialized caller workspace. Reserved-span
# and warmed controls may pass; retain the original cold request in the
# detector. The observed failure is
# independent of the attention mask, sink, head precision and stride gaps.
# The same engine/knobs pass on 9.26.0.51 and 9.27.0.42. Query lengths can
# change in retained device buffers, so the declaration must be safe before
# launch; do not read lengths back or add an execute-time repair kernel.
SM120_EMPTY_Q_CRASH_FIXED_IN = 92600


def _sm120_empty_q_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return {}
    if facts.device_cc != (12, 0) or not facts.thd or not facts.padded or facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if cudnn.backend_version() >= SM120_EMPTY_Q_CRASH_FIXED_IN:
        return {}
    return {
        11: f"cuDNN {cudnn.backend_version_string()} engine 11 crashes with zero-length Q in SM120 THD SDPA forward "
        f"(reproduced through 9.25.1.1, fixed in 9.26.0.51); other backend and FROST engines remain available"
    }


def _wide_v_engine_guard(graph, facts) -> Dict[int, str]:
    import cudnn

    if facts is None or facts.invalid is not None or facts.is_backward:
        return {}
    if not facts.device_cc or facts.device_cc[0] != 10 or not facts.d_qk or not facts.d_v or not facts.d_qk <= 128 < facts.d_v:
        return {}
    version = cudnn.backend_version()
    if version < WIDE_V_WRONG_O_SINCE or (WIDE_V_WRONG_O_FIXED_IN is not None and version >= WIDE_V_WRONG_O_FIXED_IN):
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns a wrong O for SDPA forward with d_qk <= 128 < d_v on cc 10.x "
        f"(NVIDIA/cudnn-frontend#2401); the backend's other engines serve this graph"
        for engine in WIDE_V_WRONG_O_ENGINES
    }


# Actual 9.24.0.43 and 9.25.1.1 native SM100 FP8 prefill STREAM_K=1
# omit S/V/O compensation from their split partials. On an exact constant-V
# 8K row with reciprocal S scales256/448, O is16/28 instead of1. 9.24 also
# writes FP16 bits into BF16 O. Raw C++ and Python graph execution agree;
# the same engine's STREAM_K=0 is correct. Released9.26.0.51 and9.27.0.42
# and9.28 preview pass both configurations. Keep this guard plan-granular.
# 9.23.2.1 offers only STREAM_K=0 and rejects an explicit STREAM_K=1
# before launch; 9.24/9.25 also fail E4M3/E5M2 outputs, not just 16-bit O.
FP8_PREFILL_SPLIT_WRONG_O_FIXED_IN = 92600


# The native SM100 and SM107 forward engines (global ids 10 and 18) at their 64-wide KV tile (TILE_N code 1) fault with
# a misaligned address when Q/K/V are FP16 / BF16 and the bias is FP32. Plan-granular: the same engines at TILE_N
# code 2, the other engines and a bias in the Q/K/V dtype stay available.
HALF_FP32_BIAS_TILE_N64_FAULT_SINCE = 92800
# First backend version that runs the configuration, or None. Recorded from
# test_sdpa_fp32_bias_backend_guard.py::test_fp32_bias_plan_guard_is_current, which runs only with
# CUDNN_TEST_BACKEND_FAULT_DETECTOR=1 (its probe ends in a device fault on an affected backend).
HALF_FP32_BIAS_TILE_N64_FAULT_FIXED_IN: Optional[int] = None
HALF_FP32_BIAS_TILE_N64_FAULT_DEVICES = frozenset({(10, 0), (10, 3), (10, 7)})
HALF_FP32_BIAS_TILE_N64_FAULT_ENGINES = (10, 18)
HALF_FP32_BIAS_TILE_N64_FAULT_TILE_N = 1


def _half_fp32_bias_plan_guard(facts, engine_id, knobs) -> Optional[str]:
    """Reject engines 10 and 18 at the 64-wide KV tile for a half graph with an FP32 bias; their 128-wide siblings stay."""
    import cudnn
    from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID

    if facts.is_fp8 or facts.is_mxfp8 or not facts.has_bias or facts.device_cc not in HALF_FP32_BIAS_TILE_N64_FAULT_DEVICES:
        return None
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16) or facts.bias_dtype != cudnn.data_type.FLOAT:
        return None
    version = cudnn.backend_version()
    fixed_in = HALF_FP32_BIAS_TILE_N64_FAULT_FIXED_IN
    if version < HALF_FP32_BIAS_TILE_N64_FAULT_SINCE or (fixed_in is not None and version >= fixed_in):
        return None
    opaque = engine_id == BACKEND_HEURISTIC_ENGINE_ID
    if not opaque:
        if engine_id not in HALF_FP32_BIAS_TILE_N64_FAULT_ENGINES or not knobs:
            return None
        if knobs.get(cudnn.knob_type.TILE_N) != HALF_FP32_BIAS_TILE_N64_FAULT_TILE_N:
            return None
    return (
        f"cuDNN {cudnn.backend_version_string()} engines 10 and 18 at TILE_N=1 (the 64-wide KV tile) fault with a misaligned address for "
        f"FP16 / BF16 SDPA forward with an FP32 bias on cc 10.0 / 10.3 / 10.7; "
        + ("an opaque backend fallback cannot exclude that configuration" if opaque else "TILE_N=2 and other engines remain available")
    )


# Engine 11 at KERNEL_CFG=1 with a two-CTA cluster (TILE_CGA_M=1) passes support and build for FP16 / BF16 SDPA forward
# with paged K/V, but its launch never completes; the same engine at TILE_CGA_M=0 completes on the same graphs. Dense
# K/V fails to build that configuration. The heuristic does not list it, so only knob enumeration or an explicit pin
# reaches it, and the opaque fallback stays. cc 10.3 is guarded on the ground that it runs the same kernels.
ENG11_CGA_HANG_ENGINE = 11
ENG11_CGA_HANG_KERNEL_CFG = 1
ENG11_CGA_HANG_TILE_CGA_M = 1
# First backend version whose launch completes, or None. Recorded from
# test_sdpa_eng11_cga_backend_guard.py::test_eng11_cga_plan_guard_is_current (opt-in: its probe hangs an affected GPU).
ENG11_CGA_HANG_FIXED_IN: Optional[int] = None
ENG11_CGA_HANG_DEVICES = frozenset({(10, 0), (10, 3)})


def _eng11_cga_hang_plan_guard(facts, engine_id, knobs) -> Optional[str]:
    """Reject engine 11 at KERNEL_CFG=1 / TILE_CGA_M=1 for a paged half forward graph; its TILE_CGA_M=0 sibling stays."""
    import cudnn

    if facts.is_fp8 or facts.is_mxfp8 or not facts.has_paged_kv or facts.device_cc not in ENG11_CGA_HANG_DEVICES:
        return None
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return None
    if ENG11_CGA_HANG_FIXED_IN is not None and cudnn.backend_version() >= ENG11_CGA_HANG_FIXED_IN:
        return None
    if engine_id != ENG11_CGA_HANG_ENGINE or not knobs:
        return None
    if knobs.get(cudnn.knob_type.KERNEL_CFG) != ENG11_CGA_HANG_KERNEL_CFG or knobs.get(cudnn.knob_type.TILE_CGA_M) != ENG11_CGA_HANG_TILE_CGA_M:
        return None
    return (
        f"cuDNN {cudnn.backend_version_string()} engine 11 at KERNEL_CFG=1 / TILE_CGA_M=1 never completes its launch for FP16 / BF16 "
        f"SDPA forward with paged K/V on cc 10.0 / 10.3; TILE_CGA_M=0 and other engines remain available"
    )


def backend_plan_guard(graph, facts, engine_id, knobs) -> Optional[str]:
    """Reject an affected backend configuration while retaining its siblings: the native FP8 split (STREAM_K=1),
    the native engines' 64-wide KV tile under an FP32 bias and engine 11's two-CTA cluster at KERNEL_CFG=1."""
    import cudnn
    from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID

    if facts is None or facts.invalid is not None or facts.is_backward:
        return None
    if not facts.is_fp8:
        return _half_fp32_bias_plan_guard(facts, engine_id, knobs) or _eng11_cga_hang_plan_guard(facts, engine_id, knobs)
    if facts.device_cc not in ((10, 0), (10, 3)) or facts.s_q <= 1:
        return None
    if facts.dtype_o not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2):
        return None
    version = cudnn.backend_version()
    if not 92400 <= version < FP8_PREFILL_SPLIT_WRONG_O_FIXED_IN:
        return None
    opaque = engine_id == BACKEND_HEURISTIC_ENGINE_ID
    if not opaque and (engine_id not in (3, 10) or not knobs or knobs.get(cudnn.knob_type.STREAM_K) != 1):
        return None
    return (
        f"cuDNN {cudnn.backend_version_string()} native FP8 prefill STREAM_K=1 returns incorrectly scaled O "
        f"on SM100/SM103 (reproduced in 9.24.0.43 and 9.25.1.1, fixed in 9.26.0.51); "
        + ("an opaque backend fallback cannot exclude that configuration" if opaque else "STREAM_K=0 and other engines remain available")
    )
