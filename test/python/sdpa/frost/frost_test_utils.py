# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run-condition markers for the FROST SDPA suites.

One gate for the suite, aligned with what the ENGINES declare
(``Capabilities.sm_lo``/``sm_hi`` in sdpa/fwd/engines.py) rather than
re-derived per file. Five files each carried their own copy pinned to exactly
(10, 0), so every one skipped on sm103 -- and would have on Rubin and Thor --
while the engines they test serve the whole line.
"""

import contextlib
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
from typing import NamedTuple

import pytest


def _active_sm():
    import torch

    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


_SM = _active_sm()

# Floor for anything that needs a backend SDPA plan or a DSL kernel: the
# backend declines SDPA below Ampere and the DSL has no sm_7x target, so a
# Turing card (the fallback GPU on a runner whose Ampere board has dropped
# out) must skip these rather than fail them.
requires_sm80 = pytest.mark.skipif(
    _SM is None or _SM < 80,
    reason="needs an SM80+ GPU, have " + ("none" if _SM is None else f"sm_{_SM}"),
)
requires_blackwell = pytest.mark.skipif(
    _SM is None or not (100 <= _SM <= 119),
    reason="needs an SM100-line GPU (100 <= SM <= 119), have " + ("none" if _SM is None else f"sm_{_SM}"),
)
# Pre-Rubin gate for the suites whose lowerings do not exist on the Rubin
# line (f16/bf16 and MXFP8 SM100 paths; Rubin serves per-tensor FP8 only) —
# these must SKIP on cc10.7 so the Rubin CI lane can run the whole frost
# directory (the lane's FROST_TEST_PATHS note asks exactly for this).
requires_pre_rubin_blackwell = pytest.mark.skipif(
    _SM is None or not (100 <= _SM <= 106),
    reason="needs a pre-Rubin SM100-line GPU (100 <= SM <= 106; no f16/MXFP8 Rubin lowering), have " + ("none" if _SM is None else f"sm_{_SM}"),
)
requires_blackwell_geforce = pytest.mark.skipif(
    _SM is None or not (120 <= _SM <= 129),
    reason="needs an SM120-line GPU, have " + ("none" if _SM is None else f"sm_{_SM}"),
)


def requires_bwd_engine_row(name):
    """``skipif`` off the sm range the named FROST backward engine row DECLARES (``Capabilities.sm_lo`` / ``sm_hi`` in
    sdpa/bwd/engines.py), read from the row at import -- never a per-file copy of the range.  For the rows whose bodies are
    compiled per device (the ``sdpa_bwd_sm100_d128`` family: ``--gpu-arch sm_{cc}a`` from the device cc, cc 10.0 / 10.3 and,
    since the Rubin admission, cc 10.7) a suite gated on ``requires_pre_rubin_blackwell`` would skip exactly the lane that
    needs to run; this marker follows the row instead."""
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    caps = next(s for s in ENGINE_SPECS if s.name == name).capabilities
    return pytest.mark.skipif(
        _SM is None or not (caps.sm_lo <= _SM <= caps.sm_hi),
        reason=f"needs a GPU in the {name} row's range (SM{caps.sm_lo}-{caps.sm_hi}), have " + ("none" if _SM is None else f"sm_{_SM}"),
    )


# Rubin gate for the suites whose lowerings exist ONLY from cc 10.7 up (the
# sm107 kernel trees; their engine rows declare sm_lo=107 / sm_hi=119, so the
# marker mirrors that range rather than pinning (10, 7)).
requires_rubin = pytest.mark.skipif(
    _SM is None or not (107 <= _SM <= 119),
    reason="needs a Rubin-line GPU (107 <= SM <= 119), have " + ("none" if _SM is None else f"sm_{_SM}"),
)


def _dsl_usable():
    """``(usable, why_not)`` for the DSL these engines lower through.

    Version too, not just presence: the extra is deliberately NOT pinned to the
    floor (that would make cudnn-frontend incompatible with anything holding the
    DSL back -- quack-kernels pins ==4.6.0), so an environment can legitimately
    have an older one. The engines decline it; these tests must skip rather than
    fail, and for the same reason.
    """
    from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_state, cutedsl_too_old

    if _SM is not None and _SM < 80:
        return False, f"cutedsl has no sm_{_SM} target (needs SM80+)"
    installed, version = cutedsl_state()
    if not installed:
        return False, "needs the cutedsl extra (nvidia-cutlass-dsl)"
    if cutedsl_too_old(version):
        want = ".".join(str(v) for v in CUTEDSL_MIN_VERSION)
        return False, f"needs nvidia-cutlass-dsl >= {want}, have {version[1]}"
    return True, ""


_DSL_OK, _DSL_WHY = _dsl_usable()
requires_dsl = pytest.mark.skipif(not _DSL_OK, reason=_DSL_WHY or "cutedsl available")


@contextlib.contextmanager
def process_watchdog(seconds: float, what: str):
    """Kill THIS process (``os._exit(70)``) if the block runs longer than ``seconds``.

    For a kernel that can wedge its CUDA context: a wedged launch never returns to Python, so neither a pytest timeout
    plugin (not installed here) nor a signal handler (``torch.cuda.synchronize`` holds the GIL inside C++) can end the
    test -- only a daemon timer thread can, and exiting the whole process is the only way to free the GPU.  Exit code 70
    marks a watchdog kill (under xdist the worker crash is reported and the rest of the suite continues).  Wrap only the
    arm that can wedge, with a budget well above its compile + execute time.
    """

    def _abort():
        sys.stderr.write(f"\n[process_watchdog] {what} exceeded {seconds:.0f} s -- killing the test process (exit 70)\n")
        sys.stderr.flush()
        os._exit(70)

    timer = threading.Timer(seconds, _abort)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


@contextlib.contextmanager
def tensor_ending_at_unmapped_page(like):
    """A copy of the contiguous CUDA tensor ``like`` whose last byte is the last mapped byte of its reservation.

    The next granule is reserved but never mapped, so a kernel that reads past the tensor's end faults on every run,
    where an ordinary allocation usually hides the read inside a neighbouring block.
    """
    import torch
    from cuda.bindings import driver as cu

    def ok(result):
        err, *value = result if isinstance(result, tuple) else (result,)
        assert err == cu.CUresult.CUDA_SUCCESS, err
        return value[0] if value else None

    assert like.is_cuda and like.is_contiguous()
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = like.device.index
    gran = ok(cu.cuMemGetAllocationGranularity(prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
    nbytes = like.numel() * like.element_size()
    size = -(-nbytes // gran) * gran
    handle = ok(cu.cuMemCreate(size, prop, 0))
    base = ok(cu.cuMemAddressReserve(size + gran, 0, 0, 0))
    try:
        ok(cu.cuMemMap(base, size, 0, handle, 0))
        access = cu.CUmemAccessDesc()
        access.location = prop.location
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        ok(cu.cuMemSetAccess(base, size, [access], 1))

        class _View:
            __cuda_array_interface__ = dict(shape=(nbytes,), typestr="|u1", data=(int(base) + size - nbytes, False), version=3, strides=None)

        tail = torch.as_tensor(_View(), device=like.device).view(like.dtype).view(like.shape)
        tail.copy_(like)
        yield tail
        torch.cuda.synchronize(like.device)
    finally:
        cu.cuMemUnmap(base, size)
        cu.cuMemAddressFree(base, size + gran)
        cu.cuMemRelease(handle)


def _dsl_installed() -> bool:
    """For the few call sites that gate inside a test body rather than on it."""
    return _DSL_OK


def _is_plan_for(plan_name, engine) -> bool:
    """A plan reads ``<engine>[<knobs>]``: the heuristics name a concrete config
    for every entry, so match on the engine, not on the whole plan name."""
    if isinstance(engine, tuple):
        return any(_is_plan_for(plan_name, name) for name in engine)
    return plan_name == engine or plan_name.startswith(engine + "[")


def mxfp8_engine_names(arch="sm100") -> tuple[str, ...]:
    """Allowed MXFP8 engines for feature tests that exercise default selection: the row and its exact owners."""
    row = f"sdpa_fwd_prefill_{arch}_mxfp8"
    if arch == "sm100":
        return (
            row,
            "sdpa_fwd_sm100_d128_mxfp8_multi_q",
            "sdpa_fwd_sm100_d192_mxfp8_multi_q",
            "sdpa_fwd_sm100_d256_mxfp8_single_q",
            "sdpa_fwd_sm100_d512_mxfp8_slice_recompute",
            "sdpa_fwd_sm100_d512_mxfp8_retained_p",
        )
    if arch == "sm107":
        return (
            row,
            "sdpa_fwd_sm107_d128_mxfp8_multi_q",
            "sdpa_fwd_sm107_d192_mxfp8_multi_q",
            "sdpa_fwd_sm107_d256_mxfp8_single_q",
            "sdpa_fwd_sm107_d512_mxfp8_role_split",
        )
    return (row,)


def sm100_mxfp8_owner(d_qk, d_v, *, retained_p=False) -> str:
    """The SM100 MXFP8 engine that serves these head dims (legality only); exact top-left SWA of one KV tile, unsplit, is retained P."""
    if (d_qk, d_v) != (512, 512):
        return mxfp8_engine_name("sm100", d_qk, d_v)
    return "sdpa_fwd_sm100_d512_mxfp8_retained_p" if retained_p else "sdpa_fwd_sm100_d512_mxfp8_slice_recompute"


def sm107_mxfp8_owner(d_qk, d_v) -> str:
    """The SM107 MXFP8 engine that serves exact head dims: one body per native shape; the row keeps anything else."""
    owners = {
        (128, 128): "sdpa_fwd_sm107_d128_mxfp8_multi_q",
        (192, 128): "sdpa_fwd_sm107_d192_mxfp8_multi_q",
        (256, 256): "sdpa_fwd_sm107_d256_mxfp8_single_q",
        (512, 512): "sdpa_fwd_sm107_d512_mxfp8_role_split",
    }
    return owners.get((d_qk, d_v), "sdpa_fwd_prefill_sm107_mxfp8")


def half_engine_names(arch="sm100") -> tuple[str, ...]:
    """Allowed half engines for feature tests that exercise default selection.

    Implementation/routing tests pin a single concrete name instead. This
    list only follows ownership; it contains no shape or performance policy.
    """
    if arch == "sm100":
        return (
            "sdpa_fwd_prefill_sm100",
            "sdpa_fwd_sm100_d128_multi_q",
            "sdpa_fwd_sm100_d64_quadrant",
            "sdpa_fwd_sm100_d192_multi_q",
            "sdpa_fwd_sm100_d128_single_q",
            "sdpa_fwd_sm100_d256_lookahead",
            "sdpa_fwd_sm100_d256_swap_ab",
            "sdpa_fwd_sm100_d512_role_split",
            "sdpa_fwd_sm100_d512_2x2",
        )
    if arch == "sm107":
        return (
            "sdpa_fwd_prefill_sm107",
            "sdpa_fwd_sm107_d128_multi_q",
            "sdpa_fwd_sm107_small_batch_pair",
            "sdpa_fwd_sm107_d192_multi_q",
            "sdpa_fwd_sm107_d256_lookahead",
            "sdpa_fwd_sm107_d256_swap_ab",
            "sdpa_fwd_sm107_shared_single_q",
            "sdpa_fwd_sm107_shared_d256_lookahead",
            "sdpa_fwd_sm107_d512_role_split",
            "sdpa_fwd_sm107_d512_2x2",
        )
    if arch == "sm120":
        return (
            "sdpa_fwd_prefill_sm120",
            "sdpa_fwd_sm120_d512_paired",
            "sdpa_fwd_sm120_d256_all_compute",
            "sdpa_fwd_sm120_decode_key_group",
            "sdpa_fwd_sm120_f16_general",
        )
    if arch == "sm90":
        return ("sdpa_fwd_sm90_d64_one_wg", "sdpa_fwd_sm90_f16_three_wg", "sdpa_fwd_sm90_d128_multi_q", "sdpa_fwd_sm90_d192x128_multi_q")
    if arch == "sm80":
        return ("sdpa_fwd_prefill_sm80", "sdpa_fwd_sm80_f16_k_prefetch", "sdpa_fwd_sm80_d256_kv_prefetch", "sdpa_fwd_sm80_wide_cooperative")
    return (f"sdpa_fwd_prefill_{arch}",)


def mxfp8_engine_name(arch, d_qk, d_v) -> str:
    """Exact implementation owner for a block-scaled forward test declaration."""
    if arch == "sm107":
        return sm107_mxfp8_owner(d_qk, d_v)
    if arch == "sm100":
        owner = {
            (64, 64): "sdpa_fwd_sm100_d128_mxfp8_multi_q",
            (128, 128): "sdpa_fwd_sm100_d128_mxfp8_multi_q",
            (192, 128): "sdpa_fwd_sm100_d192_mxfp8_multi_q",
            (256, 256): "sdpa_fwd_sm100_d256_mxfp8_single_q",
            (512, 512): "sdpa_fwd_sm100_d512_mxfp8_slice_recompute",
        }.get((d_qk, d_v))
        if owner is not None:
            return owner
    return sm120_owner(f"sdpa_fwd_prefill_{arch}_mxfp8", d_qk, d_v) if arch == "sm120" else f"sdpa_fwd_prefill_{arch}_mxfp8"


def sm80_owner(d_qk, d_v, facts=None):
    """The SM80 forward engine that serves these head dims, for this graph's KV layout when facts are given (legality only, no ranking)."""
    from cudnn.sdpa.fwd.kernels.sm80 import half_flavor_contract as half

    rows = None if facts is None else half.paged_q_rows(facts.b, facts.h_q, facts.s_q, facts.has_paged_kv)
    return half.implementation_for(d_qk, d_v, rows) or half.LEGACY_ROW


def sm120_owner(row, d_qk, d_v, tile_m=None):
    """The SM120 forward engine that may serve these head dims for ``row``'s input type (legality only, no ranking).

    Half head tiles and their envelopes have two owners named by TILE_M; without one, both are returned for a ranked pin."""
    from cudnn.sdpa.fwd.kernels.sm120 import half_exact_contract as exact
    from cudnn.sdpa.fwd.kernels.sm120.d512_f16_paired import contract as half
    from cudnn.sdpa.fwd.kernels.sm120.d512_fp8_paired import contract as fp8
    from cudnn.sdpa.fwd.kernels.sm120.d512_mxfp8_paired import contract as mxfp8

    from types import SimpleNamespace

    facts = SimpleNamespace(d_qk=d_qk, d_v=d_v)
    shape = exact.padded_shape(facts)
    if row == exact.LEGACY_ROW and shape is not None:
        prefill = exact.ALL_COMPUTE if shape == exact.D256 else exact.GENERAL
        if tile_m is None:
            return (prefill, exact.KEY_GROUP)
        return exact.KEY_GROUP if tile_m in exact.key_group.QUERY_TILES else prefill
    from cudnn.sdpa.fwd.kernels.sm120 import quantized_general_contract as quant

    if quant.padded_shape(facts) is not None:
        general = {quant.fp8.LEGACY_ROW: quant.FP8, quant.mxfp8.LEGACY_ROW: quant.MXFP8}
        if row in general:
            return general[row]
    wide = {half.LEGACY_ROW: half, fp8.LEGACY_ROW: fp8, mxfp8.LEGACY_ROW: mxfp8}.get(row)
    return wide.NAME if wide is not None and wide.padded_shape(facts) is not None else row


def sm90_half_owner(d_qk, d_v, *, paged=False) -> str:
    if (d_qk, d_v) == (64, 64):
        return "sdpa_fwd_sm90_f16_three_wg" if paged else "sdpa_fwd_sm90_d64_one_wg"
    return "sdpa_fwd_sm90_f16_three_wg"


def sm120_half_owner(d_qk, d_v, tile_m=None):
    return sm120_owner("sdpa_fwd_prefill_sm120", d_qk, d_v, tile_m)


def fp8_engine_names(arch="sm100") -> tuple[str, ...]:
    """Per-tensor FP8 owners for feature tests; routing tests pin one name."""
    if arch == "sm100":
        return (
            "sdpa_fwd_prefill_sm100_fp8",
            "sdpa_fwd_sm100_d512_fp8_role_split",
            "sdpa_fwd_sm100_d256_fp8_single_q",
            "sdpa_fwd_sm100_d192_fp8_multi_q",
            "sdpa_fwd_sm100_d128_fp8_multi_q",
            "sdpa_fwd_sm100_d128_fp8_dual_kv",
            "sdpa_fwd_sm100_d128_fp8_swap_ab",
        )
    if arch == "sm120":
        return ("sdpa_fwd_prefill_sm120_fp8", "sdpa_fwd_sm120_d512_fp8_paired", "sdpa_fwd_sm120_fp8_general")
    if arch == "sm90":
        return ("sdpa_fwd_sm90_decode_fp8", "sdpa_fwd_sm90_d128_fp8")
    if arch == "sm107":
        return (
            "sdpa_fwd_prefill_sm107_fp8",
            "sdpa_fwd_sm107_d128_fp8_multi_q",
            "sdpa_fwd_sm107_d128_fp8_swap_ab",
            "sdpa_fwd_sm107_d192_fp8_multi_q",
            "sdpa_fwd_sm107_d256_fp8_single_q",
            "sdpa_fwd_sm107_d512_fp8_role_split",
        )
    return (f"sdpa_fwd_prefill_{arch}_fp8",)


# The SM80 backward row's bodies; a pin to the pair takes whichever the graph selects.
SM80_BWD_OWNERS = ("sdpa_bwd_sm80_f16_d64", "sdpa_bwd_sm80_f16_two_subgroup")
# The SM80 bodies compiled for a later part: each lists after every row written for that part. The contract tests of
# those rows set these aside; test_sdpa_fwd_thd_sm80.py and test_sdpa_bwd_wide_sm80.py pin them.
SM80_BODY_TRAIL_ROWS = frozenset({"sdpa_fwd_prefill_sm80_later_parts", "sdpa_bwd_sm90_f16_two_subgroup", "sdpa_bwd_sm100_f16_two_subgroup"})


def select_engine(graph, name, tiles=None, pack_gqa=None, split_kv=None, sched_policy=None):
    """Pin the ranked entry for engine ``name`` (or an explicit tuple of names; graph.plans holds the backend's
    plans and the python engines' in one list). A pin is strict: check_support /
    build_plans raise if that engine declines the graph.

    The FIRST entry for that engine is the heuristics' own best guess for this
    shape. ``tiles`` / ``pack_gqa`` / ``split_kv`` / ``sched_policy`` pin a different one, so a
    test can run a config the best guess would not choose. Filters match the STRUCTURED knobs,
    not the rendered plan name: substring matching a name would let a request
    for tile_n=128 select a tile_n=1280 plan, and the test would pass having
    run something else. Every filter — and each ``tiles`` component — is
    None-transparent (matches any value), so a test can pin just kv_tile
    (the auto-tile_m graph_api cases) or nothing at all (the best guess).
    Returns the pinned ``PlanConfig`` so a test can read the knobs the
    heuristics filled in (``split_kv``, tiles, ...).
    """
    names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
    want_m, want_n = tiles if tiles is not None else (None, None)

    def _wanted(i):
        if not _is_plan_for(names[i], name):
            return False
        return all(
            want is None or getattr(graph.plans[i].knobs, field, None) == want
            for field, want in (("tile_m", want_m), ("tile_n", want_n), ("pack_gqa", pack_gqa), ("split_kv", split_kv), ("sched_policy", sched_policy))
        )

    index = next((i for i in range(len(names)) if _wanted(i)), None)
    assert (
        index is not None
    ), f"no plan for engine {name!r} with tiles={tiles} pack_gqa={pack_gqa} split_kv={split_kv} sched_policy={sched_policy}; plans={names}"
    graph.select_plan(index)
    return graph.plans[index]


def offers_engine(graph, name) -> bool:
    """Whether any ranked entry is a plan for engine ``name``."""
    return any(_is_plan_for(graph.get_plan_name_at_index(i), name) for i in range(len(graph.plans)))


def make_dense_stats(batch: int, heads: int, sequence: int, layout: str):
    """Allocate dense Stats in compact or permuted-and-gapped storage."""
    import torch

    if layout == "contiguous":
        return torch.empty(batch, heads, sequence, 1, dtype=torch.float32, device="cuda")
    if layout == "strided":
        storage = torch.empty(sequence + 7, heads + 2, batch, dtype=torch.float32, device="cuda")
        stats = storage.permute(2, 1, 0)[:, :heads, :sequence].unsqueeze(-1)
        assert not stats.is_contiguous()
        return stats
    raise ValueError(f"unknown dense Stats layout {layout!r}")


_CUTE_DTYPE = {
    "torch.float16": "Float16",
    "torch.bfloat16": "BFloat16",
    "torch.float32": "Float32",
    "torch.int32": "Int32",
    "torch.int64": "Int64",
    "torch.int8": "Int8",
    "torch.float8_e4m3fn": "Float8E4M3FN",
    "torch.float8_e5m2": "Float8E5M2",
}


def check_decode_q_rows(host, sq):
    """The direct driver's Q-row guard, the contract the production binder validates: a decode body WITHOUT the token-unit
    axis covers ``S_q x HEADS_PER_TILE <= N_Q`` only and rejects more rows; a body that declares ``Q_TOKEN_UNITS`` serves
    any ``S_q`` as ``ceil(S_q / Q_BOX_TOKENS)`` units per head group, so the guard yields.  ``host`` is the module's host
    entry (its ``__globals__`` is the compiled module's namespace)."""
    import inspect

    namespace = inspect.unwrap(host).__globals__
    if "N_Q" in namespace and not namespace.get("Q_TOKEN_UNITS", False) and sq * namespace["HEADS_PER_TILE"] > namespace["N_Q"]:
        raise ValueError(f"decode Q rows exceed the compiled {namespace['N_Q']}-row tile")


def uncached_compile(monkeypatch):
    """Compile every template kernel afresh for the rest of the test, with the compiled cache and the in-process memo off:
    ``mod.compile`` then returns the DSL's in-process callable instead of a reloaded export."""
    from cudnn.frost import template_loader

    monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", "1")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.setattr(template_loader, "_MODULES", {})


def launch_f16(
    fn,
    q,
    k,
    v,
    o,
    lse,
    sinks,
    seq_kv,
    o_desc,
    problem_size,
    scale_log2,
    units,
    seq_q_lens_addr,
    *,
    o_partial_f32=None,
    block_table_tensor=None,
    block_table_v_tensor=None,
    page_size=0,
    stream=None,
    host,
):
    """Drive an EXPLICIT_ABI f16 host from BSHD torch tensors: the same operand
    list the old tensor entry took, translated to pointers plus (batch, seq, head) strides.
    Dense (padded) only — THD goes through the adapter. Direct tests must honor the
    compiled head packing and decode tile; production validates these in the binder.

    ``host`` is the template module's ``_host``: its signature names the ABI slots this
    passes. ``fn``'s may not -- with the compiled cache off, ``fn`` is the DSL's in-process
    callable, whose signature is ``(*args, **kwargs)``."""
    import inspect

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    gmem = cute.AddressSpace.gmem

    def P(t, align=16):
        return None if t is None else make_ptr(getattr(cutlass, _CUTE_DTYPE[str(t.dtype)]), t.data_ptr(), gmem, assumed_align=align)

    paged = block_table_tensor is not None
    b, h, kh, sq, skv, _ = problem_size
    namespace = inspect.unwrap(host).__globals__
    cfg = namespace["CFG"]
    if cfg.PACK_GQA and h != kh * cfg.QH_PER_KH:
        raise ValueError(f"PACK_GQA requires H_q == H_kv * {cfg.QH_PER_KH}; got H_q={h}, H_kv={kh}")
    check_decode_q_rows(host, sq)
    if paged:
        skv, n_pages = block_table_tensor.shape[1] * page_size, k.shape[0]
        k_st, v_st = (k.stride(0), k.stride(1), k.stride(2)), (v.stride(0), v.stride(1), v.stride(2))
        t_st = (block_table_tensor.stride(0), block_table_tensor.stride(1))
    else:
        n_pages = 0
        k_st, v_st = (k.stride(0), k.stride(1), k.stride(2)), (v.stride(0), v.stride(1), v.stride(2))
        t_st = (0, 0)
    kw = dict(
        q_ptr=P(q),
        k_ptr=P(k),
        v_ptr=P(v),
        o_ptr=P(o),
        lse_ptr=P(lse, 4),
        sinks_ptr=P(sinks),
        meta_ptr=P(seq_kv),
        o_desc_ptr=P(o_desc),
        problem_size=(b, h, kh, sq, skv, 0),
        q_strides=(q.stride(0), q.stride(1), q.stride(2)),
        k_strides=k_st,
        v_strides=v_st,
        o_strides=(o.stride(0), o.stride(1), o.stride(2)),
        lse_strides=tuple(lse.stride()) if lse is not None else (0, 0, 0),
        lse_ext=0,
        scale_softmax_log2=scale_log2,
        n_thd_units=units,
        seq_q_lens_addr=seq_q_lens_addr,
        thd_q_lens_ptr=None,
        thd_kv_lens_ptr=None,
        thd_lens_form=None,
        o_partial_ptr=P(o_partial_f32),
        block_table_ptr=P(block_table_tensor, 4),
        block_table_v_ptr=P(block_table_v_tensor, 4),
        table_strides=t_st,
        table_v_strides=(tuple(block_table_v_tensor.stride()) if block_table_v_tensor is not None else t_st) if paged else None,
        n_pages=n_pages,
        # The d128 decode tile's ragged-Q leg slots (dense launches leave them
        # dead: RAGGED_Q is off in every direct test's params); filtered out for
        # hosts that do not carry them.
        ragged_q_addr=0,
        ragged_q_div=1,
        # The d256 half bodies' epilogue-gate slots (a pointer + a runtime stride triple, required by their host ABI): the gate is a
        # module specialization no direct test enables, so this is the no-gate pair the binders fill; filtered out for hosts that
        # do not carry them.
        gate_ptr=None,
        gate_strides=(0, 0, 0),
        # The d128 prefill hosts' ten APPENDED operand slots (both arch trees): the score side outputs, the additive bias, the
        # per-key kv_mask and the pre-scale bias divisor.  They are explicit on the production ABI (the prepared binder fills
        # them from the frame, compile()'s fakes shape them; a Python default would leave the compiled host un-persistable), so
        # a direct launch fills them too -- with the values of a plan WITHOUT the arms: None pointers, zero strides, unit
        # broadcast extents, inv_scale 1.0 (CFG.BIAS_MODE / KV_MASK_FORM fold the paths out of every direct test's rendering;
        # the stride / divisor slots are then unread).  Filtered out for hosts that do not carry them.
        score_max_ptr=None,
        score_sum_exp_ptr=None,
        score_max_strides=(0, 0, 0),
        score_sum_exp_strides=(0, 0, 0),
        bias_ptr=None,
        bias_strides=(0, 0, 0),
        bias_extents=(1, 1),
        kv_mask_ptr=None,
        kv_mask_batch_stride=0,
        inv_scale_softmax=1.0,
        # Direct template tests request split partials, leaving the optional
        # in-kernel final-output reduction disabled.
        final_o_ptr=None,
        final_lse_ptr=None,
        final_o_strides=(0, 0, 0),
        final_lse_strides=(0, 0, 0),
        # The batch-invariant launch counts (merged-O slots, persistent CTAs): no direct test renders a BI template, so the
        # no-BI values; filtered out for hosts that do not carry them.
        bi_om_slots=0,
        bi_persist_ctas=None,
    )
    params = set(inspect.signature(host).parameters)
    fn(**{name: value for name, value in kw.items() if name in params}, stream=stream)


# ---------------------------------------------------------------------------- SASS pins: trace-compile a kernel for a target arch and count opcodes
# A perf lever that is invisible to every numerics test (the exp2 MUFU / FMA split, the Amax_O FMNMX3 fold, a spill) has
# exactly one tripwire: the SASS.  These helpers compile ONE kernel module for ONE arch in a fresh subprocess
# (`CUTE_DSL_ARCH` needs no matching device -- the suite-level `requires_blackwell` is what confines the pins to the
# Blackwell-line lanes), dump the cubin, disassemble it with the first nvdisasm on $CUDA_PATH/bin or $PATH that decodes
# the arch, and hand the caller the opcode counts plus whatever module-derived expectations the probe body printed.
# SKIPS (never fails) when no nvdisasm decodes the cubin; a compile failure IS a failure.

# Opcode -> the substrings a listing line must all contain.  The leading space on the packed ops keeps `FFMA2` from
# matching a hypothetical `XFFMA2`; `MUFU.EX2` also matches `MUFU.EX2.F16x2`-style variants on purpose.  `BSSY` and the
# per-lane ` SYNCS.ARRIVE` (the leading space excludes the uniform `USYNCS.ARRIVE`) are the two opcodes that tell the
# scheduler credit arrive's lowerings apart: the lane-compare branch form costs one BSSY reconverge and `cga_size` arrives
# per call site, the predicated form none and one (`tile_dsl/scheduler.py::read_tile_id_arrive`).
# A count spec is a tuple of substrings a line must ALL contain, or ``("regex:", <pattern>)`` for the few opcodes whose
# name must not be spelled in this source (the CI guardword scan): the predicate-to-general-register move is counted through
# the pattern ``" P\dR "`` (P, a digit, R -- the reverse of R2P).
SASS_OPCODE_COUNTS = {
    "MUFU_EX2": ("MUFU.EX2",),
    "FFMA2": (" FFMA2",),
    "FADD2": (" FADD2",),
    "FSETP": ("FSETP",),
    "FSEL": ("FSEL",),
    "FMNMX3": ("FMNMX3",),
    "STL": ("STL",),
    "LDL": ("LDL",),
    "BSSY": ("BSSY",),
    "SYNCS_ARRIVE": (" SYNCS.ARRIVE",),
}
# The masked-softmax-arm pins (`tile_dsl.mask.apply_mask_chunk`, the bit-word form): every masked KV-tile body carries 4 R2P
# per 32-column keep-word and ~0.04 ISETP per cell; the per-cell compare + select form it replaced carried 0 R2P and one ISETP
# per cell per mask term, and a build that ran out of predicate registers spilled them into GPRs through predicate-to-register moves.
MASK_SASS_OPCODE_COUNTS = {
    **SASS_OPCODE_COUNTS,
    "R2P": (" R2P ",),
    "ISETP": (" ISETP",),
    "PRED2GPR": ("regex:", r" P\dR "),
}

_SASS_PROBE_TEMPLATE = """
import glob, hashlib, json, os, re, subprocess, sys
dump, arch, params_json, cands = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
os.environ["CUTE_DSL_DUMP_DIR"] = dump          # read once, at the first cutlass import
os.environ["CUTE_DSL_KEEP"] = "cubin"            # keep the cubin, disassemble it ourselves
os.environ["CUTE_DSL_ARCH"] = arch               # unconditional: an inherited value would pin the wrong target's SASS
os.environ["CUDNN_FRONTEND_DISABLE_COMPILED_CACHE"] = "1"  # a compiled-plan cache HIT skips ptxas and dumps no cubin
from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module, supported_cgas_for
from cudnn.sdpa.fwd.config_sm100 import TemplateParams
params_kw = json.loads(params_json)
%(body)s
cubins = sorted(glob.glob(os.path.join(dump, "*.cubin")), key=os.path.getmtime)
if not cubins:
    print("FAIL no cubin dumped into", dump, os.listdir(dump)); sys.exit(3)
print("CUBIN_MD5", hashlib.md5(open(cubins[-1], "rb").read()).hexdigest())
nvd = None
for c in cands:
    try:
        proc = subprocess.run([c, "-c", cubins[-1]], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        print("REJECT", c, "->", repr(exc)); continue
    if proc.returncode == 0 and proc.stdout.strip():
        nvd = c; print("NVDISASM", c); break
    print("REJECT", c, "->", (proc.stderr.strip().splitlines() or [str(proc.returncode)])[-1])
if nvd is None:
    print("SKIP no nvdisasm candidate decodes the cubin"); sys.exit(0)
sass = subprocess.run([nvd, "-c", cubins[-1]], capture_output=True, text=True, check=True).stdout.splitlines()
%(scope)s
def cnt(*subs):
    if subs and subs[0] == "regex:":  # ("regex:", <pattern>): one match per line
        pat = re.compile(subs[1])
        return sum(1 for ln in sass if pat.search(ln))
    return sum(1 for ln in sass if all(sb in ln for sb in subs))
for key, subs in json.loads(%(counts)r).items():
    print("SASS", key, cnt(*subs))
print("SASS LINES", len(sass))
"""


def kernel_sass(lines, symbol_prefix="cudnn_kernel_cutlass__kernel", *, numbered_renderings=False):
    """Return one kernel's instructions. For aggregate diagnostics, include its numbered renderings when requested."""
    import re

    entries = {}
    current = None
    for line in lines:
        if re.match(r"\s*\.section\s+", line):
            match = re.match(r"\s*\.section\s+\.text\.([^,\s]+)", line)
            current = match.group(1) if match else None
            if current is None:
                continue
            # Implementation-owned attention kernels add their public name before the kernel symbol.
            owned = symbol_prefix == "cudnn_kernel_cutlass__kernel" and re.match(r"cudnn_sdpa_(?:fwd|bwd)_\w+_kernel_cutlass__kernel(?:_|$)", current)
            if owned or current == symbol_prefix or current.startswith(symbol_prefix + "_"):
                if current in entries:
                    raise AssertionError(f"duplicate attention text section {current}")
                entries[current] = []
        elif current in entries:
            entries[current].append(line)
    if numbered_renderings and len(entries) > 1:
        stems = {re.sub(r"_\d+$", "", name) for name in entries}
        if len(stems) != 1 or not all(re.search(r"_\d+$", name) for name in entries):
            raise AssertionError(f"expected numbered renderings of one attention kernel, found {list(entries)}")
    elif len(entries) != 1:
        raise AssertionError(f"expected one nonempty attention text section, found {list(entries)}")
    for name, section in entries.items():
        if not any(re.search(r"/\*\s*[0-9a-fA-F]+\s*\*/", line) and ";" in line for line in section):
            raise AssertionError(f"empty attention text section {name}")
    return [line for section in entries.values() for line in section]


def sass_probe_source(body: str, counts: dict = SASS_OPCODE_COUNTS) -> str:
    """The source of a SASS-probe subprocess.  ``body`` (dedented, column-0 statements) builds ``params`` from
    ``TemplateParams(..., **params_kw)``, loads the module with ``_load_sm100_kernel_module``, prints any
    module-derived expectation as ``<UPPER_NAME> <int>`` lines (e.g. ``EXPECT_MUFU_EX2 194``) and calls
    ``mod.compile(...)``; the template around it fixes the arch, dumps the cubin, picks an nvdisasm and prints one
    ``SASS <key> <count>`` line per entry of ``counts``."""
    return _SASS_PROBE_TEMPLATE % {"body": textwrap.dedent(body).strip("\n"), "counts": json.dumps(counts), "scope": ""}


def forward_sass_probe_source(body: str, counts: dict = SASS_OPCODE_COUNTS) -> str:
    """Generate a forward probe that counts only instructions in its attention entry."""
    return _SASS_PROBE_TEMPLATE % {
        "body": textwrap.dedent(body).strip("\n"),
        "counts": json.dumps(counts),
        "scope": inspect.getsource(kernel_sass) + "\nsass = kernel_sass(sass)",
    }


def unread_matrix_loads(sass_lines) -> list:
    """Rule 11 detector for a stage released by a barrier: every ``LDSM`` of a disassembly whose destination registers are
    not all read before the next ``BAR`` (any barrier), branch or exit, in text order. Returns ``(instruction, reason)``
    pairs, empty when each load feeds its consumer in front of every release. ``HMMA.16816`` reads 4 / 2 / 4 registers
    from its A / B / C operands and a ``.64`` / ``.128`` data operand 2 / 4; an address operand reads only the registers
    it names. A destination overwritten before it is read also counts as unread. A read under a predicate counts only when
    the load carries the same predicate and that predicate register has not been written since the load (a predicate
    in the first three operands, or ``R2P``, counts as a write); a predicated write still counts as an overwrite."""
    code = []
    for line in sass_lines:
        m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
        if m:
            g = re.match(r"^(@!?U?P[T\d]+)\s+(.*)$", m.group(1).strip())
            guard, body = (g.group(1), g.group(2)) if g else (None, m.group(1).strip())
            code.append((None if guard in ("@PT", "@UPT") else guard, body))
    found = []
    for i, (load_guard, ins) in enumerate(code):
        m = re.match(r"(LDSM\S*)\s+R(\d+),", ins)
        if not m:
            continue
        ldsm_regs = 4 if m.group(1).endswith(".4") else 2 if m.group(1).endswith(".2") else 1
        if "1616" in m.group(1):
            ldsm_regs *= 2
        pending = {int(m.group(2)) + k for k in range(ldsm_regs)}
        pred = re.search(r"U?P\d+", load_guard).group(0) if load_guard else None
        same_guard = load_guard
        reason = "end of text"
        for guard, later in code[i + 1 :]:
            op, _, rest = later.partition(" ")
            if op.startswith("BAR"):
                reason = f"R{sorted(pending)} unread at {later}"
                break
            if op.startswith(("BRA", "EXIT", "RET", "CALL", "BSYNC", "WARPSYNC")):
                reason = f"R{sorted(pending)} unread at the branch {later}"
                break
            ops = [o.strip() for o in rest.split(",")]
            nd = 0 if op.startswith(("ST", "RED", "ATOM")) else 1
            widths = (
                [4, 4, 2, 4]
                if op.startswith(("HMMA.16816.F32", "QMMA.16832"))
                else [4, 4, 2, 4, 1, 1] if op.startswith("QMMA.SF.16832") else [2, 4, 2, 2] if op.startswith("HMMA.16816.F16") else None
            )
            if widths is None:
                wide = re.search(r"\.(64|128)\b", op)
                widths = [{None: 1, "64": 2, "128": 4}[wide.group(1) if wide else None]] * len(ops)

            def cover(k):
                # An address operand ([R2+0x10]) reads only the registers it names: widening it would count reads that
                # never happen and hide an unread load.
                width = 1 if "[" in ops[k] else widths[k] if k < len(widths) else 1
                return {int(r) + w for r in re.findall(r"\bR(\d+)\b", ops[k]) for w in range(width)}

            if guard is None or guard == same_guard:
                pending -= set().union(set(), *(cover(k) for k in range(nd, len(ops))))
            if pred and (pred in ops[:3] or op.startswith("R2P")):
                # The guard no longer names the lanes that loaded, so later reads under it prove nothing.
                same_guard = None
            if not pending:
                break
            overwritten = pending & set().union(set(), *(cover(k) for k in range(nd)))
            if overwritten:
                reason = f"R{sorted(overwritten)} overwritten before a read at {later}"
                break
        if pending:
            found.append(((load_guard + " " if load_guard else "") + ins, reason))
    return found


def nvdisasm_candidates() -> list:
    """Every nvdisasm the pins may try, in preference order: $CUDA_PATH/bin first (an internal toolkit that decodes a
    newer arch than the wheel's), then $PATH.  Only existing executables."""
    cands = []
    if os.environ.get("CUDA_PATH"):
        cands.append(os.path.join(os.environ["CUDA_PATH"], "bin", "nvdisasm"))
    on_path = shutil.which("nvdisasm")
    if on_path:
        cands.append(on_path)
    return [c for c in dict.fromkeys(cands) if os.path.isfile(c) and os.access(c, os.X_OK)]


def arch_known_to_the_dsl(arch: str) -> bool:
    try:
        from cutlass.base_dsl.enums import Arch

        Arch.from_string(arch)
        return True
    except Exception:
        return False


# Spill counts are a property of the TOOLCHAIN at a fixed geometry, so a pin on them is a BOUND, never a compiler-specific
# literal.  The causal specializations of the three exp2-split kernels read STL / LDL 0 / 0 under cutlass-dsl 4.8.0.dev0 +
# the CUDA 13.5 ptxas and 1 / 1 under the CI lane's 4.7.0 + CUDA 13.3 ptxas, on sm_100a and sm_103a alike, on develop AND
# on the branch (review on PR #1178) -- an exact zero there fails a lane on which nothing changed.  A pin records the count
# MEASURED on the branch's own toolchain and :func:`assert_no_new_spills` accepts up to SPILL_TOLERANCE more per opcode: a
# real regression (a fold site or an emulated exp2 pair spilling its operands into local memory) adds tens of STL / LDL,
# the DSL / ptxas jitter one or two.
SPILL_TOLERANCE = 4


def assert_no_new_spills(stats: dict, pins: dict, tag: str = "") -> None:
    """``stats["STL"]`` / ``stats["LDL"]`` at or below ``pins["STL"]`` / ``pins["LDL"]`` plus :data:`SPILL_TOLERANCE`."""
    for key in ("STL", "LDL"):
        assert stats[key] <= pins[key] + SPILL_TOLERANCE, (
            f"{tag}{key} {stats[key]} > {pins[key]} + {SPILL_TOLERANCE}: new spills -- the pin is the count measured on the branch's own "
            f"toolchain, the tolerance the DSL / ptxas jitter (SPILL_TOLERANCE): {stats}"
        )


def cubin_frames(path) -> dict:
    """``{function: (stack frame bytes, local memory bytes)}`` read from a cubin's ELF, no toolkit binary needed.

    The global ``.nv.info`` section carries EIATTR_FRAME_SIZE (0x11) and EIATTR_MIN_STACK_SIZE (0x12) records, each
    ``(symbol index, bytes)``; local arrays are the ``.nv.local.<function>`` sections. These are the STACK and LOCAL columns
    of ``cuobjdump -res-usage``."""
    import struct

    with open(path, "rb") as f:
        blob = f.read()
    shoff = struct.unpack_from("<Q", blob, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    heads = [struct.unpack_from("<IIQQQQIIQQ", blob, shoff + i * shentsize) for i in range(shnum)]

    def cstr(base, off):
        return blob[base + off : blob.index(b"\0", base + off)].decode()

    secs = {cstr(heads[shstrndx][4], h[0]): h for h in heads}
    symtab, strtab = secs[".symtab"], secs[".strtab"]
    names = [cstr(strtab[4], struct.unpack_from("<I", blob, symtab[4] + 24 * k)[0]) for k in range(symtab[5] // 24)]
    frames = {}
    info = secs[".nv.info"]
    data, i = blob[info[4] : info[4] + info[5]], 0
    while i + 2 <= len(data):
        fmt, attr = data[i], data[i + 1]
        i += 2
        if fmt == 4:  # EIFMT_SVAL: u16 size, then the payload
            size = struct.unpack_from("<H", data, i)[0]
            if attr in (0x11, 0x12) and size == 8:
                sym, value = struct.unpack_from("<II", data, i + 2)
                frames[names[sym]] = max(frames.get(names[sym], 0), value)
            i += 2 + size
        else:  # EIFMT_NVAL / BVAL / HVAL: 0 / 1 / 2 payload bytes
            i += {1: 0, 2: 1, 3: 2}[fmt]
    local = {name[len(".nv.local.") :]: h[5] for name, h in secs.items() if name.startswith(".nv.local.")}
    return {fn: (frames.get(fn, 0), local.get(fn, 0)) for fn in set(frames) | set(local)}


class SassProbe(NamedTuple):
    stats: dict  # opcode key -> count, one per SASS_OPCODE_COUNTS entry (plus LINES)
    expect: dict  # every `<UPPER_NAME> <int>` line the probe body printed (module-derived expectations)
    cubin_md5: str


def run_sass_probe(tmp_path, *, probe_src: str, arch: str, params: dict, tag: str, timeout: int = 1500) -> SassProbe:
    """Run ``probe_src`` (from :func:`sass_probe_source`) for ``arch`` with the per-build ``params`` (the TemplateParams
    fields the adapter would derive for that device -- JSON-serialised into ``params_kw``) in a fresh interpreter and
    parse its output.  Skips when the DSL has no such arch or no nvdisasm decodes the cubin; a non-zero exit fails."""
    if not arch_known_to_the_dsl(arch):
        pytest.skip(f"this cutlass-dsl has no {arch}")
    cands = nvdisasm_candidates()
    if not cands:
        pytest.skip("no nvdisasm executable to try (CUDA_PATH unset and none on PATH)")
    # One dump dir per (arch, tag, params): two probes of the same kernel that differ only in ``params`` (the dense and the
    # causal specialization of one pin) must not share a dir, or the second compile trips over the first's.
    dump = tmp_path / f"{arch}_{tag}_{hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]}"
    dump.mkdir()
    argv = [sys.executable, "-c", probe_src, str(dump), arch, json.dumps(params), *cands]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, f"{arch} trace-compile of {tag} failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    out = proc.stdout.splitlines()
    if any(ln.startswith("SKIP") for ln in out):
        pytest.skip(str([ln for ln in out if ln.startswith(("SKIP", "REJECT"))]))
    stats = {ln.split()[1]: int(ln.split()[2]) for ln in out if ln.startswith("SASS ") and len(ln.split()) == 3 and ln.split()[2].isdigit()}
    expect = {}
    for ln in out:
        parts = ln.split()
        if len(parts) == 2 and parts[0].isupper() and parts[0] not in ("SASS", "CUBIN_MD5", "NVDISASM") and parts[1].lstrip("-").isdigit():
            expect[parts[0]] = int(parts[1])
    md5 = next((ln.split()[1] for ln in out if ln.startswith("CUBIN_MD5 ")), "")
    print(f"\n{tag} {arch} {params} SASS: {stats}; module says {expect}; cubin md5 {md5}")
    return SassProbe(stats, expect, md5)


def cuda_launch_names(*runs):
    """The CUDA kernel launches per callable under ``torch.profiler``, by name and in launch order (memset / memcpy excluded),
    or ``None`` when the profiler records no CUDA activity here (CUPTI absent, or failing to start -- the ONLY failure this
    swallows).  An exception raised by a callable propagates.  The caller skips EXPLICITLY on ``None`` (an empty capture is
    unavailable validation, never a missing-kernel finding) and asserts on the returned names OUTSIDE any handler, so a wrong
    launch census fails the test instead of printing "unverified" (the launch censuses of the MXFP8 backward, review of PR #1355)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    names = []
    for run in runs:
        prof = profile(activities=[ProfilerActivity.CUDA])
        try:
            prof.start()
        except Exception:  # noqa: BLE001 -- CUPTI unavailable on this box: the caller's bitwise pins stand on their own
            return None
        try:
            run()
            torch.cuda.synchronize()
        finally:
            prof.stop()
        names.append(
            [
                e.name
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA and "memset" not in e.name.lower() and "memcpy" not in e.name.lower()
            ]
        )
    return names if names and names[0] else None


def cuda_launch_counts(*runs):
    """CUDA kernel launches per callable under ``torch.profiler`` (memset / memcpy excluded), or ``None`` when the profiler
    records no CUDA activity here (CUPTI absent, or failing to start -- the ONLY failure this swallows).  An exception raised
    by a callable propagates, and the caller asserts on the returned counts OUTSIDE any handler, so a wrong launch count
    fails the test instead of printing "unverified" (the launch-count pins of the external-delta tests, review of PR #1352).
    The capture itself is ``cuda_launch_names``."""
    names = cuda_launch_names(*runs)
    return None if names is None else [len(n) for n in names]


def run_d512_delayed_observer(tmp_path, engine):
    """Delay a passive CTA before observing a reused empty slot; check liveness and gradients.

    The delay belongs only to the test's private template copy. No production knob or
    scheduling probability is involved. A child process bounds an unfixed kernel's hang.
    """
    from pathlib import Path

    import cudnn

    script = tmp_path / "delayed_observer.py"
    script.write_text(textwrap.dedent(r"""
        import hashlib, json, os, sys
        from pathlib import Path
        test_root, expected_fe, engine, work = sys.argv[1:]
        sys.path.insert(0, test_root)
        import conftest  # Preserve allocator setup and Transformer Engine import ordering.
        sys.path.insert(0, str(Path(test_root) / "sdpa/frost"))
        import torch
        import cudnn
        from cudnn.sdpa.bwd import api_dsl
        from frost_test_utils import process_watchdog, select_engine
        import test_sdpa_bwd_dsl_sm100 as ref

        assert Path(cudnn.__file__).resolve() == Path(expected_fe).resolve()
        api_dsl.STAGE2_2X2 = True
        original = api_dsl.load_template
        served = []

        def delayed(path, params, tag="template"):
            p = Path(path)
            relative = p.relative_to(Path(api_dsl.__file__).parent / "kernels").as_posix()
            expected = "sm107/d512_f16_2x2/kernel.py" if engine == "sdpa_bwd_sm107_d512" else "sm100/d512_f16_2x2/kernel.py"
            if relative == expected:
                source = p.read_text()
                begin = source.index("def _ldg_kv_tile(")
                end = source.index("\n@cute.jit\ndef _tmaldg_warp_group(", begin)
                section = source[begin:end]
                anchor = "    for c in cutlass.range_constexpr(CFG.N_CHUNKS):\n"
                assert section.count(anchor) == 1
                # Chunk 0 of the second KV tile reuses slot 0 on both the four-
                # and eight-stage rings. CTA 3 is passive on this even chunk.
                delay = (
                    "        if cutlass.const_expr(c == 0):\n"
                    "            if (pair_id == cutlass.Int32(1)) & (is_leader == False) & (kv_loop == cutlass.Int32(1)) & (tile_no == cutlass.Int32(0)):\n"
                    "                observer_start = cute.arch.globaltimer()\n"
                    "                while cute.arch.globaltimer() - observer_start < cutlass.Int64(10_000_000):\n"
                    "                    pass\n"
                )
                patched = source[:begin] + section.replace(anchor, anchor + delay) + source[end:]
                target = Path(work) / (p.parent.name + "_delayed_observer.py")
                target.write_text(patched)
                served.append(dict(path=str(p), sha256=hashlib.sha256(source.encode()).hexdigest(), params=repr(params)))
                path = str(target)
            return original(path, params, tag)

        api_dsl.load_template = delayed
        torch.manual_seed(1519)
        b, h, sq, skv, d = 1, 4, 256, 1024, 512
        tensors = {n: ref._bshd(b, s, h, d) for n, s in (("q", sq), ("k", skv), ("v", skv), ("do", sq))}
        o, lse, _, dq, dk, dv = ref._reference(*(tensors[n] for n in ("q", "k", "v", "do")))
        expected = (dq, dk, dv)
        tensors["o"] = torch.empty_like(tensors["q"]).copy_(o)
        tensors["stats"] = lse.unsqueeze(-1).contiguous()
        for n, like in (("dq", "q"), ("dk", "k"), ("dv", "v")):
            tensors[n] = torch.empty_like(tensors[like])
        g, ports, outputs = ref._build_graph(b, h, h, sq, skv, d, d**-0.5)
        select_engine(g, engine)
        g.check_support()
        g.build_plans()
        ports.update(zip(("dq", "dk", "dv"), outputs))
        pack = {ports[n]: t for n, t in tensors.items()}
        workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
        assert served, "the delayed twin template did not serve the graph"
        print("DELAYED_OBSERVER_SOURCE", json.dumps(served), flush=True)

        def check():
            for name, want in zip(("dq", "dk", "dv"), expected):
                got = tensors[name].float()
                cos = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
                rel = ((got - want).abs().max() / max(want.abs().max().item(), 1e-30)).item()
                assert cos > ref._TOL_COS and rel < ref._TOL_REL, (name, cos, rel)

        # Compilation is outside the execution watchdog; a slow compiler is not a hang.
        with process_watchdog(45.0, "D512 delayed empty-phase observer"):
            g.execute(pack, workspace)
            torch.cuda.synchronize()
            check()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g.execute(pack, workspace)
            for _ in range(8):
                for name in ("dq", "dk", "dv"):
                    tensors[name].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                check()
        print("DELAYED_OBSERVER_PASS", flush=True)
    """))
    env = dict(os.environ, CUDNN_FRONTEND_ENABLE_FROST_ENGINES="1", CUDNN_FRONTEND_COMPILED_CACHE=str(tmp_path / "compiled"))
    proc = subprocess.run(
        [sys.executable, str(script), str(Path(__file__).resolve().parents[2]), cudnn.__file__, engine, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    (tmp_path / "delayed_observer.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    assert proc.returncode == 0 and "DELAYED_OBSERVER_PASS" in proc.stdout, f"rc={proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"


# ------------------------------------------------------------------------------------------------------------ per-kernel PTX hashes
# A chain's dumped PTX module holds one `.visible .entry` per kernel it launches.  Two renderings are compared kernel by kernel through the md5 of
# each kernel's entry region alone; the module preamble (compiler banner, `.version` / `.target`, the dynamic-SMEM declaration) is not a kernel.
D128_THD_SHARED_KERNELS = ("dkv_reduce_thd_origins_kernel",)  # the dK / dV group fold launched by the one-CTA AND the pair grouped THD chains
_PTX_ENTRY = re.compile(r"^(?:\.visible )?\.entry (\S+?)\(", re.M)
_KERNEL_NAME = re.compile(r"^cudnn_kernel_cutlass_(\w+?_kernel)(?:_|$)")


def ptx_kernel_name(mangled: str) -> str:
    """The DSL function's name from a mangled entry symbol: ``cudnn_kernel_cutlass_<name>_kernel<type mangling>`` -> ``<name>_kernel``."""
    m = _KERNEL_NAME.match(mangled)
    return m.group(1) if m else mangled


def ptx_entry(text: str, symbol_prefix: str) -> tuple[str, str]:
    """Return the symbol and body of one PTX entry, excluding siblings and out-of-line functions."""
    import re

    entries = list(re.finditer(r"(?m)^[ \t]*(?:\.(?:visible|weak)\s+)?\.entry\s+([^\s(]+)", text))
    matches = [i for i, entry in enumerate(entries) if entry[1] == symbol_prefix or entry[1].startswith(symbol_prefix + "_")]
    assert len(matches) == 1, f"expected one PTX entry for {symbol_prefix}, found {[entry[1] for entry in entries]}"
    index = matches[0]
    end = entries[index + 1].start() if index + 1 < len(entries) else len(text)
    region = text[entries[index].end() : end]
    depth = 0
    for token in re.finditer(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|[{}]', region, re.S):
        if token[0] == "{":
            if depth == 0:
                start = token.end()
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                body = region[start : token.start()]
                assert body.strip(), f"empty PTX body for {symbol_prefix}"
                return entries[index][1], body
    raise AssertionError(f"incomplete PTX body for {symbol_prefix}")


def ptx_kernel_md5s(text: str) -> dict:
    """Hash every entry region. The shared THD fold has straight-line and
    grid-stride specializations in one module, selected by a runtime bound;
    both are hashed together in symbol order. Duplicate symbols and
    unrecognized multiple specializations remain errors.
    """
    entries = list(_PTX_ENTRY.finditer(text))
    regions = {}
    symbols = set()
    for i, m in enumerate(entries):
        end = entries[i + 1].start() if i + 1 < len(entries) else len(text)
        symbol = m.group(1)
        assert symbol not in symbols, f"duplicate PTX entry symbol {symbol}"
        symbols.add(symbol)
        name = ptx_kernel_name(symbol)
        variants = regions.setdefault(name, [])
        assert not variants or (name in D128_THD_SHARED_KERNELS and len(variants) == 1), f"unexpected multiple entries named {name} in one module"
        variants.append((symbol, text[m.start() : end]))
    return {name: hashlib.md5("".join(region for _, region in sorted(variants)).encode()).hexdigest() for name, variants in regions.items()}


@pytest.fixture
def packed_offsets_rows(monkeypatch):
    """Let the prefix-only THD backward rows (``thd`` without ``thd_ragged_offsets``) be offered THD graphs.

    In production those rows decline THD graphs: they address sequences at the length prefixes, so a padded layout would be
    mis-addressed. A suite that drives their lowering with PACKED offsets (offsets == prefix(lengths)) turns the gate off here.
    """
    from cudnn.sdpa.bwd import engines

    monkeypatch.setattr(engines, "_thd_offsets_mismatch", lambda capabilities, facts: None)
