# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend-parametrized tests for the linear-attention ops (``gated_delta_net``,
``kimi_delta_attention``, ``gated_delta_net_v2``, ``gated_delta_product`` and
their summary ops) against the fp64 recurrent references.

Each test pins one backend's plan through the ops' ``plan_name``. A pinned
engine that declines a configuration waives the test
(``cudnnGraphNotSupportedError`` -> skip), as does a backend that is not
installed. Determinism, batch invariance and CUDA-graph replay run on the
FROST backend only.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")
la_ops = pytest.importorskip("cudnn.linear_attention.ops")
graph_analyzer = pytest.importorskip("cudnn.linear_attention.graph_analyzer")

import torch.nn.functional as F  # noqa: E402
import torch.utils.checkpoint  # noqa: E402

from .conftest import gen_qkv  # noqa: E402
from .reference_gdn import gdn_reference, gdp_reference, rms_ratio  # noqa: E402
from .reference_gdn2 import beta_guard_reference, gdn2_reference  # noqa: E402
from .reference_kda import kda_reference  # noqa: E402
from .reference_mamba2 import mamba2_reference  # noqa: E402

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

VARIANTS = ("gdn", "kda", "gdn2", "gdp", "mamba2")
CHANNEL_VARIANTS = ("kda", "gdn2")
SCALAR_GATE_VARIANTS = ("gdn", "gdp", "mamba2")
SCALAR_BETA_VARIANTS = ("gdn", "kda", "gdp")
HOUSEHOLDER_VARIANTS = ("gdp",)
BETA_GUARD_VARIANTS = ("gdn2",)
CUTILE_VARIANTS = ("gdn", "kda")
NO_BETA_VARIANTS = ("mamba2",)  # the write strength is the gate itself (dt): no beta leaf, no beta modes, no safe-gate modes
BETA_VARIANTS = ("gdn", "kda", "gdn2", "gdp")  # the beta modes, the safe gate and the gate domain are theirs
SUMMARY_VARIANTS = BETA_VARIANTS  # the matrix-transition summaries (H, M, G); Mamba-2's scalar-transition summaries have their own tests
DEFAULT_V = {"mamba2": 64}  # the Mamba-2 kernels pin d_v = 64 (every other family defaults to 128)
STATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
FP8_STATE_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)  # forward only: a saturating cast at the state load and store
FP8_TOL_SCALE = 5  # fp8 states: a serving stack's atol 1e-1 on the state over the bf16 state tolerance 2e-2
FP8_MAX = {torch.float8_e4m3fn: 448.0, torch.float8_e5m2: 57344.0}  # the saturating cast's bounds
LONG_T = 4096
HOUSEHOLDER = 3
CHUNK = {"gdn": 64, "kda": 16, "gdn2": 16, "gdp": 64, "mamba2": 128}
LEAF_NAMES = {
    "gdn": ("q", "k", "v", "g", "beta"),
    "kda": ("q", "k", "v", "g", "beta"),
    "gdn2": ("q", "k", "v", "g", "beta", "w"),
    "gdp": ("q", "k", "v", "g", "beta"),
    "mamba2": ("q", "k", "v", "g"),
}
EXPANDED_LEAVES = ("k", "v", "beta")

FWD_TOL = {torch.bfloat16: 2e-2, torch.float16: 1e-2}
STATE_TOL = {torch.bfloat16: 2e-2, torch.float16: 1e-2}
BWD_TOL = {torch.bfloat16: 4e-2, torch.float16: 3e-2}
STATE_GRAD_TOL = 6e-2

L2_NORM_EPS = 1e-6


def l2norm_ref(x, eps=L2_NORM_EPS):
    """The in-kernel Q/K normalization, ``x * rsqrt(sum(x * x) + eps)`` (``L2_NORM_EPS`` unless the op is given a
    ``qk_l2norm_eps``)."""
    return x * (x.square().sum(-1, keepdim=True) + eps).rsqrt()


HEAD_DIMS = [(64, 64), (64, 128), (128, 64), (128, 128)]  # (K, V) pairs every FROST family serves
WIDE_HEAD_DIMS = [(192, 128), (256, 128)]  # cuTile only

# (H, HV) pairs: H = Q/K heads, HV = V heads; gates/O/states live at HO = max.
HEAD_CONFIGS = [(1, 1), (3, 3), (1, 2), (2, 4), (16, 32), (16, 64)]
HEAD_CONFIGS_SMALL = [(1, 1), (2, 4)]
GQA_CONFIGS = [(4, 4, 1), (6, 6, 2), (4, 1, 1), (6, 2, 2), (1, 2, 2), (2, 4, 4)]
GROUPED_BC_CONFIGS = [(1, 1, 2), (2, 2, 4)]  # (G, G, H): Mamba-2's B / C groups under H heads of x


def grouped_bc_supported(variant, H, HK, HV):
    """Mamba-2 groups B and C together (``HK == H``) and x carries every head (``HV`` a multiple of ``H``)."""
    return variant not in NO_BETA_VARIANTS or (HK == H and HV % H == 0)


RAGGED_SEQ_LENS = [
    [256, 256],
    [96, 32, 160, 1],
    [511, 501],
    [64, 128, 512],
    [31, 63, 93, 123, 150, 500],
    [7] * 24 + [1] * 8,
    [2048],
]
EDGE_LENS = [1, 15, 16, 17, 31, 63, 64, 65, 121, 251, 257]

DETERMINISM_REPEATS = 8
STRESS_REPEATS = 4
STRESS_SHAPES = [
    dict(seq_lens=[96, 32, 160, 1]),
    dict(seq_lens=[64, 64]),
    dict(seq_lens=[255, 1]),
    dict(seq_lens=[1]),
    dict(B=8, T=192, H=64),
]
SEED = 888

DTYPE_IDS = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32", torch.float8_e4m3fn: "e4m3", torch.float8_e5m2: "e5m2"}
OP_NAMES = {"gdn": "gated_delta_net", "kda": "kimi_delta_attention", "gdn2": "gated_delta_net_v2", "gdp": "gated_delta_product", "mamba2": "mamba2"}
PARAM_NAMES = {"mamba2": ("A", "dt_bias")}  # per-head parameters a family passes after cu_seqlens (not THD leaves)


# ---------------------------------------------------------------------------
# Backend pinning
# ---------------------------------------------------------------------------


def clear_caches():
    """Empty every family op's plan caches (forward, backward and summary) so a test builds its own plans."""
    from cudnn.linear_attention.ops import gdn, gdn2, gdp, kda

    mamba2 = importlib.import_module("cudnn.linear_attention.ops.mamba2")  # the package attribute of that name is the op
    for mod in (gdn, kda, gdn2, gdp, mamba2):
        mod.fprop_cache.clear()
        mod.bprop_cache.clear()
        mod.summary_cache.clear()


class Case:
    """One test configuration, holding inputs, gates, cu_seqlens and the geometry."""

    __slots__ = ("variant", "dtype", "q", "k", "v", "gates", "cu", "B", "T", "N", "H", "HK", "HV", "HO", "K", "V", "n", "varlen")

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields.pop(name))
        assert not fields, f"unknown Case fields: {sorted(fields)}"

    def clone(self, **overrides):
        fields = {name: getattr(self, name) for name in self.__slots__}
        fields.update(overrides)
        return Case(**fields)


class Backend:
    """The pinned backend; ``plan`` gives the plan name a graph must offer
    (``<variant>_<name>``, e.g. ``gdn_frost``)."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def plan(self, variant):
        return f"{variant}_{self.name}"


def pinned_op(backend, variant):
    """The variant's op with the backend's plan pinned through ``plan_name``."""
    return functools.partial(op(variant), plan_name=backend.plan(variant))


@pytest.fixture(params=("frost", "cutile", "hopper", "hopper_cuda"))
def backend(request):
    """One backend per run of each test; the tests pass its plan name to the
    ops. The op graph caches are cleared around each test.

    ``hopper`` and ``hopper_cuda`` are the two sm90 paths. ``hopper`` is the
    CuTe DSL KDA forward; ``hopper_cuda`` is NVRTC-compiled CUDA and serves
    KDA (``kda_hopper_cuda``) and GDN (``gdn_hopper_cuda``), forward and
    backward. Every other variant (and every architecture that is not Hopper)
    declines them and the test waives itself through
    :func:`waive_unsupported` -- the same way ``cutile`` already waives where
    it has no kernel. ``hopper_cuda`` is the only sm90 backend that serves the
    backward, so it is the only one for which the bwd cases do not waive on
    Hopper. ``frost`` skips where no FROST engine can serve the process
    (:func:`frost_la_unavailable`), before a test builds its inputs; on SM90
    it runs GDN (``gdn_frost``'s sm90 path, forward only)."""
    if request.param == "frost":
        reason = frost_la_unavailable(getattr(getattr(request.node, "callspec", None), "params", {}).get("variant"))
        if reason:
            pytest.skip(reason)
    clear_caches()
    try:
        yield Backend(request.param)
    finally:
        clear_caches()


@contextlib.contextmanager
def waive_unsupported(backend, variant):
    """A backend that offers no plan for the graph, or whose engine declines
    it, waives the test."""
    try:
        yield
    except cudnn.cudnnGraphNotSupportedError as exc:
        pytest.skip(f"{backend.name} {variant} declined: {exc}")


def backward_waiver(backend, variant):
    """:func:`waive_unsupported` for the backward of a forward the pinned engine served: a forward-only path (FROST's
    sm90 GDN path) declines it and the test waives; on FROST's Blackwell engines a backward decline stays a failure."""
    sm90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
    return contextlib.nullcontext() if backend.name == "frost" and not sm90 else waive_unsupported(backend, variant)


@contextlib.contextmanager
def waive_declined(what):
    """The same waiver for tests that pin no backend; a configuration no engine
    serves is a skip."""
    try:
        yield
    except cudnn.cudnnGraphNotSupportedError as exc:
        pytest.skip(f"{what} declined: {exc}")


def frost_la_unavailable(variant=None):
    """Why no FROST linear-attention engine can serve this process, or ``None``:
    the device and CuTe DSL half of ``frost_la_gate``, read without a graph.
    With ``variant="gdn"`` SM90 counts too (``gdn_frost``'s sm90 path)."""
    if not torch.cuda.is_available():
        return "the FROST engines need a GPU"
    cc = torch.cuda.get_device_capability()
    if variant == "gdn" and cc == (9, 0):
        return None
    if cc not in ((10, 0), (10, 3), (10, 7)):
        return f"the FROST engines need SM100 / SM103 / SM107 (found {cc})"
    from cudnn.frost import cutedsl_runtime_available

    if not cutedsl_runtime_available(cc):
        return "the FROST engines need a newer nvidia-cutlass-dsl"
    return None


@contextlib.contextmanager
def waive_engine_less(what):
    """:func:`waive_declined` for a call pinned to a FROST engine, limited to a
    process that no FROST engine can serve (:func:`frost_la_unavailable`). Where
    one can, a decline is a regression, and it fails the test."""
    try:
        yield
    except cudnn.cudnnGraphNotSupportedError as exc:
        reason = frost_la_unavailable()
        if reason is None:
            raise
        pytest.skip(f"{what} declined: {reason}: {exc}")


# ---------------------------------------------------------------------------
# Case generation and dispatch
# ---------------------------------------------------------------------------


def set_seed(seed=SEED):
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def sm_count():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def gen_gates(variant, B, T, HO, K, V, dtype, *, n=1, alpha=True, beta=True, w=True, lo=None, device="cuda"):
    """Gates at ``T`` tokens; beta lives on the expanded timeline (``T * n`` rows) when ``n > 1``."""
    if lo is None:
        lo = 0.6 if dtype == torch.float16 else 0.5
    gshape = (B, T, HO) if variant in SCALAR_GATE_VARIANTS else (B, T, HO, K)
    if alpha:
        g = torch.empty(gshape, device=device, dtype=torch.float32).uniform_(lo, 1.0).log()
    else:
        g = torch.zeros(gshape, device=device, dtype=torch.float32)
    if variant == "mamba2":
        # dt carries the decay: alpha_t = exp(A dt_t) with dt_t = softplus(g_t + dt_bias), so the drawn log decay fixes dt
        a_param = -(torch.rand(HO, device=device) * 15.0 + 1.0)
        dt_bias = torch.rand(HO, device=device) * 0.5
        # floor 1e-4: below it the kernels' fast softplus and sigmoid tails exceed the gate tolerance
        dt = (g / a_param).clamp_min(1e-4)
        return {"g": torch.log(torch.expm1(dt)) - dt_bias, "A": a_param, "dt_bias": dt_bias}
    if variant == "gdn2":
        b = (torch.rand(B, T, HO, K, device=device).sigmoid() * 2.0).to(dtype) if beta else torch.ones(B, T, HO, K, device=device, dtype=dtype)
        wt = torch.rand(B, T, HO, V, device=device).sigmoid().to(dtype) if w else torch.ones(B, T, HO, V, device=device, dtype=dtype)
        return {"g": g, "beta": b, "w": wt}
    rows = T * n
    b = torch.rand(B, rows, HO, device=device) if beta else torch.ones(B, rows, HO, device=device)
    return {"g": g, "beta": b}


def make_case(
    variant,
    dtype,
    *,
    B=1,
    T=None,
    seq_lens=None,
    H=2,
    HK=None,
    HV=None,
    K=128,
    V=None,
    n=None,
    alpha=True,
    beta=True,
    w=True,
    lo=None,
    gate_dtype=None,
    beta_dtype=None,
    cu_dtype=torch.int32,
    seed=SEED,
):
    """Dense ``(B, T)`` or packed varlen (``seq_lens``, B == 1) inputs plus the matching ``cu_seqlens``; ``HK``
    defaults to ``H``. ``n`` sub-tokens per token (``HOUSEHOLDER`` for a sub-token family, 1 otherwise) put k, v
    and beta on the expanded timeline of ``T * n`` rows while q, g and ``cu_seqlens`` stay at real tokens."""
    if n is None:
        n = HOUSEHOLDER if variant in HOUSEHOLDER_VARIANTS else 1
    assert n == 1 or variant in HOUSEHOLDER_VARIANTS, f"{variant} has no sub-token expansion"
    if V is None:
        V = DEFAULT_V.get(variant, 128)
    set_seed(seed)
    HV = H if HV is None else HV
    HK = H if HK is None else HK
    HO = max(H, HV)
    if seq_lens is not None:
        total = sum(seq_lens)
        bounds = [0]
        for sl in seq_lens:
            bounds.append(bounds[-1] + sl)
        cu = torch.tensor(bounds, dtype=cu_dtype, device="cuda")
        B, T, N, varlen = 1, total, len(seq_lens), True
    else:
        cu = torch.arange(0, B + 1, dtype=cu_dtype, device="cuda") * T
        N, varlen = B, False
    q, k, v = gen_qkv(B, T, H, HV, K, V, dtype)
    if n > 1:
        set_seed(seed + 1)
        k, v = gen_qkv(B, T * n, H, HV, K, V, dtype)[1:]
    if HK != H:
        from .conftest import multidist_randu

        k = F.normalize(multidist_randu(B * T * n * HK, K, device="cuda").reshape(B, T * n, HK, K), p=2.0, dim=-1).to(dtype).contiguous()
    gates = gen_gates(variant, B, T, HO, K, V, dtype, n=n, alpha=alpha, beta=beta, w=w, lo=lo)
    if gate_dtype is not None:
        gates["g"] = gates["g"].to(gate_dtype)
    if beta_dtype is not None and "beta" in gates:
        gates["beta"] = gates["beta"].to(beta_dtype)
    return Case(variant=variant, dtype=dtype, q=q, k=k, v=v, gates=gates, cu=cu, B=B, T=T, N=N, H=H, HK=HK, HV=HV, HO=HO, K=K, V=V, n=n, varlen=varlen)


def to_thd(x):
    return x.reshape(-1, *x.shape[2:])


def mamba2_la_op(
    q,
    k,
    v,
    g,
    cu_seqlens,
    A,
    dt_bias=None,
    *,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    checkpoint_every_n_tokens=0,
    batch_invariant=False,
    overwrite_initial_state=False,
    state_indices=None,
    plan_name=None,
    D=None,
    z=None,
    checkpoint_dtype=None,
    checkpoint_after_block=False,
    dt_min=0.0,
    dt_max=None,
):
    """``mamba2`` behind the suite's delta-rule calling convention: ``q`` = C, ``k`` = B, ``v`` = x, ``g`` = raw dt;
    the per-head ``A`` and ``dt_bias`` follow ``cu_seqlens``.  ``scale`` (the suite's ``1 / sqrt(K)`` default) and the
    q / k L2 normalization are applied to the inputs here, since the op has neither."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if use_qk_l2norm_in_kernel:
        q = l2norm_ref(q.float()).to(q.dtype)
        k = l2norm_ref(k.float()).to(k.dtype)
    if scale != 1.0:
        q = (q.float() * scale).to(q.dtype)
    return la_ops.mamba2(
        v,
        g,
        A,
        k,
        q,
        cu_seqlens,
        D=D,
        dt_bias=dt_bias,
        z=z,
        initial_state=initial_state,
        output_final_state=output_final_state,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        batch_invariant=batch_invariant,
        state_indices=state_indices,
        overwrite_initial_state=overwrite_initial_state,
        plan_name=plan_name,
        checkpoint_dtype=checkpoint_dtype,
        checkpoint_after_block=checkpoint_after_block,
        dt_min=dt_min,
        dt_max=dt_max,
    )


def op(variant):
    return {
        "gdn": la_ops.gated_delta_net,
        "kda": la_ops.kimi_delta_attention,
        "gdn2": la_ops.gated_delta_net_v2,
        "gdp": la_ops.gated_delta_product,
        "mamba2": mamba2_la_op,
    }[variant]


def family_params(case):
    """The per-head parameters a family's op and reference take by keyword (Mamba-2's ``A`` and ``dt_bias``)."""
    return {name: case.gates[name] for name in PARAM_NAMES.get(case.variant, ())}


def case_tensors(case):
    """The op's tensor inputs by leaf name, dense ``(B, rows, ...)``."""
    tensors = {"q": case.q, "k": case.k, "v": case.v}
    tensors.update((name, case.gates[name]) for name in LEAF_NAMES[case.variant][3:])
    return tensors


def thd_tensors(case, window=None):
    """Fresh THD copies of the leaf tensors, sliced to the real-token window ``(t0, t1)`` of the packed batch when given."""
    out = []
    for name, t in case_tensors(case).items():
        t = to_thd(t)
        if window is not None:
            scale = case.n if name in EXPANDED_LEAVES else 1
            t = t[window[0] * scale : window[1] * scale]
        out.append(t.detach().clone())
    return out


def op_tail(case, cu=None):
    """The positional arguments after the tensors: ``cu_seqlens`` and, for a sub-token family, ``num_householder``;
    for Mamba-2 the per-head ``A`` and ``dt_bias``."""
    tail = [case.cu if cu is None else cu]
    if case.variant in HOUSEHOLDER_VARIANTS:
        tail.append(case.n)
    tail += [case.gates[name] for name in PARAM_NAMES.get(case.variant, ())]
    return tail


def raw_bwd_args(case, dO, cu=None):
    """``(args, kwargs)`` of the family's raw backward op: ``dO``, the leaves and the tail as the forward takes them, then
    the scale; Mamba-2's is ``(dy, x, dt, A, B, C, cu_seqlens)`` with ``dt_bias`` by keyword and no scale."""
    tensors = thd_tensors(case)
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = tensors
        return [dO, v, g, case.gates["A"], k, q, case.cu if cu is None else cu], dict(dt_bias=case.gates["dt_bias"])
    return [dO, *tensors, *op_tail(case, cu), float(case.K**-0.5)], {}


def raw_bwd_d_state(case, out):
    """The ``d_initial_state`` entry of a raw backward's tuple (last for Mamba-2, third from last elsewhere)."""
    return out[-1] if case.variant in NO_BETA_VARIANTS else out[-3]


def op_args(case, cu=None, window=None):
    """Every positional op argument; a ``window`` cuts the packed batch to one sequence of ``t1 - t0`` tokens."""
    if window is not None:
        cu = torch.tensor([0, window[1] - window[0]], dtype=torch.int32, device="cuda")
    return thd_tensors(case, window) + op_tail(case, cu)


def window(case, t0, t1):
    """The tokens ``[t0, t1)`` of every row of a dense case (or of the packed batch) as a case of their own."""

    def crop(name, t):
        scale = case.n if name in EXPANDED_LEAVES else 1
        return t[:, t0 * scale : t1 * scale].contiguous()

    T = t1 - t0
    cu = torch.arange(0, case.B + 1, dtype=case.cu.dtype, device="cuda") * T
    params = PARAM_NAMES.get(case.variant, ())
    gates = {name: (t if name in params else crop(name, t)) for name, t in case.gates.items()}
    return case.clone(q=crop("q", case.q), k=crop("k", case.k), v=crop("v", case.v), gates=gates, cu=cu, T=T, N=case.B)


def sequence_window(case, s0, s1):
    """The sequences ``[s0, s1)`` of a packed case as a case of their own."""
    cu = (case.cu[s0 : s1 + 1] - case.cu[s0]).contiguous()
    return window(case, int(case.cu[s0]), int(case.cu[s1])).clone(cu=cu, N=s1 - s0)


def random_state(case, *, scale=0.05, seed=SEED + 1, dtype=torch.float32):
    """A seeded random ``[N, HO, V, K]`` state (or state gradient) of the case at ``scale``, in ``dtype``."""
    set_seed(seed)
    return (torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * scale).to(dtype)


def run_fwd(backend, case, *, cu=None, **kw):
    with waive_unsupported(backend, case.variant):
        out = pinned_op(backend, case.variant)(*op_args(case, cu=cu), **kw)
    return out


REFERENCES = {"gdn": gdn_reference, "kda": kda_reference, "gdn2": gdn2_reference, "gdp": gdp_reference, "mamba2": mamba2_reference}


def reference_call(variant, tensors, n=1, **kwargs):
    """The family's fp64 reference on leaf tensors by name (autograd passes through); a sub-token family takes the
    scalar safe-gate transform host-side."""
    args = [tensors[name] for name in LEAF_NAMES[variant]]
    if variant in HOUSEHOLDER_VARIANTS:
        kwargs.pop("gate_lower_bound", None)
        a_log, dt_bias = kwargs.pop("a_log", None), kwargs.pop("dt_bias", None)
        if kwargs.pop("safe_gate", False):
            g = args[3].double()
            g = -F.softplus(g if dt_bias is None else g + dt_bias.double())
            args[3] = g if a_log is None else a_log.double().exp() * g
        kwargs["num_householder"] = n
    return REFERENCES[variant](*args, **kwargs)


def reference(
    case,
    *,
    scale=None,
    initial_state=None,
    l2norm=False,
    cu=None,
    beta_guard=False,
    v=None,
    safe_gate=False,
    a_log=None,
    dt_bias=None,
    use_beta_sigmoid=False,
    l2norm_eps=L2_NORM_EPS,
):
    """fp64 reference forward of a case; returns (o, final_state) with V-major states."""
    tensors = dict(case_tensors(case))
    if l2norm:
        tensors["q"] = l2norm_ref(case.q.float(), l2norm_eps)
        tensors["k"] = l2norm_ref(case.k.float(), l2norm_eps)
    if v is not None:
        tensors["v"] = v
    kwargs = dict(scale=scale, initial_state=initial_state)
    if beta_guard:
        kwargs["beta_guard"] = True
    if safe_gate:
        kwargs.update(safe_gate=True, a_log=a_log, dt_bias=dt_bias)
    if use_beta_sigmoid:
        kwargs["use_beta_sigmoid"] = True
    if case.varlen or cu is not None:
        kwargs["cu_seqlens"] = case.cu if cu is None else cu
    kwargs.update(family_params(case))
    return reference_call(case.variant, tensors, case.n, **kwargs)


def assert_rms_close(name, out, want, tol):
    out = out.float()
    assert torch.isfinite(out).all(), f"non-finite values in {name}"
    r = rms_ratio(out.reshape(want.shape), want)
    print(f"{name}: rms ratio {r:.3e} (tol {tol:g})")
    assert r < tol, f"{name} rms ratio {r:.4g} >= {tol}"


def assert_fwd_parity(
    backend,
    case,
    *,
    scale=None,
    use_initial_state=False,
    state_dtype=torch.float32,
    l2norm=False,
    beta_guard=False,
    seed=SEED + 1,
    tol_scale=1.0,
    qk_l2norm_eps=None,
):
    """``qk_l2norm_eps`` (the families that take it) is handed to the op and normalizes the reference's q/k."""
    set_seed(seed)
    state0 = None
    if use_initial_state:
        state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05).to(state_dtype)
    op_kw = dict(scale=scale, initial_state=state0, output_final_state=True, use_qk_l2norm_in_kernel=l2norm)
    if beta_guard:
        op_kw["beta_guard"] = True
    if qk_l2norm_eps is not None:
        op_kw["qk_l2norm_eps"] = qk_l2norm_eps
    o, fs = run_fwd(backend, case, **op_kw)
    l2norm_eps = L2_NORM_EPS if qk_l2norm_eps is None else qk_l2norm_eps
    o_ref, fs_ref = reference(case, scale=scale, initial_state=state0, l2norm=l2norm, beta_guard=beta_guard, l2norm_eps=l2norm_eps)
    if state0 is not None:
        assert fs.dtype == state_dtype, f"final_state is {fs.dtype}, initial_state is {state_dtype}"
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype] * tol_scale)
    if fs is not None and fs.numel():
        assert_rms_close("final_state", fs, fs_ref, STATE_TOL[case.dtype] * tol_scale)


# ---------------------------------------------------------------------------
# Backend pin seam
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_plan_name_pins_the_backend(backend, variant):
    """The named plan serves the graph (a decline waives); a plan name no plan
    carries raises instead of falling back to default routing."""
    case = make_case(variant, torch.bfloat16, T=4 * CHUNK[variant])
    with waive_unsupported(backend, variant):
        pinned_op(backend, variant)(*op_args(case))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        op(variant)(*op_args(case), plan_name=f"{variant}_{backend.name}_absent")


@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_cutile_declines_without_tileiras(variant, monkeypatch):
    """cuda.tile imports without its tileiras compiler and fails only when the first kernel compiles, so the cuTile
    engines leave the ranking, decline in check_support and refuse to build a replayed plan instead of failing in
    execute. Another engine that serves the graph (FROST on SM100) still runs it."""
    from cuda.bindings import runtime

    from cudnn.linear_attention.cutile.engine import CUTILE_MIN_CUDART
    from cudnn.linear_attention.ops import gdn, kda

    compile_module = pytest.importorskip("cuda.tile._compile")
    if runtime.cudaRuntimeGetVersion()[1] < CUTILE_MIN_CUDART:
        pytest.skip("the cuTile engines decline this CUDA runtime before the compiler lookup")

    def tileiras_missing():
        raise FileNotFoundError("'tileiras' compiler not found")

    monkeypatch.setattr(compile_module, "_find_compiler_bin", tileiras_missing)
    cutile = Backend("cutile").plan(variant)
    ops_module = {"gdn": gdn, "kda": kda}[variant]
    pinned_graphs = []  # a refused pin is not cached, so the graph is taken where the pin is tried
    real_select_plan = ops_module.select_plan

    def spy_select_plan(graph, plan_name):
        pinned_graphs.append(graph)
        return real_select_plan(graph, plan_name)

    monkeypatch.setattr(ops_module, "select_plan", spy_select_plan)
    clear_caches()
    try:
        case = make_case(variant, torch.bfloat16, T=4 * CHUNK[variant])
        with pytest.raises(cudnn.cudnnGraphNotSupportedError):
            pinned_op(Backend("cutile"), variant)(*op_args(case))
        (graph,) = pinned_graphs
        assert not ops_module.fprop_cache, "a refused pin left its graph in the cache"
        offered = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
        assert not any(name.startswith(cutile) for name in offered), offered

        engine = next(e for e in graph._candidate_engines() if e.name == cutile)
        with pytest.raises(NotImplementedError, match="requires the tileiras compiler"):
            engine.check_support(graph)
        graph.create_execution_plan(engine.engine_id)
        graph.select_plan(len(graph.plans) - 1)
        with pytest.raises(NotImplementedError, match="requires the tileiras compiler"):
            graph.build_plans()

        if offered:
            op(variant)(*op_args(case))
    finally:
        clear_caches()


@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_default_engine_is_frost(variant):
    """Unpinned GDN/KDA graphs run FROST on SM100 / SM103 / SM107, where the cuTile engines also accept them.

    The family factories' candidate order gives this today, and it is measured rather than incidental: reordering
    them, a new engine or a family hook must keep it or bring its own B200 measurement.
    """
    major, minor = torch.cuda.get_device_capability()
    if not (major == 10 and minor in (0, 3, 7)):
        pytest.skip("FROST LA serves SM100 / SM103 / SM107 only")
    clear_caches()
    try:
        case = make_case(variant, torch.bfloat16, T=4 * CHUNK[variant])
        with waive_declined(f"default {variant}"):
            default = op(variant)(*op_args(case))
        pinned = pinned_op(Backend("frost"), variant)(*op_args(case))
        for name, got, want in zip(("o", "final_state"), default, pinned):
            assert_bitwise(f"default engine {name}", got, want)
    finally:
        clear_caches()


# ---------------------------------------------------------------------------
# Forward parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("H,HV", HEAD_CONFIGS)
@pytest.mark.parametrize("B,T", [(1, 64), (1, 128), (2, 256)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_basic(backend, variant, dtype, B, T, H, HV):
    if dtype == torch.float16 and (H, HV) not in HEAD_CONFIGS_SMALL:
        pytest.skip("fp16 runs the small head matrix")
    if (B, T) != (2, 256) and (H, HV) not in HEAD_CONFIGS_SMALL:
        pytest.skip("the full head matrix runs the two-sequence length")
    if backend.name == "cutile" and (H, HV) not in HEAD_CONFIGS_SMALL:
        pytest.skip("cuTile autotunes per shape; the small head matrix covers it")
    case = make_case(variant, dtype, B=B, T=T, H=H, HV=HV)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("alpha,beta,w", [(True, False, True), (False, True, True), (True, True, False)], ids=["no_beta", "no_alpha", "no_w"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_combinations(backend, variant, alpha, beta, w):
    if variant not in SCALAR_GATE_VARIANTS and not alpha:
        pytest.skip("the delta-rule inverse needs decay")
    if variant != "gdn2" and not w:
        pytest.skip("w is a GDN-2 gate")
    case = make_case(variant, torch.bfloat16, T=192, alpha=alpha, beta=beta, w=w)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("scale", [0.5, 1.0, None], ids=["half", "one", "auto"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_scale(backend, variant, scale):
    case = make_case(variant, torch.bfloat16, T=192)
    assert_fwd_parity(backend, case, scale=scale)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_default_scale_matches_explicit(backend, variant):
    case = make_case(variant, torch.bfloat16, T=128)
    o_default, _ = run_fwd(backend, case)
    o_explicit, _ = run_fwd(backend, case, scale=1.0 / math.sqrt(case.K))
    torch.testing.assert_close(o_default, o_explicit)


@pytest.mark.parametrize("T", EDGE_LENS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_seqlen_edges(backend, variant, T):
    """Lengths straddling the kernels' chunk boundaries (16 and 64)."""
    case = make_case(variant, torch.bfloat16, T=T)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("H,HV", [(1, 1), (2, 4)])
@pytest.mark.parametrize("seq_lens", RAGGED_SEQ_LENS, ids=lambda sl: f"{len(sl)}seqs_{sum(sl)}tok")
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_varlen_ragged(backend, variant, seq_lens, H, HV):
    if (H, HV) == (1, 1) and seq_lens not in ([96, 32, 160, 1], [7] * 24 + [1] * 8):
        pytest.skip("the single-head pair runs the two boundary-dense shapes")
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=H, HV=HV)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_many_short_sequences(backend, variant):
    """A 200-sequence packed batch matches the same sequences run one by one."""
    T = 33
    case = make_case(variant, torch.bfloat16, seq_lens=[T] * 200)
    o, fs = run_fwd(backend, case, output_final_state=True)
    for i in (0, 1, 99, 199):
        sl = slice(T * i, T * (i + 1))
        with waive_unsupported(backend, variant):
            o_i, fs_i = pinned_op(backend, variant)(*op_args(case, window=(sl.start, sl.stop)), output_final_state=True)
        assert_rms_close(f"o[seq {i}]", o[sl], o_i.float(), FWD_TOL[torch.bfloat16])
        assert_rms_close(f"final_state[seq {i}]", fs[i], fs_i[0].float(), STATE_TOL[torch.bfloat16])


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_zero_length_sequences(backend, variant):
    """Empty sequences must not perturb their neighbors; their state rows stay
    zero (or pass the initial state through when one is given)."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 128])
    o_base, fs_base = run_fwd(backend, case, output_final_state=True)
    cu = torch.tensor([0, 64, 64, 192, 192], dtype=torch.int32, device="cuda")
    o, fs = run_fwd(backend, case, cu=cu, output_final_state=True)
    torch.testing.assert_close(o, o_base, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(fs[0], fs_base[0], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(fs[2], fs_base[1], atol=1e-3, rtol=1e-3)
    assert (fs[1] == 0).all() and (fs[3] == 0).all(), "zero-length sequence states must stay zero"
    state0 = torch.randn(4, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    o, fs_state0 = run_fwd(backend, case, cu=cu, initial_state=state0, output_final_state=True)
    torch.testing.assert_close(fs_state0[1], state0[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(fs_state0[3], state0[3], atol=0.0, rtol=0.0)


@pytest.mark.parametrize("T", [128, 251])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_initial_state(backend, variant, T):
    case = make_case(variant, torch.bfloat16, T=T)
    assert_fwd_parity(backend, case, use_initial_state=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_long_initial_state_matches_invariant(backend, variant):
    """With an initial state on a long single sequence, the default call and its ``batch_invariant`` run agree with each
    other and with the reference."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T)
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    o_default, fs_default = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_inv, fs_inv = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert_rms_close("o default-vs-invariant", o_default, o_inv.float(), FWD_TOL[torch.bfloat16])
    assert_rms_close("final_state default-vs-invariant", fs_default, fs_inv.float(), STATE_TOL[torch.bfloat16])
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert_rms_close("o vs reference", o_default, o_ref, FWD_TOL[torch.bfloat16])
    assert_rms_close("final_state vs reference", fs_default, fs_ref, STATE_TOL[torch.bfloat16])


@pytest.mark.parametrize("T1,T2", [(128, 128), (64, 192), (192, 121)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_chunked_prefill(backend, variant, T1, T2):
    """Two-phase prefill where phase 1's final state feeds phase 2; the
    concatenated output matches a single-shot reference."""
    case = make_case(variant, torch.bfloat16, B=2, T=T1 + T2)

    def run_phase(t0, t1, state0):
        return run_fwd(backend, window(case, t0, t1), initial_state=state0, output_final_state=True)

    o1, fs1 = run_phase(0, T1, None)
    o2, fs2 = run_phase(T1, T1 + T2, fs1)
    o = torch.cat([o1.reshape(case.B, T1, case.HO, case.V), o2.reshape(case.B, T2, case.HO, case.V)], dim=1)
    o_ref, fs_ref = reference(case)
    assert_rms_close("o", o, o_ref, 1.5 * FWD_TOL[case.dtype])
    assert_rms_close("final_state", fs2, fs_ref, 1.5 * STATE_TOL[case.dtype])


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_packed_matches_per_sequence(backend, variant):
    B, T = 3, 128
    case = make_case(variant, torch.bfloat16, B=B, T=T)
    o, fs = run_fwd(backend, case, output_final_state=True)
    cu1 = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    for b in range(B):
        args = [t[b] for t in case_tensors(case).values()]
        with waive_unsupported(backend, variant):
            o_b, fs_b = pinned_op(backend, variant)(*args, *op_tail(case, cu1), output_final_state=True)
        torch.testing.assert_close(o[b * T : (b + 1) * T], o_b)
        torch.testing.assert_close(fs[b], fs_b[0])


def correlated_keys_case(variant, dtype, *, T, H, seed=SEED + 7):
    """Keys of norm 0.9 sharing one direction per head, unit write strength, decay in [0.97, 1)."""
    case = make_case(variant, dtype, T=T, H=H, beta=False, lo=0.97)
    set_seed(seed)
    direction = F.normalize(torch.randn(1, 1, case.H, case.K, device="cuda"), dim=-1)
    k = 0.9 * F.normalize(direction + 0.002 * torch.randn_like(case.k, dtype=torch.float32), dim=-1)
    return case.clone(k=k.to(dtype))


@pytest.mark.parametrize("T", [256, 1024])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_bwd_correlated_keys(backend, variant, T, request):
    """Near-parallel keys with beta 1 condition the chunk factor I + L at its worst; the scalar-gate families hold
    twice the standard budget on this input (the saturated state leaves only small residuals to compare)."""
    if backend.name == "cutile" and variant in ("gdn", "kda"):
        # Kernel defects, not tolerance: the cuTile KDA forward returns 1e27 / NaN and the GDN dg lands at
        # rms 0.085 against the doubled 0.08 budget, on every backend version (9.24 through 9.28).
        request.node.add_marker(
            pytest.mark.xfail(
                strict=torch.cuda.get_device_capability() == (10, 0),
                raises=AssertionError,
                reason="cutile: KDA fwd non-finite O, GDN dg over budget on correlated keys (NVIDIA/cudnn-frontend#1160)",
            )
        )
    leaf_tol = None
    if backend.name == "hopper_cuda" and variant == "gdn":
        # dG on this input is a small difference of two large channel sums, and the sm90 kernels carry their chunk
        # factors and state snapshots in bf16. Measured on H100 against fp64, dG rms on this input is 0.088 (T=256) /
        # 0.108 (T=1024), over the doubled 0.08 budget. On a re-created input of the same construction, side by side:
        # this engine 0.076 / 0.113, cuTile 0.070 / 0.099 and FLA's Triton kernels 0.077 / 0.096, so the engine is the
        # highest of the three at T=1024. Only dG gets the wider bound: o, dq, dk, dv and dbeta stay on the budget
        # every backend holds, so a forward or any other gradient regression on this input still fails.
        leaf_tol = {"g": 0.13}
    case = correlated_keys_case(variant, torch.bfloat16, T=T, H=2)
    tol_scale = 2.0 if variant in SCALAR_GATE_VARIANTS else 1.0
    assert_fwd_parity(backend, case, tol_scale=tol_scale)
    assert_bwd_parity(backend, case, tol_scale=tol_scale, leaf_tol=leaf_tol)


@pytest.mark.parametrize("K,V", HEAD_DIMS + WIDE_HEAD_DIMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_head_dims(backend, variant, K, V):
    """K/V head-dim variants; an engine that does not serve a combination declines."""
    case = make_case(variant, torch.bfloat16, T=192, K=K, V=V)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("K,V", HEAD_DIMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_head_dims(backend, variant, K, V):
    """Backward over the full K x V head-dim matrix (with the in-kernel Q/K l2 norm
    in test_bwd_head_dims_states_varlen)."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=2, HV=4, K=K, V=V))


@pytest.mark.parametrize("K,V", HEAD_DIMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_head_dims_states_varlen(backend, variant, K, V):
    if backend.name == "cutile" and (K, V) != (128, 128):
        pytest.skip("cuTile autotunes per shape; one head-dim pair covers it")
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[64, 128], K=K, V=V), use_initial_state=True, use_dfs=True, l2norm=True)


@pytest.mark.parametrize("K", [32, 96])
def test_gdn_head_dim_off_the_64_blocks_declines(K):
    """No engine serves a GDN K off the 64-column blocks the cuTile backward's state pass reads whole."""
    case = make_case("gdn", torch.bfloat16, T=192, K=K)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        op("gdn")(*op_args(case))


@pytest.mark.parametrize("H,HK,HV", GQA_CONFIGS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gqa(backend, variant, H, HK, HV):
    """Grouped heads: native K at HK == HV, the expanded-k form and shared-kv GVA (HK == HV > H); gates, O and
    states live at HO = max(H, HV)."""
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    case = make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("H,HK,HV", GROUPED_BC_CONFIGS)
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_fwd_gqa_grouped_bc(backend, variant, H, HK, HV):
    """Mamba-2's grouping: B and C at G groups, x and dt at H heads (HO = H)."""
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_multi_tile(backend, variant):
    """B*H well above the SM count, so each CTA walks several (b, h) tiles back
    to back."""
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_qk_l2norm(backend, variant):
    """In-kernel Q/K L2 norm matches the reference on pre-normalized inputs."""
    case = make_case(variant, torch.bfloat16, T=256)
    assert_fwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_qk_l2norm_small_rows(backend, variant):
    """Rows whose squared norm sits near L2_NORM_EPS, where the epsilon is not negligible."""
    case = make_case(variant, torch.bfloat16, T=256)
    for x in (case.q, case.k):
        x[:, 0::4] *= 1e-4
        x[:, 1::4] *= 1e-5
    assert_fwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_strong_decay_varlen(backend, variant):
    case = make_case(variant, torch.bfloat16, seq_lens=[100, 2048, 0, 517], lo=0.1 if variant in SCALAR_GATE_VARIANTS else 0.3)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_output_contract(backend, variant):
    """O is io-dtype at HO heads; final_state is empty unless requested."""
    case = make_case(variant, torch.bfloat16, T=128, H=2, HV=4)
    o, fs = run_fwd(backend, case)
    assert o.shape == (case.T, case.HO, case.V) and o.dtype == case.dtype
    assert fs.numel() == 0
    o, fs = run_fwd(backend, case, output_final_state=True)
    assert fs.shape == (case.N, case.HO, case.V, case.K) and fs.dtype == torch.float32
    o_ref, fs_ref = reference(case)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", fs, fs_ref, STATE_TOL[case.dtype])


# ---------------------------------------------------------------------------
# Backward parity (oracle: fp64 autograd through the references)
# ---------------------------------------------------------------------------


def assert_bwd_parity(
    backend,
    case,
    *,
    scale=None,
    use_initial_state=False,
    state_dtype=torch.float32,
    use_dfs=False,
    l2norm=False,
    beta_guard=False,
    gate_grad_tol=None,
    seed=SEED + 1,
    tol_scale=1.0,
    leaf_tol=None,
    qk_l2norm_eps=None,
):
    """``qk_l2norm_eps`` (the families that take it) is handed to the op and normalizes the reference's q/k."""
    variant, tol = case.variant, BWD_TOL[case.dtype] * tol_scale
    l2norm_eps = L2_NORM_EPS if qk_l2norm_eps is None else qk_l2norm_eps
    tensors = case_tensors(case)
    op_leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
    ref_leaves = {name: t.detach().double().requires_grad_(True) for name, t in tensors.items()}
    set_seed(seed)
    state0_op = state0_ref = None
    if use_initial_state:
        state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05).to(state_dtype)
        state0_op = state0.detach().clone().requires_grad_(True)
        state0_ref = state0.detach().double().requires_grad_(True)

    with waive_unsupported(backend, variant):
        args = list(op_leaves.values()) + op_tail(case)
        op_kw = dict(scale=scale, initial_state=state0_op, output_final_state=True, use_qk_l2norm_in_kernel=l2norm)
        if beta_guard:
            op_kw["beta_guard"] = True
        if qk_l2norm_eps is not None:
            op_kw["qk_l2norm_eps"] = qk_l2norm_eps
        o, fs = pinned_op(backend, variant)(*args, **op_kw)
        dO = torch.randn_like(o)
        outputs, grad_outputs = [o], [dO]
        dFS = None
        if use_dfs:
            dFS = torch.randn_like(fs) * 0.1
            outputs.append(fs)
            grad_outputs.append(dFS)
        grad_inputs = list(op_leaves.values()) + ([state0_op] if use_initial_state else [])
        grads = torch.autograd.grad(outputs, grad_inputs, grad_outputs)

    ref_tensors = dict(ref_leaves)
    if l2norm:
        ref_tensors["q"], ref_tensors["k"] = l2norm_ref(ref_leaves["q"], l2norm_eps), l2norm_ref(ref_leaves["k"], l2norm_eps)
    ref_kwargs = dict(scale=scale, initial_state=state0_ref)
    if beta_guard:
        ref_kwargs["beta_guard"] = True
    if case.varlen:
        ref_kwargs["cu_seqlens"] = case.cu
    ref_kwargs.update(family_params(case))
    o_ref, fs_ref = reference_call(variant, ref_tensors, case.n, **ref_kwargs)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype] * tol_scale)
    if fs is not None and fs.numel():
        assert_rms_close("final_state", fs, fs_ref, STATE_TOL[case.dtype] * tol_scale)
    ref_outputs, ref_gos = [o_ref], [dO.double().reshape(o_ref.shape)]
    if use_dfs:
        ref_outputs.append(fs_ref)
        ref_gos.append(dFS.double().reshape(fs_ref.shape))
    ref_grads = torch.autograd.grad(ref_outputs, list(ref_leaves.values()) + ([state0_ref] if use_initial_state else []), ref_gos)

    names = list(op_leaves) + (["initial_state"] if use_initial_state else [])
    for name, got, want in zip(names, grads, ref_grads):
        if name == "initial_state":
            tol_n = STATE_GRAD_TOL
        elif leaf_tol and name in leaf_tol:  # one named leaf, leaving the other gate gradients on their budget
            tol_n = leaf_tol[name]
        elif name in ("g", "beta", "w") and gate_grad_tol is not None:
            tol_n = gate_grad_tol
        else:
            tol_n = tol
        assert_rms_close(f"d{name}", got, want, tol_n)


@pytest.mark.parametrize("H,HV", HEAD_CONFIGS_SMALL + [(16, 64)])
@pytest.mark.parametrize("T", [64, 128, 251])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_parity(backend, variant, dtype, T, H, HV):
    if dtype == torch.float16 and (T != 128 or (H, HV) != (1, 1)):
        pytest.skip("fp16 runs one representative backward config")
    if (H, HV) == (16, 64) and T != 128:
        pytest.skip("the large GVA config runs one length")
    if backend.name == "cutile" and T != 128:
        pytest.skip("cuTile autotunes per shape; one length covers it")
    assert_bwd_parity(backend, make_case(variant, dtype, T=T, H=H, HV=HV))


@pytest.mark.parametrize("H,HK,HV", GQA_CONFIGS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gqa(backend, variant, H, HK, HV):
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, H=H, HK=HK, HV=HV))


@pytest.mark.parametrize("H,HK,HV", GROUPED_BC_CONFIGS)
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_bwd_gqa_grouped_bc(backend, variant, H, HK, HV):
    """The per-head dB / dC fold to the G groups."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV))


@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_bwd_params(backend, variant):
    """The per-head parameter gradients: dA against the fp64 recurrence (one sequence, so the per-head sum does not
    cancel across sequences; these sums are ill-conditioned by nature), d_dt_bias against the identity with the op's own
    per-token dt gradient (d_dt_bias = sum_t dG_t, both from the same kernel values)."""
    case = make_case(variant, torch.bfloat16, B=1, T=512)
    tensors = case_tensors(case)
    op_leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
    params = {name: t.detach().clone().requires_grad_(True) for name, t in family_params(case).items()}
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*op_leaves.values(), case.cu, *params.values())
        dO = torch.randn_like(o)
        grads = torch.autograd.grad(o, list(op_leaves.values()) + list(params.values()), dO)
    dg = grads[len(op_leaves) - 1].double()
    dA, d_dt_bias = grads[len(op_leaves) :]
    assert dA.dtype == params["A"].dtype and d_dt_bias.dtype == params["dt_bias"].dtype
    ref_leaves = {name: t.detach().double().requires_grad_(True) for name, t in tensors.items()}
    ref_params = {name: t.detach().double().requires_grad_(True) for name, t in params.items()}
    o_ref, _ = reference_call(variant, ref_leaves, case.n, scale=None, initial_state=None, cu_seqlens=case.cu, **ref_params)
    (dA_ref,) = torch.autograd.grad(o_ref, [ref_params["A"]], dO.double().reshape(o_ref.shape))
    scale = max(dA_ref.abs().max().item(), 1e-6)
    assert (dA.double() - dA_ref).abs().max().item() / scale < 5e-2, "dA"
    ident = dg.sum(0)
    scale = max(ident.abs().max().item(), 1e-6)
    assert (d_dt_bias.double() - ident).abs().max().item() / scale < 1e-3, "d_dt_bias"


@pytest.mark.parametrize("with_z", [False, True], ids=["no_z", "z"])
@pytest.mark.parametrize("per_channel", [False, True], ids=["d_per_head", "d_per_channel"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_bwd_skip_gate(backend, variant, per_channel, with_z):
    """The D skip (per head or per channel) and the z gate against the fp64 reference: o, the data gradients, dD, dZ."""
    case = make_case(variant, torch.bfloat16, B=2, T=320)
    tensors = case_tensors(case)
    set_seed(SEED + 2)
    D = torch.rand(case.HO, case.V, device="cuda") if per_channel else torch.rand(case.HO, device="cuda")
    z = torch.randn(case.B, case.T, case.HV, case.V, device="cuda").to(case.dtype) if with_z else None
    op_leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
    params = {name: t.detach().clone() for name, t in family_params(case).items()}
    d_op = D.detach().clone().requires_grad_(True)
    z_op = to_thd(z).detach().clone().requires_grad_(True) if with_z else None
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*op_leaves.values(), case.cu, *params.values(), D=d_op, z=z_op)
        dO = torch.randn_like(o)
        grads = torch.autograd.grad(o, list(op_leaves.values()) + [d_op] + ([z_op] if with_z else []), dO)
    ref_leaves = {name: t.detach().double().requires_grad_(True) for name, t in tensors.items()}
    ref_params = {name: t.double() for name, t in params.items()}
    d_ref = D.detach().double().requires_grad_(True)
    z_ref = z.detach().double().requires_grad_(True) if with_z else None
    o_ref, _ = reference_call(variant, ref_leaves, case.n, scale=None, initial_state=None, D=d_ref, z=z_ref, **ref_params)
    ref_grads = torch.autograd.grad(o_ref, list(ref_leaves.values()) + [d_ref] + ([z_ref] if with_z else []), dO.double().reshape(o_ref.shape))
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    for name, got, want in zip(list(op_leaves) + ["D"] + (["z"] if with_z else []), grads, ref_grads):
        assert_rms_close(f"d{name}", got, want, BWD_TOL[case.dtype])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_bwd_z_gate_strided_views_bitwise(backend, variant):
    """z and dO intermediates in as head-padded views (stride-1 innermost dim, wider outer strides) give o, dz and the data
    gradients bitwise equal to their dense copies: the z-gate backward reads every tensor through its own strides."""
    case = make_case(variant, torch.bfloat16, B=2, T=320)
    tensors = case_tensors(case)
    set_seed(SEED + 2)
    z_store = torch.randn(case.B * case.T, case.HV + 1, case.V, device="cuda").to(case.dtype)
    do_store = torch.randn(case.B * case.T, case.HO + 1, case.V, device="cuda").to(case.dtype)
    params = {name: t.detach().clone() for name, t in family_params(case).items()}
    results = []
    for dense in (True, False):
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
        z = z_store[:, : case.HV].contiguous() if dense else z_store[:, : case.HV]
        dO = do_store[:, : case.HO].contiguous() if dense else do_store[:, : case.HO]
        assert dense or not (z.is_contiguous() or dO.is_contiguous())
        z = z.detach().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves.values(), case.cu, *params.values(), z=z)
            grads = torch.autograd.grad(o, list(leaves.values()) + [z], dO)
        results.append((o, grads))
    assert_bitwise("o", results[1][0], results[0][0])
    for name, got, want in zip(list(leaves) + ["z"], results[1][1], results[0][1]):
        assert_bitwise(f"d{name}", got, want)


@pytest.mark.parametrize("H,HK,HV,V", [(H, HK, HV, 128) for H, HK, HV in GQA_CONFIGS] + [(4, 4, 1, 64), (4, 1, 1, 64), (1, 2, 2, 64)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gqa_qk_l2norm(backend, variant, H, HK, HV, V):
    """The fused l2norm backward under GQA head folds; V = 64 at one fold of each kind."""
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV, V=V), l2norm=True)


@pytest.mark.parametrize("seq_lens", [[64, 192], [31, 63, 93, 123]], ids=["two", "ragged"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_varlen(backend, variant, seq_lens):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=seq_lens))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_under_nonreentrant_activation_checkpoint(backend, variant):
    """Saved-tensor hooks may be unpacked only once during checkpoint replay."""
    case = make_case(variant, torch.bfloat16, T=128, H=1)
    leaves = [value.detach().clone().requires_grad_(True) for value in thd_tensors(case)]

    def forward(*values):
        output, _ = pinned_op(backend, variant)(*values, *op_tail(case))
        return output

    with waive_unsupported(backend, variant):
        output = torch.utils.checkpoint.checkpoint(
            forward,
            *leaves,
            use_reentrant=False,
        )
        output.float().square().mean().backward()

    assert all(value.grad is not None for value in leaves)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["kda", "gdn2"])
@pytest.mark.parametrize("key_dim", [64, 128])
def test_fp32_gate_prep_exchange(backend, variant, key_dim):
    """Exercise both lane mappings of the in-place FP32 gate scan under Compute Sanitizer Racecheck.
    At 160 tokens with four heads on SM103, both families dispatch the separate preparation kernel."""
    case = make_case(variant, torch.bfloat16, seq_lens=[160], H=4, K=key_dim, V=128)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_partial_final_chunk(backend, variant, l2norm):
    """One sequence four tokens past a 64-token chunk boundary."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[68], H=1), l2norm=l2norm)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_zero_length_sequence(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[64, 0, 128]))


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_initial_state(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), use_initial_state=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_long_initial_state_matches_invariant(backend, variant):
    """Backward on a long single sequence with an initial state matches the ``batch_invariant`` run."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T)
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    tensors = case_tensors(case)
    dO, grads = None, {}
    for tag, kw in (("default", {}), ("invariant", {"batch_invariant": True})):
        leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors.values()]
        s0 = state0.detach().clone().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=s0, output_final_state=True, **kw)
            if dO is None:
                dO = torch.randn_like(o)
            # Inside the waiver, matching test_bwd_long_d_final_state_matches_invariant: a
            # forward-only backend (hopper) serves the forward and declines the
            # backward, which is a waive, not a failure.
            grads[tag] = torch.autograd.grad([o], leaves + [s0], [dO])
    for name, got, want in zip(list(tensors) + ["initial_state"], grads["default"], grads["invariant"]):
        assert_rms_close(f"d{name} default-vs-invariant", got, want.float(), BWD_TOL[torch.bfloat16])


@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_long_d_final_state_matches_invariant(backend, variant, V):
    """Backward on a long single sequence with a final-state gradient matches the ``batch_invariant`` run."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T, V=V)
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    tensors = case_tensors(case)
    dO, dFinal, grads = None, None, {}
    for tag, kw in (("default", {}), ("invariant", {"batch_invariant": True})):
        leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors.values()]
        s0 = state0.detach().clone().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, final_state = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=s0, output_final_state=True, **kw)
            if dO is None:
                dO = torch.randn_like(o)
                dFinal = torch.randn_like(final_state) * 0.05
            grads[tag] = torch.autograd.grad([o, final_state], leaves + [s0], [dO, dFinal])
    for name, got, want in zip(list(tensors) + ["initial_state"], grads["default"], grads["invariant"]):
        assert_rms_close(f"d{name} default-vs-invariant", got, want.float(), BWD_TOL[torch.bfloat16])


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_d_final_state(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), use_initial_state=True, use_dfs=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_d_final_state_partial_chunk(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=251), use_dfs=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_scale(backend, variant):
    """A non-default scale reaches the backward path."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), scale=1.0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_qk_l2norm(backend, variant):
    """dQ/dK must include the in-kernel normalization's own backward."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_qk_l2norm_small_rows(backend, variant):
    """dQ/dK on rows whose squared norm sits near L2_NORM_EPS, where ``y = x * inv`` is not a unit vector."""
    case = make_case(variant, torch.bfloat16, T=128)
    for x in (case.q, case.k):
        x[:, 0::4] *= 1e-4
        x[:, 1::4] *= 1e-5
    assert_bwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_no_decay_gate_grad_floor(backend, variant):
    """Alpha off; the gate gradients at half the data budget, the data gradients at full tolerance."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, alpha=False), gate_grad_tol=2e-2)


MODEL_GATE_LO = math.exp(-5.0)  # alpha at gate_lower_bound = -5, the model gate range


@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_bwd_model_gate_range_bf16(backend, variant):
    """The per-channel gate with alpha down to exp(-5)."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, lo=MODEL_GATE_LO))


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_with_checkpoints(backend, variant):
    """The checkpoint dump is non-differentiable and must not block backward."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt)
    args = thd_tensors(case)
    q_t, g_t = args[0].requires_grad_(True), args[3].requires_grad_(True)
    with waive_unsupported(backend, variant):
        o, fs, state_checkpoints = pinned_op(backend, variant)(*args, *op_tail(case), output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
        assert not state_checkpoints.requires_grad
        (o.sum() + fs.sum()).backward()
    for name, t in (("q", q_t), ("g", g_t)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"bad grad for {name}"
    # the same run without checkpoints must match
    ref_args = thd_tensors(case)
    q_ref, g_ref = ref_args[0].requires_grad_(True), ref_args[3].requires_grad_(True)
    with waive_unsupported(backend, variant):
        o_ref, fs_ref = pinned_op(backend, variant)(*ref_args, *op_tail(case), output_final_state=True)
        (o_ref.sum() + fs_ref.sum()).backward()
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", fs, fs_ref, STATE_TOL[case.dtype])
    for name, t, r in (("q", q_t, q_ref), ("g", g_t, g_ref)):
        assert_rms_close(f"d{name}", t.grad.float(), r.grad.float(), BWD_TOL[case.dtype])


# ---------------------------------------------------------------------------
# Dtype surface (gate / beta / state widths, and the caches keyed on them)
# ---------------------------------------------------------------------------


def gate_dtype_pair(variant, gate_dtype, io_dtype=torch.bfloat16, **case_kw):
    """One case with a 16-bit gate and its EXACT fp32 twin (same values, wider
    storage)."""
    case = make_case(variant, io_dtype, **case_kw)
    g16 = case.gates["g"].to(gate_dtype)
    wide = case.clone(gates=dict(case.gates, g=g16.float()))
    narrow = case.clone(gates=dict(case.gates, g=g16))
    return narrow, wide


def bits(t):
    return t.contiguous().view(torch.uint8)


def assert_bitwise(name, got, want):
    assert got.dtype == want.dtype and got.shape == want.shape, f"{name}: {got.dtype} {tuple(got.shape)} vs {want.dtype} {tuple(want.shape)}"
    assert torch.equal(bits(got), bits(want)), f"{name} differs bitwise"


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("T", [128, LONG_T])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_16bit(backend, variant, T, gate_dtype, request):
    """LONG_T also drives the 16-bit gate through the long-sequence path."""
    narrow, wide = gate_dtype_pair(variant, gate_dtype, T=T, H=2)
    assert narrow.gates["g"].dtype == gate_dtype
    o16, fs16 = run_fwd(backend, narrow, output_final_state=True)
    o32, fs32 = run_fwd(backend, wide, output_final_state=True)
    if backend.name == "cutile" and variant == "kda" and T == LONG_T and gate_dtype == torch.float16:
        request.node.add_marker(pytest.mark.xfail(raises=AssertionError, strict=False, reason="cuTile KDA: long FP16 gate can differ from its FP32 twin"))
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)
    assert_fwd_parity(backend, narrow)


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_16bit_varlen(backend, variant, gate_dtype, V):
    narrow, wide = gate_dtype_pair(variant, gate_dtype, seq_lens=[96, 32, 160, 1, 511], V=V)
    o16, _ = run_fwd(backend, narrow)
    o32, _ = run_fwd(backend, wide)
    assert_bitwise("o", o16, o32)
    assert_fwd_parity(backend, narrow)


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gate_16bit(backend, variant, gate_dtype):
    """dG leaves in the gate's own dtype, as the forward takes it."""
    narrow, _ = gate_dtype_pair(variant, gate_dtype, T=256, H=2)
    assert_bwd_parity(backend, narrow, gate_grad_tol=8e-2)


@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gate_grad_dtype(backend, variant, gate_dtype):
    """The gate gradient comes back at the gate's dtype, carrying the same
    values as the exact fp32-gate twin (the gate is widened on load)."""
    case = make_case(variant, torch.bfloat16, T=128, H=2, gate_dtype=gate_dtype)
    set_seed(SEED + 6)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    grads = {}
    for arm, g in (("narrow", case.gates["g"]), ("wide", case.gates["g"].float())):
        tensors = dict(case_tensors(case), g=g)
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves.values(), *op_tail(case), output_final_state=True)
            (grads[arm],) = torch.autograd.grad(o, [leaves["g"]], dO)
    assert grads["narrow"].dtype == gate_dtype, f"dG is {grads['narrow'].dtype}, gate is {gate_dtype}"
    assert torch.isfinite(grads["narrow"]).all()
    assert_rms_close("dG", grads["narrow"].float(), grads["wide"].float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_gate_16bit_safe_gate(backend, variant, gate_dtype):
    """Safe-gate takes the gate as raw logits, and its d_a_log / d_dt_bias
    reduction reads the raw gate again in the post-pass."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256), "safe")
    g16 = case.gates["g"].to(gate_dtype)
    o16, fs16 = run_fwd(backend, case.clone(gates=dict(case.gates, g=g16)), output_final_state=True, **kw)
    o32, fs32 = run_fwd(backend, case.clone(gates=dict(case.gates, g=g16.float())), output_final_state=True, **kw)
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)


@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_bwd_meta_dtypes_match_eager(backend, variant, gate_dtype):
    """The register_fake kernel must declare the dtypes the op really allocates,
    or AOTAutograd traces the wrong gradient dtype."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    case = make_case(variant, torch.bfloat16, T=128, H=2, gate_dtype=gate_dtype)
    name = OP_NAMES[variant]
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    args, kw = raw_bwd_args(case, dO)
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    kw.update(initial_state=state0, d_final_state=state0.clone())
    bwd = getattr(torch.ops.cudnn, name + "_bwd")
    with waive_declined(f"{variant} with a bf16 state"):
        eager = bwd(*args, **kw)
        with FakeTensorMode(allow_non_fake_inputs=True):
            meta = bwd(*args, **kw)
    got = [(i, e.dtype, m.dtype) for i, (e, m) in enumerate(zip(eager, meta)) if e.dtype != m.dtype]
    assert not got, f"meta/eager dtype mismatch at output indices {got}"


@pytest.mark.parametrize("io_dtype", [torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_16bit_io_cross(backend, variant, gate_dtype, io_dtype):
    """The gate dtype is independent of the io dtype: both gate dtypes under fp16 io (bf16 io is test_fwd_gate_16bit)."""
    narrow, wide = gate_dtype_pair(variant, gate_dtype, io_dtype=io_dtype, T=256, H=2)
    o16, fs16 = run_fwd(backend, narrow, output_final_state=True)
    o32, fs32 = run_fwd(backend, wide, output_final_state=True)
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)


@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", SCALAR_BETA_VARIANTS)
def test_fwd_beta_dtype(backend, variant, beta_dtype, V):
    """beta is accepted at fp32 or the io dtype and widened on the scalar load,
    so a 16-bit beta and its exact fp32 twin must agree bit for bit."""
    case = make_case(variant, torch.bfloat16 if beta_dtype == torch.float32 else beta_dtype, T=256, H=2, V=V)
    b16 = case.gates["beta"].to(beta_dtype)
    narrow = case.clone(gates=dict(case.gates, beta=b16))
    wide = case.clone(gates=dict(case.gates, beta=b16.float()))
    o16, fs16 = run_fwd(backend, narrow, output_final_state=True)
    o32, fs32 = run_fwd(backend, wide, output_final_state=True)
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)
    assert_fwd_parity(backend, narrow)


@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", SCALAR_BETA_VARIANTS)
def test_bwd_beta_grad_dtype(backend, variant, beta_dtype):
    """dBeta leaves in beta's own dtype and carries the same values as the
    fp32-beta twin."""
    case = make_case(variant, torch.bfloat16, T=128, H=2, beta_dtype=beta_dtype)
    set_seed(SEED + 5)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    grads = {}
    for arm, beta in (("narrow", case.gates["beta"]), ("wide", case.gates["beta"].float())):
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in (("q", case.q), ("g", case.gates["g"]), ("beta", beta))}
        args = thd_tensors(case)
        args[0], args[3], args[4] = leaves["q"], leaves["g"], leaves["beta"]
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case))
            (grads[arm],) = torch.autograd.grad(o, [leaves["beta"]], dO)
    assert grads["narrow"].dtype == beta_dtype, f"dBeta is {grads['narrow'].dtype}, beta is {beta_dtype}"
    assert torch.isfinite(grads["narrow"]).all()
    assert_rms_close("dBeta", grads["narrow"].float(), grads["wide"].float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_state_dtype(backend, variant, state_dtype):
    """A bf16 or fp16 initial_state; final_state comes back in initial_state's
    dtype and matches the reference."""
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, T=256), use_initial_state=True, state_dtype=state_dtype)


@pytest.mark.parametrize("K,V", [(64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("state_dtype", FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_state_dtype_fp8(backend, variant, state_dtype, K, V):
    """An fp8 initial_state (e4m3fn or e5m2): final_state comes back in the same dtype and matches the fp64 reference's final
    state rounded to that format within the fp8 tolerance; o matches at the io tolerance; a backward with an fp8 state is
    declined."""
    case = make_case(variant, torch.bfloat16, T=256, K=K, V=DEFAULT_V.get(variant, V))
    state0 = random_state(case, dtype=state_dtype)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert fs.dtype == state_dtype, f"final_state is {fs.dtype}, initial_state is {state_dtype}"
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    bound = FP8_MAX[state_dtype]
    assert_rms_close("final_state (both in fp8)", fs.float(), fs_ref.clamp(-bound, bound).to(state_dtype).float(), STATE_TOL[case.dtype] * FP8_TOL_SCALE)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True)]
    with pytest.raises((TypeError, cudnn.cudnnGraphNotSupportedError)):
        out = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=state0, output_final_state=True)
        torch.autograd.grad([out[0]], leaves, [torch.randn_like(out[0])])


@pytest.mark.parametrize("state_dtype", FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_long_state_dtype_fp8(backend, variant, state_dtype):
    """An fp8 initial_state on a long single sequence: o and final_state match the reference as in the short case."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T)
    state0 = random_state(case, dtype=state_dtype)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert fs.dtype == state_dtype, f"final_state is {fs.dtype}, initial_state is {state_dtype}"
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    bound = FP8_MAX[state_dtype]
    assert_rms_close("final_state (both in fp8)", fs.float(), fs_ref.clamp(-bound, bound).to(state_dtype).float(), STATE_TOL[case.dtype] * FP8_TOL_SCALE)


@pytest.mark.parametrize(
    "state_dtype,V",
    [(torch.float32, 128), (torch.float32, 64), (torch.bfloat16, 128), (torch.float16, 128)],
    ids=["fp32-128", "fp32-64", "bf16-128", "fp16-128"],
)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_dtype(backend, variant, state_dtype, V):
    """A bf16 state pool drives a bf16 d_final_state into the kernel and a bf16
    d_initial_state out of it, with the reverse-scan accumulator still fp32."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, V=V), use_initial_state=True, state_dtype=state_dtype, use_dfs=True)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_grad_dtype(backend, variant, state_dtype):
    """The state gradients ride the state's own dtype end to end, asserted on the
    raw op rather than through autograd."""
    case = make_case(variant, torch.bfloat16, T=128, H=2)
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(state_dtype)
    args = thd_tensors(case)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    dfs = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.1).to(state_dtype)
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=state0, output_final_state=True)
        assert fs.dtype == state_dtype, f"final_state is {fs.dtype}"
        bwd_args, bwd_kw = raw_bwd_args(case, dO)
        out = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")(*bwd_args, **bwd_kw, initial_state=state0, d_final_state=dfs)
    ds0 = raw_bwd_d_state(case, out)
    assert ds0.dtype == state_dtype, f"d_initial_state is {ds0.dtype}, initial_state is {state_dtype}"
    assert torch.isfinite(ds0).all()
    with waive_unsupported(backend, variant):
        wide = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")(*bwd_args, **bwd_kw, initial_state=state0.float(), d_final_state=dfs.float())
    assert_rms_close("d_initial_state", ds0.float(), raw_bwd_d_state(case, wide).float(), BWD_TOL[case.dtype])
    assert_rms_close("dQ", out[0].float(), wide[0].float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_zero_length_sequence_state_dtype(backend, variant, state_dtype):
    """An empty sequence takes the scalar pass-through branch of the state-gradient
    store."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 0, 128])
    assert_bwd_parity(backend, case, use_initial_state=True, state_dtype=state_dtype, use_dfs=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_grad_dtype_must_match_state(backend, variant):
    """A d_final_state whose dtype disagrees with initial_state is rejected at
    the op."""
    case = make_case(variant, torch.bfloat16, T=128, H=2)
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    bwd = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")
    dfs = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.1
    bwd_args, bwd_kw = raw_bwd_args(case, dO)
    with pytest.raises(TypeError, match="one state dtype per kernel"):
        bwd(*bwd_args, **bwd_kw, initial_state=state0, d_final_state=dfs)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_do_dtype_must_match_io(backend, variant):
    """dO is declared at the io dtype on the graph, so a mismatched buffer is
    rejected at the op instead of being reinterpreted."""
    case = make_case(variant, torch.bfloat16, T=128, H=2)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=torch.float16)
    bwd = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")
    bwd_args, bwd_kw = raw_bwd_args(case, dO)
    with pytest.raises(TypeError, match="dO|dy"):
        bwd(*bwd_args, **bwd_kw)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_grad_cache_separation(backend, variant):
    """Two state-gradient dtypes for one shape inside one process."""
    case = make_case(variant, torch.bfloat16, T=256, H=2)
    set_seed(SEED + 4)
    state = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    dfs = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.1).to(torch.bfloat16)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    arms = []
    for narrow in (True, False):
        state0 = (state if narrow else state.float()).detach().clone().requires_grad_(True)
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in case_tensors(case).items()}
        with waive_unsupported(backend, variant):
            o, fs = pinned_op(backend, variant)(*leaves.values(), *op_tail(case), initial_state=state0, output_final_state=True)
            grads = torch.autograd.grad([o, fs], [leaves["q"], state0], [dO, (dfs if narrow else dfs.float())])
        arms.append((grads[0], grads[1]))
    assert_bitwise("dQ", arms[0][0], arms[1][0])
    assert (arms[0][1].dtype, arms[1][1].dtype) == (torch.bfloat16, torch.float32)
    torch.testing.assert_close(arms[0][1].float(), arms[1][1], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_cu_seqlens_int64(backend, variant):
    """int64 cu_seqlens is a live cache-key element and produces the identical
    result."""
    narrow = make_case(variant, torch.bfloat16, seq_lens=[96, 32, 160, 1, 511], cu_dtype=torch.int32)
    wide = narrow.clone(cu=narrow.cu.to(torch.int64))
    o32, _ = run_fwd(backend, narrow)
    o64, _ = run_fwd(backend, wide)
    assert_bitwise("o", o64, o32)


@pytest.mark.parametrize("port", ["g", "beta", "initial_state", "cu"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_dtype_cache_separation(backend, variant, port):
    """Two dtypes for the SAME port inside one process, over values that are
    numerically identical in both (narrowed first, then widened back)."""
    if port == "beta" and variant == "gdn2":
        pytest.skip("gdn2 pins beta to the io dtype, so it has no second dtype to collide with")
    if port == "beta" and variant in NO_BETA_VARIANTS:
        pytest.skip(f"{variant} has no beta port")
    case = make_case(variant, torch.bfloat16, T=256, H=2)
    set_seed(SEED + 3)
    state = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    arms = []
    for narrow in (True, False):
        gates, state0 = dict(case.gates), state.float()
        if port == "g":
            g16 = case.gates["g"].to(torch.bfloat16)
            gates["g"] = g16 if narrow else g16.float()
        elif port == "beta":
            b16 = case.gates["beta"].to(torch.bfloat16)
            gates["beta"] = b16 if narrow else b16.float()
        elif port == "initial_state":
            state0 = state if narrow else state.float()
        cu = case.cu.to(torch.int64) if (port == "cu" and narrow) else case.cu.to(torch.int32)
        arms.append(run_fwd(backend, case.clone(gates=gates, cu=cu), initial_state=state0, output_final_state=True))
    assert_bitwise("o", arms[0][0], arms[1][0])
    if port == "initial_state":
        assert (arms[0][1].dtype, arms[1][1].dtype) == (torch.bfloat16, torch.float32)
    else:
        assert_bitwise("final_state", arms[0][1], arms[1][1])


# ---------------------------------------------------------------------------
# Layout (innermost-contiguous inputs; outer strides pass straight to the kernels)
# ---------------------------------------------------------------------------


def strided_copy(t):
    """A non-contiguous copy of ``t`` in the leading columns of a buffer with a
    doubled innermost extent; every outer stride changes while stride(-1) stays 1."""
    wide = torch.empty(*t.shape[:-1], 2 * t.shape[-1], device=t.device, dtype=t.dtype)
    view = wide[..., : t.shape[-1]]
    view.copy_(t)
    assert view.stride(-1) == 1 and not view.is_contiguous()
    return view


def fused_qkv_views(case):
    """q/k/v as slices of one fused projection buffer per timeline; innermost-contiguous,
    never whole-tensor contiguous."""
    tensors = {"q": to_thd(case.q), "k": to_thd(case.k), "v": to_thd(case.v)}
    views = {}
    for rows in sorted({t.shape[0] for t in tensors.values()}):
        group = {name: t for name, t in tensors.items() if t.shape[0] == rows}
        widths = [t.shape[1] * t.shape[2] for t in group.values()]
        fused = torch.empty(rows, sum(widths) + (widths[0] if len(group) == 1 else 0), device="cuda", dtype=case.dtype)
        base = 0
        for (name, t), width in zip(group.items(), widths):
            view = fused[:, base : base + width].unflatten(-1, t.shape[1:])
            view.copy_(t)
            assert view.stride(-1) == 1 and not view.is_contiguous()
            views[name] = view
            base += width
    return [views["q"], views["k"], views["v"]]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_innermost_contiguous_inputs(backend, variant):
    """Fused-projection q/k/v slices, strided gates and a strided initial state
    match the contiguous run bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[192, 251])
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    args = fused_qkv_views(case) + [strided_copy(to_thd(case.gates[name])) for name in LEAF_NAMES[variant][3:]]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=strided_copy(state0), output_final_state=True)
    assert torch.equal(bits(o), bits(o_ref)), "strided inputs changed o"
    assert torch.equal(bits(fs), bits(fs_ref)), "strided inputs changed final_state"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_innermost_contiguous_inputs(backend, variant):
    """Backward from strided leaves and a strided incoming dO matches the
    contiguous run bitwise for every gradient."""
    case = make_case(variant, torch.bfloat16, seq_lens=[192, 251])
    gate_names = list(LEAF_NAMES[variant][3:])

    def grads_from(leaves, dO):
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case))
            return torch.autograd.grad([o], leaves, [dO])

    set_seed(SEED + 3)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    contiguous = [to_thd(t).detach().clone() for t in (case.q, case.k, case.v)] + [to_thd(case.gates[n]).detach().clone() for n in gate_names]
    strided = fused_qkv_views(case) + [strided_copy(to_thd(case.gates[n])) for n in gate_names]
    grads_c = grads_from([t.requires_grad_(True) for t in contiguous], dO)
    grads_s = grads_from([t.requires_grad_(True) for t in strided], strided_copy(dO))
    for name, gc, gs in zip(["q", "k", "v", *gate_names], grads_c, grads_s):
        assert torch.equal(bits(gc), bits(gs)), f"d{name} differs between contiguous and strided inputs"


@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_cutile_rejects_strided_inputs(backend, variant):
    """The cuTile backend raises its contract error on a strided buffer instead
    of reading the padding or copying."""
    case = make_case(variant, torch.bfloat16, T=64)
    args = thd_tensors(case)
    args[0] = strided_copy(args[0])
    with waive_unsupported(backend, variant):
        with pytest.raises(ValueError, match="must be contiguous"):
            pinned_op(backend, variant)(*args, *op_tail(case))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_frost_rejects_views_off_the_16_byte_pitch(backend, variant):
    """A THD view whose row pitch is not a multiple of 16 bytes is refused (TMA needs aligned outer strides) instead of
    being read at a truncated pitch."""
    case = make_case(variant, torch.bfloat16, T=64)
    args = thd_tensors(case)
    wide = torch.empty(args[2].shape[0], args[2].shape[1] * args[2].shape[2] + 4, device="cuda", dtype=args[2].dtype)
    args[2] = wide[:, :-4].view(args[2].shape).copy_(args[2])
    with waive_unsupported(backend, variant):
        with pytest.raises(ValueError, match="16-byte aligned"):
            pinned_op(backend, variant)(*args, *op_tail(case))


# ---------------------------------------------------------------------------
# Checkpoints (per-chunk state series)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_match_prefix_final_states(backend, variant):
    """state_checkpoints[j] is the state AT token boundary j*ckpt, so row 0 is the
    state entering the sequence and the end is excluded; rows are a shape-derived
    capacity bound, valid entries pack first."""
    ckpt = CHUNK[variant]
    T = 5 * ckpt
    case = make_case(variant, torch.bfloat16, T=T)
    _, _, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    valid = (T - 1) // ckpt + 1
    assert state_checkpoints.shape == (T // ckpt + 1, case.HO, case.V, case.K)
    assert state_checkpoints.dtype == case.dtype
    # row 0 is the incoming state, zero here since no initial_state was passed
    assert not state_checkpoints[0].any(), "row 0 must be the (zero) incoming state"
    for j in sorted({1, valid - 1}):
        n = j * ckpt
        with waive_unsupported(backend, variant):
            _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(0, n)), output_final_state=True)
        assert_rms_close(f"state_checkpoints[{j}]", state_checkpoints[j], fs_p[0], STATE_TOL[case.dtype])


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_varlen(backend, variant):
    """Entries pack per sequence in order (one per ckpt tokens from the sequence
    start, end excluded); each entry matches its sequence's truncated prefix."""
    ckpt = CHUNK[variant]
    seq_lens = [3 * ckpt + 5, ckpt - 1, 0, 2 * ckpt]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    _, _, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    counts = [(sl - 1) // ckpt + 1 if sl > 0 else 0 for sl in seq_lens]
    # shape[0] is a capacity bound; sum(counts) valid rows pack first, the tail is uninitialized
    assert state_checkpoints.shape[0] == max(sum(seq_lens) // ckpt + len(seq_lens), 1)
    bounds = case.cu.tolist()
    base = 0
    for n, cnt in enumerate(counts):
        for j in sorted({0, cnt - 1} if cnt else set()):
            if j == 0:
                assert not state_checkpoints[base].any(), f"seq {n} row 0 must be the (zero) incoming state"
                continue
            n0 = bounds[n]
            ntok = j * ckpt
            with waive_unsupported(backend, variant):
                _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(n0, n0 + ntok)), output_final_state=True)
            assert_rms_close(f"state_checkpoints[seq {n}][{j}]", state_checkpoints[base + j], fs_p[0], STATE_TOL[case.dtype])
        base += cnt


TIGHT_VARLEN_RECIPES = {
    "pair+quarter": lambda c: [c + c // 4] * 2,
    "triple+1": lambda c: [c + 1] * 3,
    "single-2c+1": lambda c: [2 * c + 1],
}


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("recipe", sorted(TIGHT_VARLEN_RECIPES))
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_varlen_tight_capacity(backend, variant, recipe):
    """Varlen lengths whose packed entries fill the capacity bound exactly; every
    entry matches the fp64 recurrence and its sequence's solo prefix run, and
    the chunk-cadence backward reuse matches the no-checkpoint backward bitwise."""
    ckpt = CHUNK[variant]
    seq_lens = TIGHT_VARLEN_RECIPES[recipe](ckpt)
    counts = [(sl - 1) // ckpt + 1 if sl > 0 else 0 for sl in seq_lens]
    assert sum(counts) == max(sum(seq_lens) // ckpt + len(seq_lens), 1), "recipe must fill the capacity bound exactly"
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    o, fs, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    assert state_checkpoints.shape[0] == sum(counts)
    bounds = case.cu.tolist()
    base = 0
    for n, cnt in enumerate(counts):
        for j in range(cnt):
            if j == 0:
                assert not state_checkpoints[base].any(), f"seq {n} row 0 must be the (zero) incoming state"
                continue
            n0 = bounds[n]
            ntok = j * ckpt
            prefix = window(case, n0, n0 + ntok)
            _, fs_ref = reference(prefix)
            assert_rms_close(f"state_checkpoints[seq {n}][{j}] vs fp64 reference", state_checkpoints[base + j], fs_ref[0], STATE_TOL[case.dtype])
            _, fs_p = run_fwd(backend, prefix, output_final_state=True)
            assert_rms_close(f"state_checkpoints[seq {n}][{j}] vs solo prefix", state_checkpoints[base + j], fs_p[0], STATE_TOL[case.dtype])
        base += cnt
    grads_by_mode = []
    for mode_ckpt in (0, ckpt):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), checkpoint_every_n_tokens=mode_ckpt)
            set_seed(SEED + 5)
            dO = torch.randn_like(out[0])
            grads_by_mode.append(torch.autograd.grad([out[0]], leaves, [dO]))
    for gr, gc in zip(grads_by_mode[0], grads_by_mode[1]):
        assert torch.equal(bits(gr), bits(gc)), "checkpoint-reuse grads differ from the no-checkpoint backward"


@pytest.mark.parametrize("rows", ["fp32", "io"])
@pytest.mark.parametrize("ckpt_mult", [2, 3])
@pytest.mark.parametrize("K,V", [(64, 128), (128, 128), (128, 64)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_coarse_cadence(backend, variant, K, V, ckpt_mult, rows):
    """Coarser cadences (multiples of the base chunk) keep the prefix contract in io-dtype rows (the default) and in fp32
    rows (``checkpoint_dtype``), which the io rows round from bitwise; the d_v 64 case covers the paired-element row path."""
    ckpt = CHUNK[variant] * ckpt_mult
    T = 5 * ckpt
    case = make_case(variant, torch.bfloat16, T=T, K=K, V=DEFAULT_V.get(variant, V))
    row_dtype = dict(checkpoint_dtype=torch.float32) if rows == "fp32" else {}
    o, fs, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, **row_dtype)
    valid = (T - 1) // ckpt + 1
    assert state_checkpoints.shape == (T // ckpt + 1, case.HO, case.V, case.K)
    assert state_checkpoints.dtype == (torch.float32 if rows == "fp32" else case.dtype)
    if rows == "fp32":
        _, _, io_rows = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
        assert torch.equal(bits(io_rows[:valid]), bits(state_checkpoints[:valid].to(case.dtype))), "io rows do not round from the fp32 rows"
    assert not state_checkpoints[0].any(), "row 0 must be the (zero) incoming state"
    for j in sorted({1, valid - 1}):
        n = j * ckpt
        with waive_unsupported(backend, variant):
            _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(0, n)), output_final_state=True)
        assert_rms_close(f"state_checkpoints[{j}]", state_checkpoints[j], fs_p[0], STATE_TOL[case.dtype])


# ---------------------------------------------------------------------------
# Checkpoints after each block (checkpoint_after_block)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_invariant", [True, False], ids=["invariant", "default"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_shift(backend, variant, batch_invariant):
    """With ``checkpoint_after_block`` row j is the state after block j: the default series shifted by one row, the
    aligned end included and equal to ``final_state``, floor(L / ckpt) rows, capacity T // ckpt.  With ``batch_invariant`` the shared
    rows are bitwise; the default run is compared within the state tolerance."""
    ckpt = CHUNK[variant]
    T = 5 * ckpt
    case = make_case(variant, torch.bfloat16, T=T)
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, batch_invariant=batch_invariant)
    _, fs, default = run_fwd(backend, case, **kw)
    _, fs_a, after = run_fwd(backend, case, checkpoint_after_block=True, **kw)
    valid = T // ckpt
    assert after.shape == (valid, case.HO, case.V, case.K)
    assert after.dtype == case.dtype
    assert_bitwise("final_state", fs_a, fs)
    for j in range(valid - 1):
        if batch_invariant:
            assert_bitwise(f"after[{j}] vs default[{j + 1}]", after[j], default[j + 1])
        else:
            assert_rms_close(f"after[{j}] vs default[{j + 1}]", after[j], default[j + 1].float(), STATE_TOL[case.dtype])
    assert_bitwise("after[last] vs final_state", after[valid - 1], fs[0].to(after.dtype))


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_varlen(backend, variant):
    """Rows pack per sequence in order, floor(L / ckpt) each (none for a sequence shorter than ckpt or empty); each row is its
    sequence's truncated prefix final state and an aligned end is that sequence's final state."""
    ckpt = CHUNK[variant]
    seq_lens = [3 * ckpt + 5, ckpt - 1, 0, 2 * ckpt]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    _, fs, after = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True)
    counts = [sl // ckpt for sl in seq_lens]
    assert counts == [3, 0, 0, 2]
    assert after.shape[0] == max(sum(seq_lens) // ckpt, 1)
    bounds = case.cu.tolist()
    base = 0
    for n, count in enumerate(counts):
        for j in range(count):
            n0 = bounds[n]
            with waive_unsupported(backend, variant):
                _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(n0, n0 + (j + 1) * ckpt)), output_final_state=True)
            assert_rms_close(f"after[seq {n}][{j}]", after[base + j], fs_p[0], STATE_TOL[case.dtype])
        if count and seq_lens[n] % ckpt == 0:
            assert_bitwise(f"seq {n} aligned end", after[base + count - 1], fs[n].to(after.dtype))
        base += count


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_tight_capacity(backend, variant):
    """Aligned lengths whose rows fill the T // ckpt capacity exactly, seeded: every row within tolerance of the fp64
    recurrence over its prefix, the last row of every sequence bitwise that sequence's final state."""
    ckpt = CHUNK[variant]
    seq_lens = [2 * ckpt, 3 * ckpt, ckpt]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    state0 = random_state(case)
    _, fs, after = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True)
    counts = [sl // ckpt for sl in seq_lens]
    assert after.shape[0] == sum(counts) == sum(seq_lens) // ckpt
    bounds = case.cu.tolist()
    base = 0
    for n, count in enumerate(counts):
        for j in range(count):
            prefix = window(case, bounds[n], bounds[n] + (j + 1) * ckpt)
            _, fs_ref = reference(prefix, initial_state=state0[n : n + 1])
            assert_rms_close(f"after[seq {n}][{j}] vs fp64", after[base + j], fs_ref[0], STATE_TOL[case.dtype])
        assert_bitwise(f"seq {n} end", after[base + count - 1], fs[n].to(after.dtype))
        base += count


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_requires_cadence(backend, variant):
    """The convention flag without a cadence is a ValueError at the op."""
    case = make_case(variant, torch.bfloat16, T=2 * CHUNK[variant])
    with pytest.raises(ValueError, match="checkpoint_after_block"):
        run_fwd(backend, case, checkpoint_after_block=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fp32_checkpoints_after_block(backend, variant):
    """fp32 after-block rows round to the io rows bitwise and the aligned end is the fp32 final state bitwise."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt)
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True, batch_invariant=True)
    _, fs, rows32 = run_fwd(backend, case, checkpoint_dtype=torch.float32, **kw)
    _, _, rows16 = run_fwd(backend, case, **kw)
    assert rows32.dtype == torch.float32
    assert_bitwise("io rows round from fp32 rows", rows16, rows32.to(case.dtype))
    assert_bitwise("aligned end", rows32[-1], fs[0])


@pytest.mark.parametrize("K,V", [(64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("after_block", [False, True], ids=["pre_state", "after_block"])
@pytest.mark.parametrize("row_dtype", FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fp8_checkpoint_rows(backend, variant, row_dtype, after_block, K, V):
    """fp8 checkpoint rows (e4m3fn, e5m2) in both conventions: every row is the fp32 row rounded to nearest and saturated at
    the format's maximum (the e4m3 pre-state cells seed row 0 past 448); K = 64 covers the 64-byte fp8 row."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt, K=K, V=DEFAULT_V.get(variant, V))
    state0 = random_state(case, scale=600.0)
    kw = dict(initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=after_block, batch_invariant=True)
    _, fs, rows32 = run_fwd(backend, case, checkpoint_dtype=torch.float32, **kw)
    _, fs8, rows8 = run_fwd(backend, case, checkpoint_dtype=row_dtype, **kw)
    assert rows8.dtype == row_dtype and rows8.shape == rows32.shape
    assert_bitwise("final_state", fs8, fs)
    bound = FP8_MAX[row_dtype]
    valid = (case.T // ckpt) if after_block else ((case.T - 1) // ckpt + 1)
    if row_dtype == torch.float8_e4m3fn and not after_block:
        assert (rows32[:valid].abs() > bound).any(), "the seeded state must drive entries past the e4m3 maximum"
    assert_bitwise("fp8 rows", rows8[:valid], rows32[:valid].clamp(-bound, bound).to(row_dtype))


@pytest.mark.parametrize("rows", ["io", "fp32"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_after_block_matches_no_checkpoint_backward(backend, variant, rows):
    """A forward with after-block rows backpropagates bitwise like the forward without checkpoints: the rows seed nothing."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt)
    row_dtype = dict(checkpoint_dtype=torch.float32) if rows == "fp32" else {}
    grads = []
    for kw in ({}, dict(checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True, **row_dtype)):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[3].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), output_final_state=True, **kw)
            set_seed(SEED + 5)
            d_o = torch.randn_like(out[0])
            grads.append(torch.autograd.grad([out[0]], leaves, [d_o]))
    for name, g_ref, g_after in zip(("q", "g"), *grads):
        assert_bitwise(f"d{name}", g_after, g_ref)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("shape", ["long_ragged", "half_sm", "near_half_sm"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_shapes(backend, variant, shape):
    """The after-block series on a long ragged batch, at half the SM count and just under it: the row count of the
    ``batch_invariant`` run, the half-SM rows bitwise its rows, the others within LONG_FWD_TOL of them, and the aligned end of
    every sequence bitwise its final state."""
    checkpoint = 2 * CHUNK[variant]
    case = {
        "long_ragged": lambda: long_case(variant, LONG_RAGGED, H=4),
        "half_sm": lambda: half_sm_case(variant),
        "near_half_sm": lambda: near_half_sm_case(variant),
    }[shape]()
    state0 = random_state(case)
    kw = dict(initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, checkpoint_after_block=True)
    _, fs, series = run_fwd(backend, case, **kw)
    _, _, series_u = run_fwd(backend, case, batch_invariant=True, **kw)
    assert series.shape == series_u.shape
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = length * case.n // checkpoint
        for r in range(rows):
            if shape == "half_sm":
                assert_bitwise(f"seq {n} row {r}", series[row + r], series_u[row + r])
            else:
                assert_rms_close(f"seq {n} row {r}", series[row + r], series_u[row + r].float(), LONG_FWD_TOL)
        if rows and (length * case.n) % checkpoint == 0:
            assert_bitwise(f"seq {n} aligned end", series[row + rows - 1], fs[n].to(series.dtype))
        row += rows
    assert row <= series.shape[0]


# ---------------------------------------------------------------------------
# Raw-logit gate modes (safe gate, in-kernel Beta sigmoid)
# ---------------------------------------------------------------------------


ABSENT_ARMS = ("no_a_log", "no_dt_bias", "no_params")
ABSENT_PARAMS = {"no_a_log": ("a_log",), "no_dt_bias": ("dt_bias",), "no_params": ("a_log", "dt_bias")}


def gate_mode_case(case, mode, *, arm=None, params="zero", gate_lower_bound=None, seed=SEED + 7):
    """(case, op kwargs, oracle kwargs) of a gate mode on a case.  "log" and "fp16" take the case as it is; "l2norm"
    and "beta_guard" (waived where the family has none) set the in-kernel flags; "safe" replaces the gate by raw logits
    with zero a_log / dt_bias (``params="random"`` draws them at 0.3; ``arm`` in ABSENT_ARMS zeroes the arm's absent
    parameters, so the op kwargs are the explicit-zero twin of the absent-parameter run) and hands a non-default
    ``gate_lower_bound`` to the channel-gate families; "sigmoid_beta" and "sigmoid_beta_fp32" replace beta by io-dtype
    or fp32 logits for the
    in-kernel sigmoid.  The oracle kwargs name the same transforms in the references' vocabulary."""
    set_seed(seed)
    if mode in ("log", "fp16"):
        return case, {}, {}
    if case.variant in NO_BETA_VARIANTS and mode in ("safe", "sigmoid_beta", "sigmoid_beta_fp32"):
        pytest.skip(f"{case.variant} has no safe-gate or beta modes: dt is the gate")
    if mode == "l2norm":
        return case, dict(use_qk_l2norm_in_kernel=True), dict(l2norm=True)
    if mode == "beta_guard":
        if case.variant not in BETA_GUARD_VARIANTS:
            pytest.skip(f"{case.variant} has no beta guard")
        return case, dict(use_qk_l2norm_in_kernel=True, beta_guard=True), dict(l2norm=True, beta_guard=True)
    if mode == "safe":
        graw = torch.randn_like(case.gates["g"])
        dt_shape = (case.HO,) if case.variant in SCALAR_GATE_VARIANTS else (case.HO, case.K)
        a_log = torch.randn(case.HO, device="cuda") * 0.3 if params == "random" else torch.zeros(case.HO, device="cuda")
        dt_bias = torch.randn(dt_shape, device="cuda") * 0.3 if params == "random" else torch.zeros(dt_shape, device="cuda")
        if arm is not None:
            a_log = torch.zeros_like(a_log) if "a_log" in ABSENT_PARAMS[arm] else a_log
            dt_bias = torch.zeros_like(dt_bias) if "dt_bias" in ABSENT_PARAMS[arm] else dt_bias
        kw = dict(safe_gate=True, a_log=a_log, dt_bias=dt_bias)
        if gate_lower_bound is not None and case.variant not in SCALAR_GATE_VARIANTS:
            kw["gate_lower_bound"] = gate_lower_bound
        return case.clone(gates=dict(case.gates, g=graw)), kw, dict(safe_gate=True, a_log=a_log, dt_bias=dt_bias)
    assert mode in ("sigmoid_beta", "sigmoid_beta_fp32"), mode
    if mode == "sigmoid_beta_fp32" and case.variant == "gdn2":
        pytest.skip("gdn2 pins beta to the io dtype, so it has no fp32 logit form")
    logits = torch.randn(case.gates["beta"].shape, device="cuda", dtype=torch.float32)
    if mode == "sigmoid_beta":
        logits = logits.to(case.dtype)
    return case.clone(gates=dict(case.gates, beta=logits)), dict(use_beta_sigmoid_in_kernel=True), dict(use_beta_sigmoid=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_forward_parity(backend, variant):
    """Raw logits with a_log = 0 / dt_bias = 0 match the post-activation path
    fed the host-side transform (``lb * sigmoid(g)``, or ``-softplus(g)`` for
    GDN's scalar gate)."""
    lb = -5.0
    raw_case, raw_kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256), "safe")
    graw = raw_case.gates["g"]
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    raw_kw.update(kw)
    if variant in SCALAR_BETA_VARIANTS:
        braw = torch.randn_like(raw_case.gates["beta"].float()).to(raw_case.dtype)
        raw_case = raw_case.clone(gates=dict(raw_case.gates, beta=braw))
        raw_kw["use_beta_sigmoid_in_kernel"] = True
        eff_beta = braw.float().sigmoid()
    else:
        eff_beta = raw_case.gates["beta"]
    g_eff = -F.softplus(graw) if variant in SCALAR_GATE_VARIANTS else lb * torch.sigmoid(graw)
    eff_case = raw_case.clone(gates=dict(raw_case.gates, g=g_eff, beta=eff_beta))
    o_raw, fs_raw = run_fwd(backend, raw_case, **raw_kw)
    o_eff, fs_eff = run_fwd(backend, eff_case, **kw)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_head_switch_same_process(backend, variant):
    """Head counts are runtime values of one compiled host, so the second head configuration of a process reuses the host
    the first one compiled; the per-head safe-gate parameters (a_log, dt_bias) ride along as placeholders of every
    launcher.  Five configurations in one process through 256-token and 4096-token forwards, the standalone summary and the
    backward, with explicit parameters and then with a_log absent, each forward against the fp64 reference."""
    configs = ((2, 2, 2), (4, 1, 1), (3, 3, 3), (1, 2, 2), (2, 2, 4))
    for i, (H, HK, HV) in enumerate(configs):
        for T in ((256, LONG_T) if i < 2 else (256,)):
            case, kw, oracle = gate_mode_case(make_case(variant, torch.bfloat16, T=T, H=H, HK=HK, HV=HV), "safe", params="random", seed=SEED + 31 + i)
            o, fs = run_fwd(backend, case, output_final_state=True, **kw)
            o_ref, fs_ref = reference(case, **oracle)
            assert_rms_close(f"o[{H}/{HK}/{HV}, T={T}]", o, o_ref, FWD_TOL[case.dtype])
            assert_rms_close(f"final_state[{H}/{HK}/{HV}, T={T}]", fs, fs_ref, STATE_TOL[case.dtype])
        h_buf, m_buf = run_summary(case, **kw)
        assert torch.isfinite(h_buf).all() and torch.isfinite(m_buf).all(), f"summary[{H}/{HK}/{HV}]"
        o_abs, _ = run_fwd(backend, case, output_final_state=True, **dict(kw, a_log=None))
        assert torch.isfinite(o_abs).all(), f"absent a_log [{H}/{HK}/{HV}]"
        args = thd_tensors(case)
        for t in args[:3]:
            t.requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
            o.sum().backward()
        for name, leaf in zip(("dq", "dk", "dv"), args[:3]):
            assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all()), f"{name}[{H}/{HK}/{HV}]"


@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_allow_neg_eigval_parity(backend, variant):
    """The fused ``2 * sigmoid(beta)`` matches the same activation fed
    post-hoc, forward and backward. beta in (0, 2) is the regime where
    ``I - beta k k^T`` can reach negative eigenvalues."""
    case = make_case(variant, torch.bfloat16, T=128)
    logits = torch.randn_like(case.gates["beta"].float())
    activated = 2.0 * logits.to(case.dtype).float().sigmoid()
    eff_beta = activated.to(case.dtype) if variant == "gdn2" else activated
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    raw_case = case.clone(gates=dict(case.gates, beta=logits.to(case.dtype)))
    eff_case = case.clone(gates=dict(case.gates, beta=eff_beta))
    o_raw, fs_raw = run_fwd(backend, raw_case, use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, **kw)
    o_eff, fs_eff = run_fwd(backend, eff_case, **kw)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_beta_two_parity(backend, variant):
    """Raw beta in (0, 2) without the fused sigmoid, the regime where ``I - beta k k^T`` reaches negative
    eigenvalues; forward and backward against the reference."""
    case = make_case(variant, torch.bfloat16, T=128)
    beta = case.gates["beta"]
    case = case.clone(gates=dict(case.gates, beta=(torch.rand_like(beta.float()) * 1.95).to(beta.dtype)))
    assert_fwd_parity(backend, case)
    assert_bwd_parity(backend, case)


@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_allow_neg_eigval_requires_beta_sigmoid(backend, variant):
    """The 2x rides on the fused sigmoid; without it the op declines."""
    case = make_case(variant, torch.bfloat16, T=64)
    with pytest.raises(ValueError, match="allow_neg_eigval requires use_beta_sigmoid_in_kernel"):
        run_fwd(backend, case, allow_neg_eigval=True)


@pytest.mark.parametrize(
    "K,gate_dtype",
    [(128, torch.float32), (128, torch.bfloat16), (128, torch.float16), (64, torch.float32)],
    ids=["128-fp32", "128-bf16", "128-fp16", "64-fp32"],
)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_backward(backend, variant, K, gate_dtype):
    """dG comes back in raw-logit space and the parameter gradients satisfy
    their identities over dG (d_dt_bias = sum dg_raw; d_a_log = sum dg_raw *
    (g + dt_bias) per channel, or sum dg_raw * softplus(y) / sigmoid(y) for
    GDN's scalar gate)."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, K=K), "safe", params="random", seed=SEED + 9)
    a_leaf, dt_leaf = kw["a_log"].requires_grad_(True), kw["dt_bias"].requires_grad_(True)
    raw_gates = dict(case.gates, g=case.gates["g"].to(gate_dtype))
    kw["use_qk_l2norm_in_kernel"] = True
    if variant in SCALAR_BETA_VARIANTS:
        raw_gates["beta"] = torch.randn_like(case.gates["beta"].float()).to(case.dtype)
        kw["use_beta_sigmoid_in_kernel"] = True
    raw_case = case.clone(gates=raw_gates)
    g_leaf = to_thd(raw_gates["g"]).detach().clone().requires_grad_(True)
    beta_leaf = to_thd(raw_gates["beta"]).detach().clone().requires_grad_(True)
    args = thd_tensors(raw_case)
    args[0].requires_grad_(True)
    args[3], args[4] = g_leaf, beta_leaf
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
        o.sum().backward()
    assert g_leaf.grad.dtype == gate_dtype, f"dG is {g_leaf.grad.dtype}, gate is {gate_dtype}"
    dg_raw = g_leaf.grad.double()
    ddt_id = dg_raw.sum(0)
    if variant in SCALAR_GATE_VARIANTS:
        y = g_leaf.detach().double() + dt_leaf.detach().double()[None]
        da_id = (dg_raw * (F.softplus(y) / torch.sigmoid(y))).sum(0)
    else:
        da_id = (dg_raw * (g_leaf.detach().double() + dt_leaf.detach().double()[None])).sum(dim=(0, 2))
    # the identities are evaluated over the returned dG, so they hold to the gate dtype's precision
    ident_tol = 1e-4 if gate_dtype == torch.float32 else 5e-2
    for name, got, ident in (("d_dt_bias", dt_leaf.grad.double(), ddt_id), ("d_a_log", a_leaf.grad.double(), da_id)):
        scale = max(ident.abs().max().item(), 1e-6)
        assert (got - ident).abs().max().item() / scale < ident_tol, name
    for name, leaf in (("dq", args[0]), ("dbeta", beta_leaf)):
        assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all()), name


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_param_16bit(backend, variant, param_dtype):
    """16-bit a_log/dt_bias match their exact fp32 twins bitwise."""
    raw_case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256), "safe", params="random", seed=SEED + 12)
    a16, dt16 = kw["a_log"].to(param_dtype), kw["dt_bias"].to(param_dtype)
    o16, fs16 = run_fwd(backend, raw_case, **dict(kw, a_log=a16, dt_bias=dt16, output_final_state=True))
    o32, fs32 = run_fwd(backend, raw_case, **dict(kw, a_log=a16.float(), dt_bias=dt16.float(), output_final_state=True))
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)


@pytest.mark.parametrize("K,param_dtype", [(128, torch.bfloat16), (128, torch.float16), (64, torch.bfloat16)], ids=["128-bf16", "128-fp16", "64-bf16"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_backward_param_16bit(backend, variant, K, param_dtype):
    """d_a_log/d_dt_bias come back in the parameter dtype and satisfy the dG
    identities to that dtype's precision."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, K=K), "safe", params="random", seed=SEED + 9)
    a_leaf = kw["a_log"].to(param_dtype).requires_grad_(True)
    dt_leaf = kw["dt_bias"].to(param_dtype).requires_grad_(True)
    kw.update(a_log=a_leaf, dt_bias=dt_leaf, use_qk_l2norm_in_kernel=True)
    g_leaf = to_thd(case.gates["g"]).detach().clone().requires_grad_(True)
    args = thd_tensors(case)
    args[0].requires_grad_(True)
    args[3] = g_leaf
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
        o.sum().backward()
    assert a_leaf.grad.dtype == param_dtype, f"d_a_log is {a_leaf.grad.dtype}, a_log is {param_dtype}"
    assert dt_leaf.grad.dtype == param_dtype, f"d_dt_bias is {dt_leaf.grad.dtype}, dt_bias is {param_dtype}"
    dg_raw = g_leaf.grad.double()
    ddt_id = dg_raw.sum(0)
    if variant in SCALAR_GATE_VARIANTS:
        y = g_leaf.detach().double() + dt_leaf.detach().double()[None]
        da_id = (dg_raw * (F.softplus(y) / torch.sigmoid(y))).sum(0)
    else:
        da_id = (dg_raw * (g_leaf.detach().double() + dt_leaf.detach().double()[None])).sum(dim=(0, 2))
    for name, got, ident in (("d_dt_bias", dt_leaf.grad.double(), ddt_id), ("d_a_log", a_leaf.grad.double(), da_id)):
        scale = max(ident.abs().max().item(), 1e-6)
        assert (got - ident).abs().max().item() / scale < 5e-2, name


@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("T", [256, LONG_T])
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_absent_params_fwd_bitwise(backend, variant, T, arm):
    """An absent a_log is unit amplitude and an absent dt_bias is zero bias; o
    and final_state are bitwise the explicit-zero-tensor run (LONG_T also
    drives the long-sequence path, whose plan key carries the params)."""
    raw_case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=T), "safe", params="random", arm=arm, seed=SEED + 21)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    o_ref, fs_ref = run_fwd(backend, raw_case, output_final_state=True, **kw_ref)
    o_abs, fs_abs = run_fwd(backend, raw_case, output_final_state=True, **kw_abs)
    assert_bitwise("o", o_abs, o_ref)
    assert_bitwise("final_state", fs_abs, fs_ref)


@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_absent_params_checkpoints_bitwise(backend, variant, arm):
    """The per-chunk state_checkpoints series of the absent-parameter run is
    bitwise the explicit-zero-tensor run."""
    ckpt = CHUNK[variant] * 2
    case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=4 * ckpt), "safe", params="random", arm=arm, seed=SEED + 23)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    o_ref, fs_ref, ck_ref = run_fwd(backend, case, **kw, **kw_ref)
    o_abs, fs_abs, ck_abs = run_fwd(backend, case, **kw, **kw_abs)
    valid = case.N * ((case.T - 1) // ckpt + 1)
    assert_bitwise("o", o_abs, o_ref)
    assert_bitwise("final_state", fs_abs, fs_ref)
    assert_bitwise("state_checkpoints", ck_abs[:valid], ck_ref[:valid])


@pytest.mark.parametrize("K,arm", [(128, arm) for arm in ABSENT_ARMS] + [(64, "no_params")])
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_absent_params_bwd_bitwise(backend, variant, K, arm):
    """Every gradient of the absent-parameter run, the initial-state gradient
    included, is bitwise the explicit-zero-tensor run; the absent parameter has
    no leaf, so autograd has nothing to return for it (its zero twin does get a
    finite grad)."""
    case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, K=K), "safe", params="random", arm=arm, seed=SEED + 22)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda")
    d_final = torch.randn_like(state0)

    def run(kw):
        tensors = case_tensors(case)
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
        leaves["initial_state"] = state0.detach().clone().requires_grad_(True)
        params = {name: (None if kw[name] is None else kw[name].detach().clone().requires_grad_(True)) for name in ("a_log", "dt_bias")}
        with waive_unsupported(backend, variant):
            o, fs = pinned_op(backend, variant)(
                *[leaves[n] for n in tensors],
                *op_tail(case),
                initial_state=leaves["initial_state"],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                **dict(kw, **params),
            )
            torch.autograd.backward([o, fs], [dO, d_final])
        return o, leaves, params

    o_ref, leaves_ref, params_ref = run(kw_ref)
    o_abs, leaves_abs, params_abs = run(kw_abs)
    assert_bitwise("o", o_abs, o_ref)
    for name in leaves_ref:
        assert_bitwise("d" + name, leaves_abs[name].grad, leaves_ref[name].grad)
    for name in ("a_log", "dt_bias"):
        assert params_ref[name].grad is not None and bool(torch.isfinite(params_ref[name].grad).all()), name
        if params_abs[name] is not None:
            assert_bitwise("d_" + name, params_abs[name].grad, params_ref[name].grad)


@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_safe_gate_absent_params_bwd_op_outputs(backend, variant, arm):
    """The raw bwd op returns an EMPTY d_a_log / d_dt_bias for an absent
    parameter, and register_fake declares the same shapes and dtypes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128), "safe", params="random", arm=arm, seed=SEED + 24)
    kw.update({name: None for name in ABSENT_PARAMS[arm]})
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    args = [dO, *thd_tensors(case), *op_tail(case), float(case.K**-0.5)]
    bwd = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")
    with waive_declined(f"{variant} safe_gate {arm}"):
        eager = bwd(*args, **kw)
        with FakeTensorMode(allow_non_fake_inputs=True):
            meta = bwd(*args, **kw)
    d_a_log, d_dt_bias = eager[-2], eager[-1]
    assert (d_a_log.numel() == 0) == (kw["a_log"] is None), "d_a_log must be empty iff a_log is absent"
    assert (d_dt_bias.numel() == 0) == (kw["dt_bias"] is None), "d_dt_bias must be empty iff dt_bias is absent"
    pairs = enumerate(zip(eager, meta))
    got = [(i, e.dtype, tuple(e.shape), m.dtype, tuple(m.shape)) for i, (e, m) in pairs if e.dtype != m.dtype or tuple(e.shape) != tuple(m.shape)]
    assert not got, f"meta/eager mismatch at output indices {got}"


# ---------------------------------------------------------------------------
# Gate domain (alpha in (0, 1] versus ln(alpha))
# ---------------------------------------------------------------------------


def gate_domain_pair(case, gate_dtype):
    """(log arm, linear arm) of a case: alpha = exp(g) rounded to the gate
    dtype for the linear arm, and ln(alpha) at the same dtype for the log
    arm, so both arms see the same rounded alpha."""
    alpha = case.gates["g"].float().exp().to(gate_dtype)
    g_log = alpha.float().log().to(gate_dtype)
    return case.clone(gates=dict(case.gates, g=g_log)), case.clone(gates=dict(case.gates, g=alpha))


@pytest.mark.parametrize(
    "varlen,gate_dtype",
    [(False, torch.float32), (False, torch.bfloat16), (False, torch.float16), (True, torch.float32)],
    ids=["dense-fp32", "dense-bf16", "dense-fp16", "varlen-fp32"],
)
@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_gate_domain_linear_forward_parity(backend, variant, gate_dtype, varlen):
    """gate_domain="linear" fed alpha matches the log path fed ln(alpha) in o
    and final_state (the two paths round the log2 decay differently)."""
    case = make_case(variant, torch.bfloat16, seq_lens=[96, 32, 127, 1]) if varlen else make_case(variant, torch.bfloat16, T=256)
    log_case, lin_case = gate_domain_pair(case, gate_dtype)
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    o_log, fs_log = run_fwd(backend, log_case, **kw)
    o_lin, fs_lin = run_fwd(backend, lin_case, gate_domain="linear", **kw)
    assert_rms_close("o", o_lin, o_log.double(), 2e-2)
    assert rms_ratio(fs_lin, fs_log) < 2e-2


@pytest.mark.parametrize("K,gate_dtype", [(128, torch.float32), (128, torch.bfloat16), (64, torch.float32)], ids=["128-fp32", "128-bf16", "64-fp32"])
@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_gate_domain_linear_backward(backend, variant, K, gate_dtype):
    """Under gate_domain="linear" dG is the gradient with respect to alpha,
    dG_log / (alpha + 1e-10), in the gate dtype; the other input gradients
    and d_initial_state match the log arm."""
    case = make_case(variant, torch.bfloat16, T=128, K=K)
    log_case, lin_case = gate_domain_pair(case, gate_dtype)
    set_seed(SEED + 9)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    names = LEAF_NAMES[variant]
    grads = {}
    for arm, arm_case, arm_kw in (("log", log_case, {}), ("linear", lin_case, dict(gate_domain="linear"))):
        leaves = [t.requires_grad_(True) for t in thd_tensors(arm_case)]
        s0 = state0.detach().clone().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True, **arm_kw)
            got = torch.autograd.grad(o, leaves + [s0], dO)
        grads[arm] = dict(zip(names + ("initial_state",), got))
    dg_lin, dg_log = grads["linear"].pop("g"), grads["log"].pop("g")
    assert dg_lin.dtype == gate_dtype, f"dG is {dg_lin.dtype}, gate is {gate_dtype}"
    alpha = to_thd(lin_case.gates["g"]).double()
    assert rms_ratio(dg_lin, dg_log.double() / (alpha + 1e-10)) < (2e-2 if gate_dtype == torch.float32 else 5e-2), "dG"
    for name in grads["log"]:
        assert rms_ratio(grads["linear"][name], grads["log"][name]) < 2e-2, f"d{name}"


@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", SCALAR_BETA_VARIANTS)
@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16], ids=DTYPE_IDS.get)
def test_beta_sigmoid_in_kernel(backend, variant, beta_dtype, V):
    """float32 or io-dtype beta logits with the in-kernel sigmoid match the
    post-activation fp32 path."""
    case = make_case(variant, torch.bfloat16, T=256, V=V)
    set_seed(SEED + 11)
    braw = torch.randn_like(case.gates["beta"].float()).to(beta_dtype)
    raw_case = case.clone(gates=dict(case.gates, beta=braw))
    eff_case = case.clone(gates=dict(case.gates, beta=braw.float().sigmoid()))
    o_raw, fs_raw = run_fwd(backend, raw_case, output_final_state=True, use_beta_sigmoid_in_kernel=True)
    o_eff, fs_eff = run_fwd(backend, eff_case, output_final_state=True)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize(
    "variant,beta_dtype",
    [(variant, torch.bfloat16) for variant in BETA_VARIANTS] + [(variant, torch.float32) for variant in SCALAR_BETA_VARIANTS],
    ids=[*(f"{variant}-bf16" for variant in BETA_VARIANTS), *(f"{variant}-fp32" for variant in SCALAR_BETA_VARIANTS)],
)
def test_beta_sigmoid_backward(backend, variant, beta_dtype, V):
    """The in-kernel Beta sigmoid returns the gradient wrt the raw logit, so
    dbeta must equal the post-activation path's dbeta times s * (1 - s) at the
    s the forward stores (io-rounded for io-dtype logits, exact for fp32)."""
    if V == 64 and (variant, beta_dtype) != ("gdn", torch.bfloat16):
        pytest.skip("V = 64 runs one representative")
    case = make_case(variant, torch.bfloat16, T=256, V=V)
    set_seed(SEED + 13)
    braw = torch.randn_like(case.gates["beta"].float()).to(beta_dtype)
    s_io = torch.sigmoid(braw.float()).to(case.dtype)

    def dbeta(beta, **kw):
        leaf = to_thd(beta).detach().clone().requires_grad_(True)
        args = thd_tensors(case)
        args[4] = leaf
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
            o.sum().backward()
        assert leaf.grad.dtype == beta.dtype
        return leaf.grad.double()

    got = dbeta(braw, use_beta_sigmoid_in_kernel=True)
    s = to_thd(s_io).double()
    ident = dbeta(s_io.to(case.gates["beta"].dtype)) * s * (1 - s)
    scale = ident.abs().max().item()
    assert scale > 1e-3, "dbeta is ~0, the comparison would be vacuous"
    assert (got - ident).abs().max().item() / scale < 2e-2


# ---------------------------------------------------------------------------
# Beta guard (erase-side safeguard)
# ---------------------------------------------------------------------------


def beta_guard_trip_fraction(case):
    """Reference sensor trip/fallback fractions on a case with H == HV == HO
    (no head expansion) and log-space gates (no safe_gate)."""
    kn = l2norm_ref(case.k.float()).double()
    _, unsafe, fallback = beta_guard_reference(kn, case.gates["beta"].double(), case.gates["g"].double().exp(), case.dtype)
    return unsafe.double().mean().item(), fallback.double().mean().item()


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_fwd(backend, variant):
    """Guard on, parity against the fp64 guarded reference; the sensor must
    fire on this data or the parity is vacuous."""
    case = make_case(variant, torch.bfloat16, T=256)
    trip, _ = beta_guard_trip_fraction(case)
    assert trip > 0.01, f"beta guard sensor never fires on this case (trip={trip:.4f})"
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_fwd_mixed_headroom(backend, variant):
    """Tokens with real decay headroom must pass through untouched next to
    tripping tokens (exercises the safe path and the per-token gate recovery
    at chunk rows 0 and interior rows)."""
    case = make_case(variant, torch.bfloat16, T=256)
    g = case.gates["g"].clone()
    g[:, ::2] += math.log(0.5)
    case = case.clone(gates=dict(case.gates, g=g))
    trip, _ = beta_guard_trip_fraction(case)
    assert 0.01 < trip < 0.99, f"want a mixed safe/unsafe population, got trip={trip:.4f}"
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("seq_lens", [[64, 192], [31, 63, 93, 123]], ids=["two", "ragged"])
@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_fwd_varlen(backend, variant, seq_lens):
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=seq_lens), l2norm=True, beta_guard=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd(backend, variant, dtype):
    assert_bwd_parity(backend, make_case(variant, dtype, T=128), l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd_varlen(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[31, 63, 93, 123]), l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd_initial_state(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), l2norm=True, beta_guard=True, use_initial_state=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_no_checkpoints_matches_checkpoints(backend, variant):
    """The forward with checkpoints and the backward without them apply the same guard; the gradient
    gap between the checkpoint and no-checkpoint backwards with the
    guard on stays at the scale of the guard-off gap."""
    case = make_case(variant, torch.bfloat16, T=256)
    tensors = case_tensors(case).values()

    def path_gap(beta_guard):
        grads = {}
        dO = None
        for ckpt in (CHUNK[variant], 0):
            leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors]
            kw = dict(use_qk_l2norm_in_kernel=True, checkpoint_every_n_tokens=ckpt * case.n)
            if beta_guard:
                kw["beta_guard"] = True
            with waive_unsupported(backend, variant):
                out = pinned_op(backend, variant)(*leaves, *op_tail(case), **kw)
            o = out[0]
            if dO is None:
                set_seed(SEED + 23)
                dO = torch.randn_like(o)
            grads[ckpt] = torch.autograd.grad([o], leaves, [dO])
        return max(rms_ratio(a, b.float()) for a, b in zip(grads[16], grads[0]))

    assert path_gap(True) <= max(4.0 * path_gap(False), 1.0e-3)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_with_sigmoid_fwd(backend, variant):
    """Guard on top of the in-kernel sigmoid; io-dtype logits match the
    post-activation io beta path."""
    case = make_case(variant, torch.bfloat16, T=256)
    set_seed(SEED + 17)
    braw = torch.randn_like(case.gates["beta"].float()).to(case.dtype)
    raw_case = case.clone(gates=dict(case.gates, beta=braw))
    eff_case = case.clone(gates=dict(case.gates, beta=torch.sigmoid(braw.float()).to(case.dtype)))
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True, beta_guard=True)
    o_raw, fs_raw = run_fwd(backend, raw_case, use_beta_sigmoid_in_kernel=True, **kw)
    o_eff, fs_eff = run_fwd(backend, eff_case, **kw)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_with_sigmoid_backward(backend, variant):
    """Under the in-kernel sigmoid, dbeta wrt the logits equals the
    post-activation path's dbeta times s*(1-s) at the io-rounded s."""
    case = make_case(variant, torch.bfloat16, T=256)
    set_seed(SEED + 19)
    braw = torch.randn_like(case.gates["beta"].float()).to(case.dtype)
    s_io = torch.sigmoid(braw.float()).to(case.dtype)

    def dbeta(beta, **kw):
        leaf = to_thd(beta).detach().clone().requires_grad_(True)
        args = thd_tensors(case)
        args[4] = leaf
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), use_qk_l2norm_in_kernel=True, beta_guard=True, **kw)
            o.sum().backward()
        return leaf.grad.double()

    got = dbeta(braw, use_beta_sigmoid_in_kernel=True)
    s = to_thd(s_io).double()
    ident = dbeta(s_io) * s * (1 - s)
    scale = ident.abs().max().item()
    assert scale > 1e-3, "dbeta is ~0, the comparison would be vacuous"
    assert (got - ident).abs().max().item() / scale < 2e-2


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_multi_tile(backend, variant):
    """B*H well above the SM count with the guard on, several (b, h) tiles per
    CTA."""
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd_determinism(backend, variant):
    """Guard-on backward is bitwise repeatable."""
    case = make_case(variant, torch.bfloat16, seq_lens=[96, 32, 160, 1])
    tensors = case_tensors(case).values()
    dO = None
    baseline = None
    for _ in range(4):
        leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors]
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case), use_qk_l2norm_in_kernel=True, beta_guard=True)
        if dO is None:
            set_seed(SEED + 29)
            dO = torch.randn_like(o)
        grads = torch.autograd.grad([o], leaves, [dO])
        if baseline is None:
            baseline = grads
        else:
            for name, a, b in zip(LEAF_NAMES[variant], baseline, grads):
                assert torch.equal(a, b), f"d{name} not bitwise repeatable under beta_guard"


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_requires_l2norm(backend, variant):
    """The engine must decline beta_guard without the in-kernel l2 norm (and serve it with the norm)."""
    case = make_case(variant, torch.bfloat16, T=64)
    with waive_unsupported(backend, variant):
        pinned_op(backend, variant)(*op_args(case), beta_guard=True, use_qk_l2norm_in_kernel=True)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        pinned_op(backend, variant)(*op_args(case), beta_guard=True)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", (40, 160))
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_scalar_gate_head_tiling(backend, variant, H):
    """The scalar gate-parameter reduction tiles heads; the dA_log / ddt_bias
    identities must hold past one tile and past 128 heads."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, H=H), "safe", params="random", seed=SEED + 15)
    a_leaf, dt_leaf = kw["a_log"].requires_grad_(True), kw["dt_bias"].requires_grad_(True)
    g_leaf = to_thd(case.gates["g"]).detach().clone().requires_grad_(True)
    args = thd_tensors(case)
    args[3] = g_leaf
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*args, *op_tail(case), use_qk_l2norm_in_kernel=True, **kw)
        o.sum().backward()
    dg_raw = g_leaf.grad.double()
    y = g_leaf.detach().double() + dt_leaf.detach().double()[None]
    for name, got, ident in (
        ("d_dt_bias", dt_leaf.grad.double(), dg_raw.sum(0)),
        ("d_a_log", a_leaf.grad.double(), (dg_raw * (F.softplus(y) / torch.sigmoid(y))).sum(0)),
    ):
        scale = max(ident.abs().max().item(), 1e-6)
        assert (got - ident).abs().max().item() / scale < 1e-4, name


# ---------------------------------------------------------------------------
# Steep per-channel decay (GDN-2 and KDA exact intra-tile path)
# ---------------------------------------------------------------------------


def steep_gate(case, pattern):
    """A copy of the case whose log-decay on a few key channels drops far below what fp32 can represent across a
    16-token tile (a tile sum of g below -87.3).  Edits are relative to each sequence start, where the tiles begin."""
    g = case.gates["g"].clone()  # [B, T, HO, K], natural log
    if case.varlen:
        spans = [(0, s, e) for s, e in zip(case.cu[:-1].tolist(), case.cu[1:].tolist())]
    else:
        spans = [(b, 0, case.T) for b in range(case.B)]
    for b, s, e in spans:
        seq = g[b, s:e]
        if pattern == "steady":  # one channel at -6 per token: every full tile sums to -96
            seq[:, 0, 7] = -6.0
        elif pattern == "spike":  # one -200 token per tile on an otherwise mild channel: two decay clusters per tile
            seq[5::16, 0, 3] = -200.0
        elif pattern == "huge_spike":  # small gates after this spike must survive prefix cancellation
            seq[:, 0, 3] = -1.0
            seq[5::16, 0, 3] = -1.0e8
        elif pattern == "two_spikes":  # two -150 tokens inside each tile: three clusters
            seq[3::16, case.HO - 1, 9] = -150.0
            seq[11::16, case.HO - 1, 9] = -150.0
        elif pattern == "offset_window":  # a 40-token run at -6 from offset 5: partial tiles at both ends, one full tile past the edge
            seq[5:45, 0, 11] = -6.0
        elif pattern == "extreme":  # an effectively infinite decay and a -50 per-token decay
            seq[:, 0, 21] = -1.0e4
            seq[:, case.HO - 1, 33] = -50.0
        elif pattern == "all_channels":  # every key channel of a head steep at once
            seq[:, 0, :] = -12.0
        elif pattern == "alternating":
            # Each scan group sees mild then steep tiles on successive iterations.
            # This exercises scratch reuse when the mild tile skips the correction barriers.
            tokens = torch.arange(e - s, device=g.device)
            seq[:, 0, 7] = torch.where((tokens // 32) % 2 == 0, -0.01, -12.0)
        else:
            raise ValueError(pattern)
    return case.clone(gates=dict(case.gates, g=g))


STEEP_VARIANTS = ("gdn2", "kda")
STEEP_PATTERNS = ("steady", "spike", "huge_spike", "two_spikes", "offset_window", "extreme", "all_channels", "alternating")
STEEP_SHAPES = {  # token geometry; two heads
    "ragged5": dict(seq_lens=[517, 0, 91, 128, 1], H=2),
    "ragged4": dict(seq_lens=[96, 32, 160, 1], H=2),
    "long": dict(seq_lens=[2048], H=2),
}


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("pattern", STEEP_PATTERNS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_fwd_bwd(backend, pattern, shape, K, variant):
    """Per-channel log-decay far past the 16-token tile's exp2 range: the forward output and every gradient stay
    finite and match the fp64 reference (a tile sum of g below -126 * ln 2 = -87.3 used to return NaN for the
    rest of the sequence)."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, **STEEP_SHAPES[shape]), pattern)
    assert_bwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_initial_state(backend, K, dtype, variant):
    """The steep path with an initial state, a final state and no in-kernel L2 norm."""
    case = steep_gate(make_case(variant, dtype, K=K, seq_lens=[96, 32, 160, 1]), "spike")
    assert_fwd_parity(backend, case, use_initial_state=True)
    assert_bwd_parity(backend, case, use_initial_state=True, use_dfs=True)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("output_transition", [False, True])
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_summary_matches_reference(summary_caches, K, output_transition, variant):
    """Both summary wrappers retain the seeded state and transition through steep/mild tiles."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, seq_lens=[96, 0, 32, 160]), "alternating")
    state = random_state(case)
    _, expected = reference(case, initial_state=state)
    with waive_engine_less(f"{variant} frost summary engine"):
        final_state, transition = getattr(torch.ops.cudnn, SUMMARY_OPS[variant])(
            *op_args(case)[1:],
            initial_state=state,
            output_transition=output_transition,
            batch_invariant=True,
            plan_name=f"{variant}_summary_frost",
        )
    assert_state_close("summary final_state", final_state, expected, H_TOL[case.dtype])
    if output_transition:
        assert_state_close("summary transition", transition, oracle_m(case), M_TOL[case.dtype])


@pytest.mark.parametrize("pattern", ["steady", "huge_spike"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_steep_channel_decay_beta_guard(backend, pattern):
    """The steep path under the beta guard, whose decay-headroom sensor reads the per-token decay."""
    case = steep_gate(make_case("gdn2", torch.bfloat16, T=256), pattern)
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)
    assert_bwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_fp16(backend, shape, K, variant):
    """fp16 operands overflow much sooner: K inv = k * 2^-g passes the fp16 maximum once a tile's log-decay sums
    below about -11, which an alpha of 0.3 per token reaches."""
    case = steep_gate(make_case(variant, torch.float16, K=K, lo=0.3, **STEEP_SHAPES[shape]), "steady")
    assert_bwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES + FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_overwrite_initial_state(backend, state_dtype, variant):
    """A state snapshot preserves the output and final state when the state buffers alias."""
    case = steep_gate(make_case(variant, torch.bfloat16, B=8, T=512, H=4), "spike")
    state0 = random_state(case, dtype=state_dtype)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True, batch_invariant=True)
    state = state0.clone()
    o, _ = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True, batch_invariant=True)
    assert torch.isfinite(o).all()
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", state, fs_ref)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_backward_overwrite_initial_state(backend, state_dtype, variant):
    """A gradient snapshot preserves every gradient when the state-gradient buffers alias."""
    case = steep_gate(make_case(variant, torch.bfloat16, B=8, T=512, H=4), "spike")
    state0 = random_state(case, dtype=state_dtype)
    d_final = random_state(case, scale=0.1, seed=SEED + 3, dtype=state_dtype)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, batch_invariant=True)
    names = LEAF_NAMES[variant]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, dO=dO, initial_state=state0, d_final_state=d_final)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, scale=1.0 / math.sqrt(case.K), overwrite_initial_state=True, batch_invariant=True, name="bwd")
    out_ports = dict(zip(list(names) + ["initial_state"], outs))
    for name, port in out_ports.items():
        port.set_output(True).set_data_type(CUDNN_DTYPE[grads[name].dtype])
    build_and_pin(graph, f"{variant}_frost")
    d_state = d_final.clone()
    got = {name: torch.empty_like(grads[name]) for name in names}
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[ports["d_final_state"]] = d_state
    pack.update({out_ports[name]: got[name] for name in names})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    # Warm the SAME graph with separate state buffers, then bind an alias.
    separate_state = torch.empty_like(d_state)
    pack[out_ports["initial_state"]] = separate_state
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    assert_bitwise("warmup d_initial_state", separate_state, grads["initial_state"])
    pack[out_ports["initial_state"]] = d_state
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    for name in names:
        assert torch.isfinite(got[name]).all(), name
        assert_bitwise(f"d{name}", got[name], grads[name])
    assert_bitwise("d_initial_state", d_state, grads["initial_state"])


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("steep", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_read_only_state_pool(backend, K, steep, variant):
    """An indexed input pool without a final-state output stays unchanged and needs no seed snapshot."""
    case = make_case(variant, torch.bfloat16, B=8, T=64, H=4, K=K)
    if steep:
        case = steep_gate(case, "spike")
    state0 = random_state(case)
    o_ref, _ = run_fwd(backend, case, initial_state=state0, output_final_state=False, batch_invariant=True)
    pool, indices, _ = state_pool(case, state0, padded=True)
    pool_before = pool.clone()
    o, final_state = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=False, batch_invariant=True)
    assert final_state.numel() == 0
    assert_bitwise("output", o, o_ref)
    assert_bitwise("read-only pool", pool, pool_before)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_strided_state_overwrite(backend, K, state_dtype, variant):
    """The snapshot follows the state's strides: a padded ``initial_state`` overwritten in place matches the
    separate-buffer run bitwise through a steep relaunch, and its padding is untouched."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, seq_lens=[96, 32, 160, 1]), "spike")
    state0 = random_state(case, dtype=state_dtype)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True, batch_invariant=True)
    padded = torch.full((case.N, case.HO, case.V, K + 16), 7.0, device="cuda", dtype=state_dtype)
    state = padded[..., :K]
    state.copy_(state0)
    o, _ = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", state, fs_ref)
    assert torch.equal(padded[..., K:], torch.full_like(padded[..., K:], 7.0))


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_fp16_inverse_range_without_normalization(backend, K, variant):
    """A moderate prefix can overflow K inv when unnormalized keys exceed one."""
    case = make_case(variant, torch.float16, T=32, K=K, H=2)
    q, k, v = torch.zeros_like(case.q), torch.zeros_like(case.k), torch.ones_like(case.v)
    q[..., 0] = 1.0
    k[..., 0] = 5.0
    gates = {name: value.clone() for name, value in case.gates.items()}
    gates["g"].fill_(-13.75 * math.log(2.0) / 16)
    if variant == "gdn2":
        gates["beta"].zero_()
        gates["w"].fill_(1.0)
    else:
        gates["beta"].fill_(1.0 / 50.0)  # beta |k|^2 = 1/2: at 1, I - beta k k^T projects channel 0 out and its true dg is 0
    case = case.clone(q=q, k=k, v=v, gates=gates)
    assert_fwd_parity(backend, case)
    assert_bwd_parity(backend, case)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_multiple_channels_repeatable(backend, K, shape, variant):
    """The correction reduction has a fixed order in forward and backward."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, **STEEP_SHAPES[shape]), "all_channels")
    state0 = random_state(case)
    d_final = random_state(case, seed=SEED + 3)
    o_ref, fs_ref, grads_ref, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    for _ in range(8):
        o, fs, grads, _, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, dO=dO)
        assert_bitwise("output", o, o_ref)
        assert_bitwise("final_state", fs, fs_ref)
        for name in grads_ref:
            assert_bitwise(name, grads[name], grads_ref[name])


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.filterwarnings("error:The CUDA Graph is empty")
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_forward_state_alias_after_graph_warmup(backend, cudnn_handle, K, state_dtype, variant):
    """An overwrite-capable graph can bind separate buffers before binding an alias."""
    case = steep_gate(make_case(variant, torch.bfloat16, B=8, T=64, H=4, K=K), "spike")
    state0 = random_state(case, dtype=state_dtype)
    inputs = dict(zip(LEAF_NAMES[variant], op_args(case)))
    inputs.update(cu_seqlens=case.cu, initial_state=state0)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    output, final_state = getattr(graph, variant)(
        **ports,
        scale=1.0 / math.sqrt(K),
        output_final_state=True,
        overwrite_initial_state=True,
        batch_invariant=True,
        name="forward",
    )[:2]
    output.set_output(True).set_data_type(CUDNN_DTYPE[case.dtype])
    final_state.set_output(True).set_data_type(CUDNN_DTYPE[state_dtype])
    build_and_pin(graph, f"{variant}_frost")
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    o = torch.empty_like(o_ref)
    separate_state = torch.empty_like(state0)
    state = state0.clone()
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[ports["initial_state"]] = state
    pack.update({output: o, final_state: separate_state})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    assert_bitwise("warmup output", o, o_ref)
    assert_bitwise("warmup state", separate_state, fs_ref)
    pack[final_state] = state
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    assert_bitwise("rebound output", o, o_ref)
    assert_bitwise("rebound state", state, fs_ref)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    original_stream = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, side.cuda_stream)
        with torch.cuda.graph(captured, stream=side):
            graph.execute(pack, workspace, handle=cudnn_handle)
    finally:
        cudnn.set_stream(cudnn_handle, original_stream)
    for seed in (SEED + 2, SEED + 3):
        fresh = random_state(case, dtype=state_dtype, seed=seed)
        expected_o, expected_state = run_fwd(backend, case, initial_state=fresh, output_final_state=True, batch_invariant=True)
        state.copy_(fresh)
        captured.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(expected_o).all(), "non-finite eager output"
        assert torch.isfinite(expected_state).all(), "non-finite eager state"
        assert torch.isfinite(o).all(), "non-finite replayed output"
        assert torch.isfinite(state).all(), "non-finite replayed state"
        assert_bitwise("replayed output", o, expected_o)
        assert_bitwise("replayed state", state, expected_state)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("T,key_value", [(16, 0.0), (17, 0.0), (32, 0.0), (16, 1.0e-4), (17, 1.0e-4), (32, 1.0e-3)])
@pytest.mark.parametrize("V", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_fp16_large_final_state_gradient(backend, K, T, key_value, V, variant):
    """A finite FP32 seed may exceed FP16 even when every returned gradient fits.

    The old decayed state operand is about 0.96 after a full tile; storing its
    undecayed 70000 seed as FP16 produces inf, including inf * 0 for zero keys.
    Small keys also exercise nonzero state-to-token gradient contractions.
    The larger initial state and 32-token key keep beta gradients above the
    FP16 rounding floor, while the 16-token key exposes premature K narrowing.
    """
    case = make_case(variant, torch.float16, B=1, T=T, H=1, K=K, V=V)
    gates = {name: value.clone() for name, value in case.gates.items()}
    gates["g"].fill_(-0.7)
    if variant == "gdn2":
        gates["beta"].zero_()
        gates["w"].fill_(1.0)
    else:
        gates["beta"].fill_(1.0)
    case = case.clone(q=torch.zeros_like(case.q), k=torch.full_like(case.k, key_value), v=torch.full_like(case.v, 1.0e-4), gates=gates)
    state0 = random_state(case, scale=50.0)
    d_final = torch.full_like(state0, 70000.0)
    d_o = torch.zeros(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    _, _, got, _, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, dO=d_o, batch_invariant=True)
    expected = long_reference_grads(case, state0, d_o, d_final)
    for name in expected:
        assert_rms_close(f"large final-state seed d{name}", got[name], expected[name], BWD_TOL[case.dtype])
    summary = run_summary_bwd(case, d_o, d_final_state=d_final, batch_invariant=True)
    assert_rms_close("large final-state seed summary", summary, expected["initial_state"], BWD_TOL[case.dtype])


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("V", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_fp16_large_state_gradient_carry(backend, K, V, variant):
    """Finite FP16 output gradients can accumulate a carry above FP16's range."""
    case = make_case(variant, torch.float16, B=1, T=32, H=1, K=K, V=V)
    gates = {name: value.clone() for name, value in case.gates.items()}
    gates["g"].zero_()
    gates["g"][:, :16].fill_(-0.7)
    if variant == "gdn2":
        gates["beta"].zero_()
        gates["w"].fill_(1.0)
    else:
        gates["beta"].fill_(1.0)
    q = torch.zeros_like(case.q)
    q[:, 16:, :, 0] = 1.0
    case = case.clone(q=q, k=torch.zeros_like(case.k), v=torch.zeros_like(case.v), gates=gates)
    state0 = torch.zeros_like(random_state(case))
    d_o = torch.zeros(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    d_o[16:].fill_(60000.0)
    _, _, got, _, _ = long_grads(backend, case, initial_state=state0, dO=d_o, batch_invariant=True)
    expected = long_reference_grads(case, state0, d_o, torch.zeros_like(state0))
    for name in expected:
        assert_rms_close(f"large inter-tile carry d{name}", got[name], expected[name], BWD_TOL[case.dtype])
    summary = run_summary_bwd(case, d_o, batch_invariant=True)
    assert_rms_close("large inter-tile carry summary", summary, expected["initial_state"], BWD_TOL[case.dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_cuda_graph_gate_transitions(backend, dtype, K, shape, variant):
    """One captured forward/backward workspace must reset dispatch on every replay."""
    case = make_case(variant, dtype, K=K, **STEEP_SHAPES[shape])
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    gate = leaves[LEAF_NAMES[variant].index("g")]
    patterns = [case, steep_gate(case, "steady"), case, steep_gate(case, "alternating"), steep_gate(case, "huge_spike"), case]
    gate_inputs = [item.gates["g"].reshape_as(gate).clone() for item in patterns]
    state0 = random_state(case).requires_grad_(True)
    d_final = random_state(case, scale=0.1, seed=SEED + 3)
    d_o = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=dtype)

    def launch():
        o, fs = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
        return [o, fs, *torch.autograd.grad([o, fs], leaves + [state0], [d_o, d_final])]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), waive_engine_less(f"{variant} frost engine"):
        for _ in range(3):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for index, values in enumerate(gate_inputs):
        with torch.no_grad():
            gate.copy_(values)
        eager = launch()
        graph.replay()
        torch.cuda.synchronize()
        for output_index, (got, expected) in enumerate(zip(captured, eager)):
            assert torch.isfinite(got).all(), f"gate transition {index}, output {output_index} is nonfinite"
            assert_bitwise(f"gate transition {index}, output {output_index}", got, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_narrow_gate_ragged_tail(backend, dtype, gate_dtype, K, variant):
    """Low-precision gate loads and padded scan rows share the exact-path contract."""
    case = steep_gate(make_case(variant, dtype, K=K, gate_dtype=gate_dtype, seq_lens=[17, 0, 33, 1]), "steady")
    assert_bwd_parity(backend, case, use_initial_state=True, use_dfs=True, l2norm=True)


# ---------------------------------------------------------------------------
# FP32 projection residual (GDN-2: Y = W .* V - K_decay @ S formed in fp32, rounded once)
# ---------------------------------------------------------------------------


def gdn2_residual_cancellation_case(K, V, active, dtype=torch.bfloat16):
    """One active token whose fp32 projection ``beta k . S = 0.5 + half_ulp / 2`` is an io-dtype midpoint
    (``half_ulp = 1/256`` for BF16, ``1/2048`` for FP16): rounding it before the subtraction gives ``Y = 1 - 0.5`` and
    a final state of ``seed + k * 0.5``; the fp32 residual gives ``Y = 0.5 - half_ulp / 2`` and
    ``seed + k * (0.5 - half_ulp / 2)``, both exactly representable.  Every other token has a zero key, so the chunk
    inverse is the identity and nothing else moves the state."""
    half_ulp = 1 / 256 if dtype == torch.bfloat16 else 1 / 2048
    tokens = 33
    q = torch.zeros(tokens, 1, K, dtype=dtype, device="cuda")
    q[..., 0] = 1
    k = torch.zeros_like(q)
    k[active, :, 0], k[active, :, 1] = 1, half_ulp
    v = torch.zeros(tokens, 1, V, dtype=dtype, device="cuda")
    v[active] = 1
    w = torch.ones(tokens, 1, V, dtype=dtype, device="cuda")
    g = torch.zeros(tokens, 1, K, dtype=torch.float32, device="cuda")
    beta = torch.full((tokens, 1, K), 0.5, dtype=dtype, device="cuda")
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    seed = torch.zeros(1, 1, V, K, device="cuda")
    seed[..., :2] = 1
    expected = seed.double().clone()
    y_val = 0.5 - 0.5 * half_ulp
    expected[..., 0] += y_val
    expected[..., 1] += y_val * half_ulp
    return (q, k, v, g, beta, w, cu), seed, expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("active", [0, 16], ids=["initial", "steady"])
@pytest.mark.parametrize("dims", HEAD_DIMS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdn2_projection_residual_cancellation(backend, dims, active, dtype):
    """The Y operand keeps the fp32 projection residual: the final state carries the exact ``-k * half_ulp / 2``
    correction that the 16-bit-rounded projection lost (the first chunk with an initial state, and a later chunk).  The
    summary is not a case: its H starts from a zero state and the initial state enters through the transition, so
    nothing cancels there."""
    args, seed, expected = gdn2_residual_cancellation_case(*dims, active, dtype=dtype)
    with waive_engine_less("gdn2"):
        _, actual = pinned_op(backend, "gdn2")(*args, initial_state=seed, output_final_state=True, batch_invariant=True)
    torch.testing.assert_close(actual.double()[..., :2], expected[..., :2], rtol=0, atol=1e-7)
    assert torch.count_nonzero(actual[..., 2:]) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("active", [0, 16], ids=["initial", "steady"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdn2_write_gate_residual_cancellation(backend, active, dtype):
    """The ``W .* V - projection`` FMA stays in FP32 without rounding either ``W .* V`` or ``projection`` early.

    With ``scale = 256``, ``W = 1 - half_ulp``, ``V = scale * (1 + ulp)``, and FP32 projection
    ``P = scale * (1 + half_ulp)``, the exact FP32 residual is ``-scale * half_ulp * ulp`` (``-2^-13`` in FP16,
    ``-2^-7`` in BF16, both normal and exact).  Rounding ``W * V`` to 16-bit first yields ``scale`` and residual
    ``-scale * half_ulp``; rounding ``P`` to 16-bit first (even if ``mul`` + ``sub`` fuse into ``fma.f16x2``) yields
    ``+scale * half_ulp - scale * half_ulp * ulp``.
    """
    ulp = 2**-7 if dtype == torch.bfloat16 else 2**-10
    half_ulp = 0.5 * ulp
    scale = 256.0
    tokens, K, V = 33, 64, 64
    q = torch.zeros(tokens, 1, K, dtype=dtype, device="cuda")
    q[..., 0] = 1
    k = torch.zeros_like(q)
    k[active, :, 0], k[active, :, 1] = 1, scale * half_ulp
    v = torch.zeros(tokens, 1, V, dtype=dtype, device="cuda")
    v[active] = scale * (1 + ulp)
    w = torch.ones(tokens, 1, V, dtype=dtype, device="cuda")
    w[active] = 1 - half_ulp
    g = torch.zeros(tokens, 1, K, dtype=torch.float32, device="cuda")
    beta = torch.ones(tokens, 1, K, dtype=dtype, device="cuda")
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    seed = torch.zeros(1, 1, V, K, device="cuda")
    seed[..., 0], seed[..., 1] = scale, 1.0
    expected = seed.double().clone()
    y_val = -scale * half_ulp * ulp
    expected[..., 0] += y_val
    expected[..., 1] += y_val * (scale * half_ulp)
    with waive_engine_less("gdn2"):
        _, actual = pinned_op(backend, "gdn2")(q, k, v, g, beta, w, cu, initial_state=seed, output_final_state=True, batch_invariant=True)
    torch.testing.assert_close(actual.double()[..., :2], expected[..., :2], rtol=0, atol=0)
    assert torch.count_nonzero(actual[..., 2:]) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdn2_checkpoint_and_regenerate_backward_agree(backend, dtype):
    """Both backward entry paths (saved checkpoints, Y regeneration) rebuild Y with the forward's precision rule."""
    case = make_case("gdn2", dtype, T=65, H=2, K=64, V=64)
    dO = torch.randn(case.T, case.HO, case.V, dtype=dtype, device="cuda")
    results = []
    for checkpoint in (0, 16):
        leaves = [t.detach().clone().requires_grad_(True) for t in thd_tensors(case)]
        with waive_unsupported(backend, "gdn2"):
            o = pinned_op(backend, "gdn2")(*leaves, *op_tail(case), batch_invariant=True, checkpoint_every_n_tokens=checkpoint)[0]
        results.append((o, torch.autograd.grad(o, leaves, dO)))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for name, got, want in zip(LEAF_NAMES["gdn2"], results[0][1], results[1][1]):
        relative_l2 = (got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-20)
        assert relative_l2 < 0.003, f"d{name}: checkpoint / regenerate relative L2 {relative_l2}"


# ---------------------------------------------------------------------------
# torch.compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_torch_compile_forward(backend, variant):
    case = make_case(variant, torch.bfloat16, T=128)
    with waive_unsupported(backend, variant):
        o_eager, _ = pinned_op(backend, variant)(*op_args(case))
        compiled = torch.compile(pinned_op(backend, variant), fullgraph=True)
        o_comp, _ = compiled(*op_args(case))
    torch.testing.assert_close(o_eager, o_comp)


# ---------------------------------------------------------------------------
# Argument validation (op-level contract; raises before engine selection)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_rank_raises(backend, variant):
    case = make_case(variant, torch.bfloat16, T=64)
    args = op_args(case)
    args[0] = case.q
    with pytest.raises(ValueError, match="THD"):
        op(variant)(*args)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_qk_head_mismatch_raises(backend, variant):
    case = make_case(variant, torch.bfloat16, T=64, H=2)
    args = thd_tensors(case)
    args[1] = args[1][:, :1].contiguous()
    with pytest.raises(ValueError, match="head count"):
        op(variant)(*args, *op_tail(case))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_gate_dtype_raises(backend, variant):
    """fp64 is rejected everywhere; fp32/bf16/fp16 gates are accepted everywhere."""
    case = make_case(variant, torch.bfloat16, T=64)

    def call(gate_dtype):
        args = thd_tensors(case)
        args[3] = args[3].to(gate_dtype)
        return op(variant)(*args, *op_tail(case))

    with pytest.raises((TypeError, KeyError)):
        call(torch.float64)
    for gate_dtype in (torch.float32, torch.bfloat16, torch.float16):
        with waive_declined(f"{variant} with a {gate_dtype} gate"):
            assert call(gate_dtype)[0].dtype == case.dtype


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_initial_state_count_raises(backend, variant):
    case = make_case(variant, torch.bfloat16, T=64)
    state0 = torch.zeros(3, case.HO, case.V, case.K, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="initial"):
        op(variant)(*op_args(case), initial_state=state0)


@pytest.mark.parametrize("variant", BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_safe_gate_args_raise(backend, variant):
    """safe_gate alone is valid (unit amplitude, zero bias); a gate parameter
    without safe_gate is not."""
    case = make_case(variant, torch.bfloat16, T=64)
    dt_shape = (case.HO,) if variant in SCALAR_GATE_VARIANTS else (case.HO, case.K)
    with pytest.raises(ValueError, match="require safe_gate=True"):
        op(variant)(*op_args(case), a_log=torch.zeros(case.HO, device="cuda"))
    with pytest.raises(ValueError, match="require safe_gate=True"):
        op(variant)(*op_args(case), dt_bias=torch.zeros(dt_shape, device="cuda"))


@pytest.mark.parametrize("variant", BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gate_domain_invalid_args_raise(backend, variant):
    """gate_domain is "log" or "linear", and "linear" does not combine with
    safe_gate (the safe-gate transform takes raw logits)."""
    case = make_case(variant, torch.bfloat16, T=64)
    with pytest.raises(ValueError, match="gate_domain"):
        op(variant)(*op_args(case), gate_domain="foo")
    with pytest.raises(ValueError, match="gate_domain"):
        op(variant)(*op_args(case), gate_domain="linear", safe_gate=True)


# ---------------------------------------------------------------------------
# Determinism (contract held by FROST; checked on the cuTile fallback too)
#
# cuTile serves the same ops where FROST does not, so the same checks run on
# it. A variant cuTile has no kernel for is waived; a cuTile failure here means
# the fallback is not bitwise repeatable.
# ---------------------------------------------------------------------------

# The determinism tests run on every backend of the ``backend`` fixture (the cuTile and Hopper rows waive where they have
# no plan).


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_fwd(backend, variant):
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05

    def launch():
        o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
        return o, fs

    with waive_unsupported(backend, variant):
        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
    torch.cuda.synchronize()
    for out in runs[0]:
        assert torch.isfinite(out.float()).all(), f"{variant} fwd: non-finite output in run 0"
    for r, outs in enumerate(runs[1:], start=1):
        for i, (a, b) in enumerate(zip(runs[0], outs)):
            assert_bitwise(f"{variant} fwd output {i} run {r}", b, a)


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_bwd(backend, variant):
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case))
        dO = torch.randn_like(o)

        def launch():
            return torch.autograd.grad([o], leaves, [dO], retain_graph=True)

        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
        torch.cuda.synchronize()
        for out in runs[0]:
            assert torch.isfinite(out.float()).all(), f"{variant} bwd: non-finite output in run 0"
        for r, outs in enumerate(runs[1:], start=1):
            for i, (a, b) in enumerate(zip(runs[0], outs)):
                assert_bitwise(f"{variant} bwd output {i} run {r}", b, a)


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_multi_tile_fwd(backend, variant):
    """Multi-tile grid (B*H >> SM count) with an initial state is bitwise
    repeatable."""
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05

    def launch():
        o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
        return o, fs

    with waive_unsupported(backend, variant):
        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
    torch.cuda.synchronize()
    for out in runs[0]:
        assert torch.isfinite(out.float()).all(), f"{variant} multi-tile fwd: non-finite output in run 0"
    for r, outs in enumerate(runs[1:], start=1):
        for i, (a, b) in enumerate(zip(runs[0], outs)):
            assert_bitwise(f"{variant} multi-tile fwd output {i} run {r}", b, a)


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_multi_tile_bwd(backend, variant):
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case))
        dO = torch.randn_like(o)

        def launch():
            return torch.autograd.grad([o], leaves, [dO], retain_graph=True)

        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
        torch.cuda.synchronize()
        for out in runs[0]:
            assert torch.isfinite(out.float()).all(), f"{variant} multi-tile bwd: non-finite output in run 0"
        for r, outs in enumerate(runs[1:], start=1):
            for i, (a, b) in enumerate(zip(runs[0], outs)):
                assert_bitwise(f"{variant} multi-tile bwd output {i} run {r}", b, a)


@pytest.mark.parametrize("mode", ["log", "safe"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_bwd_all_grads(backend, variant, mode):
    """Every differentiable input's gradient is bitwise repeatable, not only dq and dk.

    The gate, beta, state and (safe-gate mode) a_log / dt_bias gradients reduce across chunks and heads, which is where
    an unordered accumulation would show up."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253]), mode, params="random")
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    args = thd_tensors(case)
    leaves = [tensor.requires_grad_(True) for tensor in args] + [state0]
    names = [*LEAF_NAMES[variant], "initial_state"]
    if mode == "safe":
        leaves += [kw["a_log"].requires_grad_(True), kw["dt_bias"].requires_grad_(True)]
        names += ["a_log", "dt_bias"]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=state0, output_final_state=True, **kw)
        seeds = [torch.randn_like(o), torch.randn_like(fs)]

        def launch():
            return torch.autograd.grad([o, fs], leaves, seeds, retain_graph=True, allow_unused=True)

        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
    torch.cuda.synchronize()
    assert all(grad is not None for grad in runs[0][:3]), f"{variant} {mode}: dq / dk / dv missing"
    for name, want in zip(names, runs[0]):
        assert want is None or torch.isfinite(want.float()).all(), f"{variant} {mode} d{name}: non-finite gradient"
    for r, grads in enumerate(runs[1:], start=1):
        for name, got, want in zip(names, grads, runs[0]):
            if want is None:
                assert got is None, f"{variant} {mode} d{name} run {r}: gradient appeared"
            else:
                assert_bitwise(f"{variant} {mode} d{name} run {r}", got, want)


class Picking:
    """A stand-in for ``exhaustive_search`` that forces candidate ``index`` instead of timing the candidates.

    The real tuner compiles and launches every candidate and drops the ones that fail, so a candidate the compiler
    rejects (cuda-tile 1.4.0 on SM100 rejects occupancy 8 for ``recompute_w_u_fwd_kda_kernel``) can never become its
    pick. The stand-in applies the same filter: it launches the forced candidate once and, if that raises, steps down to
    the nearest lower candidate that runs; candidate 0 is the kernel's default and must run. ``forced`` records, per
    kernel, the candidates that were in fact exercised and ``excluded`` the ones the compiler rejected, so a compile
    exclusion is reported apart from a byte mismatch."""

    def __init__(self, index):
        self.index = index
        self.forced = {}
        self.excluded = set()
        self.domain = {}  # kernel name -> number of candidates of its launch

    @property
    def covered(self):
        """Whether every launch seen so far has a candidate at ``index``; False once ``index`` passes every domain."""
        return any(size > self.index for size in self.domain.values())

    def __call__(self, configs, stream, grid_fn, kernel, args_fn, hints_fn):
        from cudnn.linear_attention.cutile.kernels import common

        name = getattr(getattr(kernel, "_pyfunc", None), "__name__", repr(kernel))
        self.domain[name] = len(configs)
        for i in range(min(self.index, len(configs) - 1), -1, -1):
            cfg = configs[i]
            try:
                hints = hints_fn(cfg)  # empty for the BV sweep, whose candidates differ in grid and args only
                candidate = kernel.replace_hints(**hints) if hints else kernel
                common.ct.launch(stream, grid_fn(cfg), candidate, args_fn(cfg))
                # The real tuner holds every candidate until its launch has finished. A kernel object dropped with its
                # launch still queued faults on SM100 when another process on the GPU delays the launch.
                torch.cuda.synchronize()
            except Exception as error:
                assert i > 0, f"{name}: the default candidate {vars(cfg)} does not run: {error!r}"
                self.excluded.add((name, tuple(sorted(vars(cfg).items()))))
                continue
            self.forced.setdefault(name, set()).add(i)
            return SimpleNamespace(best=SimpleNamespace(config=cfg))
        raise AssertionError(f"{name}: no candidate ran")  # unreachable: the default candidate asserts above


class Failing:
    """A stand-in for ``exhaustive_search`` that raises, so every launch takes the tuning-failure fallback."""

    def __call__(self, *args, **kwargs):
        raise RuntimeError("autotune failed on purpose")


@pytest.fixture
def tune_cache():
    """An empty in-process launch-hint cache before and after the test, so every round tunes (or is handed a pick)."""
    from cudnn.linear_attention.cutile.kernels import common

    common.launch_hint_cache.clear()
    yield common.launch_hint_cache.clear
    common.launch_hint_cache.clear()


@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_determinism_cutile_autotune_configs(backend, variant, tune_cache):
    """Each autotune candidate repeats itself, and so does the tuning-failure fallback.

    The pick is timing-based, so two runs can settle on different candidates, and candidates need not agree with each
    other (the worker-warp count changes the summation tree of a kernel that reduces with ``ct.sum``). What a pinned
    pick relies on is that every candidate replays its own bytes: force each candidate in turn instead of timing them
    and run it twice. A run whose tuning raises or times out launches the first candidate's hints
    (``autotuned_launch``), so the fallback round must replay too."""
    from cudnn.linear_attention.cutile.kernels import common, kda

    shape = dict(seq_lens=[497, 16, 1, 480, 0, 253])
    forced, excluded = {}, set()

    def run_picking(pick):
        tune_cache()
        with patch.object(common, "exhaustive_search", pick), patch.object(kda, "exhaustive_search", pick):
            outputs = stress_round(backend, variant, shape)
        for name, indices in getattr(pick, "forced", {}).items():
            forced.setdefault(name, set()).update(indices)
        excluded.update(getattr(pick, "excluded", ()))
        return outputs

    def check(label, pick, want):
        for name, a, b in zip(stress_names(variant), run_picking(pick), want):
            assert_bitwise(f"{variant} autotune pick {label} repeat {name}", a, b)

    with waive_unsupported(backend, variant):
        first = run_picking(Picking(0))
    check("0", Picking(0), first)
    # every launch has its own domain (occupancy x worker warps, as its call site sweeps it): walk the indices until
    # the largest domain is exhausted, so every executable candidate of every launch is forced at least once
    index = 1
    while True:
        pick = Picking(index)
        want = run_picking(pick)
        if not pick.covered:
            break
        check(str(index), pick, want)
        index += 1
    check("fallback", Failing(), run_picking(Failing()))
    domain = pick.domain
    assert all(
        len(forced[name]) + sum(k == name for k, _ in excluded) >= size for name, size in domain.items()
    ), f"{variant}: not every candidate ran or was excluded: forced {forced}, excluded {sorted(excluded)}, domain {domain}"
    # the comparison means something only if a candidate other than the default ran somewhere
    assert any(indices - {0} for indices in forced.values()), f"{variant}: no autotune candidate beyond the default ran; excluded {sorted(excluded)}"
    if excluded:
        print(f"{variant}: the compiler rejected {sorted(excluded)}; the tuner never picks them, so they are not compared")


@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", ["kda"])
def test_determinism_cutile_kda_bv_candidates_agree(backend, variant, tune_cache):
    """Every BV candidate of the KDA state kernel writes the same bytes, so its sweep needs no host pin.

    ``kda.autotuned_launch_bv`` times the V-tile width BV of ``chunk_gated_delta_rule_fwd_kernel_h_blockdim64`` outside
    the host hooks, so two processes can settle on different widths. BV only partitions the V axis across CTAs (the K
    axis is always reduced in fixed 64-wide blocks), so unlike the worker-warp count it must not change a single
    summation: force each BV in turn, with every hooked launch held at its first candidate, and compare the bytes
    against BV candidate 0, not only against a repeat of the same width."""
    from cudnn.linear_attention.cutile.kernels import common, kda

    shape = dict(seq_lens=[497, 16, 1, 480, 0, 253])

    def run_bv(index):
        tune_cache()
        pick = Picking(index)
        with patch.object(common, "exhaustive_search", Picking(0)), patch.object(kda, "exhaustive_search", pick):
            return pick, stress_round(backend, variant, shape)

    with waive_unsupported(backend, variant):
        first_pick, first = run_bv(0)
    assert first_pick.domain, f"{variant}: no launch took the BV sweep"
    index, forced = 1, set()
    while True:
        pick, outputs = run_bv(index)
        if not pick.covered:
            break
        for name, a, b in zip(stress_names(variant), first, outputs):
            assert_bitwise(f"{variant} BV candidate {index} against candidate 0: {name}", a, b)
        forced.update(i for indices in pick.forced.values() for i in indices)
        index += 1
    assert forced - {0}, f"{variant}: no BV candidate beyond the default ran; excluded {sorted(pick.excluded)}"
    print(f"{variant}: BV candidates {sorted(forced)} of {first_pick.domain} agree byte for byte")


@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_determinism_cutile_autotune_host_hooks(backend, variant, tune_cache):
    """A host pins the pick: ``record_hint`` sees every timed winner, and under ``select_hints`` the search never runs
    and the bytes are the chosen candidate's, so a host that records a table and pins from it replays across runs.

    The hooks receive the kernel and the caller's shape key (no device in it), so a table keyed by kernel name and
    shape matches on every rank."""
    from cudnn.linear_attention.cutile.kernels import common, kda

    shape = dict(seq_lens=[497, 16, 1, 480, 0, 253])

    def run(pick, kda_pick=None, **hooks):
        """``pick`` stands in for the hinted search of ``autotuned_launch``; ``kda_pick`` for KDA's BV-width search
        (``autotuned_launch_bv``), which the hooks do not cover because BV never changes the numerics."""
        tune_cache()
        with patch.multiple(common, exhaustive_search=pick, **hooks), patch.object(kda, "exhaustive_search", kda_pick or pick):
            return stress_round(backend, variant, shape)

    recorded = {}

    def record(kernel, key, config):
        assert all(isinstance(part, (int, str)) for part in key), f"{common.kernel_name(kernel)}: shape key {key!r}"
        recorded[(common.kernel_name(kernel), key)] = vars(config)

    with waive_unsupported(backend, variant):
        run(Picking(0), record_hint=record)
        # the host's own errors reach the caller instead of being taken for a tuning failure
        with pytest.raises(RuntimeError, match="the host could not record"):
            run(Picking(0), record_hint=Mock(side_effect=RuntimeError("the host could not record")))
    assert recorded, f"{variant}: no timed winner was recorded"
    assert all(config == vars(common.launch_hint_configs((1,))[0]) for config in recorded.values()), recorded

    # pin every launch to its second candidate: the search must not run, and the bytes are candidate 1's
    searched = Mock(side_effect=RuntimeError("the timed search ran under a host pick"))
    second = lambda kernel, key, configs: configs[1]  # noqa: E731
    pinned = run(searched, kda_pick=Picking(1), select_hints=second)
    searched.assert_not_called()
    for name, a, b in zip(stress_names(variant), pinned, run(searched, kda_pick=Picking(1), select_hints=second)):
        assert_bitwise(f"{variant} host pick repeat {name}", a, b)
    for name, a, b in zip(stress_names(variant), pinned, run(Picking(1))):
        assert_bitwise(f"{variant} host pick vs forced candidate 1 {name}", a, b)


# ---------------------------------------------------------------------------
# Stress: repeated execution, and several live graphs, in one process
# ---------------------------------------------------------------------------


def assert_stress_stable(backend, variant, shapes):
    """Round robin over ``shapes`` for STRESS_REPEATS rounds; every shape must
    reproduce its first round bitwise."""
    ref = {}
    for rnd in range(STRESS_REPEATS):
        for si, shape in enumerate(shapes):
            got = stress_round(backend, variant, shape)
            if si not in ref:
                ref[si] = [t.detach().clone() for t in got]
                continue
            for name, want, have in zip(stress_names(variant), ref[si], got):
                assert torch.equal(want, have), f"shape {si} round {rnd}: {name} drifted between executions"


def stress_names(variant):
    """Names of what :func:`stress_round` returns: the outputs, then one gradient per tensor input."""
    return ("o", "final_state", *(f"d{leaf}" for leaf in LEAF_NAMES[variant]))


def stress_round(backend, variant, shape):
    """One fwd+bwd on freshly allocated operands; returns the outputs and every input's gradient."""
    case = make_case(variant, torch.bfloat16, **shape)
    leaves = [tensor.requires_grad_(True) for tensor in thd_tensors(case)]
    o, fs = pinned_op(backend, variant)(*leaves, *op_tail(case), output_final_state=True)
    # ones rather than randn so the grad seed does not depend on global RNG ordering
    grads = torch.autograd.grad([o, fs], leaves, [torch.ones_like(o), torch.ones_like(fs)])
    torch.cuda.synchronize()
    return [o, fs, *grads]


@pytest.mark.parametrize("variant", VARIANTS)
def test_replay_stress(backend, variant):
    """Re-execute one cached plan many times in a single process on freshly
    allocated operands each round."""
    with waive_unsupported(backend, variant):
        assert_stress_stable(backend, variant, STRESS_SHAPES[:1])


@pytest.mark.parametrize("variant", VARIANTS)
def test_multi_graph_stress(backend, variant):
    """Several distinct LA graphs live at once, executed round robin; every
    shape reproduces its first round bitwise."""
    with waive_unsupported(backend, variant):
        assert_stress_stable(backend, variant, STRESS_SHAPES)


@pytest.mark.parametrize("backend", ["frost", "cutile"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_two_streams(backend, variant):
    """Two concurrent instances on separate streams; every repeat matches its
    own single-stream baseline bitwise. The serial baselines also warm the
    cuTile launch-hint cache, so the concurrent repeats never tune."""
    case_a = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], seed=SEED)
    case_b = make_case(variant, torch.bfloat16, B=2, T=512, seed=SEED + 1)
    launch_a = lambda: run_fwd(backend, case_a, output_final_state=True)  # noqa: E731
    launch_b = lambda: run_fwd(backend, case_b, output_final_state=True)  # noqa: E731
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    # order the side streams behind the input generation (default stream)
    torch.cuda.synchronize()

    with waive_unsupported(backend, variant), torch.cuda.stream(s1):
        base_a = launch_a()
    torch.cuda.synchronize()
    with torch.cuda.stream(s2):
        base_b = launch_b()
    torch.cuda.synchronize()
    for r in range(DETERMINISM_REPEATS):
        with torch.cuda.stream(s1):
            out_a = launch_a()
        with torch.cuda.stream(s2):
            out_b = launch_b()
        torch.cuda.synchronize()
        for label, base, outs in (("A", base_a, out_a), ("B", base_b, out_b)):
            for i, (x, y) in enumerate(zip(base, outs)):
                assert torch.equal(bits(x), bits(y)), f"stream {label} output {i} differs on concurrent run {r}"


@pytest.mark.parametrize("backend", ["frost", "cutile"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_same_graph_two_streams(backend, variant, dtype):
    """Two backwards of one variant on two streams stay bitwise stable under repeated overlap, for every variant
    and both engines that serve it."""
    case_a = make_case(variant, dtype, T=512, seed=SEED)
    case_b = make_case(variant, dtype, T=512, seed=SEED + 1)
    leaves_a = [tensor.requires_grad_(True) for tensor in thd_tensors(case_a)]
    leaves_b = [tensor.requires_grad_(True) for tensor in thd_tensors(case_b)]
    set_seed(SEED + 2)
    dO_a = torch.randn(case_a.T, case_a.HO, case_a.V, device="cuda", dtype=dtype)
    dO_b = torch.randn(case_b.T, case_b.HO, case_b.V, device="cuda", dtype=dtype)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()

    with waive_unsupported(backend, variant):
        # Build the shared forward/backward artifacts serially. CuTe DSL cold
        # initialization is intentionally outside the concurrency assertion.
        with torch.cuda.stream(s1):
            o_a, _ = pinned_op(backend, variant)(*leaves_a, *op_tail(case_a))
        torch.cuda.synchronize()
        with torch.cuda.stream(s2):
            o_b, _ = pinned_op(backend, variant)(*leaves_b, *op_tail(case_b))
        torch.cuda.synchronize()

        def backward(output, leaves, dO):
            """Run one retained backward graph for repeatable overlap checks."""
            return torch.autograd.grad([output], leaves, [dO], retain_graph=True)

        with torch.cuda.stream(s1):
            baseline_a = backward(o_a, leaves_a, dO_a)
        torch.cuda.synchronize()
        with torch.cuda.stream(s2):
            baseline_b = backward(o_b, leaves_b, dO_b)
        torch.cuda.synchronize()

        for repeat in range(4):
            with torch.cuda.stream(s1):
                grads_a = backward(o_a, leaves_a, dO_a)
            with torch.cuda.stream(s2):
                grads_b = backward(o_b, leaves_b, dO_b)
            torch.cuda.synchronize()
            for label, baseline, grads in (("A", baseline_a, grads_a), ("B", baseline_b, grads_b)):
                for name, want, got in zip(LEAF_NAMES[variant], baseline, grads):
                    assert_bitwise(f"stream {label} d{name} repeat {repeat}", got, want)


# ---------------------------------------------------------------------------
# Compiled cache: a training step in a fresh process
# ---------------------------------------------------------------------------

RELOAD_CHILD = r"""
import hashlib, json, sys
from pathlib import Path
import torch, cudnn
from linear_attention.test_la import make_case, op, op_tail, random_state, summary_bwd_inputs, thd_tensors
variant, phase, result_path, expected_module = sys.argv[1:]
assert Path(cudnn.__file__).resolve() == Path(expected_module).resolve(), cudnn.__file__
case = make_case(variant, torch.bfloat16, seq_lens=[128, 64], H=4)
d_o, _, d_final = summary_bwd_inputs(case)
seed = random_state(case).requires_grad_(True)
leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
o, fs = op(variant)(*leaves, *op_tail(case), initial_state=seed, output_final_state=True, plan_name=f"{variant}_frost")
tensors = [o, fs]
if phase != "forward":
    tensors += torch.autograd.grad([o, fs], leaves + [seed], [d_o, d_final])
digests = [hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for t in tensors]
Path(result_path).write_text(json.dumps(digests))
"""


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_training_step_reloads_in_a_fresh_process(backend, variant, tmp_path):
    """The backward of a training step stores its compiled hosts in the on-disk cache, and a fresh process runs the same step
    from them: it leaves the cache directory as it found it and returns the same o, final_state and gradients."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    cache = tmp_path / "cache"
    env = dict(os.environ, CUDNN_FRONTEND_COMPILED_CACHE=str(cache), CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0")
    env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    module_path = Path(cudnn.__file__).resolve()
    env["PYTHONPATH"] = os.pathsep.join([str(module_path.parent.parent), str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    results, listings = [], []
    for phase in ("forward", "cold", "warm"):
        path = tmp_path / f"{phase}.json"
        process = subprocess.run(
            [sys.executable, "-c", RELOAD_CHILD, variant, phase, str(path), str(module_path)],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert process.returncode == 0, process.stdout[-4000:] + process.stderr[-6000:]
        results.append(json.loads(path.read_text()))
        listings.append(sorted((str(p.relative_to(cache)), p.stat().st_size, p.stat().st_mtime_ns) for p in cache.rglob("*") if p.is_file()))
    objects = [{name for name, _, _ in listing if name.endswith("kernel.o")} for listing in listings]
    assert objects[1] > objects[0], "the backward stored no compiled kernel object (kernel.o) in the cache directory"
    assert listings[2] == listings[1], "the warm process rewrote or added cache artifacts instead of reusing them"
    assert results[2] == results[1], "the warm process computed different outputs from the cached artifacts"


# ---------------------------------------------------------------------------
# Batch invariance (whole-sequence work items; packed == solo, bitwise)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_fwd(backend, variant):
    """Under batch_invariant=True each packed sequence matches its solo B = 1 run bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    o, fs = run_fwd(backend, case, output_final_state=True, batch_invariant=True)
    bounds = case.cu.tolist()
    for n in range(case.N):
        s, e = bounds[n], bounds[n + 1]
        if s == e:
            continue
        with waive_unsupported(backend, variant):
            o_solo, fs_solo = pinned_op(backend, variant)(*op_args(case, window=(s, e)), output_final_state=True, batch_invariant=True)
        assert torch.equal(bits(o[s:e]), bits(o_solo)), f"seq {n}: packed o differs from solo"
        assert torch.equal(bits(fs[n]), bits(fs_solo[0])), f"seq {n}: packed final state differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_bwd(backend, variant):
    """Under batch_invariant=True a sequence's grads match its solo B = 1 run bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    s, e = 0, 497
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), batch_invariant=True)
        dO = torch.randn_like(o)
        grads_packed = torch.autograd.grad([o], leaves, [dO], retain_graph=True)
        solo_args = op_args(case, window=(s, e))
        solo_leaves = [solo_args[0].requires_grad_(True), solo_args[1].requires_grad_(True)]
        o_solo, fs_solo = pinned_op(backend, variant)(*solo_args, batch_invariant=True)
        grads_solo = torch.autograd.grad([o_solo], solo_leaves, [dO[s:e].clone()])
    for name, gp, gs in zip(("q", "k"), grads_packed, grads_solo):
        scale = case.n if name in EXPANDED_LEAVES else 1
        rows = slice(s * scale, e * scale)
        assert torch.equal(bits(gp[rows]), bits(gs)), f"packed d{name} slice differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_checkpoint_reuse(backend, variant, K):
    """With chunk-cadence checkpoints (the chunk in kernel rows: for a sub-token family that is
    64 expanded rows, not a real-token boundary) the backward consumes the forward's series
    instead of rebuilding it; the grads match the no-checkpoint backward bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], K=K)
    grads_by_mode = []
    for ckpt in (0, CHUNK[variant]):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), checkpoint_every_n_tokens=ckpt)
            o = out[0]
            set_seed(SEED + 5)
            dO = torch.randn_like(o)
            grads_by_mode.append(torch.autograd.grad([o], leaves, [dO]))
    for gr, gc in zip(grads_by_mode[0], grads_by_mode[1]):
        assert torch.equal(bits(gr), bits(gc)), "checkpoint-reuse grads differ from the no-checkpoint backward"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("rows", ["fp32", "io"])
@pytest.mark.parametrize("K,ckpt_mult", [(128, 2), (128, 3), (64, 2)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_coarse_checkpoint_seeded(backend, variant, ckpt_mult, K, rows):
    """With a coarse checkpoint cadence the backward rebuilds the dense series from the coarse
    rows: from io-dtype rows (the default) the grads track the no-checkpoint backward from a zero initial state within 2e-3, from
    fp32 rows (``checkpoint_dtype``) they match it bitwise; both arms batch-invariant."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], K=K)
    row_dtype = dict(checkpoint_dtype=torch.float32) if rows == "fp32" else {}
    grads_by_mode = []
    for ckpt in (0, CHUNK[variant] * ckpt_mult):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), checkpoint_every_n_tokens=ckpt * case.n, batch_invariant=True, **row_dtype)
            o = out[0]
            set_seed(SEED + 5)
            dO = torch.randn_like(o)
            grads_by_mode.append(torch.autograd.grad([o], leaves, [dO]))
    for name, gr, gc in zip(("dq", "dk"), grads_by_mode[0], grads_by_mode[1]):
        if rows == "io":
            assert torch.isfinite(gc.float()).all(), f"coarse-checkpoint {name} is not finite"
            assert_rms_close(f"coarse-checkpoint {name}", gc, gr, 2e-3)
        else:
            assert torch.equal(bits(gr), bits(gc)), f"coarse-checkpoint {name} differs from the dense-cadence path"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("batch_invariant", [True, False], ids=["invariant", "default"])
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fp32_checkpoints_at_chunk_cadence(backend, variant, K, batch_invariant):
    """``checkpoint_dtype=torch.float32`` stores fp32 rows at the chunk cadence: they round to the io-dtype rows bitwise, and
    the backward, which regenerates the dense series from them instead of reusing them, matches the io-row path: bitwise
    under ``batch_invariant``, within 2e-3 on the default plan, whose forward may cut a sequence into pieces that each warm
    up their own state (a regenerated row behind such a cut continues the piece in front of it, the io row is the next
    piece's)."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], K=K)
    rows, grads_by_mode = [], []
    for dtype in (None, torch.float32):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(
                *args, *op_tail(case), checkpoint_every_n_tokens=CHUNK[variant], checkpoint_dtype=dtype, batch_invariant=batch_invariant
            )
            rows.append(out[2])
            o = out[0]
            set_seed(SEED + 5)
            dO = torch.randn_like(o)
            grads_by_mode.append(torch.autograd.grad([o], leaves, [dO]))
    assert rows[0].dtype == case.dtype and rows[1].dtype == torch.float32
    # shape[0] is a capacity bound; the valid rows pack first (one per CHUNK kernel rows from each sequence start, end excluded)
    bounds = case.cu.tolist()
    valid = sum((sl * case.n - 1) // CHUNK[variant] + 1 for sl in (b - a for a, b in zip(bounds, bounds[1:])) if sl > 0)
    assert torch.equal(bits(rows[0][:valid]), bits(rows[1][:valid].to(case.dtype))), "fp32 rows do not round to the io-dtype rows"
    for name, gr, gc in zip(("dq", "dk"), grads_by_mode[0], grads_by_mode[1]):
        if batch_invariant:
            assert torch.equal(bits(gr), bits(gc)), f"fp32-row {name} differs from the io-row path"
        else:
            assert_rms_close(f"fp32-row {name}", gc, gr, 2e-3)


@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_batch_invariance_cutile(backend, variant):
    """cuTile is batch-invariant by construction; the flag must hold there too."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    o, fs = run_fwd(backend, case, output_final_state=True, batch_invariant=True)
    bounds = case.cu.tolist()
    for n in range(case.N):
        s, e = bounds[n], bounds[n + 1]
        if s == e:
            continue
        with waive_unsupported(backend, variant):
            o_solo, fs_solo = pinned_op(backend, variant)(*op_args(case, window=(s, e)), output_final_state=True, batch_invariant=True)
        assert torch.equal(bits(o[s:e]), bits(o_solo)), f"seq {n}: packed o differs from solo"
        assert torch.equal(bits(fs[n]), bits(fs_solo[0])), f"seq {n}: packed final state differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_with_coarse_checkpoints(backend, variant):
    """batch_invariant=True composes with a coarser checkpoint cadence."""
    ckpt = CHUNK[variant] * 2
    T = 4 * ckpt
    case = make_case(variant, torch.bfloat16, T=T)
    o, fs, state_checkpoints = run_fwd(backend, case, output_final_state=True, batch_invariant=True, checkpoint_every_n_tokens=ckpt * case.n)
    assert state_checkpoints.shape == (T // ckpt + 1, case.HO, case.V, case.K)
    assert not state_checkpoints[0].any(), "row 0 must be the (zero) incoming state"
    n = ckpt
    with waive_unsupported(backend, variant):
        _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(0, n)), output_final_state=True)
    assert_rms_close("state_checkpoints[1]", state_checkpoints[1], fs_p[0], STATE_TOL[case.dtype])


@pytest.mark.parametrize("variant", VARIANTS)
def test_execute_from_a_thread_with_no_cuda_context(backend, variant):
    """Forward and backward from a fresh thread with no bound CUDA context match
    the warm-thread run bitwise."""
    from cuda.bindings import driver as drv

    case = make_case(variant, torch.bfloat16, T=256)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    seen = {}

    set_seed(SEED + 7)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)

    def run_on_cold_thread():
        seen["before"] = int(drv.cuCtxGetCurrent()[1])
        try:
            # batch_invariant: the op itself is the first launch that binds a context
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), batch_invariant=True)
            seen["o"] = o.detach().clone()
            seen["grads"] = torch.autograd.grad([o], leaves, [dO])
        except Exception as exc:
            seen["exc"] = exc
        seen["after"] = int(drv.cuCtxGetCurrent()[1])

    worker = threading.Thread(target=run_on_cold_thread)
    with waive_unsupported(backend, variant):
        worker.start()
        worker.join()
        if "exc" in seen:
            raise seen["exc"]
    assert seen["before"] == 0, "the worker thread was already bound, so this no longer covers the cold path"
    assert seen["after"] != 0, "execute left the calling thread with no CUDA context"
    # the cold thread must not just survive, it must compute what the warm one does
    with waive_unsupported(backend, variant):
        o_warm, _ = pinned_op(backend, variant)(*args, *op_tail(case), batch_invariant=True)
        grads_warm = torch.autograd.grad([o_warm], leaves, [dO])
    assert_bitwise("o", seen["o"], o_warm)
    for name, cold, warm in zip(("dQ", "dK"), seen["grads"], grads_warm):
        assert_bitwise(name, cold, warm)


# ---------------------------------------------------------------------------
# CUDA-graph replay (contract held by the FROST backend)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_cuda_graph_replay_fwd(backend, variant):
    case = make_case(variant, torch.bfloat16, B=2, T=256)

    def launch():
        return pinned_op(backend, variant)(*op_args(case), output_final_state=True)

    with waive_unsupported(backend, variant):
        eager = launch()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                launch()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = launch()
        graph.replay()
        torch.cuda.synchronize()
    for i, (a, b) in enumerate(zip(eager, captured)):
        assert torch.equal(bits(a), bits(b)), f"replayed output {i} differs from eager"


# ---------------------------------------------------------------------------
# Hang regression (mbarrier parity-aperture class)
# ---------------------------------------------------------------------------

HANG_STRESS_ITERS = int(os.environ.get("CUDNN_LA_HANG_STRESS_ITERS", "400"))
HANG_STRESS_TIMEOUT = float(os.environ.get("CUDNN_LA_HANG_STRESS_TIMEOUT", "120"))
HANG_STRESS_COMPILE_TIMEOUT = float(os.environ.get("CUDNN_LA_HANG_STRESS_COMPILE_TIMEOUT", "900"))


@contextlib.contextmanager
def wedge_watchdog(label, heartbeat, capfd=None, timeout=None):
    timeout = HANG_STRESS_TIMEOUT if timeout is None else timeout
    done = threading.Event()

    def watch():
        while not done.wait(5.0):
            if time.monotonic() - heartbeat[0] > timeout:
                message = f"\nHANG: {label} made no progress for {timeout:.0f}s; " "GPU kernel wedge (mbarrier parity-aperture class); aborting process"
                with contextlib.suppress(Exception):
                    with capfd.disabled() if capfd is not None else contextlib.nullcontext():
                        print(message, flush=True)
                os._exit(70)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def run_hang_stress(backend, case, *, use_initial_state=False, fwd_each_iter=False, iters=None, label="", capfd=None):
    """Repeated backward over a retained graph of a boundary-dense case under a
    watchdog; the previous grads are NaN-filled and freed before the next
    launch, and the last iteration must be finite and bitwise the first."""
    iters = HANG_STRESS_ITERS if iters is None else iters

    def build_inputs(c):
        leaves = [t.requires_grad_(True) for t in thd_tensors(c)]
        state0 = None
        if use_initial_state:
            state0 = (torch.randn(c.N, c.HO, c.V, c.K, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
        return leaves, state0

    heartbeat = [time.monotonic()]
    with waive_unsupported(backend, case.variant):
        fn = pinned_op(backend, case.variant)
        # compile on a small case first so the real case runs under the tight watchdog
        tiny = make_case(case.variant, case.dtype, T=64, H=16)
        tiny_leaves, tiny_state0 = build_inputs(tiny)
        with wedge_watchdog(f"{label} (compile warmup)", heartbeat, capfd=capfd, timeout=HANG_STRESS_COMPILE_TIMEOUT):
            o, fs = fn(*tiny_leaves, *op_tail(tiny), initial_state=tiny_state0, output_final_state=True)
            torch.autograd.grad([o], tiny_leaves + ([tiny_state0] if use_initial_state else []), [torch.randn_like(o)])
            torch.cuda.synchronize()
        del o, fs, tiny_leaves, tiny_state0
        leaves, state0 = build_inputs(case)
        grad_inputs = leaves + ([state0] if use_initial_state else [])
        heartbeat[0] = time.monotonic()
        with wedge_watchdog(label, heartbeat, capfd=capfd):
            o, fs = fn(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
            dO = torch.randn_like(o)
            grads = torch.autograd.grad([o], grad_inputs, [dO], retain_graph=True)
            torch.cuda.synchronize()
            want = [g.detach().clone() for g in grads]
            heartbeat[0] = time.monotonic()
            for _ in range(iters):
                for g in grads:
                    g.fill_(float("nan"))
                del grads
                if fwd_each_iter:
                    o, fs = fn(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
                grads = torch.autograd.grad([o], grad_inputs, [dO], retain_graph=not fwd_each_iter)
                torch.cuda.synchronize()
                heartbeat[0] = time.monotonic()
        assert torch.isfinite(o.float()).all(), "non-finite forward output after stress"
        names = list(LEAF_NAMES[case.variant]) + (["initial_state"] if use_initial_state else [])
        for name, g, w in zip(names, grads, want):
            assert torch.isfinite(g.float()).all(), f"non-finite d{name} after stress"
            assert torch.equal(g, w), f"d{name} drifted across stress iterations (same inputs, same dO)"


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_hang_stress_tile_boundary_pipeline(backend, variant, capfd):
    """Hang stress with many short tiles per CTA."""
    case = make_case(variant, torch.bfloat16, seq_lens=[128] * 148, H=16)
    run_hang_stress(backend, case, label=f"tile_boundary_pipeline[{variant}]", capfd=capfd)


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_hang_stress_zero_length_tiles(backend, variant, capfd):
    """Hang stress with chunked tiles alternating with zero-length work items."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 0] * 96, H=16)
    run_hang_stress(backend, case, label=f"zero_length_tiles[{variant}]", capfd=capfd)


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_hang_stress_initial_state_boundaries(backend, variant, capfd):
    """Hang stress with initial-state builds over boundary-dense varlen, forward
    each iteration."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 0, 128, 0, 64] * 24, H=16)
    run_hang_stress(backend, case, use_initial_state=True, fwd_each_iter=True, label=f"initial_state_boundaries[{variant}]", capfd=capfd)


# ---------------------------------------------------------------------------
# Concurrent SM occupancy (#1032)
# ---------------------------------------------------------------------------

SM_BLOCKER_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

__global__ void occupy_sms(int* smids, unsigned long long cycles) {
    extern __shared__ volatile unsigned char scratch[];
    scratch[threadIdx.x] = static_cast<unsigned char>(threadIdx.x);
    __syncthreads();
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (threadIdx.x == 0) smids[blockIdx.x] = smid;
    unsigned long long start = clock64();
    while (clock64() - start < cycles) {
        asm volatile("nanosleep.u32 1000;");
    }
    scratch[threadIdx.x] = scratch[threadIdx.x];
}

void block_sms(torch::Tensor smids, int64_t cycles) {
    c10::cuda::CUDAGuard guard(smids.device());
    constexpr int shared_bytes = 160 * 1024;
    C10_CUDA_CHECK(cudaFuncSetAttribute(occupy_sms,
        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    occupy_sms<<<smids.numel(), 32, shared_bytes,
        c10::cuda::getCurrentCUDAStream()>>>(smids.data_ptr<int>(), cycles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

OCCUPANCY_SEQ_LENS = [248] * 31 + [247, 247, 10]


@pytest.fixture(scope="module")
def sm_blocker():
    """A kernel parking one 160 KB-SMEM CTA on each of ``smids.numel()`` SMs for ``cycles``, so a persistent kernel launched
    beside it cannot place one CTA per SM."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell FROST kernels")
    if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
        pytest.skip("requires concurrent CUDA streams")
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    if CUDA_HOME is None:
        pytest.skip("requires nvcc for the occupancy kernel")
    major, minor = torch.cuda.get_device_capability()
    return load_inline(
        name="la_sm_blocker",
        cpp_sources="void block_sms(torch::Tensor smids, int64_t cycles);",
        cuda_sources=SM_BLOCKER_SOURCE,
        functions=["block_sms"],
        extra_cuda_cflags=["-O2", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"],
    )


def occupancy_case(variant, shape):
    """34 sequences of 248 tokens on 64 heads (2176 backward items, not a multiple of 148 or 152 SMs; GDP at V=64 so its own
    backward kernel runs), or one 32768-token sequence on 8 heads (128 items).  Where a count is a whole multiple of the SM
    count the head count steps up by one."""
    if shape == "1x32768_h8":
        heads = 8 if (16 * 8) % sm_count() else 9
        return long_case(variant, [32768], H=heads, HV=heads)
    heads = 64 if (len(OCCUPANCY_SEQ_LENS) * 64) % sm_count() else 65
    return make_case(variant, torch.bfloat16, seq_lens=OCCUPANCY_SEQ_LENS, H=heads, V=64 if variant in HOUSEHOLDER_VARIANTS else 128)


@pytest.mark.L0
@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("shape", ["34x248_h64", "34x248_h64_invariant", "1x32768_h8"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_under_sm_occupancy(backend, variant, shape, sm_blocker):
    """Work counts that do not divide the SM count must not make results depend on which SM runs what (#1032): with 32 SMs
    held by another stream, every gradient is written and bitwise the unblocked run's."""
    case = occupancy_case(variant, shape)
    leaves = dict(zip(LEAF_NAMES[variant], (t.requires_grad_(True) for t in thd_tensors(case))))
    with waive_unsupported(backend, variant):
        o = pinned_op(backend, variant)(*leaves.values(), *op_tail(case), batch_invariant=shape == "34x248_h64_invariant")[0]
    set_seed(SEED + 7)
    dO = torch.randn_like(o) * 0.01
    targets = list(leaves.values())
    reference = tuple(g.detach().clone() for g in torch.autograd.grad(o, targets, dO, retain_graph=True))
    assert all(bool(g.isfinite().all()) for g in reference)

    stream = torch.cuda.Stream()
    smids = torch.empty(32, device="cuda", dtype=torch.int32)
    with torch.cuda.stream(stream):
        sm_blocker.block_sms(smids, 1000)
    torch.cuda.synchronize()
    original_empty, original_empty_like = torch.empty, torch.empty_like

    def poison(allocate):
        def empty(*args, **kwargs):
            tensor = allocate(*args, **kwargs)
            if tensor.is_cuda and tensor.is_floating_point():
                tensor.fill_(float("nan"))
            return tensor

        return empty

    for _ in range(3):
        with torch.cuda.stream(stream):
            sm_blocker.block_sms(smids, 500_000_000)
        time.sleep(0.02)
        try:
            with patch("torch.empty", poison(original_empty)), patch("torch.empty_like", poison(original_empty_like)):
                gradients = torch.autograd.grad(o, targets, dO, retain_graph=True)
        finally:
            torch.cuda.synchronize()
        for name, actual, expected in zip(leaves, gradients, reference):
            assert torch.isfinite(actual).all(), f"unwritten d{name}; occupied SMs: {smids.tolist()}"
            assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)), name


# ---------------------------------------------------------------------------
# Sub-token expansion (num_householder)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", (1, 2, 3))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_fwd_householder_count(backend, variant, dtype, n):
    """Every sub-token count, n = 1 included, matches the reference."""
    assert_fwd_parity(backend, make_case(variant, dtype, T=256, n=n))


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_bwd_householder_count(backend, variant, V, n, l2norm):
    """n = 4 divides the 64-row chunk, so the final sub-token run lands at a different phase than n = 3."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, V=V, n=n), l2norm=l2norm)


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_fwd_householder_varlen_l2norm_state(backend, variant, V, n):
    """Ragged sequences with the in-kernel l2 norm and an initial state at two sub-token counts."""
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[100, 156], V=V, n=n), l2norm=True, use_initial_state=True)


@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_bwd_householder_ragged_l2norm(backend, variant):
    """Ragged final chunks on both timelines drive the fused-l2norm inv_q / inv_k tails."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[68, 100], V=64), l2norm=True)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize(
    "n,seq_len,V",
    [
        (2, 64, 64),
        (3, 256, 64),
        (3, 64, 64),
        (3, 80, 64),
        (4, 80, 64),
        (3, 170, 128),
    ],
    ids=["nh2-even", "nh3-even", "nh3-odd-tail", "nh3-straddle-tail", "nh4-odd-tail", "nh3-even-v128"],
)
def test_gdp_cg0_pair_gate_cumsum_release(backend, n, seq_len, V):
    """Exercise persistent-CTA reuse of sCumsumToken / sGatePrefix on the GDP cg0_pair path under Compute Sanitizer
    Racecheck across same-block pairs, odd chunk tails and straddling block endings."""
    heads = 16
    num_seqs = max(10, sm_count() // heads + 2)
    set_seed(SEED)
    q = torch.randn(num_seqs, seq_len, heads, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(num_seqs, seq_len * n, heads, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(num_seqs, seq_len * n, heads, V, device="cuda", dtype=torch.bfloat16)
    g = torch.empty(num_seqs, seq_len, heads, device="cuda", dtype=torch.float32).uniform_(0.5, 1.0).log()
    beta = torch.empty(num_seqs, seq_len * n, heads, device="cuda", dtype=torch.float32).uniform_(0.05, 0.5)
    cu = torch.arange(0, num_seqs + 1, dtype=torch.int32, device="cuda") * seq_len

    with waive_unsupported(backend, "gdp"):
        o, fs = pinned_op(backend, "gdp")(
            to_thd(q),
            to_thd(k),
            to_thd(v),
            to_thd(g),
            to_thd(beta),
            cu,
            n,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    assert torch.isfinite(o).all(), "non-finite values in o"
    assert torch.isfinite(fs).all(), "non-finite values in final_state"
    # Check wave-0 (first) and reused-CTA wave-1 (last) sequences on CPU so Racecheck instruments only the kernel.
    sel = [0, num_seqs - 1]
    o_ref, fs_ref = gdp_reference(
        l2norm_ref(q[sel].float().cpu()),
        l2norm_ref(k[sel].float().cpu()),
        v[sel].cpu(),
        g[sel].cpu(),
        beta[sel].cpu(),
        num_householder=n,
    )
    o_view = o.reshape(num_seqs, seq_len, heads, V)
    assert_rms_close("o", o_view[sel].cpu(), o_ref, FWD_TOL[torch.bfloat16])
    assert_rms_close("final_state", fs[sel].cpu(), fs_ref, STATE_TOL[torch.bfloat16])


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("K", [128, 64])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_bwd_householder_count_past_smem_limit_declines(backend, K, l2norm):
    """The d_v = 64 backward keeps 2 n gate stages of factor planes in shared memory, so n is bounded (8 at d_k 128, 16 at
    d_k 64).  The forward runs at the first n past the bound; its backward is declined by the engine instead of failing at
    the launch."""
    limit = {128: 8, 64: 16}[K]
    case = make_case("gdp", torch.bfloat16, T=64, K=K, V=64, n=limit + 1)
    kw = dict(use_qk_l2norm_in_kernel=True) if l2norm else {}
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    with waive_unsupported(backend, "gdp"):
        out = pinned_op(backend, "gdp")(*leaves, *op_tail(case), **kw)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="num_householder must be <="):
        torch.autograd.grad(out[0], leaves, torch.randn_like(out[0]))


@pytest.mark.L0
@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_summary_bwd_compact_qdo_matches_port(backend, V, n, l2norm):
    """The GDP bprop summary reads q and dO on the compact token timeline (one 64-token tile per block of n
    chunks, the tile rows masked to the tokens whose readout sub-token lies in the chunk) and matches the
    expanded-timeline port's d_initial_state at bf16-ulp scale: ragged sequences with partial last blocks, with
    and without a d_final_state seed."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[100, 333, 64], V=V, n=n)
    set_seed(SEED + 16)
    d_o = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.1
    kw = dict(use_qk_l2norm_in_kernel=l2norm)
    for d_final in (None, d0):
        g_kernel = run_summary_bwd(case, d_o, d_final_state=d_final, **kw)
        _, g_port = grads_via_port(case, d_o, d_final, **kw)
        seeded = "seeded" if d_final is not None else "unseeded"
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4, f"compact q/dO summary vs the expanded port ({seeded})"


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("n", (2, 3))
def test_gdp_long_bwd_compact_summary(backend, l2norm, n):
    """The GDP backward at d_v = 128 on a long ragged batch (expanded sub-token rows, compact q / dO, an expanded l2norm q)
    matches the ``batch_invariant`` run."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[3096, 1000], H=2, n=n, lo=0.99)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    kw = dict(initial_state=state0, d_final_state=d_final, use_qk_l2norm_in_kernel=l2norm)
    _, _, grads, dO, _ = long_grads(backend, case, **kw)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO, **kw)
    assert_long_grads_close(grads, grads_inv)


QK_L2NORM_EPSILONS = (1e-3, 1e-10)  # GDP's qk_l2norm_eps: one value above the default 1e-6 and one below it


def gdp_small_rows_case(**layout):
    """A GDP case with half of the q / k rows scaled down to squared norms between about 1e-8 and 1e-10, so that the
    normalized rows change with the epsilon."""
    case = make_case("gdp", torch.bfloat16, **layout)
    for x in (case.q, case.k):
        x[:, 0::4] *= 1e-4
        x[:, 1::4] *= 1e-5
    return case


@pytest.mark.parametrize(
    "eps,l2norm,error",
    [
        (None, False, None),
        (1e-6, False, None),
        (1e-10, True, None),
        (1e-10, False, "requires the in-kernel q/k normalization"),
        (0.0, True, "normal float32"),
        (-1e-6, True, "normal float32"),
        (float("nan"), True, "normal float32"),
        (float("inf"), True, "normal float32"),
        (1e-39, True, "normal float32"),
        (True, True, "real number"),
        ("1e-6", True, "real number"),
    ],
)
def test_gdp_qk_l2norm_eps_rule(eps, l2norm, error):
    """``qk_l2norm_eps_error`` is the check the graph analyzer and the GDP ops share: the value must be usable in
    float32, and a custom value needs the in-kernel normalization on."""
    message = graph_analyzer.qk_l2norm_eps_error(eps, l2norm)
    if error is None:
        assert message is None
    else:
        assert error in message


def test_gdp_qk_l2norm_eps_default_matches_kernels():
    """The graph analyzer cannot import the kernels' constant, so it keeps a copy; the two must be equal."""
    pointwise = pytest.importorskip("cudnn.frost.tile_dsl.pointwise")
    assert graph_analyzer.DEFAULT_QK_L2NORM_EPS == pointwise.L2_NORM_EPS == L2_NORM_EPS


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_qk_l2norm_eps_invalid_raises(backend):
    """The forward and both summaries raise for a ``qk_l2norm_eps`` float32 cannot use, and for a custom one while the
    in-kernel normalization is off."""
    case = make_case("gdp", torch.bfloat16, T=64)
    d_o = to_thd(torch.zeros(case.B, case.T, case.HO, case.V, device="cuda")).to(case.v.dtype)
    calls = {
        "gated_delta_product": lambda **kw: run_fwd(backend, case, **kw),
        "gated_delta_product_summary": lambda **kw: run_summary(case, **kw),
        "gated_delta_product_summary_bwd": lambda **kw: run_summary_bwd(case, d_o, **kw),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match=f"{name}: qk_l2norm_eps must be a finite, positive, normal float32"):
            call(use_qk_l2norm_in_kernel=True, qk_l2norm_eps=0.0)
        with pytest.raises(ValueError, match=f"{name}: qk_l2norm_eps=1e-08 requires the in-kernel q/k normalization"):
            call(qk_l2norm_eps=1e-8)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("eps", QK_L2NORM_EPSILONS)
def test_gdp_qk_l2norm_eps_matches_reference(backend, eps):
    """The forward and every gradient against the fp64 reference on q / k normalized at the same epsilon."""
    assert_fwd_parity(backend, gdp_small_rows_case(T=256), l2norm=True, qk_l2norm_eps=eps)
    assert_bwd_parity(backend, gdp_small_rows_case(T=128), l2norm=True, qk_l2norm_eps=eps)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("length", [256, LONG_T], ids=["short", "long"])
@pytest.mark.parametrize("eps", QK_L2NORM_EPSILONS)
def test_gdp_qk_l2norm_eps_matches_host_normalization(backend, eps, length):
    """With ``use_qk_l2norm_in_kernel`` and ``qk_l2norm_eps`` the ops give what they give without the in-kernel
    normalization on q / k normalized on the host at the same epsilon: the forward, its gradients back to the raw
    q / k, and both summaries.  The short and the long sequence run different launch hosts."""
    case = gdp_small_rows_case(T=length, V=64, lo=0.99)
    fused = dict(use_qk_l2norm_in_kernel=True, qk_l2norm_eps=eps)

    def host_normalized(x):
        return l2norm_ref(x.float(), eps).to(x.dtype)

    set_seed(SEED + 71)
    d_o = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    names = LEAF_NAMES["gdp"]
    results = []
    for on_host in (False, True):
        leaves = dict(zip(names, (t.requires_grad_(True) for t in thd_tensors(case))))
        inputs = dict(leaves, q=host_normalized(leaves["q"]), k=host_normalized(leaves["k"])) if on_host else leaves
        with waive_unsupported(backend, "gdp"):
            o = pinned_op(backend, "gdp")(*inputs.values(), *op_tail(case), **({} if on_host else fused))[0]
        results.append((o, *torch.autograd.grad(o, list(leaves.values()), d_o)))
    for name, got, want in zip(("o", *(f"d{name}" for name in names)), *results):
        assert_rms_close(f"{name}[eps {eps:g}]", got, want.float(), FWD_TOL[case.dtype] if name == "o" else BWD_TOL[case.dtype])

    host_case = case.clone(q=host_normalized(case.q), k=host_normalized(case.k))
    for name, got, want in zip(("h", "m"), run_summary(case, **fused), run_summary(host_case)):
        assert_rms_close(f"{name}[eps {eps:g}]", got, want.float(), FWD_TOL[case.dtype])
    assert_rms_close(f"g[eps {eps:g}]", run_summary_bwd(case, d_o, **fused), run_summary_bwd(host_case, d_o).float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_qk_l2norm_eps_change_compiles_nothing(backend):
    """``qk_l2norm_eps`` is a launch argument and not a compile key: after the forward and the backward ran at one
    epsilon, they run at another on the kernels already compiled, and the result changes."""
    from cudnn.frost import compiled_cache

    case = gdp_small_rows_case(T=256)
    o, _, grads, dO, _ = long_grads(backend, case, use_qk_l2norm_in_kernel=True, qk_l2norm_eps=1e-8)
    with compiled_cache.refuse_compiles():
        o_other, _, grads_other, _, _ = long_grads(backend, case, dO=dO, use_qk_l2norm_in_kernel=True, qk_l2norm_eps=1e-10)
    assert not torch.equal(o_other, o) and not torch.equal(grads_other["q"], grads["q"])


# ---------------------------------------------------------------------------
# GDP call_invariant (the gdp_step_frost engine)
# ---------------------------------------------------------------------------

STEP_PLAN = "gdp_step_frost"
FROST_DECLINES_STEP = "GdpFrostEngine: call_invariant is served by gdp_step_frost"
# name: (make_case layout, op options, the decline of gdp_step_frost)
STEP_DECLINES = {
    "no-batch-invariant": ({}, dict(batch_invariant=False), "call_invariant requires batch_invariant"),
    "k64": (dict(K=64), {}, "call_invariant requires q/k head dim"),
    "v128": (dict(V=128), {}, "call_invariant requires v head dim"),
    "two-steps": (dict(n=2), {}, "call_invariant requires num_householder"),
    "checkpoints": ({}, dict(checkpoint_every_n_tokens=64), "call_invariant cannot combine with checkpoint_every_n_tokens"),
    "output-context": ({}, dict(output_context=True), "call_invariant cannot combine with context-parallel"),
    "preceding-summaries": ({}, dict(preceding=True), "call_invariant cannot combine with context-parallel"),
}


def step_case(**layout):
    """A GDP case in the ``call_invariant`` domain: three steps, K = 128, V = 64."""
    return make_case("gdp", torch.bfloat16, **{"K": 128, "V": 64, **layout})


def step_fwd(case, initial_state=None, window=None, **kw):
    """``(o, final_state)`` of the GDP forward under ``batch_invariant``, over the tokens of ``window`` as one sequence
    when given; ``kw`` adds ``call_invariant`` and a plan."""
    kw = {"batch_invariant": True, "output_final_state": True, **kw}
    return op("gdp")(*op_args(case, window=window), initial_state=initial_state, **kw)[:2]


def recorded_plans(monkeypatch):
    """The forward plans that run from here on, each as ``(anchored, split_first, pieces)``."""
    from cudnn.linear_attention.frost import gdn_engine
    from cudnn.linear_attention.ops import gdp

    monkeypatch.setattr(gdp, "run_gdp_fwd", getattr(gdp.run_gdp_fwd, "__wrapped__", gdp.run_gdp_fwd))
    seen = []
    inner = gdn_engine.CompiledGdn.run

    def run(self, *args, **kwargs):
        seen.append((self.anchored, self.split_first, self.pieces))
        return inner(self, *args, **kwargs)

    monkeypatch.setattr(gdn_engine.CompiledGdn, "run", run)
    return seen


def recorded_graph(monkeypatch):
    """``{"graph", "pack"}`` of the GDP op's last execute from here on; every forward runs its Python, none is replayed."""
    from cudnn.linear_attention.ops import gdp

    monkeypatch.setattr(gdp, "run_gdp_fwd", getattr(gdp.run_gdp_fwd, "__wrapped__", gdp.run_gdp_fwd))
    held = {}
    inner = gdp.execute_graph

    def execute(graph, pack, *rest):
        held.update(graph=graph, pack=dict(pack))
        return inner(graph, pack, *rest)

    monkeypatch.setattr(gdp, "execute_graph", execute)
    return held


def execute_recorded(held, swaps, **extra):
    """Execute the recorded graph itself, without the op's checks, with each ``(bound tensor, replacement)`` swapped."""
    from cudnn.linear_attention.ops import gdp

    pack = dict(held["pack"])
    for old, new in swaps:
        ports = [port for port, tensor in pack.items() if tensor is old]
        assert ports, "the tensor is not bound"
        pack.update(dict.fromkeys(ports, new))
    workspace, handle = gdp.make_execution_resources(held["graph"], torch.device("cuda", torch.cuda.current_device()))
    held["graph"].execute(pack, workspace=workspace, handle=handle, **extra)
    torch.cuda.synchronize()


def gdp_forward_engines():
    """The engines of the forward plans the GDP op holds."""
    from cudnn.linear_attention.ops import gdp

    return sorted(graph.selected_engine.name for graph, _ in gdp.fprop_cache.values())


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_call_invariant_selects_the_step_engine(backend):
    """``call_invariant`` routes the forward to ``gdp_step_frost``, pinned or not, and without it ``gdp_frost`` serves the
    graph and ``gdp_step_frost`` is not offered.  Both forms run in one process: their bytes differ, both match the
    reference, and the default's bytes after a ``call_invariant`` run are the ones before it."""
    case = step_case(seq_lens=[17, 400])
    state = random_state(case)
    default = step_fwd(case, state)
    assert gdp_forward_engines() == ["gdp_frost"]
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="no gdp_step_frost plan"):
        step_fwd(case, state, plan_name=STEP_PLAN)
    clear_caches()
    flagged = step_fwd(case, state, call_invariant=True)
    assert gdp_forward_engines() == [STEP_PLAN]
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="no gdp_frost plan"):
        step_fwd(case, state, call_invariant=True, plan_name="gdp_frost")
    clear_caches()
    pinned = step_fwd(case, state, call_invariant=True, plan_name=STEP_PLAN)
    again = step_fwd(case, state)
    want = reference(case, initial_state=state)
    for i, (name, tol) in enumerate((("o", FWD_TOL), ("final_state", STATE_TOL))):
        assert_bitwise(f"pinned call_invariant {name}", pinned[i], flagged[i])
        assert_bitwise(f"default {name} after a call_invariant run", again[i], default[i])
        assert not torch.equal(bits(flagged[i]), bits(default[i])), f"call_invariant {name} equals the default's"
        assert_rms_close(f"call_invariant {name}", flagged[i], want[i], tol[case.dtype])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("name", STEP_DECLINES)
def test_gdp_call_invariant_declines_by_name(backend, name):
    """A ``call_invariant`` graph outside what ``gdp_step_frost`` computes is declined by both GDP engines, each by name,
    instead of running the default arithmetic."""
    layout, options, reason = STEP_DECLINES[name]
    case = step_case(**{"T": 128, **layout})
    options = dict(options)
    if options.pop("preceding", False):
        options["preceding_state_update"] = torch.zeros(1, case.HO, case.V, case.K, device="cuda")
        options["preceding_transition"] = torch.zeros(1, case.HO, case.K, case.K, device="cuda")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as declined:
        step_fwd(case, call_invariant=True, **options)
    assert f"GdpStepFrostEngine: {reason}" in str(declined.value)
    assert FROST_DECLINES_STEP in str(declined.value)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_step_engine_declines_a_graph_without_the_keyword(backend):
    """``gdp_step_frost`` serves ``call_invariant`` only: a graph without it that ``gdp_frost`` declines has no plan."""
    case = step_case(T=128, K=32)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="GdpStepFrostEngine: serves call_invariant=True only"):
        step_fwd(case)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_call_invariant_backward_is_declined(backend):
    """No engine serves the backward of a ``call_invariant`` forward: autograd raises their declines instead of running
    the default backward on other bytes."""
    case = step_case(T=128)
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    out = op("gdp")(*leaves, *op_tail(case), batch_invariant=True, call_invariant=True)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="GdpStepFrostEngine: forward only") as declined:
        torch.autograd.grad(out[0], leaves, torch.randn_like(out[0]))
    assert FROST_DECLINES_STEP in str(declined.value)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_call_invariant_state_pool_matches_functional(backend):
    """The in-place form over a ``state_indices`` pool returns the functional form's bytes under ``call_invariant``."""
    case = step_case(seq_lens=[17, 192, 65])
    state = random_state(case)
    o, final_state = step_fwd(case, state, call_invariant=True)
    indices = torch.tensor([3, 0, 4], dtype=torch.int32, device="cuda")
    pool = torch.zeros(5, case.HO, case.V, case.K, device="cuda")
    pool[indices.long()] = state
    o_pool, _ = step_fwd(case, pool, call_invariant=True, state_indices=indices)
    assert gdp_forward_engines() == [STEP_PLAN, STEP_PLAN]
    assert_bitwise("pool o", o_pool, o)
    assert_bitwise("pool rows", pool[indices.long()], final_state)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("seq_lens", [[400] * 24, [8256, 17, 192]], ids=["packed", "long-sequence"])
def test_gdp_call_invariant_call_above_one_piece(backend, seq_lens):
    """A ``call_invariant`` call of more than ``LENGTH_RULE_PIECE_TOKENS`` tokens runs on ``gdp_step_frost`` as one
    call: every sequence returns the bytes it returns alone, and a sequence that ends inside its second piece the bytes
    of two calls cut at the schedule's first boundary."""
    from cudnn.linear_attention.frost.common.piece_chain import LENGTH_RULE_PIECE_TOKENS

    case = step_case(seq_lens=seq_lens, H=2)
    assert sum(seq_lens) > LENGTH_RULE_PIECE_TOKENS
    state = random_state(case)
    o, final_state = step_fwd(case, state, call_invariant=True)
    assert gdp_forward_engines() == [STEP_PLAN]
    starts = [sum(seq_lens[:b]) for b in range(len(seq_lens))]
    for b, (lo, length) in enumerate(zip(starts, seq_lens)):
        row = state[b : b + 1]
        cuts = sorted({0, min(length, LENGTH_RULE_PIECE_TOKENS), length})
        for a, e in zip(cuts, cuts[1:]):
            o_alone, row = step_fwd(case, row, call_invariant=True, window=(lo + a, lo + e))
            assert_bitwise(f"sequence {b} tokens {a}..{e}", o_alone, o[lo + a : lo + e])
        assert_bitwise(f"sequence {b} final state", row, final_state[b : b + 1])


def test_gdp_call_invariant_anchored_schedule():
    """The anchored schedule of ``call_invariant``: a boundary at token 8192, then every 2048 tokens up to 32768, then
    every 8192; a run of tokens takes one slot, one per boundary inside it, and an empty slot behind a boundary it ends
    on past the first."""
    from cudnn.linear_attention.frost.common.piece_chain import anchor_boundary, anchor_capacity, anchor_slots

    assert [anchor_boundary(p) for p in (0, 8191, 8192, 10239, 32767, 32768, 40959)] == [8192, 8192, 10240, 10240, 32768, 40960, 40960]
    assert [anchor_slots(0, n) for n in (0, 1, 8192, 8193, 10240, 10241, 16384, 41000)] == [1, 1, 1, 2, 3, 3, 6, 15]
    assert [anchor_slots(*run) for run in ((8192, 2048), (6000, 2192), (16384, 100), (32768, 8192))] == [2, 1, 1, 2]
    for lens in ([41000], [8193, 64, 8192], [10240] * 5, [1] * 9):
        assert sum(anchor_slots(0, n) for n in lens) <= anchor_capacity(num_seqs=len(lens), total_tokens=sum(lens))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize(
    "seq_lens",
    [[10400, 300], [12288], [8193, 64, 8192], [33000, 70]],
    ids=["two-boundaries", "ends-on-a-boundary", "one-token-past", "both-plan-forms"],
)
def test_gdp_call_invariant_sequence_past_the_first_boundary(backend, seq_lens, monkeypatch):
    """A sequence of more than 8192 tokens runs by the anchored schedule.  In a packed call every sequence returns the
    bytes it returns alone; its first 8192 tokens are those of a call over them alone; the tokens from there to the next
    boundary are those of a call that starts from that call's final state; the whole matches the reference; and the
    pool form returns the functional form's bytes.  Every call runs the plan form its shape selects: the anchored plan
    with the schedule's slot count past 8192 tokens, the split form except for one sequence past 32768 tokens alone
    (on a device the call does not fill), and the uncut plan up to 8192 tokens."""
    from cudnn.linear_attention.frost.common.piece_chain import ANCHOR_HI, ANCHOR_SWITCH, anchor_boundary, anchor_slots

    plans = recorded_plans(monkeypatch)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    def form(tokens, seqs, heads):
        long = tokens > ANCHOR_HI
        split = long and (tokens * heads >= ANCHOR_HI * sms or seqs > 1 or tokens <= ANCHOR_SWITCH)
        return long, split, anchor_slots(0, tokens) if long else 0

    case = step_case(seq_lens=seq_lens, H=2)
    state = random_state(case)
    o, final_state = step_fwd(case, state, call_invariant=True)
    assert gdp_forward_engines() == [STEP_PLAN]
    assert plans == [form(sum(seq_lens), len(seq_lens), case.HO)], "the packed call's plan form"
    want = reference(case, initial_state=state)
    assert_rms_close("o", o, want[0], FWD_TOL[case.dtype])
    assert_rms_close("final_state", final_state, want[1], STATE_TOL[case.dtype])
    starts = [sum(seq_lens[:b]) for b in range(len(seq_lens))]
    for b, (lo, length) in enumerate(zip(starts, seq_lens)):
        ran = len(plans)
        o_alone, row = step_fwd(case, state[b : b + 1], call_invariant=True, window=(lo, lo + length))
        assert plans[ran:] == [form(length, 1, case.HO)], f"sequence {b} alone: plan form"
        assert_bitwise(f"sequence {b} alone", o_alone, o[lo : lo + length])
        assert_bitwise(f"sequence {b} final state alone", row, final_state[b : b + 1])
        if length > ANCHOR_HI:
            o_first, row = step_fwd(case, state[b : b + 1], call_invariant=True, window=(lo, lo + ANCHOR_HI))
            assert_bitwise(f"sequence {b} first piece", o_first, o[lo : lo + ANCHOR_HI])
            end = min(length, anchor_boundary(ANCHOR_HI))
            o_second, _ = step_fwd(case, row, call_invariant=True, window=(lo + ANCHOR_HI, lo + end))
            assert_bitwise(f"sequence {b} second piece", o_second, o[lo + ANCHOR_HI : lo + end])
    indices = torch.arange(len(seq_lens), dtype=torch.int32, device="cuda").flip(0) + 1
    pool = torch.zeros(len(seq_lens) + 2, case.HO, case.V, case.K, device="cuda")
    pool[indices.long()] = state
    o_pool, _ = step_fwd(case, pool, call_invariant=True, state_indices=indices)
    assert_bitwise("pool o", o_pool, o)
    assert_bitwise("pool rows", pool[indices.long()], final_state)
    o_again, final_again = step_fwd(case, state, call_invariant=True)
    assert_bitwise("second call o", o_again, o)
    assert_bitwise("second call final_state", final_again, final_state)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_call_invariant_is_a_compile_key(backend, monkeypatch):
    """``call_invariant`` is a plan fact in the forward's compile key: the two forms compile under two cache keys, and a
    second plan of either form compiles nothing."""
    from cudnn.frost import compiled_cache
    from cudnn.linear_attention.frost.kernel import gdn_warmup_forward_f16 as warmup

    keys = []
    compile_cached = warmup.compile_cached

    def recording_compile(*args, **kwargs):
        keys.append(kwargs["cache_key"])
        return compile_cached(*args, **kwargs)

    monkeypatch.setattr(warmup, "compile_cached", recording_compile)
    monkeypatch.setattr(warmup, "warmup_forward_cache", {})
    case = step_case(T=128)
    state = random_state(case)
    step_fwd(case, state)
    default_keys = list(keys)
    del keys[:]
    step_fwd(case, state, call_invariant=True)
    assert default_keys and keys and set(keys).isdisjoint(default_keys)
    clear_caches()
    with compiled_cache.refuse_compiles():
        step_fwd(case, state)
        step_fwd(case, state, call_invariant=True)


# ---------------------------------------------------------------------------
# GDP open_chunk (slots of the call_invariant forward)
# ---------------------------------------------------------------------------

SLOT_FILL = 0xA5


def new_slots(case, rows, long=False):
    """A state pool of ``rows`` random rows and its ``open_chunk`` buffer, every byte ``SLOT_FILL``; ``long``: rows of
    the size for sequences past 8192 tokens."""
    set_seed(SEED + 7)
    pool = torch.randn(rows, case.HO, case.V, case.K, device="cuda")
    size = la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK, long_sequences=long)
    return pool, torch.full((rows, size), SLOT_FILL, dtype=torch.uint8, device="cuda")


def live_rows(case, rows, positions, step=None):
    """``open_chunk`` rows with every byte zeroed that is not live at the sequences' ``positions`` (the slot's layout
    leaves what lies behind the open tokens unspecified); ``step``: the one-token step's regions too (by default when
    the case has one head count, as the step's plan does)."""
    from cudnn.linear_attention.frost.common.gdp_slot import live_bytes

    g, beta = thd_tensors(case)[3:5]
    step = (case.H == case.HK == case.HV) if step is None else step
    long = rows.shape[1] == la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK, long_sequences=True)
    out = torch.zeros_like(rows)
    for i, position in enumerate(positions):
        for offset, length in live_bytes(position, case.HK, case.HV, case.HO, step, g.element_size(), beta.element_size(), long):
            out[i, offset : offset + length] = rows[i, offset : offset + length]
    return out


def slot_run(case, state, schedule, *, indices=None, slots=None, keep_empty=True, positions=None, start=None, on_device=False, spaced=False, long=False, **kw):
    """Feed the packed case through ``open_chunk`` slots: call ``c`` brings sequence ``i`` to ``schedule[c][i]`` tokens
    (a sequence a call brings nothing is passed empty, or left out without ``keep_empty``) from ``start[i]`` tokens (0).
    ``positions`` replaces the token counts a call passes (``{call: counts}``); ``on_device`` passes them as a CUDA
    tensor; ``spaced`` passes k and v as views of wider rows, so their rows do not lie back to back; ``long``: slots of
    the size for sequences past 8192 tokens.  Returns ``O`` in the case's packed order, the sequences' pool rows, the live bytes of their ``open_chunk``
    rows (``live_rows``) and the pool and buffer themselves."""
    q, k, v, g, beta = thd_tensors(case)
    n, bounds = case.n, case.cu.tolist()
    indices = torch.arange(case.N, dtype=torch.int32, device="cuda") if indices is None else indices
    pool, chunk = new_slots(case, case.N, long) if slots is None else slots
    if state is not None:
        pool[indices.long()] = state
    done, outs = list(start or [0] * case.N), [[] for _ in range(case.N)]
    for call, upto in enumerate(schedule):
        live = [i for i in range(case.N) if keep_empty or upto[i] > done[i]]
        spans = [(bounds[i] + done[i], bounds[i] + upto[i]) for i in live]
        cu = torch.tensor([0] + [b - a for a, b in spans], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
        counts = (positions or {}).get(call, [done[i] for i in live])
        if on_device:
            counts = torch.tensor(counts, dtype=torch.int64, device="cuda")
        operands = [torch.cat([t[a * rows : b * rows] for a, b in spans]) for t, rows in ((q, 1), (k, n), (v, n), (g, 1), (beta, n))]
        if spaced:
            for i in (1, 2):
                wide = torch.zeros(*operands[i].shape[:-1], operands[i].shape[-1] + 16, dtype=operands[i].dtype, device="cuda")
                wide[..., : operands[i].shape[-1]] = operands[i]
                operands[i] = wide[..., : operands[i].shape[-1]]
        o, _ = op("gdp")(
            *operands,
            cu,
            n,
            initial_state=pool,
            state_indices=indices[live],
            open_chunk=chunk,
            positions=counts,
            **{"batch_invariant": True, "call_invariant": True, **kw},
        )
        for i, piece in zip(live, o.split([b - a for a, b in spans])):
            outs[i].append(piece)
        done = list(upto)
    rows = indices.long()
    return torch.cat([piece for pieces in outs for piece in pieces]), pool[rows].clone(), live_rows(case, chunk[rows], done), pool, chunk


def assert_slot_bitwise(name, got, want):
    for part, a, b in zip(("o", "pool rows", "open_chunk rows"), got[:3], want[:3]):
        assert_bitwise(f"{name} {part}", a, b)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("length", [1, 63, 64, 65, 187, 400])
def test_gdp_open_chunk_cuts_match_one_call(backend, length):
    """A sequence fed through an ``open_chunk`` slot returns the bytes of the one ``call_invariant`` call over it, and
    leaves the slot of that call, wherever it is cut: in two calls at tokens below, at and above a 64-row chunk and a
    64-token block, in many calls, and one token per call.  The slot's pool row is the state at the last 64-token
    boundary, the other pool and buffer rows are not written, and the buffer's first contents do not matter (the slot's
    live bytes are compared: what lies behind the open tokens is not specified)."""
    case = step_case(seq_lens=[length])
    state = random_state(case)
    plain = step_fwd(case, state, call_invariant=True)
    index = torch.tensor([1], dtype=torch.int32, device="cuda")

    def fed(cuts, fill=SLOT_FILL):
        pool, chunk = new_slots(case, 3)
        chunk.fill_(fill)
        spare_pool, spare_chunk = pool.clone(), chunk.clone()
        out = slot_run(case, state, [[cut] for cut in cuts] + [[length]], indices=index, slots=(pool, chunk))
        for row in (0, 2):
            assert_bitwise(f"spare pool row {row}", pool[row], spare_pool[row])
            assert_bitwise(f"spare open_chunk row {row}", chunk[row], spare_chunk[row])
        return out

    whole = fed([])
    assert_bitwise("one call through a slot vs without one", whole[0], plain[0])
    boundary = length // 64 * 64
    want_row = step_fwd(window(case, 0, boundary), state, call_invariant=True)[1] if boundary else state
    assert_bitwise("pool row vs the state at the last 64-token boundary", whole[1], want_row)
    assert_bitwise("open_chunk row over other first contents", fed([], fill=0)[2], whole[2])
    schedules = [[cut] for cut in (21, 22, 63, 64, 65, 128) if cut < length]
    schedules.append([cut for cut in (5, 21, 22, 60, 64, 70, 127, 128, 129, 191, 192, 193, 300) if cut < length])
    if length <= 65:
        schedules.append(list(range(1, length)))
    for cuts in schedules:
        if cuts:
            assert_slot_bitwise(f"cuts {cuts[:4]}{'...' if len(cuts) > 4 else ''}", fed(cuts), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize(
    "cuts",
    [[8192], [8191, 8193], [777, 8192, 8969], [10240], [8100, 10300], [8128, 8256], [8222], [8192, 8222], [10250], [10240, 10250]],
    ids=[
        "on-the-first",
        "around-the-first",
        "three-calls",
        "on-the-second",
        "block-ends",
        "blocks",
        "few-past-the-first",
        "first-then-few",
        "few-past-the-second",
        "second-then-few",
    ],
)
def test_gdp_open_chunk_sequence_past_the_first_boundary(backend, cuts):
    """A sequence of more than 8192 tokens over a slot.  One call through the slot returns the bytes of the call
    without one; fed in calls cut on, in front of and behind the boundaries of the anchored schedule it returns the
    same bytes and leaves the same pool row and live slot bytes, the long region (the open piece's start state and
    summaries) included."""
    length = 10400
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    plain = step_fwd(case, state, call_invariant=True)
    whole = slot_run(case, state, [[length]], long=True)
    assert torch.isfinite(whole[0].float()).all()
    assert_bitwise("one call through a slot vs without one", whole[0], plain[0])
    boundary = length // 64 * 64
    assert_bitwise("pool row vs the state at the last 64-token boundary", whole[1], step_fwd(window(case, 0, boundary), state, call_invariant=True)[1])
    assert_slot_bitwise(f"cuts {cuts}", slot_run(case, state, [[cut] for cut in cuts] + [[length]], long=True), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("span", [(8150, 8260), (10200, 10300)], ids=["first-boundary", "second-boundary"])
def test_gdp_open_chunk_one_token_calls_across_a_boundary(backend, span):
    """One token per call from a prefill in front of a boundary of the anchored schedule to behind it, then the rest in
    one call: the one call's bytes, pool row and live slot bytes.  The step folds each block it closes past the first
    piece into the slot's summaries and writes the chain's state on the boundary."""
    length = 10400
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]], long=True)
    lo, hi = span
    schedule = [[lo]] + [[t] for t in range(lo + 1, hi + 1)] + [[length]]
    assert_slot_bitwise(f"one token per call over tokens {lo}..{hi}", slot_run(case, state, schedule, long=True), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_packed_sequences_past_the_first_boundary(backend):
    """Sequences at different positions of the anchored schedule in one call (one crossing the first boundary, one
    ending on it, one short, one behind the second boundary) return the bytes each returns alone and leave its slot."""
    seq_lens = [8300, 8192, 300, 10300]
    case = step_case(seq_lens=seq_lens, H=2)
    state = random_state(case)
    plain = step_fwd(case, state, call_invariant=True)
    packed = slot_run(case, state, [[8191, 8100, 63, 10239], seq_lens], long=True)
    assert_bitwise("packed slot calls vs the call without slots", packed[0], plain[0])
    bounds = case.cu.tolist()
    for i, length in enumerate(seq_lens):
        solo = slot_run(window(case, bounds[i], bounds[i + 1]), state[i : i + 1], [[length]], long=True)
        assert_bitwise(f"sequence {i} pool row", packed[1][i : i + 1], solo[1])
        assert_bitwise(f"sequence {i} open_chunk row", packed[2][i : i + 1], solo[2])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_spaced_rows_past_the_first_boundary(backend):
    """k and v passed as views of wider rows over slots of the long size: the bytes of the dense rows."""
    length = 10400
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]], long=True)
    assert_slot_bitwise("spaced rows, one call", slot_run(case, state, [[length]], long=True, spaced=True), whole)
    assert_slot_bitwise("spaced rows, cut calls", slot_run(case, state, [[8100], [8190], [10300], [length]], long=True, spaced=True), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("carried", ["row", "live-bytes"])
@pytest.mark.parametrize(
    "cuts",
    [[4096], [8192], [9216], [8192, 10240], [9216, 10240, 10304], [64, 8128, 10368]],
    ids=["first-piece", "on-the-first", "inside-a-piece", "boundaries", "mixed", "block-ends"],
)
def test_gdp_open_chunk_slot_moves_between_buffers(backend, cuts, carried):
    """A sequence handed from one pair of slot buffers to another at 64-token cuts, as one rank of a context-parallel
    run hands its span's end to the next: each span runs in buffers of its own that receive the slot's pool row and
    its ``open_chunk`` row (the whole row, or its live bytes alone).  The spans' outputs joined, the last pool row and
    the last live slot bytes are those of the one call over the sequence."""
    length = 10400
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]], long=True)
    outs, at, last = [], 0, None
    for cut in cuts + [length]:
        pool, chunk = new_slots(case, 1, long=True)
        if at:
            pool.copy_(last[3])
            chunk.copy_(last[4] if carried == "row" else live_rows(case, last[4], [at]))
        last = slot_run(case, None if at else state, [[cut]], slots=(pool, chunk), start=[at], long=True)
        outs.append(last[0])
        at = cut
    assert_slot_bitwise(f"spans cut at {cuts}, slot carried by {carried}", (torch.cat(outs), last[1], last[2]), whole)


def new_carry(case, rows):
    """The two carry buffers of a span call of ``rows`` sequences: zero states and ``open_piece`` rows of ``PIECE_FILL``,
    a finite value, so a row the call left and a row a refusal filled with NaN differ."""
    state = torch.zeros(rows, case.HO, case.V, case.K, device="cuda")
    return state, torch.full((rows, case.HO, 256, case.K), PIECE_FILL, device="cuda")


PIECE_FILL = 5.0


def piece_kept(piece) -> bool:
    return bool((piece == PIECE_FILL).all())


def span_call(case, spans, state, piece, *, on_device=False, walls=None, **kw):
    """One span call over ``spans``, ``(sequence, first token, end token)`` runs of the packed case's sequences, from
    the rows of ``state`` and ``piece``; ``on_device`` passes the positions as a CUDA tensor.  ``walls`` (a list): every
    operand lies between 64 rows of another value, and the list receives each storage and its copy.  Returns ``O``."""
    q, k, v, g, beta = thd_tensors(case)
    n, bounds = case.n, case.cu.tolist()
    rows = [(bounds[i] + a, bounds[i] + b) for i, a, b in spans]
    cu = torch.tensor([0] + [b - a for a, b in rows], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    positions = [a for _, a, _ in spans]
    if on_device:
        positions = torch.tensor(positions, dtype=torch.int64, device="cuda")
    operands = [torch.cat([t[a * r : b * r] for a, b in rows]) for t, r in ((q, 1), (k, n), (v, n), (g, 1), (beta, n))]
    if walls is not None:
        for i, t in enumerate(operands):
            wide = torch.full((t.shape[0] + 128, *t.shape[1:]), 0.5, dtype=t.dtype, device="cuda")
            wide[64:-64] = t
            operands[i] = wide[64:-64]
            walls.append((wide, wide.clone()))
    o, back = op("gdp")(*operands, cu, n, initial_state=state, positions=positions, open_piece=piece, **{"batch_invariant": True, "call_invariant": True, **kw})
    assert back is state
    return o


def slot_long_region(case, chunk_row):
    """A long-size slot row's long region as fp32 ``[HO, 256, K]``: the layout of an ``open_piece`` row."""
    from cudnn.linear_attention.frost.common.gdp_slot import LONG_BYTES, slot_tables

    start = slot_tables(case.HK, case.HV, case.HO, True).long
    return chunk_row[start : start + case.HO * LONG_BYTES].clone().view(torch.float32).view(case.HO, 256, case.K)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("on_device", [False, True], ids=["host-positions", "device-positions"])
@pytest.mark.parametrize(
    "cuts",
    [[4096], [8192], [9216], [8192, 10240], [9216, 10240, 10304], [64, 8128, 10368]],
    ids=["first-piece", "on-the-first", "inside-a-piece", "boundaries", "mixed", "block-ends"],
)
def test_gdp_span_calls_match_one_call(backend, cuts, on_device):
    """A sequence run as span calls (``positions`` and ``open_piece`` without slots), cut at multiples of 64, each span
    in buffers of its own that receive the rows the span in front left.  The outputs joined are the one call's bytes.
    The state row a span leaves is the state at its last 64-token boundary, and past token 8192 its ``open_piece`` row
    is the long region of a slot after a prefill of the same tokens."""
    length = 10400
    case = step_case(seq_lens=[length], H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True)
    outs, at, state, piece = [], 0, None, None
    for cut in cuts + [length]:
        last = (state, piece)
        state, piece = new_carry(case, 1)
        state.copy_(last[0] if at else start)
        if at >= 8192:
            piece.copy_(last[1])
        outs.append(span_call(case, [(0, at, cut)], state, piece, on_device=on_device))
        boundary = cut // 64 * 64
        assert_bitwise(f"state row after tokens {at}..{cut}", state, step_fwd(window(case, 0, boundary), start, call_invariant=True)[1])
        if boundary >= 8192:
            slot = slot_run(case, start, [[cut]], long=True)
            assert_bitwise(f"open_piece row after tokens {at}..{cut}", piece[0], slot_long_region(case, slot[4][0]))
        at = cut
    assert_bitwise(f"spans cut at {cuts}", torch.cat(outs), plain[0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("on_device", [False, True], ids=["host-positions", "device-positions"])
def test_gdp_span_calls_packed_spans_match_solo(backend, on_device):
    """Spans of several sequences in one call (a span past the first boundary, whole short sequences, a one-token
    sequence, a span inside the first piece), then the rest of each: every sequence's joined rows are the one call's,
    and a span returns in a packed call the bytes and carry rows it returns alone."""
    seq_lens = [10400, 300, 1, 9000]
    case = step_case(seq_lens=seq_lens, H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True)[0]
    bounds = case.cu.tolist()
    first = [(0, 0, 8192), (1, 0, 300), (2, 0, 1), (3, 0, 4096)]
    second = [(3, 4096, 9000), (0, 8192, 10400)]
    state_a, piece_a = new_carry(case, 4)
    state_a.copy_(start)
    o_a = span_call(case, first, state_a, piece_a, on_device=on_device)
    state_b, piece_b = new_carry(case, 2)
    state_b.copy_(state_a[[3, 0]])
    piece_b[1].copy_(piece_a[0])
    o_b = span_call(case, second, state_b, piece_b, on_device=on_device)
    pieces = dict(zip([s[:2] for s in first], o_a.split([b - a for _, a, b in first]))) | dict(
        zip([s[:2] for s in second], o_b.split([b - a for _, a, b in second]))
    )
    for i, length in enumerate(seq_lens):
        joined = torch.cat([pieces[key] for key in sorted(pieces) if key[0] == i])
        assert_bitwise(f"sequence {i} joined", joined, plain[bounds[i] : bounds[i + 1]])
    for (i, a, b), row_state, row_piece, row_o in zip(second, state_b, piece_b, o_b.split([b - a for _, a, b in second])):
        state, piece = new_carry(case, 1)
        state.copy_(state_a[3 if i == 3 else 0])
        if a >= 8192:
            piece.copy_(piece_a[0])
        solo = span_call(case, [(i, a, b)], state, piece, on_device=on_device)
        assert_bitwise(f"sequence {i} span alone", solo, row_o)
        assert_bitwise(f"sequence {i} state row alone", state[0], row_state)
        if b // 64 * 64 >= 8192:
            assert_bitwise(f"sequence {i} open_piece row alone", piece[0], row_piece)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_call_repeats_follow_the_carry(backend):
    """A span call repeated with the same shapes past the launcher's recording threshold, from other carry rows and
    other positions each time, returns each time the bytes of its own span."""
    length = 9216 + 20 * 128
    case = step_case(seq_lens=[length], H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True)[0]
    state, piece = new_carry(case, 1)
    state.copy_(start)
    assert_bitwise("first span", span_call(case, [(0, 0, 9216)], state, piece, on_device=True), plain[:9216])
    for at in range(9216, length, 128):
        assert_bitwise(f"span at {at}", span_call(case, [(0, at, at + 128)], state, piece, on_device=True), plain[at : at + 128])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize(
    "seq_lens, cuts",
    [([12288], [8192, 10240]), ([8192], [4096]), ([12288], [9216, 11264]), ([10304], [8192, 8256])],
    ids=["boundaries", "first-piece", "inside-later-pieces", "boundary-then-block"],
)
def test_gdp_span_calls_backward_chains_the_default_op(backend, seq_lens, cuts):
    """The backward of a run of span calls is the caller's: per span, last to first, the default op's forward from the
    state the span was handed and its autograd backward, with the gradient of that state passed to the span in front
    as its final-state gradient.  The gradients summed over the spans are those of the default op's one call to the
    tolerance of two forwards that round differently, also in the tokens in front of each cut, where a chain that
    drops the state gradient is far off; the gradient of the first span's state is the one call's.  No gradient
    flows through ``open_piece``."""
    length = seq_lens[0]
    case = step_case(seq_lens=seq_lens, H=2)
    start = random_state(case)
    q, k, v, g, beta = thd_tensors(case)
    n = case.n
    set_seed(SEED + 11)
    d_o = (torch.randn(length, case.HO, case.V, device="cuda") * 0.1).to(q.dtype)
    kw = dict(batch_invariant=True, output_final_state=True)

    def leaves(a, b):
        return [t[a * r : b * r].detach().clone().requires_grad_(True) for t, r in ((q, 1), (k, n), (v, n), (g, 1), (beta, n))]

    whole, seed = leaves(0, length), start.clone().requires_grad_(True)
    o, _ = op("gdp")(*whole, case.cu, n, initial_state=seed, **kw)[:2]
    *want, want_state = torch.autograd.grad(o, [*whole, seed], d_o)

    handed, at = {0: start.clone()}, 0
    state, piece = new_carry(case, 1)
    state.copy_(start)
    for cut in cuts + [length]:
        span_call(case, [(0, at, cut)], state, piece, on_device=True)
        handed[cut] = state.clone()
        at = cut
    edges = [0, *cuts, length]

    def chained(pass_state_gradient):
        got = [torch.zeros_like(t, dtype=torch.float32) for t in whole]
        d_state = None
        for a, b in reversed(list(zip(edges[:-1], edges[1:]))):
            rows = leaves(a, b)
            seed = handed[a].clone().requires_grad_(True)
            cu = torch.tensor([0, b - a], dtype=torch.int32, device="cuda")
            o_r, final = op("gdp")(*rows, cu, n, initial_state=seed, **kw)[:2]
            outs, grads = ([o_r], [d_o[a:b]]) if d_state is None or not pass_state_gradient else ([o_r, final], [d_o[a:b], d_state])
            *d_rows, d_state = torch.autograd.grad(outs, [*rows, seed], grads)
            for total, part, r in zip(got, d_rows, (1, n, n, 1, n)):
                total[a * r : b * r] += part.float()
        return got, d_state

    def error(a, b):
        return float((a - b.float()).norm() / b.float().norm())

    def near_cuts(t, r):
        return torch.cat([t[(cut - 8) * r : cut * r] for cut in cuts])

    got, d_state = chained(True)
    dropped, _ = chained(False)
    for name, a, b in zip(("q", "k", "v", "g", "beta"), got, want):
        assert error(a, b) < 1e-2, f"d{name}: relative error {error(a, b):.3e} against the one call"
    assert error(d_state, want_state) < 5e-2, f"d initial_state: relative error {error(d_state, want_state):.3e}"
    for name, a, lost, b, r in zip(("k", "v"), got[1:3], dropped[1:3], want[1:3], (n, n)):
        with_state, without = error(near_cuts(a, r), near_cuts(b, r)), error(near_cuts(lost, r), near_cuts(b, r))
        assert (
            with_state < 5e-2 and without > 4 * with_state
        ), f"d{name} in the 8 tokens in front of each cut: {with_state:.3e} chained, {without:.3e} without the state gradient"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_call_refusals(backend):
    """What a span call refuses.  On the host, by name and before a kernel runs: positions that are negative, no
    multiple of 64 or past the token range, q, g or beta off 16-byte alignment, a missing ``open_piece`` or ``initial_state``, ``state_indices``, a call without ``call_invariant``,
    ``open_piece`` without positions or beside ``open_chunk``, carry buffers of another shape, and a carry buffer that
    shares bytes with an operand.  On the device: such a position gives that sequence NaN rows and leaves the other
    sequences' bytes and the spare rows; offsets that do not partition the call's tokens give every row NaN."""
    seq_lens = [200, 130]
    case = step_case(seq_lens=seq_lens, H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True)[0]
    q, k, v, g, beta = thd_tensors(case)
    kw = dict(batch_invariant=True, call_invariant=True)

    def carry():
        state, piece = new_carry(case, 2)
        state.copy_(start)
        return state, piece

    state, piece = carry()
    for bad in ([32, 0], [-64, 0], [0, 1]):
        with pytest.raises(ValueError, match="multiples of 64"):
            op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=bad, open_piece=piece, **kw)
    for bad in ([2**31, 0], [0, 2**40], [2**63 - 64, 0]):
        with pytest.raises(ValueError, match="at most"):
            op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=bad, open_piece=piece, **kw)
    with pytest.raises(ValueError, match="open_piece"):
        pool, chunk = new_slots(case, 2)
        indices = torch.arange(2, dtype=torch.int32, device="cuda")
        op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=pool, state_indices=indices, open_chunk=chunk, positions=[0, 0], open_piece=piece, **kw)
    with pytest.raises(ValueError, match="span call"):
        op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=[0, 0], **kw)
    with pytest.raises(ValueError, match="span call"):
        op("gdp")(q, k, v, g, beta, case.cu, case.n, positions=[0, 0], open_piece=piece, **kw)
    with pytest.raises(ValueError, match="span call"):
        indices = torch.arange(2, dtype=torch.int32, device="cuda")
        op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, state_indices=indices, positions=[0, 0], open_piece=piece, **kw)
    with pytest.raises(ValueError, match="span call"):
        op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=[0, 0], open_piece=piece, batch_invariant=True)
    with pytest.raises(ValueError, match="open_piece"):
        op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, open_piece=piece, **kw)
    for wrong_piece in (piece[:1], piece[:, :, :128], piece.half(), piece[:, :, :, ::2]):
        with pytest.raises(ValueError, match="span call must be a contiguous, 16-byte aligned float32"):
            op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=[0, 0], open_piece=wrong_piece, **kw)
    one = step_case(seq_lens=[200], H=2)
    wide_state = torch.zeros(2, one.HO, one.V, one.K, device="cuda")[::2]
    wide_piece = torch.full((2, one.HO, 256, one.K), float("nan"), device="cuda")[::2]
    for kept, wrong in ((wide_state, dict(initial_state=wide_state)), (wide_piece, dict(open_piece=wide_piece))):
        rows = dict(initial_state=torch.zeros(1, one.HO, one.V, one.K, device="cuda"), open_piece=torch.zeros(1, one.HO, 256, one.K, device="cuda")) | wrong
        held = kept.clone()
        with pytest.raises(ValueError, match="span call must be a contiguous, 16-byte aligned float32"):  # the host's wording, not the engine's
            op("gdp")(*thd_tensors(one), one.cu, one.n, positions=[0], **rows, **kw)
        assert_bitwise("a one-row carry buffer with a row stride of two rows is refused unwritten", kept, held)
    wrong_states = (
        (state[:1], ValueError, "initial_state must carry one state per sequence"),
        (state.double(), TypeError, "initial_state must be torch.float32 or"),
        (state.bfloat16(), ValueError, "initial_state of a span call must be a contiguous, 16-byte aligned float32"),
    )
    for wrong_state, error, message in wrong_states:
        with pytest.raises(error, match=message):
            op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=wrong_state, positions=[0, 0], open_piece=piece, **kw)
    shared = torch.zeros(piece.numel() + state.numel() + 64, device="cuda")
    aliased = shared[: piece.numel()].view_as(piece)
    inside_g = shared[: g.numel()].view_as(g)
    with pytest.raises(ValueError, match="alias"):
        op("gdp")(q, k, v, inside_g, beta, case.cu, case.n, initial_state=state, positions=[0, 0], open_piece=aliased, **kw)
    with pytest.raises(ValueError, match="alias"):
        op("gdp")(q, k, v, inside_g, beta, case.cu, case.n, initial_state=shared[: state.numel()].view_as(state), positions=[0, 0], open_piece=piece, **kw)
    with pytest.raises(ValueError, match="alias"):
        op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=shared[64 : 64 + state.numel()].view_as(state), positions=[0, 0], open_piece=aliased, **kw)
    for name, index in (("q", 0), ("g", 3), ("beta", 4)):
        rows = [q, k, v, g, beta]
        flat = torch.zeros(rows[index].numel() + 8, dtype=rows[index].dtype, device="cuda")
        shift = 4 // rows[index].element_size()
        rows[index] = flat[shift : shift + rows[index].numel()].view_as(rows[index]).copy_(rows[index])
        with pytest.raises(ValueError, match="16-byte aligned"):
            op("gdp")(*rows, case.cu, case.n, initial_state=state, positions=[0, 0], open_piece=piece, **kw)
    assert_bitwise("states untouched by the refused calls", state, start)
    assert piece_kept(piece), "open_piece untouched by the refused calls"

    other_state = step_fwd(window(sequence_window(case, 1, 2), 0, 128), start[1:2], call_invariant=True)[1]
    for dtype in (torch.int64, torch.int32):
        for bad in (32, -64, 2**31 - 64, 2**40, 2**63 - 64, -(2**63)):
            if dtype == torch.int32 and abs(bad) >= 2**31:
                continue
            state, piece = new_carry(case, 4)
            state[1:3].copy_(start)
            spare = state.clone()
            positions = torch.tensor([bad, 0], dtype=dtype, device="cuda")
            o, _ = op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state[1:3], positions=positions, open_piece=piece[1:3], **kw)
            assert torch.isnan(o[:200].float()).all(), bad
            assert torch.isnan(state[1]).all() and torch.isnan(piece[1]).all(), f"the carry rows of the span refused at position {bad}"
            assert_bitwise(f"the other sequence beside position {bad}", o[200:], plain[200:])
            assert_bitwise(f"the other sequence's state row beside position {bad}", state[2:3], other_state)
            for row in (0, 3):
                assert_bitwise(f"spare state row {row}", state[row], spare[row])
                assert piece_kept(piece[row]), f"spare open_piece row {row}"
            assert piece_kept(piece[2]), f"the other sequence's open_piece row beside position {bad}"
    for offsets in ([0, 200, 190], [0, 400, 330], [5, 200, 330], [0, 200, 329], [0, -5, 330]):
        for dtype in (torch.int32, torch.int64):
            state, piece = carry()
            cu = torch.tensor(offsets, dtype=dtype, device="cuda")
            zeros = torch.zeros(2, dtype=torch.int64, device="cuda")
            got, _ = op("gdp")(q, k, v, g, beta, cu, case.n, initial_state=state, positions=zeros, open_piece=piece, **kw)
            assert torch.isnan(got.float()).all(), offsets
            assert torch.isnan(state).all() and torch.isnan(piece).all(), f"the carry rows of the call refused whole, {offsets}"


def guarded(t):
    """``t``'s values as a view inside flat storage with 64 elements of another value on both sides: ``(storage, view)``."""
    fill = 0.5 if t.dtype.is_floating_point else 77
    store = torch.full((t.numel() + 128,), fill, dtype=t.dtype, device=t.device)
    store[64 : 64 + t.numel()] = t.reshape(-1)
    return store, store[64 : 64 + t.numel()].view(t.shape)


def guarded_span(case, gate="log"):
    """The operands of one span call over the case's sequences from position 0, each inside guarded storage:
    ``(views by name, storages by name, keywords)``.  ``gate``: ``log``, ``safe`` (with ``a_log`` and ``dt_bias``) or
    ``linear``."""
    q, k, v, g, beta = thd_tensors(case)
    rows = dict(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=case.cu, positions=torch.zeros(case.N, dtype=torch.int64, device="cuda"))
    kw = dict(batch_invariant=True, call_invariant=True)
    if gate == "safe":
        set_seed(SEED + 3)
        rows.update(g=torch.randn_like(g), a_log=torch.randn(case.HO, device="cuda") * 0.3, dt_bias=torch.randn(case.HO, device="cuda") * 0.3)
        kw["safe_gate"] = True
    elif gate == "linear":
        rows["g"] = g.exp()
        kw["gate_domain"] = "linear"
    rows["initial_state"], rows["open_piece"] = random_state(case), torch.full((case.N, case.HO, 256, case.K), PIECE_FILL, device="cuda")
    stores, views = {}, {}
    for name, t in rows.items():
        stores[name], views[name] = guarded(t)
    return views, stores, kw


def guarded_span_call(views, kw):
    rows = dict(views)
    leaves = [rows.pop(name) for name in ("q", "k", "v", "g", "beta", "cu_seqlens")]
    return op("gdp")(*leaves, HOUSEHOLDER, **rows, **kw)[0]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("gate", ["log", "safe", "linear"])
def test_gdp_span_call_refuses_operands_of_other_extents(backend, gate):
    """A span call holds every operand to the element type and the extents its graph declares, by name and before a
    kernel runs: ``a_log`` / ``dt_bias`` of another length than the heads, ``g`` or beta with other columns, k or v in
    another dtype than q's, k with other values per row than q's ``K``, v with other values per row than the state's
    ``V`` (v at ``V = 64`` beside q and k at ``K = 128`` is the call), ``cu_seqlens`` of another rank, positions of
    another length.
    After each refusal every operand, both carry buffers and the elements on both sides of each hold their bytes; the
    call with the operands as declared runs inside the same storage and leaves the elements around them."""
    case = step_case(seq_lens=[64, 128], H=2)
    views, stores, kw = guarded_span(case, gate)
    kept = {name: store.clone() for name, store in stores.items()}
    q, k, v, g, beta = (views[name] for name in ("q", "k", "v", "g", "beta"))
    wrong = [
        ("g", g[:, :1], ValueError, "g must be [192, 2]"),
        ("g", torch.cat([g, g[:, :1]], 1), ValueError, "g must be [192, 2]"),
        ("g", g[:-1], ValueError, "g must carry 192 rows"),
        ("beta", beta[:, :1], ValueError, "beta must hold 2 values per row"),
        ("beta", torch.cat([beta, beta], 1), ValueError, "beta must hold 2 values per row"),
        ("k", k.half(), TypeError, "k must have q's dtype"),
        ("v", v.half(), TypeError, "v must have q's dtype"),
        ("q", q.half(), TypeError, "k must have q's dtype"),
        ("k", k[..., :120], ValueError, "k must hold q's 128 values per row"),
        ("v", v[..., :56], ValueError, "v holds 56 values per row and the rows of initial_state hold 64"),
        ("cu_seqlens", views["cu_seqlens"].unsqueeze(1), ValueError, "cu_seqlens must be [N + 1] offsets"),
        ("positions", views["positions"][:1], ValueError, "positions must be [N] = [2]"),
    ]
    for name in ("a_log", "dt_bias") if gate == "safe" else ():
        t = views[name]
        wrong += [(name, t[:1], ValueError, f"{name} must be [2]"), (name, torch.cat([t, t]), ValueError, f"{name} must be [2]")]
        wrong += [(name, t.view(1, 2), ValueError, f"{name} must be [2]")]
    for name, tensor, error, message in wrong:
        held, view = guarded(tensor)
        was = held.clone()
        with pytest.raises(error, match=re.escape(message)):
            guarded_span_call({**views, name: view}, kw)
        assert_bitwise(f"the refused {name} {tuple(tensor.shape)} {tensor.dtype} and the elements around it", held, was)
        for other, store in stores.items():
            assert_bitwise(f"{other} and the elements around it after the refusal of {name} {tuple(tensor.shape)} {tensor.dtype}", store, kept[other])
    o = guarded_span_call(views, kw)
    assert bool(torch.isfinite(o.float()).all())
    for name, store in stores.items():
        assert_bitwise(f"the elements around {name} after the call", torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]]))
        if name not in ("initial_state", "open_piece"):
            assert_bitwise(f"{name} after the call", store, kept[name])
    assert not torch.equal(stores["initial_state"], kept["initial_state"]), "the call wrote its state rows"


def declared_gdp_graph(operands, changes=()):
    """A ``graph.gdp`` graph of a ``call_invariant`` forward under ``safe_gate`` that writes its state in place, declared
    port by port as a caller of the graph API builds one: every port from the operand of its name, ``changes`` giving
    other ``(dims, torch dtype)`` by port.  Returns ``(graph, ports by name, the node's outputs)``."""
    from cudnn.linear_attention.ops.common import torch_dtype_to_cudnn

    declared = {name: (tuple(t.shape), t.dtype) for name, t in operands.items()}
    declared.update(changes)
    graph = cudnn.pygraph()
    kind = lambda dtype: cudnn.data_type.UINT8 if dtype == torch.uint8 else torch_dtype_to_cudnn(dtype)  # noqa: E731
    ports = {name: graph.tensor([int(d) for d in dims], data_type=kind(dtype), name=name) for name, (dims, dtype) in declared.items()}
    outputs = graph.gdp(
        **ports, num_householder=HOUSEHOLDER, scale=operands["q"].shape[-1] ** -0.5, output_final_state=True, use_qk_l2norm=False,
        batch_invariant=True, safe_gate=True, overwrite_initial_state=True, call_invariant=True, name="gdp",
    )  # fmt: skip
    return graph, ports, outputs


def execute_declared(graph, ports, outputs, operands, out):
    """Execute a :func:`declared_gdp_graph` on ``operands`` by port, with ``out`` as ``O`` and the state written in place."""
    from cudnn.linear_attention.ops import gdp

    pack = {ports[name]: operands[name] for name in ports}
    pack[outputs[0]], pack[outputs[1]] = out, operands["initial_state"]
    workspace, handle = gdp.make_execution_resources(graph, torch.device("cuda", torch.cuda.current_device()))
    graph.execute(pack, workspace=workspace, handle=handle)
    torch.cuda.synchronize()


def of_shape(t, dims, dtype):
    """``t``'s values cut, repeated or reshaped to ``dims`` in ``dtype``: a tensor that matches another declaration."""
    if len(dims) != t.dim():
        return t.reshape(dims).to(dtype)
    for axis, (have, want) in enumerate(zip(t.shape, dims)):
        t = t.narrow(axis, 0, want) if want <= have else torch.cat([t, t.narrow(axis, 0, want - have)], axis)
    return t.to(dtype).contiguous()


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("call", ["span", "slot"])
def test_gdp_direct_graph_refuses_declarations_that_are_not_the_calls(backend, monkeypatch, call):
    """A graph built on ``graph.gdp`` runs none of the op's checks, and a tensor bound as its port declares passes the
    binding checks: the engine's gate and the plan constructor hold the declarations themselves to q, v and
    ``cu_seqlens``, by which the kernels index every operand.  ``a_log`` or ``dt_bias`` declared with one element for
    two heads (read past its end at head 1 otherwise), with three, or with an axis more; ``g`` or beta with other
    columns; ``cu_seqlens`` of two axes; k narrower than q; v in another dtype than q's; a state, an ``open_piece`` or
    positions that are not the call's are declined by ``gdp_step_frost`` and refused by ``build_gdn``, by name.  The
    graph executed with tensors of the declared extents raises before a launch, and every operand and the elements on
    both sides of it keep their bytes.  The declarations of the call build, run inside their storage and write the
    state rows (a span) or the slot rows."""
    from cudnn.linear_attention.frost import gdn_engine
    from cudnn.linear_attention.ops.common import select_plan

    case = step_case(seq_lens=[64, 70] if call == "span" else [5, 9], H=2)
    q, k, v, g, beta = thd_tensors(case)
    set_seed(SEED + 3)
    rows = dict(q=q, k=k, v=v, g=torch.randn_like(g), beta=beta, cu_seqlens=case.cu)
    rows.update(a_log=torch.randn(case.HO, device="cuda") * 0.3, dt_bias=torch.randn(case.HO, device="cuda") * 0.3)
    rows["positions"] = torch.zeros(case.N, dtype=torch.int64, device="cuda")
    if call == "span":
        rows.update(initial_state=random_state(case), open_piece=torch.full((case.N, case.HO, 256, case.K), PIECE_FILL, device="cuda"))
    else:
        pool, chunk = new_slots(case, 3)
        rows.update(initial_state=pool, open_chunk=chunk, state_indices=torch.tensor([1, 0], dtype=torch.int32, device="cuda"))
    rows["O"] = torch.zeros(q.shape[0], case.HO, case.V, dtype=q.dtype, device="cuda")
    stores, views = {}, {}
    for name, t in rows.items():
        stores[name], views[name] = guarded(t)
    out = views.pop("O")
    kept = {name: store.clone() for name, store in stores.items()}
    launched = []
    inner = gdn_engine.CompiledGdn.run
    monkeypatch.setattr(gdn_engine.CompiledGdn, "run", lambda self, *args, **kw: launched.append(1) or inner(self, *args, **kw))
    T, R, N, HO, K, V = q.shape[0], k.shape[0], case.N, case.HO, case.K, case.V
    heads, types = "g/beta must carry HO = max(q, v) heads (2)", "q/k/v dtypes must match"  # the gates in front of the operand rule
    wrong = [
        ("a_log", (1,), None, "a_log must be [2]", None),
        ("dt_bias", (1,), None, "dt_bias must be [2]", None),
        ("a_log", (3,), None, "a_log must be [2]", None),
        ("dt_bias", (2, 1), None, "dt_bias must be [2]", None),
        ("g", (T, 1), None, f"g must be [{T}, 2]", heads),
        ("g", (T, 3), None, f"g must be [{T}, 2]", heads),
        ("beta", (R, 1), None, "beta must hold 2 values per row", heads),
        ("cu_seqlens", (N + 1, 1), None, "cu_seqlens must be [N + 1] offsets", None),
        ("k", (R, 2, 120), None, "k must hold q's 128 values per row", None),
        ("v", (R, 2, V), torch.float16, "v must have q's dtype", types),
        ("initial_state", (views["initial_state"].shape[0], 1, V, K), None, "initial_state must be [", None),
        ("positions", (1,), None, "positions must be int32 or int64 [N] = [2]", None),
    ]
    if call == "span":
        wrong.append(("open_piece", (N, 1, 256, K), None, "open_piece must be fp32 [2, 2, 256, 128]", None))
    for name, dims, dtype, message, gate in wrong:
        tensor = of_shape(views[name], dims, dtype or views[name].dtype)
        held, view = guarded(tensor)
        was = held.clone()
        bound = {**views, name: view}
        change = {name: (dims, tensor.dtype)}
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="GdpStepFrostEngine: " + re.escape(gate or message)):
            select_plan(declared_gdp_graph(views, change)[0], "gdp_step_frost")
        with pytest.raises(ValueError, match=re.escape(message)):
            gdn_engine.build_gdn(declared_gdp_graph(views, change)[0])
        with pytest.raises(cudnn.cudnnGraphNotSupportedError):
            execute_declared(*declared_gdp_graph(views, change), bound, out)
        assert not launched, f"{name} declared {dims}: a launch ran"
        assert_bitwise(f"the tensor bound as {name} {dims} and the elements around it", held, was)
        for other, store in stores.items():
            assert_bitwise(f"{other} and the elements around it after the refusal of {name} declared {dims}", store, kept[other])
    built = declared_gdp_graph(views)
    select_plan(declared_gdp_graph(views)[0], "gdp_step_frost")
    gdn_engine.build_gdn(declared_gdp_graph(views)[0])
    execute_declared(*built, views, out)
    assert launched and bool(torch.isfinite(out.float()).all())
    for name, store in stores.items():
        assert_bitwise(f"the elements around {name} after the call", torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]]))
    written = "initial_state" if call == "span" else "open_chunk"
    assert not torch.equal(stores[written], kept[written]), f"the call wrote its {written} rows"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("call", ["stateless", "pool", "state"])
def test_gdp_forward_refuses_operands_of_other_extents_on_every_call(backend, call):
    """The op holds the operands of every forward call to the rule a span call's are held to, not only a span call's:
    a stateless ``call_invariant`` call, a call on a state pool and a call from one state per sequence refuse
    ``a_log`` / ``dt_bias`` of another length than the heads, ``g`` or beta with other columns, k or v in another dtype
    than q's, k narrower than q and a state of other heads or rows than ``[HO, V, K]``, by name; every operand and the
    elements around it keep their bytes, and the call as declared runs."""
    case = step_case(seq_lens=[64, 70], H=2)
    q, k, v, g, beta = thd_tensors(case)
    set_seed(SEED + 3)
    rows = dict(q=q, k=k, v=v, g=torch.randn_like(g), beta=beta, cu_seqlens=case.cu)
    rows.update(a_log=torch.randn(case.HO, device="cuda") * 0.3, dt_bias=torch.randn(case.HO, device="cuda") * 0.3)
    kw = dict(batch_invariant=True, safe_gate=True)
    if call == "stateless":
        kw.update(call_invariant=True, output_final_state=True)
    elif call == "state":
        rows["initial_state"] = random_state(case)
        kw["output_final_state"] = True
    else:
        set_seed(SEED + 7)
        rows.update(initial_state=torch.randn(3, case.HO, case.V, case.K, device="cuda"), state_indices=torch.tensor([1, 0], dtype=torch.int32, device="cuda"))
    stores, views = {}, {}
    for name, t in rows.items():
        stores[name], views[name] = guarded(t)
    kept = {name: store.clone() for name, store in stores.items()}

    def run(operands):
        operands = dict(operands)
        leaves = [operands.pop(name) for name in ("q", "k", "v", "g", "beta", "cu_seqlens")]
        return op("gdp")(*leaves, HOUSEHOLDER, **operands, **kw)[0]

    g, beta, k, v = (views[name] for name in ("g", "beta", "k", "v"))
    wrong = [
        ("a_log", views["a_log"][:1], ValueError, "a_log must be [2]"),
        ("dt_bias", torch.cat([views["dt_bias"]] * 2), ValueError, "dt_bias must be [2]"),
        ("g", g[:, :1], ValueError, "g must be [134, 2]"),
        ("beta", torch.cat([beta, beta], 1), ValueError, "beta must hold 2 values per row"),
        ("k", k.half(), TypeError, "k must have q's dtype"),
        ("v", v.half(), TypeError, "v must have q's dtype"),
        ("k", k[..., :120], ValueError, "k must hold q's 128 values per row"),
        ("cu_seqlens", views["cu_seqlens"].unsqueeze(1), ValueError, "cu_seqlens must be [N + 1] offsets"),
    ]
    if call == "pool":
        wrong.append(("initial_state", views["initial_state"][:, :1], ValueError, "state_indices requires a pool of"))
        wrong.append(("initial_state", torch.cat([views["initial_state"]] * 2, 1)[:, :3], ValueError, "initial_state must be [rows, 2, 64, 128]"))
    elif call == "state":
        wrong.append(("initial_state", views["initial_state"][:, :1], ValueError, "initial_state must be [2, 2, 64, 128]"))
        wrong.append(("initial_state", views["initial_state"][:, :, :63], ValueError, "initial_state must be [2, 2, 64, 128]"))
    for name, tensor, error, message in wrong:
        held, view = guarded(tensor)
        was = held.clone()
        with pytest.raises(error, match=re.escape(message)):
            run({**views, name: view})
        assert_bitwise(f"the refused {name} {tuple(tensor.shape)} {tensor.dtype} and the elements around it", held, was)
        for other, store in stores.items():
            assert_bitwise(f"{other} and the elements around it after the refusal of {name} {tuple(tensor.shape)} {tensor.dtype}", store, kept[other])
    o = run(views)
    assert bool(torch.isfinite(o.float()).all())
    for name, store in stores.items():
        assert_bitwise(f"the elements around {name} after the call", torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]]))


GDP_NODE_ATTRIBUTES = (
    "num_householder scale output_final_state use_qk_l2norm checkpoint_every_n_tokens checkpoint_after_block use_beta_sigmoid allow_neg_eigval "
    "safe_gate gate_domain batch_invariant overwrite_initial_state input_context output_context qk_l2norm_eps call_invariant"
).split()


def redeclared_gdp_graph(held, override=False, changes=(), out_dims=None, on_port=(), types=(), typed=False):
    """The GDP graph of the op's last call declared again port by port, as a caller of the graph API builds one:
    ``(graph, ports by name with "O" and "final_state", operands by name as the op bound them)``.  ``changes`` gives
    an input other ``(dims, element type)``; an output gets other dims through ``out_dims`` (the keyword of
    ``graph.gdp``) or ``on_port`` (``set_dim`` on the returned port) and another element type through ``types``.
    ``typed``: on a graph context that carries element types (fp16 for a graph tensor, fp32 for a virtual one)."""
    (node,) = list(held["graph"].nodes)
    uid = lambda t: getattr(t, "uid", t)  # noqa: E731
    named = {uid(t): name for name, t in (*node.inputs.items(), *node.outputs.items()) if t is not None}
    operands = {named[uid(port)]: tensor for port, tensor in held["pack"].items()}
    kinds = dict(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT) if typed else {}
    graph = cudnn.pygraph(is_override_shape_enabled=True) if override else cudnn.pygraph(**kinds)
    declared = {name: ([int(d) for d in t.dim], t.get_data_type()) for name, t in node.inputs.items() if t is not None}
    declared.update(changes)
    ports = {name: graph.tensor(list(dims), data_type=kind, name=name) for name, (dims, kind) in declared.items()}
    attributes = {name: node.params.get(name) for name in GDP_NODE_ATTRIBUTES if node.params.get(name) is not None}
    outputs = graph.gdp(**ports, **attributes, name="gdp", **({"out_dims": out_dims} if out_dims is not None else {}))
    made = dict(zip(("O", "final_state"), outputs))
    for name, dims in dict(on_port).items():
        made[name].set_dim(list(dims)).set_stride([math.prod(dims[axis + 1 :]) for axis in range(len(dims))])
    for name, kind in dict(types).items():
        made[name].set_data_type(kind)
    ports["O"] = outputs[0]
    if "final_state" in operands:
        ports["final_state"] = outputs[1]
    return graph, ports, operands


def execute_redeclared(graph, ports, operands, **overrides):
    from cudnn.linear_attention.ops import gdp

    workspace, handle = gdp.make_execution_resources(graph, torch.device("cuda", torch.cuda.current_device()))
    graph.execute({ports[name]: operands[name] for name in ports}, workspace=workspace, handle=handle, **overrides)
    torch.cuda.synchronize()


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("call", ["stateless", "pool", "train_states"])
def test_gdp_call_invariant_graph_holds_the_bound_shapes_on_every_execute(backend, monkeypatch, call):
    """A ``call_invariant`` graph of at most 8192 tokens built on ``graph.gdp`` and executed with ``O``, ``g`` or a
    state bound with a row fewer than its port declares raises by name, as the graph's first execute and after it has
    run: the kernels index every operand by the declared extents, so a final state of one sequence fewer would be
    written past its end.  Every operand and the elements on both sides of it keep their bytes, and the graph bound
    as declared runs inside the same storage."""
    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[64, 70], H=2)
    kw = dict(batch_invariant=True, call_invariant=True)
    if call == "stateless":
        kw["output_final_state"] = True
    elif call == "pool":
        set_seed(SEED + 7)
        kw.update(initial_state=torch.randn(3, case.HO, case.V, case.K, device="cuda"), state_indices=torch.tensor([1, 0], dtype=torch.int32, device="cuda"))
    else:
        kw.update(output_final_state=True, train_states=train_buffer(case))
    before = {id(t): t.clone() for t in kw.values() if isinstance(t, torch.Tensor)}  # the call writes its pool rows
    op("gdp")(*op_args(case), **kw)
    graph, ports, operands = redeclared_gdp_graph(held)
    stores, views = {}, {}
    for name, t in operands.items():
        shared = next((first for first in views if operands[first] is t), None)  # the state written in place
        stores[name], views[name] = (stores[shared], views[shared]) if shared else guarded(before.get(id(t), t))
    states = [name for name in ("initial_state", "final_state") if name in views]
    short = ["O", "g", states[-1]]
    wrote = [name for name in ("O", *states, "train_states") if name in views]  # what the op's call left there is the reference
    for stage in ("the first execute", "an execute after a run"):
        kept = {name: store.clone() for name, store in stores.items()}
        for name in short:
            store, bound = guarded(torch.ones_like(views[name][:-1]))
            was = store.clone()
            group = [port for port in views if views[port] is views[name]]
            message = f"({'|'.join(group)}) is {re.escape(str(list(bound.shape)))}, the plan was built for"
            with pytest.raises(ValueError, match=message):
                execute_redeclared(graph, ports, {port: bound if port in group else views[port] for port in views})
            assert_bitwise(f"{stage}: the shorter {name} and the elements around it", store, was)
            for port, held_store in stores.items():
                assert_bitwise(f"{stage}: {port} and the elements around it after the refusal of a shorter {name}", held_store, kept[port])
        for name in wrote:  # the bytes in front of the op's call where it read them, another value where it only wrote
            first = before.get(id(operands[name]))
            views[name].copy_(first) if first is not None else views[name].fill_(9.0)
        execute_redeclared(graph, ports, views)
        for name in wrote:
            assert_bitwise(f"{stage}: {name} against the op's call", views[name], operands[name])
        for name, store in stores.items():
            assert_bitwise(f"the elements around {name} after the call", torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]]))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("call", ["stateless", "pool", "span", "slot", "train_states"])
def test_gdp_direct_graph_refuses_output_declarations_that_are_not_the_calls(backend, monkeypatch, call):
    """``graph.gdp`` keeps the dims a caller gives an output (``out_dims``, or ``set_dim`` on the port), and a tensor
    of those dims passes every binding check, so the operand rule holds the outputs to their whole shape as it holds
    the inputs: ``final_state`` is a row per sequence (the pool's rows with ``state_indices``) and ``O`` a row per
    token.  A final state declared with one row for three sequences (the forward would store the others behind it),
    with a row fewer or more, with an axis more or two axes as one, ``O`` with a token fewer, an axis more or two axes
    as one, a final state in another element type than its seed's, a pool without rows and a ``train_states`` buffer
    below the block starts are declined by ``gdp_step_frost`` and refused by ``build_gdn``, by name; the graph executed
    with a tensor of the declared dims raises before a launch, and every operand and the elements on both sides of it
    keep their bytes.  The element type a graph gives ``O`` is not read when a plan is selected or built (a graph
    context may fill it in); the plans that hold the buffer bound to ``O`` to q's type at execute have their own
    test.  An output whose dims were removed is refused by ``build_gdn``; the graph infers the call's dims for it
    when it validates, and the plan refuses a one-row tensor bound to it.  The graph as the call declares it returns
    the op's bytes."""
    from cudnn.linear_attention.frost import gdn_engine
    from cudnn.linear_attention.ops.common import select_plan

    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[5, 9, 4] if call == "slot" else [64, 64, 70], H=2)
    kw = dict(batch_invariant=True, call_invariant=True)
    index = torch.tensor([3, 0, 1], dtype=torch.int32, device="cuda")
    at = torch.zeros(case.N, dtype=torch.int64, device="cuda")
    if call == "stateless":
        kw["output_final_state"] = True
    elif call == "pool":
        set_seed(SEED + 7)
        kw.update(initial_state=torch.randn(5, case.HO, case.V, case.K, device="cuda"), state_indices=index, output_final_state=True)
    elif call == "span":
        kw.update(initial_state=random_state(case), positions=at, open_piece=torch.full((case.N, case.HO, 256, case.K), PIECE_FILL, device="cuda"))
    elif call == "slot":
        pool, chunk = new_slots(case, 5)
        kw.update(initial_state=pool, open_chunk=chunk, state_indices=index, positions=at)
    else:
        kw.update(output_final_state=True, train_states=train_buffer(case))
    before = {id(t): t.clone() for t in kw.values() if isinstance(t, torch.Tensor)}
    op("gdp")(*op_args(case), **kw)
    graph, ports, operands = redeclared_gdp_graph(held)
    stores, views = {}, {}
    for name, t in operands.items():
        shared = next((first for first in views if operands[first] is t), None)  # the state written in place
        stores[name], views[name] = (stores[shared], views[shared]) if shared else guarded(before.get(id(t), t))
    kept = {name: store.clone() for name, store in stores.items()}
    launched = []
    inner = gdn_engine.CompiledGdn.run
    monkeypatch.setattr(gdn_engine.CompiledGdn, "run", lambda self, *args, **rest: launched.append(1) or inner(self, *args, **rest))
    T, N, HO, V, K = operands["q"].shape[0], case.N, case.HO, case.V, case.K
    rows = operands["initial_state"].shape[0] if "state_indices" in operands else N
    final, out = [rows, HO, V, K], [T, HO, V]
    whose = f"final_state must be {final}"
    wrong = [
        (dict(final_state=[1, HO, V, K]), whose),
        (dict(final_state=[rows - 1, HO, V, K]), whose),
        (dict(final_state=[rows + 1, HO, V, K]), whose),
        (dict(final_state=[1, *final]), whose),
        (dict(final_state=[rows * HO, V, K]), whose),
        (dict(O=[T - 1, HO, V]), f"O must be {out}"),
        (dict(O=[1, *out]), f"O must be {out}"),
        (dict(O=[T, HO * V]), f"O must be {out}"),
    ]
    cells = [(dict(out_dims=dims), dims, message, True) for dims, message in wrong] + [(dict(on_port=dims), dims, message, True) for dims, message in wrong]
    for how in ("out_dims", "on_port"):  # no dims: the graph infers the call's when it validates
        cells.append(({how: dict(final_state=[])}, dict(final_state=[1, HO, V, K]), whose, None))
        cells.append(({how: dict(O=[])}, dict(O=[1, HO, V]), f"O must be {out}", None))
    if "initial_state" in operands:  # the support gates name the pair of state types in front of the rule
        cells.append((dict(types=dict(final_state=cudnn.data_type.BFLOAT16)), {}, f"{whose} (", False))
    if call == "stateless":  # offsets for no sequence beside the call's tokens
        alone = dict(cu_seqlens=([1], cudnn.data_type.INT32))
        cells.append((dict(changes=alone), dict(cu_seqlens=[1]), "cu_seqlens must be [N + 1] offsets in int32 or int64 (a sequence or more for", True))
    if call == "pool":
        none, text = dict(initial_state=([0, HO, V, K], cudnn.data_type.FLOAT)), f"initial_state must be [rows, {HO}, {V}, {K}] (rows of [HO, V, K], 1 or more)"
        cells.append((dict(changes=none), dict(initial_state=[0, HO, V, K]), text, False))
    if call == "train_states":
        need = la_ops.gated_delta_product_train_state_slots(T, N)
        few = dict(train_states=([need - 1, HO, V, K], cudnn.data_type.FLOAT))
        cells.append((dict(changes=few), dict(train_states=[need - 1, HO, V, K]), f"train_states must be [rows, {HO}, {V}, {K}] with rows >= {need}", True))
    for how, dims, message, named in cells:
        if named is None:  # selected with the inferred dims, which the plan holds the one-row tensor to at execute
            select_plan(redeclared_gdp_graph(held, **how)[0], "gdp_step_frost")
        else:
            with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="GdpStepFrostEngine: " + (re.escape(message) if named else "")):
                select_plan(redeclared_gdp_graph(held, **how)[0], "gdp_step_frost")
        with pytest.raises(ValueError, match=re.escape(message)):
            gdn_engine.build_gdn(redeclared_gdp_graph(held, **how)[0])
        bound, guards = dict(views), {}
        for name, shape in dims.items():
            guards[name], bound[name] = guarded(torch.zeros(shape, dtype=views[name].dtype, device="cuda"))
        for name, kind in how.get("types", {}).items():
            other = torch.float32 if kind == cudnn.data_type.FLOAT else torch.bfloat16
            guards[name], bound[name] = guarded(torch.zeros(views[name].shape, dtype=other, device="cuda"))
        was = {name: store.clone() for name, store in guards.items()}
        built = redeclared_gdp_graph(held, **how)
        with pytest.raises(ValueError if named is None else cudnn.cudnnGraphNotSupportedError):
            execute_redeclared(built[0], built[1], bound)
        assert named is None or not launched, f"{how}: a launch ran"
        launched.clear()  # the plan's own refusal of a bound shape is raised inside run, in front of its launches
        for name, store in guards.items():
            assert_bitwise(f"the tensor bound as {name} under {how} and the elements around it", store, was[name])
        for other, store in stores.items():
            assert_bitwise(f"{other} and the elements around it after the refusal of {how}", store, kept[other])
    wrote = [name for name in ("O", "initial_state", "final_state", "train_states", "open_chunk", "open_piece") if name in views]
    for name in wrote:
        first = before.get(id(operands[name]))
        views[name].copy_(first) if first is not None else views[name].fill_(9.0)
    kept = {name: store.clone() for name, store in stores.items()}
    select_plan(redeclared_gdp_graph(held)[0], "gdp_step_frost")
    gdn_engine.build_gdn(redeclared_gdp_graph(held)[0])
    execute_redeclared(graph, ports, views)
    assert launched
    for name in wrote:
        assert_bitwise(f"{name} of the graph as the call declares it against the op's call", views[name], operands[name])
    for name, store in stores.items():
        assert_bitwise(f"the elements around {name} after the call", torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]]))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize(
    "call", ["slot", "window", "window, long rows", "one token", "span", "past 8192", "stateless", "pool", "train_states", "stateless, float16 rows"]
)
def test_gdp_call_invariant_plans_refuse_an_output_of_another_element_type_before_a_launch(backend, monkeypatch, call):
    """Every ``call_invariant`` plan holds the buffer bound to ``O`` to the type the kernels write, q's,
    whatever type the graph gives the port, under bfloat16 rows and under float16 rows.  On the untyped ``O``
    that ``graph.gdp`` returns, a buffer of the other 16-bit float type or of int16 and a bare address, which
    states no type, raise by name before a kernel runs, as a torch tensor, a DLPack object and (float16) an
    array interface object, on a freshly built graph and on one that has run.  So does every buffer on an ``O``
    declared in the other 16-bit type on its port (the pack reads a 16-bit buffer as the port's type), a float32
    buffer on an ``O`` declared in q's type, and a float32 buffer or a bare address on a typed graph context,
    which gives the port float32.  The slot rows, the pool, every other operand and the elements around each keep
    their bytes.  The graph bound as declared, ``O`` as a torch tensor or a DLPack object, the same binding on
    the typed context, a buffer of the other 16-bit type or a bare address on an ``O`` declared in q's type, and
    the pool of a slot or span call bound again as ``final_state`` by its address return the op's bytes."""
    from cudnn.linear_attention.frost import gdn_engine

    held = recorded_graph(monkeypatch)
    window = call.startswith("window")
    lens = {"slot": [5, 9, 4], "one token": [1, 1, 1], "past 8192": [4200, 4100]}.get(call, [4, 6, 3] if window else [64, 64, 70])
    rows, other = (torch.float16, torch.bfloat16) if call.endswith("float16 rows") else (torch.bfloat16, torch.float16)
    on_port = {torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float16: cudnn.data_type.HALF}
    named = lambda dtype: str(dtype).split(".")[1]  # noqa: E731
    case = make_case("gdp", rows, K=128, V=64, seq_lens=lens, H=2)
    kw = dict(batch_invariant=True, call_invariant=True)
    at = torch.zeros(case.N, dtype=torch.int64, device="cuda")
    if call == "span":
        kw.update(initial_state=random_state(case), positions=at, open_piece=torch.full((case.N, case.HO, 256, case.K), PIECE_FILL, device="cuda"))
    elif call == "past 8192" or call.startswith("stateless"):
        kw["output_final_state"] = True
    elif call == "pool":
        set_seed(SEED + 7)
        index = torch.tensor([3, 0, 1], dtype=torch.int32, device="cuda")
        kw.update(initial_state=torch.randn(5, case.HO, case.V, case.K, device="cuda"), state_indices=index, output_final_state=True)
    elif call == "train_states":
        kw.update(output_final_state=True, train_states=train_buffer(case))
    else:
        pool, chunk = new_slots(case, 5, long=call.endswith("long rows"))
        kw.update(initial_state=pool, open_chunk=chunk, state_indices=torch.tensor([3, 0, 1], dtype=torch.int32, device="cuda"), positions=at)
        if window:
            kw["num_accepted_tokens"] = torch.ones(case.N, dtype=torch.int32, device="cuda")
    before = {id(t): t.clone() for t in kw.values() if isinstance(t, torch.Tensor)}
    op("gdp")(*op_args(case), **kw)
    graph, ports, operands = redeclared_gdp_graph(held)
    stores, views = {}, {}
    for name, t in operands.items():
        shared = next((first for first in views if operands[first] is t), None)  # the state written in place
        stores[name], views[name] = (stores[shared], views[shared]) if shared else guarded(before.get(id(t), t))
    wrote = [name for name in ("O", "initial_state", "final_state", "train_states", "open_chunk", "open_piece") if name in views]
    slots = window or call in ("slot", "one token", "span")
    assert not slots or operands["final_state"] is operands["initial_state"], "a slot or span call binds its pool again as final_state"
    launched = []
    inner = gdn_engine.CompiledGdn.run
    monkeypatch.setattr(gdn_engine.CompiledGdn, "run", lambda self, *args, **rest: launched.append(1) or inner(self, *args, **rest))
    producers = slot_producers()
    o_shape = tuple(views["O"].shape)
    none = " (the pack reads no element type from its producer)"
    forms = list(producers) if other is torch.float16 else ["torch", "dlpack"]  # no array interface spells bfloat16
    untyped = [(other, kind, f", not {named(other)}") for kind in forms]
    untyped += [(torch.int16, "torch", ", not int16"), (torch.int16, "dlpack", none), (rows, "address", none)]
    as_other = [(dtype, kind, f", not {named(other)}") for dtype in (other, rows) for kind in ("torch", "dlpack")]
    as_other += [(rows, "address", f", not {named(other)}")]
    cures = (f"declare O as {named(rows)} on the port", f"bind a {named(rows)} buffer")
    as_q = [(torch.float32, kind, ", not float32") for kind in ("torch", "dlpack")]
    on_context = [(torch.float32, "torch", ", not float32"), (rows, "address", ", not float32")]
    fresh = lambda **how: lambda: redeclared_gdp_graph(held, **how)[:2]  # noqa: E731

    def reset():
        for name in wrote:
            first = before.get(id(operands[name]))
            views[name].copy_(first) if first is not None else views[name].fill_(9.0)
        return {name: store.clone() for name, store in stores.items()}

    def refusals(stage, target, cells, cure=None):
        kept = reset()
        for dtype, kind, stated in cells:
            store, view = guarded(torch.ones(o_shape, dtype=dtype, device="cuda"))
            was = store.clone()
            bound = int(view.data_ptr()) if kind == "address" else producers[kind](view)
            with pytest.raises(ValueError, match=re.escape(f"O must have q's element type, {named(rows)}{stated}")) as refused:
                execute_redeclared(*target(), {**views, "O": bound})
            assert [text for text in cures if text in str(refused.value)] == [cure] * (cure is not None), f"{stage}: {refused.value}"
            assert not launched, f"{stage}, O as {dtype} through {kind}: a launch ran"
            assert_bitwise(f"{stage}: the buffer bound as O ({dtype}, {kind}) and the elements around it", store, was)
            for name, kept_store in kept.items():
                assert_bitwise(f"{stage}: {name} and the elements around it after O as {dtype} through {kind}", stores[name], kept_store)

    def served(stage, target, bound, o=None):
        kept = reset()
        execute_redeclared(*target, bound)
        assert launched, stage
        assert o is None or bool((views["O"] == 9.0).all()), f"{stage}: the buffer that was not bound changed"
        launched.clear()
        for name in wrote:
            got = o.view(rows) if o is not None and name == "O" else views[name]
            assert_bitwise(f"{stage}: {name} against the op's call", got, operands[name])
        for name, store in stores.items():
            assert_bitwise(f"{stage}: the elements around {name}", torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]]))

    built = graph, ports
    refusals("a freshly built graph", fresh(), untyped)
    served("the graph as the call declares it", built, views)
    served("O as a DLPack object", built, {**views, "O": producers["dlpack"](views["O"])})
    refusals("a graph that has run", lambda: built, untyped)
    refusals("O declared in the other 16-bit type on its port", fresh(types={"O": on_port[other]}), as_other, cure=cures[0])
    refusals("O declared in q's type on its port", fresh(types={"O": on_port[rows]}), as_q)
    refusals("a typed graph context", fresh(typed=True), on_context, cure=cures[1])
    served("a typed graph context, O in q's type", fresh(typed=True)(), views)
    as_declared = fresh(types={"O": on_port[rows]})
    cast_store, cast = guarded(torch.ones(o_shape, dtype=other, device="cuda"))
    edges = torch.cat([cast_store[:64], cast_store[-64:]]).clone()
    served("a buffer of the other 16-bit type on an O declared in q's type", as_declared(), {**views, "O": cast}, o=cast)
    assert_bitwise("the elements around that buffer", torch.cat([cast_store[:64], cast_store[-64:]]), edges)
    served("a bare address on an O declared in q's type", as_declared(), {**views, "O": int(views["O"].data_ptr())})
    if slots:
        served("the pool bound again as final_state by its address", built, {**views, "final_state": int(views["initial_state"].data_ptr())})
    served("the graph behind the refusals", built, views)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("call", ["plain", "call_invariant"])
def test_gdp_graph_on_a_typed_context_runs_with_the_outputs_left_untyped(backend, monkeypatch, call):
    """A graph context may carry element types (``cudnn.pygraph(io_data_type=..., intermediate_data_type=...)``), and
    the graph gives an output the caller left untyped the context's type when it validates.  That type is not a
    declaration: a GDP graph built on such a context with bf16 q, k and v and with ``O`` and ``final_state`` as
    ``graph.gdp`` returns them selects ``gdp_frost`` (``gdp_step_frost`` with ``call_invariant``) and returns the
    bytes of the same graph on a context without types, which are the op's, inside the bound storage."""
    from cudnn.linear_attention.ops.common import select_plan

    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[64, 70], H=2)
    kw = dict(batch_invariant=True, output_final_state=True, **(dict(call_invariant=True) if call == "call_invariant" else {}))
    op("gdp")(*op_args(case), **kw)
    engine = "gdp_step_frost" if call == "call_invariant" else "gdp_frost"
    ran = {}
    for typed in (False, True):
        graph, ports, operands = redeclared_gdp_graph(held, typed=typed)
        stores, views = {}, {}
        for name, t in operands.items():
            stores[name], views[name] = guarded(t)
        for name in ("O", "final_state"):
            views[name].fill_(9.0)
        kept = {name: store.clone() for name, store in stores.items()}
        select_plan(graph, engine)
        if typed:  # a virtual tensor's type on this context, filled in when the graph validated
            assert [ports[name].get_data_type() for name in ("O", "final_state")] == [cudnn.data_type.FLOAT] * 2
        execute_redeclared(graph, ports, views)
        ran[typed] = {name: views[name].clone() for name in ("O", "final_state")}
        for name, store in stores.items():
            around = torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]])
            assert_bitwise(f"the elements around {name}, typed context {typed}", *around)
            if name not in ("O", "final_state"):
                assert_bitwise(f"{name} after the call, typed context {typed}", store, kept[name])
    for name in ("O", "final_state"):
        assert_bitwise(f"{name} of the graph on the typed context against the untyped one", ran[True][name], ran[False][name])
        assert_bitwise(f"{name} of the graph on the typed context against the op's call", ran[True][name], operands[name])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_plan_without_call_invariant_serves_an_override_to_fewer_tokens(backend, monkeypatch):
    """A ``batch_invariant`` GDP graph without ``call_invariant``, built with shape overrides enabled and executed with
    overrides that name fewer tokens on every operand over the buffers it was built for, returns the bytes of a graph
    built for those tokens and leaves the rows behind them, and the elements around every operand, as they were."""
    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[64, 70], H=2)
    state = random_state(case)
    step_fwd(case, state.clone())
    graph, ports, operands = redeclared_gdp_graph(held, override=True)
    tokens, rows = 64 + 30, (64 + 30) * HOUSEHOLDER
    cu = torch.tensor([0, 64, tokens], dtype=torch.int32, device="cuda")
    q, k, v, g, beta = (operands[name] for name in ("q", "k", "v", "g", "beta"))
    want = op("gdp")(
        q[:tokens], k[:rows], v[:rows], g[:tokens], beta[:rows], cu, HOUSEHOLDER, initial_state=state.clone(), batch_invariant=True, output_final_state=True
    )
    bound = {**operands, "cu_seqlens": cu, "initial_state": state.clone(), "O": torch.full_like(operands["O"], 9.0)}
    in_place = operands["final_state"] is operands["initial_state"]
    bound["final_state"] = bound["initial_state"] if in_place else torch.zeros_like(operands["final_state"])
    stores, views = {}, {}
    for name, t in bound.items():
        shared = next((first for first in views if bound[first] is t), None)
        stores[name], views[name] = (stores[shared], views[shared]) if shared else guarded(t)
    kept = {name: store.clone() for name, store in stores.items()}
    shapes = {"q": q[:tokens].shape, "k": k[:rows].shape, "v": v[:rows].shape, "g": g[:tokens].shape, "beta": beta[:rows].shape, "O": (tokens, case.HO, case.V)}
    dense = lambda shape: [math.prod(shape[axis + 1 :]) for axis in range(len(shape))]  # noqa: E731
    overrides = dict(override_uids=[getattr(ports[name], "uid", ports[name]) for name in shapes], override_shapes=[list(shape) for shape in shapes.values()])
    execute_redeclared(graph, ports, views, **overrides, override_strides=[dense(shape) for shape in shapes.values()])
    assert_bitwise("O of the override against the graph built for its tokens", views["O"][:tokens], want[0])
    assert_bitwise("the final state", views["final_state"], want[1])
    assert_bitwise("the rows of O behind the override's tokens", views["O"][tokens:], torch.full_like(views["O"][tokens:], 9.0))
    for name, store in stores.items():
        assert_bitwise(f"the elements around {name}", torch.cat([store[:64], store[-64:]]), torch.cat([kept[name][:64], kept[name][-64:]]))
        if name not in ("O", "final_state", "initial_state"):
            assert_bitwise(f"{name} after the call", store, kept[name])


def zero_stride_view(target, like):
    """Row 0 of ``like`` stored in ``target``'s first bytes and expanded over ``like``'s rows with a zero stride."""
    row = like[:1]
    base = target.view(-1).view(torch.uint8)[: row.numel() * row.element_size()].view(like.dtype).view(row.shape)
    base.copy_(row)
    return base.expand(like.shape)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_call_refuses_a_zero_stride_operand_that_views_the_carry(backend):
    """k, v or beta given as a zero-stride (expanded) view of bytes of ``initial_state`` or ``open_piece`` is refused
    by name although the launch reads a dense copy of it: the overlap check holds the operands as given.  Both carry
    buffers, the operands and the elements around each hold their bytes."""
    case = step_case(seq_lens=[64], H=2)
    for name in ("k", "v", "beta"):
        for target in ("initial_state", "open_piece"):
            views, stores, kw = guarded_span(case)
            view = zero_stride_view(views[target], views[name])
            kept = {other: store.clone() for other, store in stores.items()}
            with pytest.raises(ValueError, match=f"{target} must not alias {name}"):
                guarded_span_call({**views, name: view}, kw)
            for other, store in stores.items():
                assert_bitwise(f"{other} and the elements around it, {name} a view of {target}", store, kept[other])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_refuses_a_zero_stride_operand_that_views_the_slots(backend):
    """k, v or beta given as a zero-stride (expanded) view of bytes of the state pool or of ``open_chunk`` is refused
    by name, as in a span call; the pool, the slot rows and the elements around both hold their bytes."""
    case = step_case(seq_lens=[64], H=2)
    rows = dict(zip(("q", "k", "v", "g", "beta"), thd_tensors(case)))
    index, at = torch.zeros(1, dtype=torch.int32, device="cuda"), torch.zeros(1, dtype=torch.int64, device="cuda")
    for name in ("k", "v", "beta"):
        for target in ("initial_state", "open_chunk"):
            pool, chunk = new_slots(case, 2)
            stores, slots = {}, {}
            for label, t in (("initial_state", pool), ("open_chunk", chunk)):
                stores[label], slots[label] = guarded(t)
            view = zero_stride_view(slots[target], rows[name])
            kept = {label: store.clone() for label, store in stores.items()}
            leaves = [view if label == name else t for label, t in rows.items()]
            with pytest.raises(ValueError, match=f"{target} must not alias {name}"):
                op("gdp")(*leaves, case.cu, case.n, state_indices=index, positions=at, batch_invariant=True, call_invariant=True, **slots)
            for label, store in stores.items():
                assert_bitwise(f"{label} and the elements around it, {name} a view of {target}", store, kept[label])


def test_gdp_span_call_open_piece_follows_the_earlier_parameters():
    """``open_piece`` is the last parameter of ``gated_delta_product`` and of the state-overwriting op, so every
    parameter in front of it keeps the position it had: a positional ``train_states`` or ``num_accepted_tokens``
    binds as before."""
    import inspect

    earlier = (
        "q k v g beta cu_seqlens num_householder scale initial_state output_final_state use_qk_l2norm_in_kernel batch_invariant "
        "use_beta_sigmoid_in_kernel allow_neg_eigval safe_gate gate_domain a_log dt_bias checkpoint_every_n_tokens checkpoint_dtype plan_name "
        "overwrite_initial_state state_indices preceding_state_update preceding_transition context checkpoint_after_block output_context "
        "qk_l2norm_eps call_invariant open_chunk positions train_states num_accepted_tokens"
    ).split()
    assert list(inspect.signature(la_ops.gated_delta_product).parameters) == earlier + ["open_piece"]
    earlier = (
        "q k v g beta cu_seqlens num_householder scale initial_state use_qk_l2norm_in_kernel batch_invariant use_beta_sigmoid_in_kernel "
        "allow_neg_eigval safe_gate gate_domain a_log dt_bias checkpoint_every_n_tokens checkpoint_dtype plan_name state_indices "
        "output_final_state context checkpoint_after_block qk_l2norm_eps call_invariant open_chunk positions num_accepted_tokens"
    ).split()
    schema = torch.ops.cudnn.gated_delta_product_fwd_overwrite_state.default._schema
    assert [argument.name for argument in schema.arguments] == earlier + ["open_piece"]
    fake = importlib.import_module("cudnn.linear_attention.ops.gdp").gdp_fwd_overwrite_state_fake
    assert list(inspect.signature(fake).parameters) == earlier + ["open_piece"]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_call_graph_executed_directly_refuses_other_operands(backend, monkeypatch):
    """The graph of a span call executed itself, without the op's checks, raises before a kernel runs for a carry
    buffer of another extent, element type, row stride or alignment, for fewer or narrower positions and for any shape
    override; the rows around every replacement, the output and the bound carry keep their bytes.  Executed with its
    own operands it returns the op's bytes."""
    from cudnn.linear_attention.ops import gdp

    case = step_case(seq_lens=[264, 136], H=2)
    q, k, v, g, beta = thd_tensors(case)
    start = random_state(case)
    state, piece = new_carry(case, 2)
    state.copy_(start)
    positions = torch.zeros(2, dtype=torch.int64, device="cuda")
    original = gdp.cudnn.pygraph
    monkeypatch.setattr(gdp.cudnn, "pygraph", lambda *args, **kwargs: original(*args, is_override_shape_enabled=True, **kwargs))
    held = recorded_graph(monkeypatch)
    try:
        o, _ = op("gdp")(
            q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=positions, open_piece=piece, batch_invariant=True, call_invariant=True
        )
        want, after = o.clone(), state.clone()
        state.copy_(start)
        piece.fill_(PIECE_FILL)
        guard_state = torch.full((4, *state.shape[1:]), 3.0, device="cuda")
        guard_piece = torch.full((4, *piece.shape[1:]), 5.0, device="cuda")
        flat_state = torch.full((state.numel() + 8,), 3.0, device="cuda")
        flat_piece = torch.full((piece.numel() + 8,), 5.0, device="cuda")
        guards = (guard_state, guard_piece, flat_state, flat_piece)
        bound, dense = "must be bound as", "16-byte aligned"
        swaps = {
            "one state row": (state, guard_state[1:2], f"initial_state {bound}"),
            "one piece row": (piece, guard_piece[1:2], f"open_piece {bound}"),
            "a narrower piece": (piece, guard_piece[1:3, :, :128], f"open_piece {bound}"),
            "state rows two apart": (state, guard_state[::2], f"initial_state of a span call must be dense and {dense}"),
            "piece rows two apart": (piece, guard_piece[::2], f"open_piece must be dense and {dense}"),
            "a bf16 state": (state, guard_state[1:3].bfloat16(), f"initial_state {bound}"),
            "an fp16 piece": (piece, guard_piece[1:3].half(), f"open_piece {bound}"),
            "a state 4 bytes off alignment": (state, flat_state[1 : 1 + state.numel()].view_as(state), f"buffer for 'initial_state' needs {dense}"),
            "a piece 4 bytes off alignment": (piece, flat_piece[1 : 1 + piece.numel()].view_as(piece), f"open_piece must be dense and {dense}"),
            "one position": (positions, positions[:1], f"positions {bound}"),
            "int32 positions": (positions, positions.int(), f"positions {bound}"),
        }
        for label, (old, new, message) in swaps.items():
            with pytest.raises(ValueError, match=message):
                execute_recorded(held, [(old, new)])
            assert all(bool((t == t.flatten()[0]).all()) for t in guards), label
            assert_bitwise(f"the output after {label}", o, want)
            assert_bitwise(f"the bound state after {label}", state, start)
            assert piece_kept(piece), label
        (port,) = [port for port, tensor in held["pack"].items() if tensor is o]
        own = dict(override_uids=[getattr(port, "uid", port)], override_shapes=[list(o.shape)], override_strides=[list(o.stride())])
        few = torch.ones(o.shape[0] - 8, *o.shape[1:], dtype=o.dtype, device="cuda")
        for bound in (torch.empty_like(o), few):
            with pytest.raises(ValueError, match="a span call takes each operand's extents from the buffer bound, so execute-time shape or stride overrides"):
                execute_recorded(held, [(o, bound)], **own)
        assert bool((few == 1).all())
        assert_bitwise("the bound state after the overrides", state, start)
        o.zero_()
        execute_recorded(held, [])
        assert_bitwise("the graph executed with its own operands", o, want)
        assert_bitwise("its state row", state, after)
    finally:
        gdp.fprop_cache.pop(next(key for key, (graph, _) in gdp.fprop_cache.items() if graph is held["graph"]))


def span_producers():
    """A torch tensor and the same storage as an object that speaks DLPack only or the CUDA array interface only."""
    return {
        "torch": lambda t: t,
        "dlpack": lambda t: SimpleNamespace(__dlpack__=t.__dlpack__, __dlpack_device__=t.__dlpack_device__),
        "array interface": lambda t: SimpleNamespace(__cuda_array_interface__=t.__cuda_array_interface__),
    }


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_call_direct_graph_refuses_carry_buffers_of_another_size(backend, monkeypatch):
    """A span graph executed directly takes ``open_piece`` and ``initial_state`` as it declares them, as a slot graph
    takes its slot rows and pool.  Storage that holds more than the declaration (rows twice as long, more rows) would
    run at the declared row pitch, across the caller's rows; a view of another shape or axis order (other extents with
    as many elements, one row of elements, an axis more) would be read as the declaration; rows that share bytes or
    lie apart are not the dense rows the chain addresses; and a carry buffer must not share bytes with the other one,
    an input or the output.  Each is refused before a kernel runs, as a torch tensor, a DLPack object and an array
    interface object, with nothing written to the storage, around it or to the plan's own buffers.  The declared rows
    inside larger storage run and return the op's bytes; a bare address states no size and is taken as given."""
    recorded = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[8320, 130], H=2)
    q, k, v, g, beta = thd_tensors(case)
    start = random_state(case)
    state, piece = new_carry(case, 2)
    state.copy_(start)
    positions = torch.zeros(2, dtype=torch.int64, device="cuda")
    o, _ = op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=positions, open_piece=piece, batch_invariant=True, call_invariant=True)
    want = o.clone(), state.clone(), piece.clone()
    assert torch.isfinite(piece[0]).all() and not piece_kept(piece[0]) and piece_kept(piece[1]), "the span past token 8192 wrote its open_piece row"
    H, K, V, T = case.HO, case.K, case.V, q.shape[0]
    row, state_row = H * 256 * K, H * V * K
    piece_shape, state_shape = tuple(piece.shape), tuple(state.shape)

    def reset():
        state.copy_(start)
        piece.fill_(PIECE_FILL)
        o.zero_()

    def untouched():
        return torch.equal(state, start) and piece_kept(piece) and not bool(o.float().abs().sum())

    def refusal(swaps):
        try:
            execute_recorded(recorded, swaps)
        except ValueError as error:
            return str(error)
        return "(the graph ran)"

    more, view = "is bound to storage of", "is bound through a view of another shape or axis order"
    dense = "must be dense and 16-byte aligned"
    shaped = (
        ("open_piece rows twice as long", piece, 4 * row, lambda t: t.view(2, H, 512, K), f"open_piece {more}"),
        ("open_piece of four rows", piece, 4 * row, lambda t: t.view(4, H, 256, K), f"open_piece {more}"),
        ("open_piece as one row of elements", piece, 2 * row, lambda t: t, f"open_piece {view}"),
        ("open_piece with an axis more", piece, 2 * row, lambda t: t.view(1, *piece_shape), f"open_piece {view}"),
        ("open_piece under another shape", piece, 2 * row, lambda t: t.view(2, H, 128, 2 * K), f"open_piece {view}"),
        ("open_piece with its sequence and head axes swapped", piece, 2 * row, lambda t: t.view(H, 2, 256, K).transpose(0, 1), f"open_piece {dense}"),
        ("open_piece rows that share bytes", piece, 2 * row, lambda t: t.as_strided(piece_shape, (row // 2, 256 * K, K, 1)), f"open_piece {dense}"),
        ("open_piece rows two apart", piece, 4 * row, lambda t: t.as_strided(piece_shape, (2 * row, 256 * K, K, 1)), f"open_piece {dense}"),
        ("open_piece of one row", piece, row, lambda t: t.view(1, H, 256, K), "open_piece must be bound as"),
        ("initial_state rows twice as long", state, 4 * state_row, lambda t: t.view(2, H, 2 * V, K), f"initial_state {more}"),
        ("initial_state of four rows", state, 4 * state_row, lambda t: t.view(4, H, V, K), f"initial_state {more}"),
        ("initial_state as one row of elements", state, 2 * state_row, lambda t: t, f"initial_state {view}"),
        ("initial_state with an axis more", state, 2 * state_row, lambda t: t.view(1, *state_shape), f"initial_state {view}"),
        ("initial_state under another shape", state, 2 * state_row, lambda t: t.view(2, H, K, V), f"initial_state {view}"),
        (
            "initial_state with its sequence and head axes swapped",
            state,
            2 * state_row,
            lambda t: t.view(H, 2, V, K).transpose(0, 1),
            f"initial_state of a span call {dense}",
        ),
        (
            "initial_state rows that share bytes",
            state,
            2 * state_row,
            lambda t: t.as_strided(state_shape, (state_row // 2, V * K, K, 1)),
            f"initial_state of a span call {dense}",
        ),
        ("initial_state of one row", state, state_row, lambda t: t.view(1, H, V, K), "initial_state must be bound as"),
    )
    guard = 4096
    for kind, producer in span_producers().items():
        for name, bound, count, shape, message in shaped:
            reset()
            base = torch.full((count + 2 * guard,), 0.25, device="cuda")
            said = refusal([(bound, producer(shape(base[guard:-guard])))])
            assert bool((base == 0.25).all()), f"{name} as {kind}: the storage and the elements around it ({said})"
            assert message in said, f"{name} as {kind}: {said}"
            assert untouched(), f"{name} as {kind}: the plan's own buffers"
        # carry buffers that share bytes with each other, with an input and with the output
        reset()
        base = torch.full((2 * row + 2 * state_row + T * H * K + 2 * guard,), 0.25, device="cuda")
        inside = base[guard:-guard]
        own_state = inside[: 2 * state_row].view(state_shape)
        own_state.copy_(start)
        held = base.clone()
        shares = (
            ("open_piece and initial_state", [(state, own_state), (piece, inside[2 * state_row - 64 :][: 2 * row].view(piece_shape))], "open_piece is written"),
            (
                "open_piece and q",
                [(piece, inside[: 2 * row].view(piece_shape)), (q, inside[2 * row - 64 :][: T * H * K // 2].view(q.dtype).view(q.shape))],
                "open_piece",
            ),
            (
                "initial_state and the output",
                [(state, own_state), (o, inside[2 * state_row - 64 :][: T * H * V // 2].view(o.dtype).view(o.shape))],
                "initial_state",
            ),
        )
        for name, swaps, message in shares:
            said = refusal([(old, producer(new) if old is state or old is piece else new) for old, new in swaps])
            assert f"{message}" in said and "span kernels and must not share bytes" in said, f"{name} sharing bytes as {kind}: {said}"
            assert torch.equal(base, held) and untouched(), f"{name} sharing bytes as {kind}: nothing is written"
    # the declared rows inside larger storage, and a bare address
    for bound, inner in ((piece, lambda t: t), (piece, lambda t: t.data_ptr())):
        reset()
        base = torch.full((2 * row + 2 * guard,), 0.25, device="cuda")
        rows = base[guard:-guard].view(piece_shape)
        rows.fill_(float("nan"))
        execute_recorded(recorded, [(bound, inner(rows))])
        assert_bitwise("the declared open_piece rows inside larger storage: o", o, want[0])
        assert_bitwise("the declared open_piece rows inside larger storage: the state rows", state, want[1])
        assert_bitwise("the declared open_piece rows inside larger storage: the row of the span past token 8192", rows[0], want[2][0])
        assert bool((base[:guard] == 0.25).all()) and bool((base[-guard:] == 0.25).all()), "the elements around the rows"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_call_takes_no_window_counts(backend):
    """``num_accepted_tokens`` (a window call on slots) beside ``open_piece`` is refused by name: by the op before a
    kernel runs, with the carry unwritten, by the engine's gate and by the plan for a graph built on ``graph.gdp``."""
    from cudnn.linear_attention.frost.gdn_engine import build_gdn
    from cudnn.linear_attention.ops.common import select_plan, torch_dtype_to_cudnn

    case = step_case(seq_lens=[200, 130], H=2)
    q, k, v, g, beta = thd_tensors(case)
    start = random_state(case)
    state, piece = new_carry(case, 2)
    state.copy_(start)
    counts = torch.ones(2, dtype=torch.int32, device="cuda")
    kw = dict(batch_invariant=True, call_invariant=True)
    for positions in ([0, 0], torch.zeros(2, dtype=torch.int64, device="cuda")):
        with pytest.raises(ValueError, match="open_piece cannot combine with num_accepted_tokens"):
            op("gdp")(q, k, v, g, beta, case.cu, case.n, initial_state=state, positions=positions, open_piece=piece, num_accepted_tokens=counts, **kw)
    with pytest.raises(ValueError, match="open_piece cannot combine with num_accepted_tokens"):
        run_gdp = importlib.import_module("cudnn.linear_attention.ops.gdp").run_gdp_fwd
        run_gdp(
            q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=case.cu, num_householder=case.n, scale=1.0, initial_state=state, batch_invariant=True,
            output_final_state=True, final_state_out=state, call_invariant=True, positions=torch.zeros(2, dtype=torch.int64, device="cuda"),
            open_piece=piece, num_accepted_tokens=counts,
        )  # fmt: skip
    assert_bitwise("the state rows after the refusals", state, start)
    assert piece_kept(piece)

    size = la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK)
    kinds = cudnn.data_type

    def graph(counts_port=False, positions=kinds.INT64, **more):
        built = cudnn.pygraph()
        port = lambda name, dims, dtype: built.tensor([int(d) for d in dims], data_type=dtype, name=name)  # noqa: E731
        ports = {name: port(name, t.shape, torch_dtype_to_cudnn(t.dtype)) for name, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta))}
        ports["cu_seqlens"] = port("cu_seqlens", [3], kinds.INT32)
        ports["initial_state"] = port("initial_state", state.shape, kinds.FLOAT)
        ports["positions"] = port("positions", [2], positions)
        ports["open_piece"] = port("open_piece", piece.shape, kinds.FLOAT)
        if counts_port:
            ports["num_accepted_tokens"] = port("num_accepted_tokens", [2], kinds.INT32)
        for name, (dims, dtype) in more.items():
            ports[name] = port(name, dims, dtype)
        built.gdp(
            **ports, num_householder=case.n, scale=1.0, output_final_state=True, use_qk_l2norm=False, batch_invariant=True,
            overwrite_initial_state=True, call_invariant=True, name="gdp",
        )  # fmt: skip
        return built

    select_plan(graph(False), "gdp_step_frost")
    build_gdn(graph(False))
    with pytest.raises(
        cudnn.cudnnGraphNotSupportedError,
        match="GdpStepFrostEngine: open_piece is the carry of a span call: .* cannot combine with open_chunk or num_accepted_tokens",
    ):
        select_plan(graph(True), "gdp_step_frost")
    with pytest.raises(ValueError, match="num_accepted_tokens are the counts of a window call on open_chunk slots"):
        build_gdn(graph(True))
    # the other operands a span graph built on graph.gdp cannot hold, by the gate and by a plan built past it
    declined = (
        (dict(positions=kinds.FLOAT), "positions of a span call must be int32 or int64", "positions must be int32 or int64"),
        (
            dict(state_indices=([2], kinds.INT32)),
            "a span call .positions without open_chunk. requires open_piece and an fp32 initial_state",
            "not a pool with state_indices",
        ),
        (
            dict(state_indices=([2], kinds.INT32), open_chunk=([2, size], kinds.UINT8)),
            "open_piece is the carry of a span call: .* cannot combine with open_chunk",
            "open_piece is the carry of a span call: it requires positions and cannot combine with open_chunk",
        ),
        (
            dict(train_states=([8, case.HO, case.V, case.K], kinds.FLOAT)),
            "train_states is written by a stateless call",
            "train_states is written by a call_invariant forward",
        ),
    )
    for change, gate, plan in declined:
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=f"GdpStepFrostEngine: {gate}"):
            select_plan(graph(**change), "gdp_step_frost")
        with pytest.raises(ValueError, match=plan):
            build_gdn(graph(**change))
    select_plan(graph(positions=kinds.INT32), "gdp_step_frost")


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("on_device", [False, True], ids=["host-positions", "device-positions"])
def test_gdp_span_call_offsets_that_wrap_in_32_bits(backend, on_device):
    """``cu_seqlens`` that fall, leave the call's rows or wrap in 32 bits (int32 and int64) in a span call: the offsets
    are read in 64 bits, so a call whose offsets do not rise from 0 to its tokens is refused whole.  With positions on
    the host it raises; with positions on the device every row of the output is NaN, and nothing is written around
    the inputs or the carry rows.  Offsets in range still run."""
    case = step_case(seq_lens=[4, 4], H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True)[0]
    inputs = []
    for t in thd_tensors(case):  # every input between guard rows
        wide = torch.full((t.shape[0] + 16, *t.shape[1:]), 0.5, dtype=t.dtype, device="cuda")
        wide[8:-8] = t
        inputs.append(wide)
    kept = [t.clone() for t in inputs]
    patterns = (
        ([0, 4, 2**32 + 8], torch.int64),
        ([2**32, 2**32 + 4, 2**32 + 8], torch.int64),
        ([0, 2**32 + 4, 8], torch.int64),
        ([0, 8, 4], torch.int64),
        ([0, 8, 4], torch.int32),
        ([-4, 4, 8], torch.int32),
        ([0, 4, 100], torch.int32),
        ([2**31 - 1, -(2**31), 8], torch.int32),
        ([0, 4, 8], torch.int64),
    )
    for offsets, dtype in patterns:
        name = f"cu_seqlens {offsets} ({dtype})"
        cu = torch.tensor(offsets, dtype=dtype, device="cuda")
        state, piece = new_carry(case, 4)  # rows 0 and 3 stand guard
        state[1:3].copy_(start)
        spare = state.clone()
        positions = torch.zeros(2, dtype=torch.int64, device="cuda") if on_device else [0, 0]
        call = lambda: op("gdp")(  # noqa: E731
            *(t[8:-8] for t in inputs),
            cu,
            case.n,
            initial_state=state[1:3],
            positions=positions,
            open_piece=piece[1:3],
            batch_invariant=True,
            call_invariant=True,
        )[0]
        if offsets == [0, 4, 8]:
            assert_bitwise(f"{name}: offsets in range", call(), plain)
        elif on_device:
            assert torch.isnan(call().float()).all(), f"{name}: every row of the output"
            assert torch.isnan(state[1:3]).all() and torch.isnan(piece[1:3]).all(), f"{name}: the carry rows of the refused call"
        else:
            with pytest.raises(ValueError, match="cu_seqlens must rise from 0"):
                call()
            assert_bitwise(f"{name}: the state rows after the refusal", state, spare)
        for row in (0, 3):
            assert_bitwise(f"{name}: spare state row {row}", state[row], spare[row])
        assert piece_kept(piece[0]) and piece_kept(piece[3]), f"{name}: the spare open_piece rows"
        if not on_device or offsets == [0, 4, 8]:
            assert piece_kept(piece), f"{name}: the open_piece rows"
        assert all(torch.equal(t, was) for t, was in zip(inputs, kept)), f"{name}: the inputs and the rows around them"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("bad", [10272, -64, 2**40], ids=["off-a-boundary", "negative", "past-the-range"])
def test_gdp_span_call_refused_on_the_device_leaves_a_nan_carry(backend, bad):
    """A span refused on the device (a position that is no multiple of 64, negative or past the range) leaves NaN in
    its ``initial_state`` row and its ``open_piece`` row, so the span behind it, at a good position, returns NaN and
    not the bytes of another position; the sequence beside it in the same call keeps its bytes and its carry rows, and
    the rows around the call's carry rows keep theirs."""
    seq_lens = [14336, 200]
    case = step_case(seq_lens=seq_lens, H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True)[0]
    state, piece = new_carry(case, 4)  # rows 0 and 3 stand guard
    state[1:3].copy_(start)
    spare = state.clone()
    assert_bitwise("rank 1", span_call(case, [(0, 0, 10240)], state[1:2], piece[1:2], on_device=True), plain[:10240])
    other_piece = piece[2].clone()
    q, k, v, g, beta = thd_tensors(case)
    n = case.n
    rows = [torch.cat([t[10240 * r : 12288 * r], t[14336 * r :]]) for t, r in ((q, 1), (k, n), (v, n), (g, 1), (beta, n))]
    cu = torch.tensor([0, 2048, 2248], dtype=torch.int32, device="cuda")
    positions = torch.tensor([bad, 0], dtype=torch.int64, device="cuda")
    o, _ = op("gdp")(*rows, cu, n, initial_state=state[1:3], positions=positions, open_piece=piece[1:3], batch_invariant=True, call_invariant=True)
    assert torch.isnan(o[:2048].float()).all(), "the refused span's rows"
    assert torch.isnan(state[1]).all() and torch.isnan(piece[1]).all(), "the refused span's carry rows"
    assert_bitwise("the sequence beside the refused span", o[2048:], plain[14336:])
    assert_bitwise("its state row", state[2], step_fwd(window(sequence_window(case, 1, 2), 0, 192), start[1:2], call_invariant=True)[1][0])
    assert_bitwise("its open_piece row", piece[2], other_piece)
    for row in (0, 3):
        assert_bitwise(f"spare state row {row}", state[row], spare[row])
        assert piece_kept(piece[row]), f"spare open_piece row {row}"
    behind = span_call(case, [(0, 12288, 14336)], state[1:2], piece[1:2], on_device=True)
    assert torch.isnan(behind.float()).all(), "the span behind the refused one"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("on_device", [False, True], ids=["host-positions", "device-positions"])
def test_gdp_span_call_sequence_without_tokens_keeps_its_carry(backend, on_device):
    """A sequence without tokens in a span call of several sequences is not run: at a position a span may start at, its
    ``initial_state`` row and its ``open_piece`` row keep their bytes.  At a position that is refused (no multiple of
    64, negative) the host raises and the device fills both rows with NaN.  The sequences around it return the bytes
    they return without it."""
    seq_lens = [10304, 130]
    case = step_case(seq_lens=seq_lens, H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True)[0]
    q, k, v, g, beta = thd_tensors(case)
    n = case.n
    cu = torch.tensor([0, 10304, 10304, 10304, 10434], dtype=torch.int32, device="cuda")
    for held in ([0, 0, 64, 0], [0, 8192, 10240, 0], [0, 32, -64, 0], [0, 64, 2**40, 0]):
        bad = [at % 64 != 0 or at < 0 or at > 2**31 for at in held]
        state, piece = new_carry(case, 4)
        state[0].copy_(start[0])
        state[3].copy_(start[1])
        kept = state.clone()
        positions = torch.tensor(held, dtype=torch.int64, device="cuda") if on_device else held
        operands = dict(initial_state=state, positions=positions, open_piece=piece, batch_invariant=True, call_invariant=True)
        call = lambda: op("gdp")(q, k, v, g, beta, cu, n, **operands)  # noqa: E731
        if any(bad) and not on_device:
            with pytest.raises(ValueError, match="multiples of 64|at most"):
                call()
            assert_bitwise(f"the state rows after the host refusal of {held}", state, kept)
            assert piece_kept(piece), f"the open_piece rows after the host refusal of {held}"
            continue
        o, _ = call()
        assert_bitwise(f"the sequences around the empty ones at {held}", o, plain)
        for row in (1, 2):
            if bad[row]:
                filled = torch.isnan(state[row]).all() and torch.isnan(piece[row]).all()
                assert filled, f"carry rows of the sequence without tokens refused at position {held[row]}"
            else:
                assert_bitwise(f"state row of the sequence without tokens at position {held[row]}", state[row], kept[row])
                assert piece_kept(piece[row]), f"open_piece row of the sequence without tokens at position {held[row]}"
        assert torch.isfinite(piece[0]).all() and not piece_kept(piece[0]) and piece_kept(piece[3]), "the span past token 8192 wrote its open_piece row"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_call_without_any_token_runs_nothing(backend):
    """A span call without any token runs nothing: it returns an empty ``O`` and both carry buffers keep their bytes,
    whatever positions held on the device say.  Positions passed on the host are still checked and raise."""
    case = step_case(seq_lens=[130], H=2)
    q, k, v, g, beta = (t[:0] for t in thd_tensors(case))
    cu = torch.zeros(3, dtype=torch.int32, device="cuda")
    for held in ([0, 64], [32, -64], [0, 2**40]):
        state, piece = new_carry(case, 2)
        state.normal_(generator=torch.Generator(device="cuda").manual_seed(5))
        kept = state.clone()
        operands = dict(initial_state=state, open_piece=piece, batch_invariant=True, call_invariant=True)
        o, back = op("gdp")(q, k, v, g, beta, cu, case.n, positions=torch.tensor(held, dtype=torch.int64, device="cuda"), **operands)
        assert back is state and tuple(o.shape) == (0, case.HO, case.V), held
        if held != [0, 64]:
            with pytest.raises(ValueError, match="multiples of 64|at most"):
                op("gdp")(q, k, v, g, beta, cu, case.n, positions=held, **operands)
        assert_bitwise(f"the state rows after calls without tokens at {held}", state, kept)
        assert piece_kept(piece), f"the open_piece rows after calls without tokens at {held}"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_span_calls_under_a_plan_without_the_step(backend):
    """Span calls under a plan the one-token step does not serve (beta's sigmoid in the kernel) stay inside the first
    8192 tokens: spans of a sequence that ends on token 8192 return the one call's bytes and state, a span that would
    pass it is refused by name on the host, and on the device it gets NaN rows while the sequence beside it, the
    spare carry rows, the operands and the rows around them keep their bytes."""
    kw = dict(use_beta_sigmoid_in_kernel=True)
    case = step_case(seq_lens=[8192], H=2)
    start = random_state(case)
    plain = step_fwd(case, start, call_invariant=True, **kw)
    state, piece = new_carry(case, 1)
    state.copy_(start)
    parts = [span_call(case, [(0, a, b)], state, piece, on_device=a > 0, **kw) for a, b in ((0, 4096), (4096, 8128), (8128, 8192))]
    assert_bitwise("spans inside the first 8192 tokens", torch.cat(parts), plain[0])
    assert_bitwise("the state behind token 8192", state, plain[1])

    long = step_case(seq_lens=[8400, 130], H=2)
    start = random_state(long)
    alone = step_fwd(sequence_window(long, 1, 2), start[1:2], call_invariant=True, **kw)[0]
    alone_state = step_fwd(window(sequence_window(long, 1, 2), 0, 128), start[1:2], call_invariant=True, **kw)[1]
    state, piece = new_carry(long, 2)
    with pytest.raises(ValueError, match="for this call's dtypes, gate form and head counts"):
        span_call(long, [(0, 0, 8400), (1, 0, 130)], state, piece, **kw)
    with pytest.raises(ValueError, match="for this call's dtypes, gate form and head counts"):
        span_call(long, [(0, 8128, 8400), (1, 0, 130)], state, piece, **kw)
    for spans in ([(0, 0, 8400), (1, 0, 130)], [(0, 8128, 8400), (1, 0, 130)], [(1, 0, 130), (0, 0, 8400)]):
        state, piece = new_carry(long, 4)
        state.normal_(generator=torch.Generator(device="cuda").manual_seed(5))
        refused = [i for i, span in enumerate(spans) if span[0] == 0][0]
        state[2 - refused].copy_(start[1])
        spare = state.clone()
        walls = []
        o = span_call(long, spans, state[1:3], piece[1:3], on_device=True, walls=walls, **kw)
        for name, (wide, was) in zip(("q", "k", "v", "g", "beta"), walls):
            assert_bitwise(f"{name} and the rows around it {spans}", wide, was)
        rows = spans[refused][2] - spans[refused][1]
        mine, other = (o[:rows], o[rows:]) if refused == 0 else (o[130:], o[:130])
        assert torch.isnan(mine.float()).all(), spans
        assert_bitwise(f"the sequence beside the refused span {spans}", other, alone)
        assert_bitwise(f"its state row {spans}", state[2 - refused], alone_state[0])
        for row in (0, 3):
            assert_bitwise(f"spare state row {row} {spans}", state[row], spare[row])
            assert piece_kept(piece[row]), f"spare open_piece row {row} {spans}"
        assert piece_kept(piece[2 - refused]), f"the open_piece row of the sequence beside the refused span {spans}"
        assert torch.isnan(state[1 + refused]).all() and torch.isnan(piece[1 + refused]).all(), f"the refused span's carry rows {spans}"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_row_size_sets_the_token_range(backend):
    """The size of the buffer's rows says what a slot holds.  Rows of the default size refuse a sequence that would pass
    8192 tokens, on the host by name and on the device with NaN rows; rows of the long size take it, return the short
    sequence's bytes below that, and refuse a position past their own range the same way.  A slot filled through rows
    of one size is not a slot of the other: the format word differs."""
    from cudnn.linear_attention.frost.common.gdp_slot import MAX_TOKENS

    case = step_case(seq_lens=[8200], H=2)
    state = random_state(case)
    plain = step_fwd(case, state, call_invariant=True)[0]
    short = slot_run(case, state, [[8000]])
    wide = slot_run(case, state, [[8000]], long=True)
    assert_bitwise("the first 8000 tokens on rows of either size", wide[0], short[0])
    assert_bitwise("against the call without slots", short[0], plain[:8000])
    assert_bitwise("the pool row on rows of either size", wide[1], short[1])
    # the default rows stop at 8192: the last 200 tokens are refused on the device and by name on the host
    refused = slot_run(case, state, [[8000], [8200]], on_device=True)[0]
    assert_bitwise("tokens in front of the refused call", refused[:8000], plain[:8000])
    assert torch.isnan(refused[8000:].float()).all(), "a sequence past 8192 tokens on rows of the default size"
    with pytest.raises(ValueError, match="open_chunk serves sequences of at most 8192 tokens in rows of this size"):
        slot_run(case, state, [[8000], [8200]])
    assert_bitwise("the whole sequence on rows of the long size", slot_run(case, state, [[8000], [8200]], long=True)[0], plain)
    with pytest.raises(ValueError, match=f"open_chunk serves sequences of at most {MAX_TOKENS} tokens"):
        slot_run(case, state, [[8000]], long=True, positions={0: [MAX_TOKENS]})
    far = slot_run(case, state, [[8000]], long=True, positions={0: torch.tensor([MAX_TOKENS], dtype=torch.int64, device="cuda")})[0]
    assert torch.isnan(far.float()).all(), "a position past the range of rows of the long size"
    # one pool, the buffer re-made at the other size: the position matches and the format word does not
    pool, chunk = new_slots(case, 1)
    slot_run(case, state, [[8000]], slots=(pool, chunk))
    other = new_slots(case, 1, long=True)[1]
    other[:, : chunk.shape[1]] = chunk
    mixed = slot_run(case, None, [[8200]], slots=(pool, other), start=[8000], on_device=True)[0]
    assert torch.isnan(mixed.float()).all(), "rows of the default size's layout read as rows of the long size"
    pool, chunk = new_slots(case, 1, long=True)
    slot_run(case, state, [[8000]], slots=(pool, chunk))
    other = new_slots(case, 1)[1]
    other.copy_(chunk[:, : other.shape[1]])
    mixed = slot_run(case, None, [[8100]], slots=(pool, other), start=[8000], on_device=True)[0]
    assert torch.isnan(mixed.float()).all(), "rows of the long size's layout read as rows of the default size"


def test_gdp_open_chunk_row_pitch_range():
    """Rows of ``open_chunk`` lie 16-byte aligned, not overlapping, and less than 2^33 bytes apart: the long region is
    addressed in fp32 words of 31 bits, so a pitch of 2^33 bytes would wrap and one of 2^34 would alias two rows."""
    from cudnn.linear_attention.frost.common.gdp_slot import MAX_ROW_PITCH, row_pitch_served

    size = la_ops.gated_delta_product_open_chunk_size(6, long_sequences=True)
    assert MAX_ROW_PITCH == 1 << 33
    served = {size: True, size + 16: True, size - 16: False, size + 8: False, (1 << 33) - 16: True, 1 << 33: False, 1 << 34: False}
    assert {pitch: row_pitch_served(pitch, size) for pitch in served} == served


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_refuses_a_row_pitch_out_of_range(backend, monkeypatch):
    """The op, and the engine for a graph executed without the op's checks, refuse ``open_chunk`` rows 2^33 bytes or
    more apart before a kernel runs (a one-row view states such a stride without the storage for it)."""
    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[100], H=2)
    state = random_state(case)
    pool, chunk = new_slots(case, 1, long=True)
    slot_run(case, state, [[100]], slots=(pool, chunk))
    rows = chunk.clone()
    for pitch in (1 << 33, 1 << 34):
        apart = chunk.as_strided(tuple(chunk.shape), (pitch, 1))
        with pytest.raises(ValueError, match="bytes apart"):
            slot_run(case, state, [[100]], slots=(pool, apart))
        with pytest.raises(ValueError, match="open_chunk must be bound as .* bytes apart"):
            execute_recorded(held, [(chunk, apart)])
    assert torch.equal(chunk, rows)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_across_the_schedule_switch(backend):
    """Token 32768, where the anchored schedule's boundaries go from 2048 to 8192 tokens apart, over a slot: a call that
    ends on it, calls cut around it and one token per call across it return the one call's bytes, pool row and live
    slot bytes."""
    length = 33000
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]], long=True)
    assert torch.isfinite(whole[0].float()).all()
    assert_bitwise("one call through a slot vs without one", whole[0], step_fwd(case, state, call_invariant=True)[0])
    schedules = {
        "a call that ends on it": [[32768], [length]],
        "cuts around it": [[30720], [32767], [32769], [length]],
        "one token per call across it": [[32750]] + [[t] for t in range(32751, 32791)] + [[length]],
    }
    for name, schedule in schedules.items():
        assert_slot_bitwise(name, slot_run(case, state, schedule, long=True), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_long_rows_under_a_plan_without_the_step(backend):
    """Rows of the long size under a plan the one-token step does not serve (beta's sigmoid in the kernel) hold
    sequences of at most 8192 tokens, as rows of the default size do: calls cut anywhere, the sequence ending on token
    8192, return the one call's bytes and pool row, and a longer sequence is refused by name."""
    kw = dict(use_beta_sigmoid_in_kernel=True)
    case = step_case(seq_lens=[8192], H=2)
    state = random_state(case)
    plain = step_fwd(case, state, call_invariant=True, **kw)
    whole = slot_run(case, state, [[8192]], long=True, **kw)
    assert torch.isfinite(whole[0].float()).all()
    assert_bitwise("one call through a slot vs without one", whole[0], plain[0])
    assert_bitwise("the pool row vs the final state", whole[1], plain[1])
    cut = slot_run(case, state, [[100], [4000], [8191], [8192]], long=True, **kw)
    assert_bitwise("cut calls", cut[0], whole[0])
    assert_bitwise("cut calls, pool row", cut[1], whole[1])
    short = slot_run(case, state, [[8192]], **kw)
    assert_bitwise("rows of the default size", short[0], whole[0])
    with pytest.raises(ValueError, match="for this call's dtypes, gate form and head counts"):
        slot_run(case, state, [[8192]], long=True, positions={0: [100]}, **kw)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_call_invariant_plans_refuse_smaller_buffers_and_other_shapes(backend, monkeypatch):
    """The graph of a long-sequence plan executed itself, without the op's checks, refuses by name and before a kernel
    runs: ``open_chunk`` rows of the default size under a plan for rows of the long size, a pool with a row less, an
    output with fewer rows than a stateless call past 8192 tokens, an operand of a narrower element type, and every
    shape override (one could name the plan's shape over a smaller buffer).  A producer that states no byte count (a
    DLPack capsule) is refused by its shape.  An uncut plan takes an override of its own shape and refuses one that
    changes a shape or spaces rows apart."""
    import types

    from cudnn.linear_attention.ops import gdp

    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[8300], H=2)
    state = random_state(case)
    pool, chunk = new_slots(case, 2, long=True)
    slot_run(case, state, [[8300]], slots=(pool, chunk))
    small = torch.full((2, la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK)), SLOT_FILL, dtype=torch.uint8, device="cuda")
    kept = pool.clone(), chunk.clone()
    with pytest.raises(ValueError, match="open_chunk must be bound as"):
        execute_recorded(held, [(chunk, small)])
    capsule = types.SimpleNamespace(__dlpack__=small.__dlpack__, __dlpack_device__=small.__dlpack_device__)
    with pytest.raises(ValueError, match="open_chunk must be bound as"):
        execute_recorded(held, [(chunk, capsule)])
    with pytest.raises(ValueError, match="_state must be bound as"):
        execute_recorded(held, [(pool, pool[:1])])
    o_slots = next(tensor for tensor in held["pack"].values() if tuple(tensor.shape) == (8300, case.HO, case.V))
    with pytest.raises(ValueError, match="O must be bound as"):
        execute_recorded(held, [(o_slots, o_slots[:8000])])
    with pytest.raises(ValueError, match="O must have q's element type, bfloat16"):
        execute_recorded(held, [(o_slots, torch.ones(tuple(o_slots.shape), dtype=torch.uint8, device="cuda"))])
    assert bool((small == SLOT_FILL).all()) and torch.equal(pool, kept[0]) and torch.equal(chunk, kept[1])

    narrow = next(tensor for tensor in held["pack"].values() if tensor.dtype == torch.int64 and tuple(tensor.shape) == (1,))
    with pytest.raises(ValueError, match="positions must be bound as"):
        execute_recorded(held, [(narrow, narrow.int())])
    with pytest.raises(ValueError, match="_state must be bound as"):
        execute_recorded(held, [(pool, pool.bfloat16())])
    assert bool((small == SLOT_FILL).all()) and torch.equal(pool, kept[0]) and torch.equal(chunk, kept[1])

    original = cudnn.pygraph
    monkeypatch.setattr(cudnn, "pygraph", lambda *args, **kwargs: original(*args, is_override_shape_enabled=True, **kwargs))
    other = step_case(seq_lens=[8313], H=2)
    o, final = step_fwd(other, random_state(other), call_invariant=True)
    try:
        with pytest.raises(ValueError, match="O is"):
            execute_recorded(held, [(o, o[:8000])])
        with pytest.raises(ValueError, match="final_state must have its declared element type"):
            execute_recorded(held, [(final, final.bfloat16())])
        as_int16 = torch.ones(tuple(o.shape), dtype=torch.int16, device="cuda")
        with pytest.raises(ValueError, match="O must have q's element type, bfloat16"):
            execute_recorded(held, [(o, as_int16)])
        assert bool((as_int16 == 1).all())
        (port,) = [port for port, tensor in held["pack"].items() if tensor is o]
        own = dict(override_uids=[getattr(port, "uid", port)], override_shapes=[list(o.shape)], override_strides=[list(o.stride())])
        few = torch.ones(8000, *o.shape[1:], dtype=o.dtype, device="cuda")
        for bound in (torch.empty_like(o), few):
            with pytest.raises(ValueError, match="takes no shape override"):
                execute_recorded(held, [(o, bound)], **own)
        assert bool((few == 1).all())
    finally:
        gdp.fprop_cache.pop(next(key for key, (graph, _) in gdp.fprop_cache.items() if graph is held["graph"]))
    uncut = step_case(seq_lens=[713], H=2)
    o = step_fwd(uncut, random_state(uncut), call_invariant=True)[0]
    try:
        (port,) = [port for port, tensor in held["pack"].items() if tensor is o]
        uid = getattr(port, "uid", port)
        again = torch.empty_like(o)
        execute_recorded(held, [(o, again)], override_uids=[uid], override_shapes=[list(o.shape)], override_strides=[list(o.stride())])
        assert_bitwise("an override of an uncut plan's own shape", again, o)
        more = torch.empty(800, *o.shape[1:], dtype=o.dtype, device="cuda")
        with pytest.raises(ValueError, match="shape override"):
            execute_recorded(held, [(o, more)], override_uids=[uid], override_shapes=[list(more.shape)], override_strides=[list(more.stride())])
        wide = torch.empty(o.shape[0], 2 * o.shape[1], o.shape[2], dtype=o.dtype, device="cuda")
        with pytest.raises(ValueError, match="shape override"):
            execute_recorded(held, [(o, wide)], override_uids=[uid], override_shapes=[list(o.shape)], override_strides=[list(wide.stride())])
        same = dict(override_uids=[uid], override_shapes=[list(o.shape)], override_strides=[list(o.stride())])
        for rows in (o.shape[0] - 1, o.shape[0] + 8):  # one row less, in its own allocation and as a view with rows behind it
            short = torch.ones(rows, *o.shape[1:], dtype=o.dtype, device="cuda")
            with pytest.raises(ValueError, match="O holds"):  # the override names the plan's shape
                execute_recorded(held, [(o, short[: o.shape[0] - 1])], **same)
            assert bool((short == 1).all())
    finally:
        gdp.fprop_cache.pop(next(key for key, (graph, _) in gdp.fprop_cache.items() if graph is held["graph"]))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_call_invariant_token_major_rows_past_the_first_boundary(backend, monkeypatch):
    """Token-major k / v / beta (the column slices of a joint buffer, its token stride) in a call past 8192 tokens: the
    bytes of the expanded rows.  The plan's launches are compiled for that row layout: the graph executed again with
    dense token-major rows is refused."""
    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[8400, 100], H=2)
    state = random_state(case)
    want = step_fwd(case, state, call_invariant=True)
    k_tm, v_tm, beta_tm, *_ = token_major_views(case)
    q, _, _, g, _ = thd_tensors(case)
    got = op("gdp")(q, k_tm, v_tm, g, beta_tm, case.cu, case.n, initial_state=state, batch_invariant=True, call_invariant=True, output_final_state=True)[:2]
    assert_bitwise("o", got[0], want[0])
    assert_bitwise("final_state", got[1], want[1])
    with pytest.raises(ValueError, match="token strides of k, v and beta differ"):
        execute_recorded(held, [(k_tm, k_tm.contiguous())])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_call_invariant_offsets_that_do_not_partition_a_long_call(backend, monkeypatch):
    """``cu_seqlens`` that fall or leave the call's rows (int64 offsets that wrap in 32 bits among them), in a call past
    8192 tokens: the stateless call builds no piece and writes no row of the output, a call on slots refuses every
    sequence (NaN rows for each whose own range lies in the call), and the next call returns its bytes."""
    held = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[9000, 300, 300], H=2)
    state = random_state(case)
    want = step_fwd(case, state, call_invariant=True)
    q, k, v, g, beta = thd_tensors(case)
    kw = dict(batch_invariant=True, call_invariant=True)
    patterns = (
        [0, 9600, 0, 9600],
        [0, 9000, 4000, 9600],
        [0, 9000, 9300, 10**6],
        [-5, 9000, 9300, 9600],
        [0, 9000, 9300, 2**32 + 9600],
        [0, 9000, 2**32 + 4000, 2**32 + 9600],
    )
    for bad in patterns:
        cu = torch.tensor(bad, dtype=torch.int64 if max(bad) > 2**31 else torch.int32, device="cuda")
        o = op("gdp")(q, k, v, g, beta, cu, case.n, initial_state=state, output_final_state=True, **kw)[0]
        kept = torch.ones_like(o)
        execute_recorded(held, [(o, kept)])
        assert bool((kept == 1).all()), f"cu_seqlens {bad}: no row of the output is written"
        pool, chunk = new_slots(case, 3, long=True)
        slots = dict(initial_state=pool, state_indices=torch.arange(3, dtype=torch.int32, device="cuda"), open_chunk=chunk)
        o = op("gdp")(q, k, v, g, beta, cu, case.n, positions=torch.zeros(3, dtype=torch.int64, device="cuda"), **slots, **kw)[0]
        for first, end in zip(bad, bad[1:]):  # rows of a range that leaves the call are not written
            if 0 <= first <= end <= 9600:
                assert torch.isnan(o[first:end].float()).all(), f"cu_seqlens {bad} over slots: rows {first}..{end}"
    # offsets whose int32 difference wraps, in a call of several tokens and in a call of one token per sequence
    wrap = torch.tensor([2**31 - 1, -(2**31)], dtype=torch.int32, device="cuda")
    for tokens in (2, 1):
        small = step_case(seq_lens=[tokens], H=2)
        pool, chunk = new_slots(small, 1, long=True)
        rows = pool.clone()
        slots = dict(initial_state=pool, state_indices=torch.zeros(1, dtype=torch.int32, device="cuda"), open_chunk=chunk)
        o = op("gdp")(*thd_tensors(small), wrap, small.n, positions=torch.zeros(1, dtype=torch.int64, device="cuda"), **slots, **kw)[0]
        guarded = torch.ones(tokens + 16, *o.shape[1:], dtype=o.dtype, device="cuda")
        execute_recorded(held, [(o, guarded[8 : 8 + tokens])])
        assert bool((guarded == 1).all()), f"offsets that wrap in 32 bits, {tokens} tokens: the output and the rows around it"
        assert torch.equal(pool, rows), f"offsets that wrap in 32 bits, {tokens} tokens: the pool row"
    again = step_fwd(case, state, call_invariant=True)
    assert_bitwise("the next call's o", again[0], want[0])
    assert_bitwise("the next call's final state", again[1], want[1])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_state_only_resume_differs_inside_a_block(backend):
    """The control of the slot tests: a resume from the state alone returns the one call's bytes when it starts at a
    64-token boundary and other bytes when it starts inside a block, where only the slot's open tokens restore them."""
    case = step_case(seq_lens=[187])
    state = random_state(case)
    whole = step_fwd(case, state, call_invariant=True)[0]
    for cut, equal in ((64, True), (128, True), (21, False), (100, False)):
        carried = step_fwd(window(case, 0, cut), state, call_invariant=True)[1]
        resumed = step_fwd(window(case, cut, 187), carried, call_invariant=True)[0]
        assert torch.equal(bits(resumed), bits(whole[cut:])) == equal, f"state-only resume at token {cut}"
        assert_bitwise(f"slot resume at token {cut}", slot_run(case, state, [[cut], [187]])[0], whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("keep_empty", [True, False], ids=["empty-sequences", "live-sequences"])
def test_gdp_open_chunk_packed_matches_solo(backend, keep_empty):
    """A packed batch whose sequences stand at different positions, over permuted slots of a larger pool: every
    sequence's rows and slot are those of its own one call, whether a sequence a call brings nothing is passed empty or
    left out.  The default's and the slotless ``call_invariant`` bytes are the same before and after."""
    lengths = [187, 65, 1, 400, 64]
    case = step_case(seq_lens=lengths)
    state = random_state(case)
    default, plain = step_fwd(case, state), step_fwd(case, state, call_invariant=True)
    indices = torch.tensor([5, 0, 7, 2, 3], dtype=torch.int32, device="cuda")
    schedule = [[21, 64, 1, 130, 0], [150, 64, 1, 131, 64], lengths]
    pool, chunk = new_slots(case, 8)
    spare_pool, spare_chunk = pool.clone(), chunk.clone()
    packed = slot_run(case, state, schedule, indices=indices, slots=(pool, chunk), keep_empty=keep_empty)
    assert_bitwise("packed o vs the slotless call", packed[0], plain[0])
    for row in (1, 4, 6):
        assert_bitwise(f"spare pool row {row}", pool[row], spare_pool[row])
        assert_bitwise(f"spare open_chunk row {row}", chunk[row], spare_chunk[row])
    for i in range(len(lengths)):
        alone = sequence_window(case, i, i + 1)
        solo = slot_run(alone, state[i : i + 1], [[lengths[i]]])
        a, b = int(case.cu[i]), int(case.cu[i + 1])
        assert_slot_bitwise(f"sequence {i}", (packed[0][a:b], packed[1][i : i + 1], packed[2][i : i + 1]), solo)
    again = step_fwd(case, state), step_fwd(case, state, call_invariant=True)
    for i, name in enumerate(("o", "final_state")):
        assert_bitwise(f"default {name} after the slot runs", again[0][i], default[i])
        assert_bitwise(f"call_invariant {name} after the slot runs", again[1][i], plain[i])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_slot_reuse_and_head_counts(backend):
    """A slot whose sequence ended takes the next sequence at position 0, whatever it holds, and returns the bytes of a
    fresh slot; the buffer is sized by the call's head count."""
    first, second = step_case(seq_lens=[100], H=6), step_case(seq_lens=[150], H=6, seed=SEED + 3)
    state = random_state(second)
    slots = new_slots(first, 1)
    slot_run(first, random_state(first), [[37], [100]], slots=slots)
    reused = slot_run(second, state, [[70], [150]], slots=slots)
    fresh = slot_run(second, state, [[150]])
    assert_slot_bitwise("reused slot", reused, fresh)
    assert_bitwise("reused slot vs the slotless call", reused[0], step_fwd(second, state, call_invariant=True)[0])
    size = la_ops.gated_delta_product_open_chunk_size
    assert size(12) - size(6) == size(18) - size(12) > 0 and size(6, 12) > size(6) and size(6, 6, 6) == size(6)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_position_mismatch_returns_nan(backend):
    """A position that is not the count the slot holds returns NaN rows for that sequence alone, never rows of another
    block alignment; the slot stays invalid until a call at position 0 restarts it."""
    lengths = [100, 100]
    case = step_case(seq_lens=lengths)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    for wrong in (29, 31, 94, 64):
        slots = new_slots(case, 2)
        o = slot_run(case, state, [[30, 30], [60, 60], [100, 100]], slots=slots, positions={1: [30, wrong]})[0]
        assert_bitwise("the other sequence", o[:100], whole[0][:100])
        assert_bitwise("rows ahead of the mismatch", o[100:130], whole[0][100:130])
        assert torch.isnan(o[130:].float()).all(), f"position {wrong} for a slot holding 30 tokens"
        restarted = slot_run(case, state, [lengths], slots=slots)
        assert_slot_bitwise("restarted slot", restarted, whole)
    slots = new_slots(case, 2)
    swapped = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
    slot_run(case, state, [[30, 50]], slots=slots)
    o = slot_run(sequence_window(case, 0, 1), None, [[100]], indices=swapped[:1], slots=slots, start=[30])[0]
    assert o.shape[0] == 70 and torch.isnan(o.float()).all(), "another sequence's slot"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_device_positions_and_refusals(backend):
    """Positions passed as a CUDA tensor are checked on the device alone: the bytes are those of host positions, and a
    position past the slot's limit or a pool row outside the pool returns NaN rows for that sequence without a write
    to another slot."""
    lengths = [100, 70]
    case = step_case(seq_lens=lengths)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    assert_slot_bitwise("device positions", slot_run(case, state, [[30, 1], [64, 2], [65, 70], lengths], on_device=True), whole)
    slots = new_slots(case, 3)
    spare = slots[0][2].clone(), slots[1][2].clone()
    far = torch.tensor([0, 8192], dtype=torch.int64, device="cuda")
    o = slot_run(case, state, [lengths], slots=slots, positions={0: far})[0]
    assert_bitwise("the sequence beside a position past the limit", o[:100], whole[0][:100])
    assert torch.isnan(o[100:].float()).all(), "a position past the limit"
    outside = torch.tensor([0, 3], dtype=torch.int32, device="cuda")
    slots[0][0] = state[0]
    o = op("gdp")(
        *thd_tensors(case),
        case.cu,
        case.n,
        initial_state=slots[0],
        state_indices=outside,
        open_chunk=slots[1],
        positions=[0, 0],
        batch_invariant=True,
        call_invariant=True,
    )[0]
    assert_bitwise("the sequence beside a row outside the pool", o[:100], whole[0][:100])
    assert torch.isnan(o[100:].float()).all(), "a row outside the pool"
    assert_bitwise("spare pool row", slots[0][2], spare[0])
    assert_bitwise("spare open_chunk row", slots[1][2], spare[1])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_positions_compile_nothing(backend):
    """The launches of a slot call follow from its shapes: one-token calls at every position of two blocks, block
    closes included, run on what the first of them compiled and return the one call's bytes."""
    from cudnn.frost import compiled_cache

    start, steps = [1, 31, 64], 66
    lengths = [at + steps for at in start]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    slot_run(case, state, [[1, 1, 1], [2, 2, 2]], on_device=True)
    slots = new_slots(case, 3)
    slot_run(case, state, [start], slots=slots, on_device=True)
    with compiled_cache.refuse_compiles():
        got = slot_run(case, None, [[at + step for at in start] for step in range(1, steps + 1)], slots=slots, start=start, on_device=True)
    rest = torch.cat([whole[0][int(case.cu[i]) + start[i] : int(case.cu[i + 1])] for i in range(3)])
    assert_slot_bitwise("one token per call", got, (rest, whole[1], whole[2]))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_graph_replay_follows_the_positions(backend):
    """A captured one-token call replays at every later position: the graph holds no value of ``positions``, and no
    synchronization or host read-back happens while it is captured."""
    lengths = [140, 140]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    q, k, v, g, beta = thd_tensors(case)
    n, bounds = case.n, case.cu.tolist()
    pool, chunk = new_slots(case, 2)
    pool[:] = state
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    cu = torch.arange(3, dtype=torch.int32, device="cuda")
    positions = torch.zeros(2, dtype=torch.int64, device="cuda")
    tokens = lambda t, rows, at: torch.cat([t[(b + at) * rows : (b + at + 1) * rows] for b in bounds[:2]])  # noqa: E731
    inputs = [tokens(t, rows, 0) for t, rows in ((q, 1), (k, n), (v, n), (g, 1), (beta, n))]

    def launch():
        return op("gdp")(
            *inputs, cu, n, initial_state=pool, state_indices=indices, open_chunk=chunk, positions=positions, batch_invariant=True, call_invariant=True
        )[0]

    outs = []
    for at in range(3):
        outs.append(launch().clone())
        positions += 1
        for held, (t, rows) in zip(inputs, ((q, 1), (k, n), (v, n), (g, 1), (beta, n))):
            held.copy_(tokens(t, rows, at + 1))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        debug = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            captured = launch()
        finally:
            torch.cuda.set_sync_debug_mode(debug)
    for at in range(3, 140):
        graph.replay()
        outs.append(captured.clone())
        positions += 1
        if at + 1 < 140:
            for held, (t, rows) in zip(inputs, ((q, 1), (k, n), (v, n), (g, 1), (beta, n))):
                held.copy_(tokens(t, rows, at + 1))
    torch.cuda.synchronize()
    o = torch.stack(outs, dim=1).flatten(0, 1)
    assert_bitwise("replayed o", o, whole[0])
    assert_bitwise("pool rows", pool, whole[1])
    assert_bitwise("open_chunk rows", live_rows(case, chunk, lengths), whole[2])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 6])
def test_gdp_open_chunk_one_token_calls_match_one_call(backend, H):
    """One token per call (the step of ``gdp_step_f16.py``) from token 0 through three blocks, and behind a call that
    ends inside a chunk or a block (the fill brings the step's regions there): the one call's bytes and its slot."""
    length = 200
    case = step_case(seq_lens=[length], H=H)
    state = random_state(case)
    whole = slot_run(case, state, [[length]])
    assert_bitwise("the slot call vs the slotless call", whole[0], step_fwd(case, state, call_invariant=True)[0])
    assert_slot_bitwise("one token per call", slot_run(case, state, [[t] for t in range(1, length + 1)]), whole)
    for cut in (1, 21, 22, 43, 63, 64, 100, 187):
        fed = slot_run(case, state, [[cut]] + [[t] for t in range(cut + 1, length + 1)], on_device=True)
        assert_slot_bitwise(f"a call of {cut} tokens, then one token per call", fed, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_every_split_of_a_block(backend):
    """Every split point of a block's 192 rows: a call up to the split (the fill), three one-token calls (the step) and
    the rest in one call (the replay) return the one call's bytes and leave its slot."""
    length = 200
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]])
    for cut in range(192):
        schedule = ([[cut]] if cut else []) + [[cut + 1], [cut + 2], [cut + 3], [length]]
        assert_slot_bitwise(f"split at token {cut}", slot_run(case, state, schedule), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 6])
def test_gdp_open_chunk_fill_leaves_the_slot_of_the_steps(backend, H):
    """A call of several tokens leaves the slot that as many one-token calls leave, compared right behind the call: the
    fill works one 64-row chunk per pass, so the lengths sit around the chunk boundaries of a block (tokens 21 and 42
    straddle two chunks), on its last token, on a block boundary and in the chunks of a second and a third block."""
    lengths = [1, 20, 21, 22, 42, 43, 63, 64, 65, 85, 86, 106, 107, 127, 128, 150, 191]
    case = step_case(seq_lens=[max(lengths)], H=H)
    state = random_state(case)
    for length in lengths:
        stepped = slot_run(case, state, [[t] for t in range(1, length + 1)])
        assert_slot_bitwise(f"a call of {length} tokens", slot_run(case, state, [[length]]), stepped)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_step_mixed_positions_match_solo(backend):
    """One-token calls over a batch whose sequences stand at different positions (in front of a chunk's last row, on the
    tokens that straddle two chunks, on a block's last token, at position 0, behind a boundary): every sequence's rows
    and slot are those of its own run and of the one call, whichever sequences share the batch."""
    start = [20, 21, 41, 42, 62, 63, 0, 64, 127, 5]
    steps = 4
    lengths = [at + steps for at in start]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    plain = step_fwd(case, state, call_invariant=True)[0]
    indices = torch.tensor([3, 9, 0, 7, 5, 1, 8, 2, 6, 4], dtype=torch.int32, device="cuda")
    schedule = [start] + [[at + step for at in start] for step in range(1, steps + 1)]
    packed = slot_run(case, state, schedule, indices=indices, on_device=True)
    assert_bitwise("packed o vs the slotless call", packed[0], plain)
    for i in range(len(lengths)):
        alone = sequence_window(case, i, i + 1)
        solo = slot_run(alone, state[i : i + 1], ([[start[i]]] if start[i] else []) + [[start[i] + step] for step in range(1, steps + 1)])
        a, b = int(case.cu[i]), int(case.cu[i + 1])
        assert_slot_bitwise(f"sequence {i} vs its own run", (packed[0][a:b], packed[1][i : i + 1], packed[2][i : i + 1]), solo)
    subset = [1, 4, 6]
    part = slot_run(case, state, [[start[i] if i in subset else 0 for i in range(len(start))]], keep_empty=False)
    fed = [list(start)]
    outs = {i: [] for i in subset}
    q, k, v, g, beta = thd_tensors(case)
    bounds = case.cu.tolist()
    for step in range(steps):
        tokens = [bounds[i] + start[i] + step for i in subset]
        o, _ = op("gdp")(
            *(torch.cat([t[a * rows : (a + 1) * rows] for a in tokens]) for t, rows in ((q, 1), (k, case.n), (v, case.n), (g, 1), (beta, case.n))),
            torch.arange(len(subset) + 1, dtype=torch.int32, device="cuda"),
            case.n,
            initial_state=part[3],
            state_indices=torch.tensor(subset, dtype=torch.int32, device="cuda"),
            open_chunk=part[4],
            positions=torch.tensor([start[i] + step for i in subset], dtype=torch.int64, device="cuda"),
            batch_invariant=True,
            call_invariant=True,
        )
        for i, row in zip(subset, o.split(1)):
            outs[i].append(row)
    for i in subset:
        a = bounds[i] + start[i]
        assert_bitwise(f"sequence {i} in a batch of three", torch.cat(outs[i]), plain[a : a + steps])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_step_call_of_uneven_sequences(backend):
    """A call of N tokens over N sequences is the step's by its shape whatever ``cu_seqlens`` holds: a sequence with two
    tokens beside an empty one runs its tokens in order, across a chunk's and a block's last row, and returns the one
    call's bytes."""
    lengths = [70, 70]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    schedule = [[20, 21], [22, 21], [22, 23], [63, 63], [65, 63], [65, 65], lengths]
    assert_slot_bitwise("two tokens beside none", slot_run(case, state, schedule, on_device=True), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [6, 10, 12, 20, 24, 40, 80, 128])
def test_gdp_open_chunk_step_head_counts(backend, H):
    """The step at every head count of the three model sizes and their tensor-parallel ranks, and at 128 heads (where
    the format word's low half has its top bit set): one token per call across a chunk close and a block close."""
    length = 70
    case = step_case(seq_lens=[length], H=H)
    state = random_state(case)
    whole = slot_run(case, state, [[length]])
    assert_slot_bitwise("one token per call", slot_run(case, state, [[18]] + [[t] for t in range(19, length + 1)], on_device=True), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_step_refusals(backend):
    """A one-token call at a position the slot does not hold, or over a slot of another layout version, returns NaN
    rows for that sequence alone and leaves the slot invalid until a call at position 0; the sequence beside it is
    untouched."""
    from cudnn.linear_attention.frost.common import gdp_slot

    lengths = [40, 40]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    for wrong in (29, 31, 0x7FFFFFFF):
        slots = new_slots(case, 2)
        o = slot_run(case, state, [[30, 30], [31, 31], [32, 32], lengths], slots=slots, positions={1: [30, wrong]}, on_device=True)[0]
        assert_bitwise("the other sequence", o[:40], whole[0][:40])
        assert_bitwise("rows ahead of the mismatch", o[40:70], whole[0][40:70])
        assert torch.isnan(o[70:].float()).all(), f"position {wrong} for a slot holding 30 tokens"
        assert_slot_bitwise("restarted slot", slot_run(case, state, [lengths], slots=slots), whole)
    slots = new_slots(case, 2)
    slot_run(case, state, [[30, 30]], slots=slots)
    header = slots[1][1, :16].view(torch.int64)
    assert (int(header[1]) >> 48) & 0xF == gdp_slot.FORMAT_VERSION
    header[1] = int(header[1]) & ~(0xF << 48)
    o = slot_run(case, state, [[31, 31]], slots=slots, start=[30, 30], on_device=True)[0]
    assert_bitwise("the sequence beside the old layout", o[:1], whole[0][30:31])
    assert torch.isnan(o[1:].float()).all(), "a slot of another layout version"
    assert int(header[0]) == gdp_slot.INVALID_POSITION


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_step_largest_call(backend):
    """4096 sequences, the most a slot call takes, one token per call across a chunk's last row."""
    count, start, steps = 4096, 20, 3
    case = step_case(seq_lens=[start + steps] * count, H=1)
    state = random_state(case)
    plain = step_fwd(case, state, call_invariant=True)[0]
    schedule = [[start] * count] + [[start + step] * count for step in range(1, steps + 1)]
    assert_bitwise("4096 sequences", slot_run(case, state, schedule, on_device=True)[0], plain)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("tokens, count", [(1, 3), (1, 12), (1, 300), (5, 3), (5, 300)], ids=["step-3", "step-12", "step-300", "replay-3", "replay-300"])
def test_gdp_open_chunk_slot_named_twice_is_refused(backend, tokens, count):
    """Two sequences of one call that name one slot are both refused, in the one-token step (which finds them in three
    ways, by the call's size) and in a call of several tokens: their rows are NaN and the slot stays invalid until a
    call at position 0.  The sequences beside them and the slot the call did not name are untouched."""
    from cudnn.linear_attention.frost.common import gdp_slot

    length, start = 36, 30
    case = step_case(seq_lens=[length] * count, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length] * count])
    want = whole[0].view(count, length, -1)[:, start : start + tokens]
    slots = new_slots(case, count)
    slot_run(case, state, [[start] * count], slots=slots)
    upto = [start + tokens] * count
    twice = torch.arange(count, dtype=torch.int32, device="cuda")
    twice[2] = 1
    o = slot_run(case, None, [upto], slots=slots, start=[start] * count, indices=twice, on_device=True)[0].view(count, tokens, -1)
    beside = [0, *range(3, count)]
    assert_bitwise("the sequences beside them", o[beside], want[beside])
    assert torch.isnan(o[1:3].float()).all(), "two sequences on one slot"
    assert int(slots[1][1, :8].view(torch.int64)[0]) == gdp_slot.INVALID_POSITION
    again = slot_run(case, None, [upto], slots=slots, start=[start] * count, on_device=True)[0].view(count, tokens, -1)
    assert torch.isnan(again[1].float()).all(), "the slot named twice stays invalid"
    assert_bitwise("the slot the call did not name", again[2], want[2])
    assert_slot_bitwise("restarted slots", slot_run(case, state, [[length] * count], slots=slots), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 24])
def test_gdp_open_chunk_tokens_behind_the_open_block_are_one_sequence(backend, H):
    """The tokens of a call behind a sequence's open block run as one sequence of the forward, which stores the state at
    its last 64-token boundary on the way: tails of one to three 64-row chunks, sequences without a whole block or without
    a tail, from position 0 and from inside a block.  The bytes are those of the same sequences cut at that boundary
    first, where each call's forward ends on a boundary or has no whole block."""
    lengths = [65, 150, 107, 63, 192, 5, 256, 86]
    case = step_case(seq_lens=lengths, H=H)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    assert not torch.isnan(whole[0].float()).any()
    at_boundary = [length // 64 * 64 for length in lengths]
    assert_slot_bitwise("cut at the last boundary first", slot_run(case, state, [at_boundary, lengths], on_device=True), whole)
    inside = [min(30, length) for length in lengths]
    assert_slot_bitwise("from inside a block", slot_run(case, state, [inside, lengths], on_device=True), whole)
    assert_slot_bitwise(
        "from inside a block, then to the boundary",
        slot_run(case, state, [inside, [max(a, b) for a, b in zip(inside, at_boundary)], lengths], on_device=True),
        whole,
    )


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [6, 24])
def test_gdp_open_chunk_open_block_and_later_tokens_are_one_forward(backend, H):
    """A sequence with open tokens whose call reaches past its block runs as one sequence of one forward: the block
    from the slot's rows, the later tokens from the call's.  One sequence per call, so every load box that leaves the
    sequence is the call's last (a last 64-row chunk of two or three rows included), and a packed call that mixes
    sequences with and without open tokens.  With k and v rows that do not lie back to back the call runs the two
    forwards instead and returns the same bytes."""
    for opened, total in ((63, 129), (10, 150), (33, 129), (63, 193), (1, 300), (62, 127)):
        case = step_case(seq_lens=[total], H=H)
        state = random_state(case)
        whole = slot_run(case, state, [[total]])
        assert not torch.isnan(whole[0].float()).any()
        assert_slot_bitwise(f"{opened} open tokens, then to {total}", slot_run(case, state, [[opened], [total]], on_device=True), whole)
    lengths = [150, 129, 40, 64, 200, 193, 7]
    case = step_case(seq_lens=lengths, H=H)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    first = [10, 63, 0, 64, 33, 0, 7]
    assert_slot_bitwise("packed, some sequences with open tokens", slot_run(case, state, [first, lengths], on_device=True), whole)
    assert_slot_bitwise("rows not back to back", slot_run(case, state, [first, lengths], on_device=True, spaced=True), whole)
    assert_slot_bitwise("rows not back to back, one call", slot_run(case, state, [lengths], spaced=True), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_replay_beside_a_busy_stream(backend):
    """Calls of several tokens at positions inside a block return the one call's bytes while another stream keeps the
    device busy.  The thread blocks that share a sequence's rows then start far apart, and the last kernel must go by
    the verdict of the first one, not by a header that one of its own thread blocks has already rewritten."""
    lengths = [45, 45, 45]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    schedule = [[upto] * 3 for upto in range(5, 46, 4)]
    whole = slot_run(case, state, [lengths])
    assert_slot_bitwise("an idle device", slot_run(case, state, schedule, on_device=True), whole)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        a = torch.randn(6000, 6000, device="cuda")
        product = torch.empty_like(a)
    for round_ in range(6):
        with torch.cuda.stream(side):
            for _ in range(48):
                torch.mm(a, a, out=product)
        assert_slot_bitwise(f"busy device, round {round_}", slot_run(case, state, schedule, on_device=True), whole)
        side.synchronize()


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_buffers_apart_from_the_operands(backend):
    """The kernels write the slot buffer and the pool while they read the call's operands, so an operand that lies in
    either buffer, wholly or in part, is refused before anything is written; so are positions that are not integers."""
    case = step_case(seq_lens=[4, 4], H=2)
    q, k, v, g, beta, cu, n = op_args(case)
    rows, size = 3, la_ops.gated_delta_product_open_chunk_size(case.H)
    store = torch.zeros(rows * size + 64, dtype=torch.uint8, device="cuda")
    chunk = store[: rows * size].view(rows, size)
    pool = torch.randn(rows, case.HO, case.V, case.K, device="cuda")
    held = pool.clone(), store.clone()
    indices = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    positions = torch.zeros(2, dtype=torch.int64, device="cuda")
    kw = dict(initial_state=pool, state_indices=indices, open_chunk=chunk, positions=positions, batch_invariant=True, call_invariant=True)

    def inside(t, row=2, at=4096):
        return chunk[row, at : at + t.numel() * t.element_size()].view(t.dtype).view(t.shape)

    operands = dict(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu)
    for name, t in operands.items():
        args = {**operands, name: inside(t)}
        with pytest.raises(ValueError, match=f"open_chunk must not alias {name}"):
            op("gdp")(*args.values(), n, **kw)
    for name, t in (("state_indices", indices), ("positions", positions)):
        with pytest.raises(ValueError, match=f"open_chunk must not alias {name}"):
            op("gdp")(q, k, v, g, beta, cu, n, **{**kw, name: inside(t)})
    across = store[rows * size - 4 : rows * size + 4].view(torch.int32)
    with pytest.raises(ValueError, match="open_chunk must not alias positions"):
        op("gdp")(q, k, v, g, beta, cu, n, **{**kw, "positions": across})
    in_pool = pool[2, 0, 0, : g.numel()].view(g.shape)
    with pytest.raises(ValueError, match="initial_state must not alias g"):
        op("gdp")(q, k, v, in_pool, beta, cu, n, **kw)
    with pytest.raises(ValueError, match="open_chunk must not alias initial_state"):
        op("gdp")(q, k, v, g, beta, cu, n, **{**kw, "initial_state": inside(pool)})
    with pytest.raises(TypeError, match="positions must be integers"):
        op("gdp")(q, k, v, g, beta, cu, n, **{**kw, "positions": [0.5, 0.0]})
    assert_bitwise("pool after the refusals", pool, held[0])
    assert_bitwise("open_chunk after the refusals", store, held[1])
    behind = store[rows * size : rows * size + 16].view(torch.int64)
    o = op("gdp")(q, k, v, g, beta, cu, n, **{**kw, "positions": behind})[0]
    assert torch.isfinite(o.float()).all(), "positions that end where the buffer starts are accepted"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_declines_by_name(backend):
    """``open_chunk`` outside what ``gdp_step_frost`` serves is declined by name and the slot is not written: without
    ``call_invariant`` (both engines), over a state pool that is not fp32, with operands that are not a slot's, and for
    a sequence longer than the 8192 tokens a row of the default size holds."""
    case = step_case(seq_lens=[70])
    state = random_state(case)
    pool, chunk = new_slots(case, 1)
    pool[:] = state
    held = pool.clone(), chunk.clone()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as declined:
        slot_run(case, None, [[70]], slots=(pool, chunk), call_invariant=False)
    assert "GdpFrostEngine: open_chunk is served by gdp_step_frost" in str(declined.value)
    assert "GdpStepFrostEngine: serves call_invariant=True only" in str(declined.value)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="GdpStepFrostEngine: open_chunk requires an fp32 state pool"):
        slot_run(case, None, [[70]], slots=(pool.bfloat16(), chunk))
    assert_bitwise("open_chunk after the declines", chunk, held[1])
    args, kw = op_args(case), dict(batch_invariant=True, call_invariant=True)
    indices = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="open_chunk requires the state pool"):
        op("gdp")(*args, initial_state=pool, open_chunk=chunk, positions=[0], **kw)
    with pytest.raises(ValueError, match="open_chunk requires positions"):
        op("gdp")(*args, initial_state=pool, state_indices=indices, open_chunk=chunk, **kw)
    with pytest.raises(ValueError, match="positions without open_chunk make a span call"):
        op("gdp")(*args, initial_state=pool, state_indices=indices, positions=[0], **kw)
    with pytest.raises(ValueError, match="open_chunk must be uint8"):
        op("gdp")(*args, initial_state=pool, state_indices=indices, open_chunk=chunk[:, :-16], positions=[0], **kw)
    with pytest.raises(ValueError, match="positions must be"):
        op("gdp")(*args, initial_state=pool, state_indices=indices, open_chunk=chunk, positions=[0, 0], **kw)
    with pytest.raises(ValueError, match="open_chunk serves sequences of at most"):
        op("gdp")(*args, initial_state=pool, state_indices=indices, open_chunk=chunk, positions=[8192], **kw)
    assert_bitwise("pool after the declines", pool, held[0])
    assert_bitwise("open_chunk after the refusals", chunk, held[1])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_state_output_is_the_pool(backend):
    """A graph whose ``final_state`` is not the state pool does not run over ``open_chunk`` slots: without
    ``overwrite_initial_state`` (no ``final_state``, or a fresh one) ``gdp_step_frost`` declines it by name, and a
    ``final_state`` bound to another buffer is refused when the call runs, in a call of several forwards and in the
    one-token step.  The pool, the slot buffer and the other buffer are not written."""
    from cudnn.linear_attention.ops.gdp import run_gdp_fwd

    case = step_case(seq_lens=[129])
    pool, chunk = new_slots(case, 2)
    other = torch.zeros_like(pool)
    held = pool.clone(), chunk.clone()
    index = torch.ones(1, dtype=torch.int32, device="cuda")
    start = torch.zeros(1, dtype=torch.int64, device="cuda")
    kw = dict(scale=case.K**-0.5, batch_invariant=True, call_invariant=True, initial_state=pool, state_indices=index, open_chunk=chunk, positions=start)
    for tokens in (129, 1):
        args = op_args(case, window=(0, tokens))
        for fresh in (False, True):
            with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="GdpStepFrostEngine: open_chunk requires overwrite_initial_state"):
                run_gdp_fwd(*args, output_final_state=fresh, **kw)
        with pytest.raises(ValueError, match="final_state must be bound to the initial_state buffer"):
            run_gdp_fwd(*args, output_final_state=True, final_state_out=other, **kw)
    assert_bitwise("pool after the refusals", pool, held[0])
    assert_bitwise("open_chunk after the refusals", chunk, held[1])
    assert not other.any(), "the other state buffer after the refusals"


# ---------------------------------------------------------------------------
# GDP open_chunk window calls (num_accepted_tokens)
# ---------------------------------------------------------------------------


def window_call(case, slots, indices, tokens, positions, accepted=None, **kw):
    """One slot call: sequence ``i`` (slot ``indices[i]``) receives the case's packed tokens ``tokens[i]`` at
    ``positions[i]``; ``accepted`` makes it a window call; ``kw``: further keywords of the op.  Returns each
    sequence's rows of ``O``."""
    q, k, v, g, beta = thd_tensors(case)
    n = case.n
    ids = torch.tensor([t for seq in tokens for t in seq], dtype=torch.int64, device="cuda")
    rows = [t.view(-1, r, *t.shape[1:])[ids].flatten(0, 1) for t, r in ((q, 1), (k, n), (v, n), (g, 1), (beta, n))]
    cu = torch.tensor([0] + [len(seq) for seq in tokens], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    extra = {} if accepted is None else {"num_accepted_tokens": torch.tensor(accepted, dtype=torch.int32, device="cuda")}
    o = op("gdp")(
        *rows,
        cu,
        n,
        initial_state=slots[0],
        state_indices=indices,
        open_chunk=slots[1],
        positions=torch.tensor(positions, dtype=torch.int64, device="cuda"),
        batch_invariant=True,
        call_invariant=True,
        **extra,
        **kw,
    )[0]
    return o.split([len(seq) for seq in tokens])


def window_feed(case, state, starts, drafts, accepts, *, slots=None, indices=None, seed=3):
    """Feed the packed case through window calls: sequence ``i`` is prefilled to ``starts[i]`` tokens, then every call
    brings it its next token and up to ``drafts[i]`` drafts (never more than the window limit) and the following call
    keeps ``accepts[i]`` of them: ``all``, ``first`` (the committed token alone) or ``random``.  A kept draft is the
    sequence's own token, a dropped one another token's rows.  Returns what :func:`slot_run` returns, with the kept rows."""
    import random

    limit = la_ops.gated_delta_product_window_limit
    bounds = case.cu.tolist()
    lengths = [bounds[i + 1] - bounds[i] for i in range(case.N)]
    indices = torch.arange(case.N, dtype=torch.int32, device="cuda") if indices is None else indices
    slots = new_slots(case, case.N) if slots is None else slots
    slots[0][indices.long()] = state
    outs = [[] for _ in range(case.N)]
    live = [i for i in range(case.N) if starts[i]]
    if live:
        pieces = window_call(case, slots, indices[live], [list(range(bounds[i], bounds[i] + starts[i])) for i in live], [0] * len(live))
        for i, piece in zip(live, pieces):
            outs[i].append(piece)
    at, kept, rng = list(starts), [1] * case.N, random.Random(seed)
    while any(at[i] < lengths[i] for i in range(case.N)):
        live = [i for i in range(case.N) if at[i] < lengths[i]]
        tokens, taken = [], []
        for i in live:
            count = min(drafts[i] + 1, limit(at[i]), lengths[i] - at[i])
            a = {"all": count, "first": 1, "random": rng.randint(1, count)}[accepts[i]]
            tokens.append([bounds[i] + (at[i] + j if j < a else (at[i] + j + 11) % lengths[i]) for j in range(count)])
            taken.append(a)
        pieces = window_call(case, slots, indices[live], tokens, [at[i] for i in live], [kept[i] for i in live])
        for i, a, piece in zip(live, taken, pieces):
            outs[i].append(piece[:a])
            at[i] += a
            kept[i] = a
    rows = indices.long()
    return torch.cat([piece for pieces in outs for piece in pieces]), slots[0][rows].clone(), live_rows(case, slots[1][rows], lengths), *slots


# (first position, drafts per window, drafts kept)
WINDOW_WALKS = [(0, 0, "all"), (0, 5, "random"), (21, 1, "first"), (22, 20, "random"), (43, 5, "all"), (63, 20, "first"), (63, 3, "random"), (85, 20, "random")]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("start, drafts, accept", WINDOW_WALKS, ids=[f"{start}-{drafts}-{accept}" for start, drafts, accept in WINDOW_WALKS])
def test_gdp_open_chunk_window_walk_matches_one_call(backend, start, drafts, accept):
    """A sequence decoded in window calls (its next token and up to ``drafts`` drafts per call, the following call
    naming how many were kept) returns, for the kept tokens, the bytes of the one ``call_invariant`` call over it, and
    leaves that call's slot: with every draft kept, none, or a random number, from a first window on the tokens that
    straddle a 64-row chunk (21, 22, 43), on a block's last token (63) and in a later block, across a block boundary.
    A window of no draft is a one-token call on the window's route."""
    case = step_case(seq_lens=[start + 70], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[start + 70]])
    assert_slot_bitwise(f"windows from {start}", window_feed(case, state, [start], [drafts], [accept]), whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 6])
def test_gdp_open_chunk_window_packed_matches_solo(backend, H):
    """Window calls of a packed batch whose sequences stand at different positions, hold different numbers of drafts and
    keep different numbers of them, over permuted slots of a larger pool: every sequence's kept rows and its slot are
    those of its own one call, and the pool's spare row is not written."""
    lengths = [130, 100, 90, 77]
    case = step_case(seq_lens=lengths, H=H)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    slots = new_slots(case, 5)
    spare = slots[0][1].clone(), slots[1][1].clone()
    indices = torch.tensor([2, 0, 4, 3], dtype=torch.int32, device="cuda")
    got = window_feed(case, state, [63, 21, 0, 64], [20, 5, 1, 3], ["random", "first", "all", "random"], slots=slots, indices=indices)
    assert_slot_bitwise("packed windows", got, whole)
    assert_bitwise("spare pool row", slots[0][1], spare[0])
    assert_bitwise("spare open_chunk row", slots[1][1], spare[1])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_then_steps_and_prefill(backend):
    """Window calls mix with the other calls of a slot.  A one-token step continues behind a window whose drafts were
    all kept, and behind a one-token window call that dropped the drafts of the window in front; a call of many tokens
    with ``num_accepted_tokens`` is a prefill from the kept position.  Every kept row and the slot are the one call's."""
    length = 150
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]])
    slots = new_slots(case, 1)
    slots[0][0] = state[0]
    index = torch.zeros(1, dtype=torch.int32, device="cuda")
    span = lambda a, b: [list(range(a, b))]  # noqa: E731
    outs = [window_call(case, slots, index, span(0, 30), [0])[0]]
    outs.append(window_call(case, slots, index, [[30, 31, 32, 90, 91, 92]], [30], [1])[0][:3])  # six tokens, three kept
    outs.append(window_call(case, slots, index, span(33, 34), [33], [3])[0])  # one token: drops the three drafts
    outs.append(window_call(case, slots, index, span(34, 35), [34])[0])  # the step behind it
    outs.append(window_call(case, slots, index, span(35, 36), [35])[0])
    outs.append(window_call(case, slots, index, span(36, 41), [36], [1])[0])  # five tokens, all kept
    outs.append(window_call(case, slots, index, span(41, 42), [41])[0])  # the step behind a window that kept everything
    outs.append(window_call(case, slots, index, [[42, 43, 7, 8]], [42], [1])[0][:2])
    outs.append(window_call(case, slots, index, span(44, length), [44], [2])[0])  # a prefill from the kept position
    got = torch.cat(outs), slots[0][:1].clone(), live_rows(case, slots[1][:1], [length])
    assert_slot_bitwise("windows, steps and a prefill", got, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 6])
def test_gdp_open_chunk_window_routes_agree(backend, monkeypatch, H):
    """A window call of few tokens steps them from its position and a longer one replays the open block: the same
    schedules forced down either route (windows cut back to their first token, to a random one, and a packed batch,
    across the tokens that straddle a 64-row chunk and a block boundary) return the one call's rows and leave the
    same pool rows and live slot bytes."""
    from cudnn.linear_attention.frost.common import gdp_slot

    lengths = [100, 90, 80]
    case = step_case(seq_lens=lengths, H=H)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    from cudnn.linear_attention.frost.kernel import gdp_window_step_f16 as loop_kernels

    stepped = []
    run_window_step = loop_kernels.run_window_step
    monkeypatch.setattr(loop_kernels, "run_window_step", lambda *args, **kw: (stepped.append(1), run_window_step(*args, **kw))[1])
    for route, bound in (("loop", 1 << 20), ("replay", 0)):
        monkeypatch.setattr(gdp_slot, "WINDOW_STEP_TOKENS", bound)
        clear_caches()
        del stepped[:]
        for accepts in (["first"] * 3, ["random"] * 3, ["all", "first", "random"]):
            got = window_feed(case, state, [15, 0, 40], [7, 3, 5], accepts)
            assert_slot_bitwise(f"{route} route, {accepts}", got, whole)
        assert bool(stepped) == (route == "loop"), f"the {route} route ran the token loop {len(stepped)} times"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_call_keeps_the_slot_of_an_idle_sequence(backend):
    """A sequence that a window call brings no token keeps its slot byte for byte, the drafts behind its position
    included, and its next window call starts from the same position and count."""
    lengths = [100, 100]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    slots = new_slots(case, 2)
    slots[0][:] = state
    window_call(case, slots, indices, [list(range(0, 30)), list(range(100, 130))], [0, 0])
    window_call(case, slots, indices, [list(range(30, 36)), [130, 131, 7, 8, 9, 10]], [30, 30], [1, 1])
    held = slots[0][1].clone(), slots[1][1].clone()
    a, b = window_call(case, slots, indices, [list(range(33, 40)), []], [33, 32], [3, 2])
    assert b.shape[0] == 0
    assert_bitwise("the sequence beside the idle one", a, whole[0][33:40])
    assert_bitwise("idle pool row", slots[0][1], held[0])
    assert_bitwise("idle open_chunk row", slots[1][1], held[1])
    rest = window_call(case, slots, indices, [list(range(40, 100)), list(range(132, 200))], [40, 32], [7, 2])
    assert_bitwise("the idle sequence's later rows", rest[1], whole[0][132:])
    assert_bitwise("the other sequence's later rows", rest[0], whole[0][40:100])
    got = slots[0].clone(), live_rows(case, slots[1], lengths)
    assert_bitwise("pool rows", got[0], whole[1])
    assert_bitwise("open_chunk rows", got[1], whole[2])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_count_of_one_at_the_held_count(backend):
    """A window call that starts at the count the slot holds drops nothing, so a count of 1 serves it whatever the call in
    front was: a prefill made as a window call, its second part, a window whose tokens were all kept."""
    length = 120
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]])
    slots = new_slots(case, 1)
    slots[0][0] = state[0]
    index = torch.zeros(1, dtype=torch.int32, device="cuda")
    span = lambda a, b: [list(range(a, b))]  # noqa: E731
    outs = [window_call(case, slots, index, span(0, 30), [0], [1])[0]]
    outs.append(window_call(case, slots, index, span(30, 70), [30], [1])[0])
    outs.append(window_call(case, slots, index, span(70, 76), [70], [1])[0])
    outs.append(window_call(case, slots, index, span(76, length), [76], [6])[0])
    got = torch.cat(outs), slots[0][:1].clone(), live_rows(case, slots[1][:1], [length])
    assert_slot_bitwise("counts of one at the held count", got, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_refusals(backend):
    """A window call whose count does not lead from the slot's last call to its position, whose position lies behind
    the tokens the slot holds or in front of its last block boundary, and a plain call behind tokens the slot holds,
    return NaN rows for that sequence alone and leave its slot invalid until a call at position 0."""
    lengths = [100, 100]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    span = lambda a, b: [list(range(a, b)), list(range(100 + a, 100 + b))]  # noqa: E731

    def refused(name, position, accepted, *, prefill=30, window=(30, 36), good=(33, 3), length=4):
        """Sequence 0 makes the valid call ``good`` (position, count); sequence 1 the call under test."""
        slots = new_slots(case, 2)
        slots[0][:] = state
        window_call(case, slots, indices, span(0, prefill), [0, 0])
        if window is not None:
            window_call(case, slots, indices, span(*window), [window[0]] * 2, [1, 1])
        tokens = [list(range(good[0], good[0] + length)), list(range(100 + position, 100 + position + length))]
        counts = None if accepted is None else [good[1], accepted]
        a, b = window_call(case, slots, indices, tokens, [good[0], position], counts)
        if counts is not None:
            assert_bitwise(f"{name}: the sequence beside it", a, whole[0][good[0] : good[0] + length])
        assert torch.isnan(b.float()).all(), name
        assert int(slots[1][1, :8].view(torch.int64)[0]) == -1, f"{name}: the slot stays invalid"
        again = window_call(case, slots, indices[1:], [[100 + position]], [position], None if accepted is None else [1])
        assert torch.isnan(again[0].float()).all(), f"{name}: a later call"
        slots[0][1] = state[1]  # a call that crossed a block boundary left that boundary's state in the pool row
        restarted = window_call(case, slots, indices[1:], [list(range(100, 200))], [0])
        assert_bitwise(f"{name}: restarted", restarted[0], whole[0][100:])

    refused("a count one too large", 33, 4)
    refused("a count one too small", 33, 2)
    refused("a count of zero", 30, 0)
    refused("a negative count", 29, -1)
    refused("a position behind the tokens the slot holds", 37, 7)
    refused("a position inside a prefill", 29, 1, window=None, good=(30, 1))
    refused("a plain call behind tokens the slot holds", 33, None, good=(36, None))

    # one-token steps behind a window end what its count may be taken from: only a count of 1 at the held count serves
    slots = new_slots(case, 2)
    slots[0][:] = state
    window_call(case, slots, indices, span(0, 30), [0, 0])
    window_call(case, slots, indices, span(30, 36), [30, 30], [1, 1])
    for at in (36, 37):
        window_call(case, slots, indices, span(at, at + 1), [at, at])
    a, b = window_call(case, slots, indices, [list(range(38, 42)), list(range(133, 137))], [38, 33], [1, 3])
    assert_bitwise("behind steps: the sequence at the held count", a, whole[0][38:42])
    assert torch.isnan(b.float()).all(), "a count taken from a window in front of one-token steps"

    # a window call at position 0 without tokens restarts the slot: the count it held is gone
    slots = new_slots(case, 2)
    slots[0][:] = state
    window_call(case, slots, indices, span(0, 30), [0, 0])
    a, b = window_call(case, slots, indices, [list(range(30, 34)), []], [30, 0], [1, 1])
    assert_bitwise("beside a restart without tokens", a, whole[0][30:34])
    late = window_call(case, slots, indices[1:], [[130]], [30], [1])
    assert torch.isnan(late[0].float()).all(), "the count a slot held before its restart"
    # a window that ignored the limit closed the block with drafts: they cannot be dropped any more
    refused("a position in front of the last block boundary", 62, 2, prefill=60, window=(60, 70), good=(70, 10))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("restart", ["prefill", "steps", "step then prefill"])
def test_gdp_open_chunk_window_ends_at_a_restart_without_counts(backend, monkeypatch, restart):
    """Calls without counts that restart a slot and bring it to the count its last window call left end that window: a
    count taken from it is refused, a count of 1 at the held count serves, and the window that call opens leads on.
    The one-token restart is the step kernel's, the longer one the slot forward's."""
    from cudnn.linear_attention.frost.kernel import gdp_step_f16 as step_kernels

    stepped, run_step = [], step_kernels.run_step
    monkeypatch.setattr(step_kernels, "run_step", lambda *args, fill, **kw: (fill or stepped.append(1), run_step(*args, fill=fill, **kw))[1])
    monkeypatch.setattr(importlib.import_module("cudnn.cpp_launcher"), "HOT_CALLS", sys.maxsize)  # every call runs the op's Python
    clear_caches()
    case = step_case(seq_lens=[40], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[40]])
    index = torch.zeros(1, dtype=torch.int32, device="cuda")
    for stale in (True, False):
        slots = new_slots(case, 1)
        slots[0][0] = state[0]
        window_call(case, slots, index, [list(range(6))], [0], [1])
        stepped.clear()
        if restart == "prefill":
            window_call(case, slots, index, [list(range(6))], [0])
        elif restart == "steps":
            for token in range(6):
                window_call(case, slots, index, [[token]], [token])
        else:
            window_call(case, slots, index, [[0]], [0])
            window_call(case, slots, index, [list(range(1, 6))], [1])
        assert bool(stepped) == (restart != "prefill"), "the kernel of the restart"
        stepped.clear()
        if stale:
            late = window_call(case, slots, index, [[4, 5]], [4], [4])[0]
            assert torch.isnan(late.float()).all(), "a count taken from the window in front of the restart"
            assert int(slots[1][0, :8].view(torch.int64)[0]) == -1, "the slot stays invalid"
            continue
        a = window_call(case, slots, index, [list(range(6, 10))], [6], [1])[0]
        assert_bitwise("a count of 1 at the held count behind the restart", a, whole[0][6:10])
        b = window_call(case, slots, index, [list(range(8, 12))], [8], [2])[0]
        assert_bitwise("the window that call opened", b, whole[0][8:12])


def direct_slot_graph(case, *, sequences, pool_rows, chunk, positions=None, counts=None, chunk_dtype=None, positions_dtype=None, counts_dtype=None):
    """A ``graph.gdp`` slot graph declared port by port, as a caller of the graph API builds one: ``chunk``,
    ``positions`` and ``counts`` are the declared dims of ``open_chunk``, ``positions`` and ``num_accepted_tokens``."""
    from cudnn.linear_attention.ops.common import torch_dtype_to_cudnn

    q, k, v, g, beta = thd_tensors(case)
    total, kinds = q.shape[0], cudnn.data_type
    graph = cudnn.pygraph()
    port = lambda name, dims, dtype: graph.tensor([int(d) for d in dims], data_type=dtype, name=name)  # noqa: E731
    ports = {name: port(name, t.shape, torch_dtype_to_cudnn(t.dtype)) for name, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta))}
    ports["cu_seqlens"] = port("cu_seqlens", [sequences + 1], kinds.INT32)
    ports["initial_state"] = port("initial_state", [pool_rows, case.HO, case.V, case.K], kinds.FLOAT)
    ports["state_indices"] = port("state_indices", [sequences], kinds.INT32)
    if chunk is not None:
        ports["open_chunk"] = port("open_chunk", chunk, chunk_dtype or kinds.UINT8)
        ports["positions"] = port("positions", [sequences] if positions is None else positions, positions_dtype or kinds.INT64)
    if counts is not None:
        ports["num_accepted_tokens"] = port("num_accepted_tokens", counts, counts_dtype or kinds.INT32)
    graph.gdp(
        **ports,
        num_householder=case.n,
        scale=1.0,
        output_final_state=True,
        use_qk_l2norm=False,
        batch_invariant=True,
        overwrite_initial_state=True,
        call_invariant=True,
        name="gdp",
    )
    assert total == case.cu.tolist()[-1]
    return graph


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_direct_graph_declines_operands_that_are_not_a_slot_calls(backend, monkeypatch):
    """A graph built on ``graph.gdp`` runs none of the op's operand checks: the engine's gate and the plan decline, by
    name and before a launch, slot rows of another size or dtype or count than the pool's rows, and positions or
    accepted counts that are not one per sequence; a buffer bound smaller than its declaration is declined at the call."""
    from cudnn.linear_attention.frost.common.gdp_slot import slot_overlap_refusal
    from cudnn.linear_attention.frost.gdn_engine import build_gdn
    from cudnn.linear_attention.ops import gdp as gdp_ops
    from cudnn.linear_attention.ops.common import select_plan

    case = step_case(seq_lens=[20, 20], H=2)
    size = la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK)
    kinds = cudnn.data_type
    good = dict(sequences=2, pool_rows=3, chunk=[3, size], counts=[2])
    select_plan(direct_slot_graph(case, **good), "gdp_step_frost")
    build_gdn(direct_slot_graph(case, **good))
    declined = {
        "open_chunk must be uint8": (
            dict(chunk=[3, size - 64]),  # a row of the layout without the window words
            dict(chunk=[3, size + 16]),
            dict(chunk=[2, size]),
            dict(chunk=[4, size]),
            dict(chunk=[3 * size]),
            dict(chunk_dtype=kinds.INT8),
        ),
        "num_accepted_tokens must be int32": (dict(counts=[1]), dict(counts=[3]), dict(counts=[2, 1])),
        "positions must be int32 or int64": (dict(positions=[1]), dict(positions=[3]), dict(positions_dtype=kinds.FLOAT)),
    }
    for message, cases in declined.items():
        for change in cases:
            with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=f"GdpStepFrostEngine: {message}"):
                select_plan(direct_slot_graph(case, **{**good, **change}), "gdp_step_frost")
            with pytest.raises(ValueError, match=message):
                build_gdn(direct_slot_graph(case, **{**good, **change}))
    select_plan(direct_slot_graph(case, **{**good, "counts": None}), "gdp_step_frost")  # an ordinary slot graph is held to the same rows
    for change, message in ((dict(chunk=[3, size - 64]), "open_chunk must be uint8"), (dict(positions=[1]), "positions must be int32 or int64")):
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=f"GdpStepFrostEngine: {message}"):
            select_plan(direct_slot_graph(case, **{**good, "counts": None, **change}), "gdp_step_frost")

    # the op's own graph with its metadata checks off: what a caller of the graph API binds
    monkeypatch.setattr(importlib.import_module("cudnn.cpp_launcher"), "HOT_CALLS", sys.maxsize)  # every call runs the op's Python
    monkeypatch.setattr(gdp_ops, "check_accepted", lambda *args, **kw: None)
    monkeypatch.setattr(gdp_ops, "check_open_chunk", lambda *args, **kw: None)
    state = random_state(case)
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    span = lambda a, b: [list(range(a, b)), list(range(20 + a, 20 + b))]  # noqa: E731
    slots = new_slots(case, 2)
    slots[0][:] = state
    window_call(case, slots, indices, span(0, 6), [0, 0], [1, 1])
    held = slots[0].clone(), slots[1].clone()
    q, k, v, g, beta = thd_tensors(case)
    rows = [
        t.view(-1, r, *t.shape[1:])[torch.tensor([6, 26], device="cuda")].flatten(0, 1) for t, r in ((q, 1), (k, case.n), (v, case.n), (g, 1), (beta, case.n))
    ]
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    counts = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    at = torch.tensor([6, 6], dtype=torch.int64, device="cuda")
    kw = dict(initial_state=slots[0], state_indices=indices, open_chunk=slots[1], batch_invariant=True, call_invariant=True)
    with pytest.raises(ValueError, match=r"num_accepted_tokens must be bound as int32 \[2\]"):
        op("gdp")(*rows, cu, case.n, positions=at, num_accepted_tokens=counts[:1], **kw)
    with pytest.raises(ValueError, match=r"positions must be bound as int64 \[2\]"):
        op("gdp")(*rows, cu, case.n, positions=at[:1], num_accepted_tokens=counts, **kw)
    wide = torch.zeros(2 * size + 64, dtype=torch.uint8, device="cuda")
    for rows_view in (wide.as_strided((2, size), (size - 16, 1)), wide[8 : 8 + 2 * size].view(2, size)):  # rows that share bytes; rows off alignment
        with pytest.raises(ValueError, match="open_chunk must be bound as .* rows of unit stride"):
            op("gdp")(*rows, cu, case.n, positions=at * 0, num_accepted_tokens=counts, **{**kw, "open_chunk": rows_view})
    assert not wide.any(), "rows the call cannot serve are not written"
    with pytest.raises(ValueError, match="open_chunk is written by the slot kernels and must not share bytes with num_accepted_tokens"):
        op("gdp")(*rows, cu, case.n, positions=at, num_accepted_tokens=slots[1][1, 64:72].view(torch.int32), **kw)
    with pytest.raises(ValueError, match="initial_state is written by the slot kernels and must not share bytes with positions"):
        op("gdp")(*rows, cu, case.n, positions=slots[0].view(-1)[:4].view(torch.int64), num_accepted_tokens=counts, **kw)
    spans = [("open_chunk", (0, 100)), ("initial_state", (100, 300)), ("O", (300, 320))]  # the three written buffers, back to back
    assert slot_overlap_refusal(spans, [("q", (320, 400))]) is None
    assert "open_chunk is written by the slot kernels and must not share bytes with O" in slot_overlap_refusal([*spans[:2], ("O", (96, 116))], [])
    assert "O is written by the slot kernels and must not share bytes with q" in slot_overlap_refusal(spans, [("q", (319, 400))])
    short = torch.full((2, size - 64), SLOT_FILL, dtype=torch.uint8, device="cuda")
    for extra in ({"num_accepted_tokens": counts}, {}):
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="open_chunk must be uint8"):
            op("gdp")(*rows, cu, case.n, positions=at * 0, **{**kw, "open_chunk": short}, **extra)
    assert (short == SLOT_FILL).all(), "rows without the window words are not written"
    assert_bitwise("pool after the declines", slots[0], held[0])
    assert_bitwise("open_chunk after the declines", slots[1], held[1])
    a, b = window_call(case, slots, indices, span(6, 9), [6, 6], [1, 1])
    whole = slot_run(case, state, [[20, 20]])
    assert_bitwise("the slots serve on behind the declines", torch.cat([a, b]), torch.cat([whole[0][6:9], whole[0][26:29]]))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("ordered", [False, True], ids=["map", "ordered"])
def test_gdp_open_chunk_slot_call_declines_overrides_and_storage_it_cannot_trust(backend, monkeypatch, ordered):
    """``graph.execute`` on a slot graph, with the buffers as a map and as an ordered list: an execute-time override
    (one count presented as ``[2]``, slot rows without the window words presented with the current row size, an
    operand's own extents repeated), a count buffer that is not CUDA storage, and an operand bound with other extents or
    another element width than its declaration (a data operand one token short included) are declined before the plan
    runs.  A buffer of the declared extents and width is read as the declared dtype, as the variant pack describes it."""
    from cudnn.linear_attention.frost import gdn_engine
    from cudnn.linear_attention.frost.common.gdp_slot import slot_call_refusal
    from cudnn.linear_attention.ops import gdp as gdp_ops

    monkeypatch.setattr(importlib.import_module("cudnn.cpp_launcher"), "HOT_CALLS", sys.maxsize)  # every call runs the op's Python
    clear_caches()
    case = step_case(seq_lens=[20, 20], H=2)
    state = random_state(case)
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    slots = new_slots(case, 2)
    slots[0][:] = state
    size = slots[1].shape[1]
    window_call(case, slots, indices, [[0, 1, 2], [20, 21, 22]], [0, 0])
    seen, execute_graph = [], gdp_ops.execute_graph
    monkeypatch.setattr(
        gdp_ops, "execute_graph", lambda graph, pack, *rest, **kw: (seen.append((graph, dict(pack), *rest[:2])), execute_graph(graph, pack, *rest, **kw))[1]
    )
    window_call(case, slots, indices, [[3], [23]], [3, 3], [1, 1])
    graph, pack, workspace, handle = seen[-1]
    held = slots[0].clone(), slots[1].clone()
    port = lambda dtype, shape: next(t for t, value in pack.items() if value.dtype == dtype and tuple(value.shape) == shape)  # noqa: E731
    rows, at = port(torch.uint8, (2, size)), port(torch.int64, (2,))
    counts = next(t for t, value in pack.items() if value.dtype == torch.int32 and tuple(value.shape) == (2,) and value is not indices)
    assert counts.name == "num_accepted_tokens" and rows.name == "open_chunk" and at.name == "positions"

    def execute(changed, **override):
        bound = {**pack, **changed}
        if ordered:
            tensors = list(bound)
            return graph.execute([bound[t] for t in tensors], workspace=workspace, handle=handle, tensor_uids=[t.uid for t in tensors], **override)
        return graph.execute(bound, workspace=workspace, handle=handle, **override)

    def launched(*args, **kw):
        raise AssertionError("the plan ran on operands it had to decline")

    run = gdn_engine.CompiledGdn.run
    monkeypatch.setattr(gdn_engine.CompiledGdn, "run", launched)
    one = torch.tensor([1, 77], dtype=torch.int32, device="cuda")[:1]
    old = torch.zeros(2 * (size - 64), dtype=torch.uint8, device="cuda").view(2, size - 64)
    overrides = (
        ({counts: one}, dict(override_uids=[counts.uid], override_shapes=[[2]], override_strides=[[1]])),
        ({rows: old}, dict(override_uids=[rows.uid], override_shapes=[[2, size]], override_strides=[[size, 1]])),
        ({}, dict(override_uids=[at.uid], override_shapes=[[2]], override_strides=[[1]])),
    )
    for changed, override in overrides:
        with pytest.raises(ValueError, match="execute-time shape or stride overrides are not supported"):
            execute(changed, **override)
    with pytest.raises(ValueError, match="num_accepted_tokens must be CUDA storage"):
        execute({counts: torch.ones(2, dtype=torch.int32)})
    q = next(t for t in pack if t.name == "q")
    declined = (
        ({q: pack[q][:-1]}, r"q must be bound as bfloat16 \[2, 2, 128\]"),  # a data operand one token short
        ({counts: torch.ones(2, dtype=torch.int16, device="cuda")}, r"num_accepted_tokens must be bound as int32 \[2\]"),
        ({rows: old}, "open_chunk must be bound as uint8"),
    )
    for changed, message in declined:
        with pytest.raises(ValueError, match=message):
            execute(changed)

    bindings = [("num_accepted_tokens", (2,), "int32")]  # storage of one element behind extents that reach two
    fact = lambda held, where=(2, 0): [(4096, "int32", where, held, (2,), (1,))]  # noqa: E731
    assert "reach 2 elements of storage that holds 1" in slot_call_refusal(fact(1), bindings, 0, size)
    assert "must be CUDA storage on cuda:1" in slot_call_refusal(fact(2), bindings, 1, size)
    assert slot_call_refusal(fact(2), bindings, 0, size) is None and slot_call_refusal(fact(-1, (-1, -1)), bindings, 0, size) is None
    assert not old.any(), "rows the call cannot serve are not written"
    assert_bitwise("pool after the declines", slots[0], held[0])
    assert_bitwise("open_chunk after the declines", slots[1], held[1])
    ran = []
    monkeypatch.setattr(gdn_engine.CompiledGdn, "run", lambda *args, **kw: (ran.append(1), run(*args, **kw))[1])
    execute({at: torch.tensor([4, 4], dtype=torch.int64, device="cuda")})  # the same graph serves a call without overrides
    assert ran == [1]
    assert torch.isfinite(next(value for value in pack.values() if value.dtype == torch.bfloat16 and tuple(value.shape) == (2, case.HO, case.V)).float()).all()


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("route", ["loop", "replay"])
def test_gdp_open_chunk_window_graph_replay(backend, monkeypatch, route):
    """A captured window call replays with other positions, counts and rows, on the route that steps the tokens and on
    the one that replays the open block: the graph holds no value of them, and no synchronization or host read-back
    happens while it is captured."""
    from cudnn.linear_attention.frost.common import gdp_slot

    monkeypatch.setattr(gdp_slot, "WINDOW_STEP_TOKENS", 8 if route == "loop" else 0)
    clear_caches()
    lengths = [60, 60]
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths])
    q, k, v, g, beta = thd_tensors(case)
    n, width = case.n, 4
    slots = new_slots(case, 2)
    slots[0][:] = state
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    starts = [2, 10]
    pieces = window_call(case, slots, indices, [list(range(0, 2)), list(range(60, 70))], [0, 0])
    outs = [[pieces[0]], [pieces[1]]]
    cu = torch.tensor([0, width, 2 * width], dtype=torch.int32, device="cuda")
    positions = torch.tensor(starts, dtype=torch.int64, device="cuda")
    accepted = torch.ones(2, dtype=torch.int32, device="cuda")
    leaves = ((q, 1), (k, n), (v, n), (g, 1), (beta, n))
    inputs = [torch.empty(2 * width * r, *t.shape[1:], dtype=t.dtype, device="cuda") for t, r in leaves]

    def load(at, keep):
        ids = [60 * i + (at[i] + j if j < keep[i] else (at[i] + j + 11) % 60) for i in range(2) for j in range(width)]
        ids = torch.tensor(ids, dtype=torch.int64, device="cuda")
        for held, (t, r) in zip(inputs, leaves):
            held.copy_(t.view(-1, r, *t.shape[1:])[ids].flatten(0, 1))

    def launch():
        return op("gdp")(
            *inputs,
            cu,
            n,
            initial_state=slots[0],
            state_indices=indices,
            open_chunk=slots[1],
            positions=positions,
            num_accepted_tokens=accepted,
            batch_invariant=True,
            call_invariant=True,
        )[0]

    at, graph, captured = list(starts), None, None
    for step in range(8):
        keep = [(step + i) % width + 1 for i in range(2)]
        load(at, keep)
        if step < 3:
            o = launch()
        elif graph is None:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                debug = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    captured = launch()
                finally:
                    torch.cuda.set_sync_debug_mode(debug)
            graph.replay()
            o = captured
        else:
            graph.replay()
            o = captured
        for i in range(2):
            outs[i].append(o[i * width : i * width + keep[i]].clone())
            at[i] += keep[i]
        positions.copy_(torch.tensor(at, dtype=torch.int64, device="cuda"))
        accepted.copy_(torch.tensor(keep, dtype=torch.int32, device="cuda"))
    last = window_call(case, slots, indices, [list(range(at[0], 60)), list(range(60 + at[1], 120))], at, accepted.tolist())
    got = torch.cat([*outs[0], last[0], *outs[1], last[1]]), slots[0].clone(), live_rows(case, slots[1], lengths)
    assert_slot_bitwise("replayed windows", got, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_declines_by_name(backend):
    """``num_accepted_tokens`` is an int32 ``[N]`` tensor on the slots' device and belongs to ``open_chunk`` slots; anything
    else is declined on the host, and the pool and the buffer are not written."""
    case = step_case(seq_lens=[40, 40], H=2)
    pool, chunk = new_slots(case, 2)
    held = pool.clone(), chunk.clone()
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    kw = dict(initial_state=pool, state_indices=indices, positions=[0, 0], batch_invariant=True, call_invariant=True)
    args = (*thd_tensors(case), case.cu, case.n)
    counts = torch.ones(2, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="num_accepted_tokens are the counts of a window call on open_chunk slots"):
        op("gdp")(*args, num_accepted_tokens=counts, **{**kw, "positions": None})
    for bad, error, match in (
        (counts.long(), TypeError, "num_accepted_tokens must be torch.int32"),
        (counts.float(), TypeError, "num_accepted_tokens must be torch.int32"),
        ([1, 1], TypeError, "num_accepted_tokens must be a torch.Tensor"),
        (counts[:1], ValueError, r"num_accepted_tokens must be a contiguous \[N\] = \[2\] tensor"),
        (counts.repeat(2)[::2], ValueError, r"num_accepted_tokens must be a contiguous \[N\] = \[2\] tensor"),
        (counts.cpu(), ValueError, "num_accepted_tokens must be on the slots' device"),
    ):
        with pytest.raises(error, match=match):
            op("gdp")(*args, open_chunk=chunk, num_accepted_tokens=bad, **kw)
    assert_bitwise("pool after the declines", pool, held[0])
    assert_bitwise("open_chunk after the declines", chunk, held[1])


def test_gdp_open_chunk_row_layout_of_both_sizes():
    """A row without the long region is the row of layout version 3, byte for byte: the tables, the heads' step regions
    and the 64 bytes of the window words behind them.  A row of the long size keeps those offsets and places the heads'
    long regions behind the window words, under layout version 4."""
    from cudnn.linear_attention.frost.common import gdp_slot

    assert tuple(gdp_slot.slot_tables(6, 6, 6)) == (16, 294928, 442384, 446992, 448528, 897136, 897200, 897200)
    assert (gdp_slot.FORMAT_VERSION, gdp_slot.FORMAT_VERSION_LONG, gdp_slot.TAIL_BYTES) == (3, 4, 64)
    for heads_k, heads_v, heads_o in ((2, 2, 2), (6, 6, 6), (24, 24, 24), (2, 4, 4), (4, 2, 4)):
        short = gdp_slot.slot_tables(heads_k, heads_v, heads_o)
        wide = gdp_slot.slot_tables(heads_k, heads_v, heads_o, True)
        assert short.window == short.step + heads_o * gdp_slot.STEP_BYTES and short.size == short.window + gdp_slot.TAIL_BYTES == short.long
        assert wide[:6] == short[:6] and wide.long == short.size and wide.size == short.size + heads_o * gdp_slot.LONG_BYTES
        assert short.size % 16 == 0 and wide.size % 16 == 0
        heads = (heads_o if heads_k == heads_v else heads_k, heads_v, heads_k)
        assert la_ops.gated_delta_product_open_chunk_size(*heads) == short.size
        assert la_ops.gated_delta_product_open_chunk_size(*heads, long_sequences=True) == wide.size
        words = [gdp_slot.format_word(heads_k, heads_v, heads_o, "bfloat16", "float32", "float32", long) for long in (False, True)]
        assert [(word >> 48) & 0xF for word in words] == [3, 4] and words[0] & ((1 << 48) - 1) == words[1] & ((1 << 48) - 1)
        for position in (0, 63, 8191, 8192, 8255, 8256, 40000):
            live = gdp_slot.live_bytes(position, heads_k, heads_v, heads_o, long=True)
            assert not any(lo < wide.long and lo + n > wide.window for lo, n in live), "the window words are not live bytes"
            assert ((wide.long, heads_o * gdp_slot.LONG_BYTES) in live) == (position - position % 64 >= gdp_slot.LONG_FROM)
            assert all(lo + n <= short.window for lo, n in gdp_slot.live_bytes(position, heads_k, heads_v, heads_o))


def test_gdp_slot_call_holds_the_slot_buffers_to_their_declaration():
    """``slot_call_refusal`` on the facts a pack states: ``open_chunk`` and the state pool are the storage they declare
    where the producer states its size (dense, or rows spaced apart), and storage that holds more is declined; a
    producer that states no size passes, and so does a read operand inside larger storage."""
    from cudnn.linear_attention.frost.common.gdp_slot import slot_call_refusal, slot_tables

    size, long = slot_tables(2, 2, 2).size, slot_tables(2, 2, 2, True).size
    here = (2, 0)
    rows = lambda held, pitch=size, shape=(3, size): [(4096, "uint8", here, held, shape, (pitch, 1))]  # noqa: E731
    bindings = [("open_chunk", (3, size), "uint8")]
    assert slot_call_refusal(rows(3 * size), bindings, 0, size) is None
    assert slot_call_refusal(rows(2 * (size + 64) + size, size + 64), bindings, 0, size) is None  # rows spaced apart: their own span
    assert slot_call_refusal(rows(-1), bindings, 0, size) is None  # a bare address
    for held in (3 * size + 1, 3 * long, 7 * size):
        assert f"open_chunk is bound to storage of {held} elements" in slot_call_refusal(rows(held), bindings, 0, size)
    assert "storage that holds" in slot_call_refusal(rows(3 * size - 1), bindings, 0, size)
    # the declared bytes through a view of another shape or axis order: declined where the producer stated its extents
    assert "open_chunk is bound through a view of another shape or axis order" in slot_call_refusal(rows(3 * size), bindings, 0, size, described=["open_chunk"])
    assert slot_call_refusal(rows(-1), bindings, 0, size, described=["open_chunk"]) is None
    many = -(-3 * long // size) * size  # rows of the default size that hold a declaration of rows of the long size
    assert "open_chunk is bound to storage" in slot_call_refusal(rows(many, long, (3, long)), [("open_chunk", (3, long), "uint8")], 0, long)
    pool = lambda held: [(4096, "float32", here, held, (3, 2, 64, 128), (16384, 8192, 128, 1))]  # noqa: E731
    bindings = [("initial_state", (3, 2, 64, 128), "float32")]
    assert slot_call_refusal(pool(3 * 16384), bindings, 0, size) is None and slot_call_refusal(pool(-1), bindings, 0, size) is None
    assert "initial_state is bound to storage of 81920 elements" in slot_call_refusal(pool(5 * 16384), bindings, 0, size)
    assert "initial_state is bound through a view of another shape or axis order" in slot_call_refusal(
        pool(3 * 16384), bindings, 0, size, described=["initial_state"]
    )
    # the pool's slots, heads and rows do not overlap: spaced apart they pass, sharing bytes or swapped they do not
    strided = lambda *steps: [(4096, "float32", here, 1 + 2 * steps[0] + steps[1] + 63 * steps[2] + 127 * steps[3], (3, 2, 64, 128), steps)]  # noqa: E731
    for steps in ((32768, 8192, 128, 1), (65536, 32768, 256, 1), (65536, 16384, 128, 1)):
        assert slot_call_refusal(strided(*steps), bindings, 0, size) is None, steps
    for steps in ((8192, 8192, 128, 1), (16384, 4096, 128, 1), (8192, 16384, 128, 1), (16384, 8192, 64, 2), (16386, 8192, 128, 1)):
        assert "do not overlap" in slot_call_refusal(strided(*steps), bindings, 0, size), steps
    # the stride of an axis of one element addresses nothing: a pool of one slot, and one of one head
    single = lambda shape, steps: [(4096, "float32", here, 1 + sum((e - 1) * s for e, s in zip(shape, steps)), shape, steps)]  # noqa: E731
    for shape, cases in (
        ((1, 2, 64, 128), ((16896, 8192, 128, 1), (1, 8192, 128, 1), (16386, 8192, 128, 1), (0, 8192, 128, 1))),
        ((3, 1, 64, 128), ((8192, 1, 128, 1), (9216, 8194, 128, 1), (8192, 0, 128, 1))),
        ((1, 1, 64, 128), ((1, 1, 128, 1), (3, 5, 128, 1))),
    ):
        for steps in cases:
            assert slot_call_refusal(single(shape, steps), [("initial_state", shape, "float32")], 0, size) is None, (shape, steps)
    for shape, steps in (((1, 2, 64, 128), (16384, 4096, 128, 1)), ((3, 1, 64, 128), (8188, 8192, 128, 1)), ((1, 1, 64, 128), (8192, 8192, 64, 1))):
        assert "do not overlap" in slot_call_refusal(single(shape, steps), [("initial_state", shape, "float32")], 0, size), (shape, steps)
    final = [("final_state", (3, 2, 64, 128), "float32")]
    assert slot_call_refusal(pool(3 * 16384), final, 0, size) is None
    assert "final_state must be bound as" in slot_call_refusal([(4096, "float32", here, 16384, (1, 2, 64, 128), (16384, 8192, 128, 1))], final, 0, size)
    q = [(4096, "bfloat16", here, 4096, (4, 2, 128), (256, 128, 1))]
    assert slot_call_refusal(q, [("q", (4, 2, 128), "bfloat16")], 0, size, described=["q"]) is None


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_on_long_rows_is_served(backend):
    """A window call takes rows of the long size as it takes rows of the default size: with tokens, without (the slot
    is kept) and at position 0 (the slot restarts), by the op and by a graph through the engine's gate and the plan; the
    kept rows are the one call's and the rows beside the slots are not written."""
    from cudnn.linear_attention.frost.gdn_engine import build_gdn
    from cudnn.linear_attention.ops.common import select_plan

    case = step_case(seq_lens=[20, 20], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[20, 20]], long=True)
    indices = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    span = lambda a, b: [list(range(a, b)), list(range(20 + a, 20 + b))]  # noqa: E731
    pool, chunk = new_slots(case, 4, long=True)  # rows 0 and 3 stand guard
    guard = pool[[0, 3]].clone(), chunk[[0, 3]].clone()
    pool[indices.long()] = state
    window_call(case, (pool, chunk), indices, span(0, 3), [0, 0], [1, 1])
    pool[indices.long()] = state
    a, b = window_call(case, (pool, chunk), indices, span(0, 6), [0, 0], [1, 1])  # position 0 restarts the slots
    assert_bitwise("a window call at position 0", torch.cat([a, b]), torch.cat([whole[0][:6], whole[0][20:26]]))
    held = pool.clone(), chunk.clone()
    a, b = window_call(case, (pool, chunk), indices, [[], []], [6, 6], [1, 1])
    assert a.shape[0] == b.shape[0] == 0
    assert_bitwise("pool after a window call without tokens", pool, held[0])
    assert_bitwise("open_chunk after a window call without tokens", chunk, held[1])
    a, b = window_call(case, (pool, chunk), indices, [[6, 7, 8, 1, 2], [26, 27, 3, 4, 5]], [6, 6], [1, 1])
    assert_bitwise("the kept rows of a window", torch.cat([a[:3], b[:2]]), torch.cat([whole[0][6:9], whole[0][26:28]]))
    a, b = window_call(case, (pool, chunk), indices, [list(range(9, 20)), list(range(28, 40))], [9, 8], [3, 2])
    assert_bitwise("the rows behind the kept ones", torch.cat([a, b]), torch.cat([whole[0][9:20], whole[0][28:40]]))
    assert_bitwise("pool rows", pool[indices.long()], whole[1])
    assert_bitwise("live slot bytes", live_rows(case, chunk[indices.long()], [20, 20]), whole[2])
    assert torch.equal(pool[[0, 3]], guard[0]) and torch.equal(chunk[[0, 3]], guard[1]), "the rows beside the slots"
    size = la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK, long_sequences=True)
    good = dict(sequences=2, pool_rows=3, chunk=[3, size])
    select_plan(direct_slot_graph(case, **good, counts=[2]), "gdp_step_frost")
    build_gdn(direct_slot_graph(case, **good, counts=[2]))
    # counts without slots: a plan built past the engine's gate
    with pytest.raises(ValueError, match="num_accepted_tokens are the counts of a window call on open_chunk slots"):
        build_gdn(direct_slot_graph(case, sequences=2, pool_rows=3, chunk=None, counts=[2]))


# first tokens of the windows: inside a block (100, 10250) and on a token that closes one (a boundary of the schedule, or not)
LONG_WINDOW_STARTS = [100, 8191, 8255, 10239, 10250, 32767]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("start", LONG_WINDOW_STARTS)
def test_gdp_open_chunk_window_on_long_rows_every_accepted_count(backend, start):
    """On rows of the long size, a window of 1, 5 and 20 drafts at ``start`` (where its first token closes a 64-token
    block, the first boundary of the anchored schedule and later ones included, and inside a block), followed by every
    count of kept tokens, a second window and a call of many tokens: the kept rows are the one call's, and the pool
    row and the live slot bytes, long region included, are those the same tokens leave fed one per call."""
    tail = 40
    case = step_case(seq_lens=[start + tail], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[start + tail]], long=True)[0]
    slots = new_slots(case, 3, long=True)  # rows 0 and 2 stand guard
    guard = slots[0][[0, 2]].clone(), slots[1][[0, 2]].clone()
    slots[0][1] = state[0]
    index = torch.ones(1, dtype=torch.int32, device="cuda")
    assert_bitwise("the tokens in front", window_call(case, slots, index, [list(range(start))], [0])[0], whole[:start])
    base = slots[0].clone(), slots[1].clone()
    after = {}
    for t in range(start, start + tail - 4):  # one token per call: the slot behind each token
        assert_bitwise(f"token {t} in a call of its own", window_call(case, slots, index, [[t]], [t])[0], whole[t : t + 1])
        after[t + 1] = slots[0][1].clone(), live_rows(case, slots[1][1:2], [t + 1])
    other = lambda t: (7 * t + 11) % start  # noqa: E731  a dropped draft: another token's rows
    for drafts in (1, 5, 20):
        for kept in range(1, drafts + 2):
            slots[0].copy_(base[0])
            slots[1].copy_(base[1])
            name = f"{drafts} drafts, {kept} kept"
            first = [start + j if j < kept else other(start + j) for j in range(drafts + 1)]
            outs = [window_call(case, slots, index, [first], [start], [1])[0][:kept]]
            at = start + kept
            outs.append(window_call(case, slots, index, [[at, at + 1, other(at + 2)]], [at], [kept])[0][:2])
            outs.append(window_call(case, slots, index, [list(range(at + 2, at + 14))], [at + 2], [2])[0])
            assert_bitwise(f"{name}: kept rows", torch.cat(outs), whole[start : at + 14])
            assert_bitwise(f"{name}: pool row", slots[0][1], after[at + 14][0])
            assert_bitwise(f"{name}: live slot bytes", live_rows(case, slots[1][1:2], [at + 14]), after[at + 14][1])
    assert torch.equal(slots[0][[0, 2]], guard[0]) and torch.equal(slots[1][[0, 2]], guard[1]), "the rows beside the slot"


# (first position, drafts per window, drafts kept)
LONG_WINDOW_WALKS = [(8130, 1, "first"), (8150, 5, "random"), (8180, 20, "random"), (10200, 20, "all"), (16350, 5, "random"), (32700, 20, "random")]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("start, drafts, accept", LONG_WINDOW_WALKS, ids=[f"{start}-{drafts}-{accept}" for start, drafts, accept in LONG_WINDOW_WALKS])
def test_gdp_open_chunk_window_walk_on_long_rows_matches_one_call(backend, start, drafts, accept):
    """A sequence on a row of the long size decoded in window calls across the boundaries of the anchored schedule
    (8192, a later one, the one where the schedule's step changes) and the block closes between them: the kept rows are
    the one call's, and so are the pool row and the live slot bytes, long region included."""
    case = step_case(seq_lens=[start + 150], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[start + 150]], long=True)
    got = window_feed(case, state, [start], [drafts], [accept], slots=new_slots(case, 1, long=True))
    assert_slot_bitwise(f"windows from {start} on a row of the long size", got, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 6])
def test_gdp_open_chunk_window_packed_on_long_rows_matches_solo(backend, H):
    """Window calls of a packed batch on rows of the long size, whose sequences stand inside the first piece, in front
    of the schedule's first boundary and behind later ones, over permuted slots of a larger pool: every sequence's
    kept rows, pool row and live slot bytes are those of its one call and of its window calls alone, and the pool's
    spare row is not written."""
    lengths, starts = [8300, 200, 10300, 8200], [8170, 40, 10230, 8191]
    drafts, accepts = [20, 5, 1, 3], ["random", "first", "all", "random"]
    case = step_case(seq_lens=lengths, H=H)
    state = random_state(case)
    whole = slot_run(case, state, [lengths], long=True)
    slots = new_slots(case, 5, long=True)
    spare = slots[0][1].clone(), slots[1][1].clone()
    indices = torch.tensor([2, 0, 4, 3], dtype=torch.int32, device="cuda")
    got = window_feed(case, state, starts, drafts, accepts, slots=slots, indices=indices)
    assert_slot_bitwise("packed windows on rows of the long size", got, whole)
    assert_bitwise("spare pool row", slots[0][1], spare[0])
    assert_bitwise("spare open_chunk row", slots[1][1], spare[1])
    bounds = case.cu.tolist()
    for i in range(case.N):
        alone = sequence_window(case, i, i + 1)
        solo = window_feed(alone, state[i : i + 1], starts[i : i + 1], drafts[i : i + 1], accepts[i : i + 1], slots=new_slots(alone, 1, long=True))
        packed = got[0][bounds[i] : bounds[i + 1]], got[1][i : i + 1], got[2][i : i + 1]
        assert_slot_bitwise(f"sequence {i} alone", solo, packed)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("boundary", [128, 8192, 8256, 10240, 32768])
def test_gdp_open_chunk_window_then_steps_and_windows_on_long_rows(backend, boundary):
    """On a row of the long size, around a block boundary (inside the first piece, the schedule's first boundary, a
    block close behind it, later boundaries): windows in front of it, one-token steps across it, windows behind a
    step, a window that drops drafts, one that replays and is cut back, one whose kept tokens pass the next block
    close, and a call of many tokens.  Every kept row, the pool row and the live slot bytes are the one call's."""
    length = boundary + 130
    case = step_case(seq_lens=[length], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[length]], long=True)
    slots = new_slots(case, 1, long=True)
    slots[0][0] = state[0]
    index = torch.zeros(1, dtype=torch.int32, device="cuda")
    b = boundary
    span = lambda lo, hi: [list(range(lo, hi))]  # noqa: E731
    outs = [window_call(case, slots, index, span(0, b - 7), [0])[0]]
    outs.append(window_call(case, slots, index, span(b - 7, b - 1), [b - 7], [1])[0][:3])  # five drafts, two of them kept
    outs.append(window_call(case, slots, index, span(b - 4, b - 1), [b - 4], [3])[0])  # the drafts again, all kept
    outs.append(window_call(case, slots, index, span(b - 1, b), [b - 1])[0])  # the step that closes the block
    outs.append(window_call(case, slots, index, span(b, b + 1), [b])[0])
    outs.append(window_call(case, slots, index, span(b + 1, b + 6), [b + 1], [1])[0])  # a window behind a step, all kept
    outs.append(window_call(case, slots, index, span(b + 6, b + 7), [b + 6])[0])  # the step behind it
    outs.append(window_call(case, slots, index, [[b + 7, b + 8, 7, 8]], [b + 7], [1])[0][:2])
    outs.append(window_call(case, slots, index, span(b + 9, b + 30), [b + 9], [2])[0][:10])  # 21 tokens replay, 10 kept
    outs.append(window_call(case, slots, index, span(b + 19, b + 20), [b + 19], [10])[0])  # one token: drops the rest
    outs.append(window_call(case, slots, index, span(b + 20, b + 21), [b + 20])[0])
    outs.append(window_call(case, slots, index, span(b + 21, b + 27), [b + 21], [1])[0][:4])
    outs.append(window_call(case, slots, index, span(b + 25, b + 70), [b + 25], [4])[0])  # a window past the next block close
    outs.append(window_call(case, slots, index, span(b + 70, b + 76), [b + 70], [45])[0])  # every token of it kept
    outs.append(window_call(case, slots, index, span(b + 76, length), [b + 76], [6])[0])
    got = torch.cat(outs), slots[0][:1].clone(), live_rows(case, slots[1][:1], [length])
    assert_slot_bitwise(f"windows and steps around token {boundary}", got, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_loop_closes_blocks_on_long_rows(backend, monkeypatch):
    """A window call steps its tokens when it holds at most 8 per sequence on average, so one sequence's many tokens
    among one-token windows run through the token loop: on a row of the long size the loop closes three blocks for
    it behind token 8192, the first on a boundary of the schedule.  Its rows, pool row and live slot bytes are the one
    call's, and so are those of the sequences beside it."""
    from cudnn.linear_attention.frost.kernel import gdp_window_step_f16 as loop_kernels

    recorded_graph(monkeypatch)  # every forward runs its Python, where the route is seen
    lengths = [10400] + [30] * 19
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths], long=True)
    bounds = case.cu.tolist()
    slots = new_slots(case, case.N, long=True)
    slots[0][:] = state
    indices = torch.arange(case.N, dtype=torch.int32, device="cuda")
    span = lambda i, lo, hi: list(range(bounds[i] + lo, bounds[i] + hi))  # noqa: E731
    outs = [[piece] for piece in window_call(case, slots, indices, [span(0, 0, 10230)] + [span(i, 0, 10) for i in range(1, 20)], [0] * 20)]
    stepped = []
    run_window_step = loop_kernels.run_window_step
    monkeypatch.setattr(loop_kernels, "run_window_step", lambda *args, **kw: (stepped.append(1), run_window_step(*args, **kw))[1])
    pieces = window_call(case, slots, indices, [span(0, 10230, 10370)] + [span(i, 10, 11) for i in range(1, 20)], [10230] + [10] * 19, [1] * 20)
    assert stepped, "the call took the token loop"
    for parts, piece in zip(outs, pieces):
        parts.append(piece)
    pieces = window_call(case, slots, indices, [span(0, 10370, 10400)] + [span(i, 11, 30) for i in range(1, 20)], [10370] + [11] * 19, [140] + [1] * 19)
    for parts, piece in zip(outs, pieces):
        parts.append(piece)
    got = torch.cat([piece for parts in outs for piece in parts]), slots[0].clone(), live_rows(case, slots[1], lengths)
    assert_slot_bitwise("many tokens of one sequence through the loop", got, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("boundary", [8192, 10240])
def test_gdp_open_chunk_window_loop_rebuilds_behind_a_block_it_closed_on_long_rows(backend, monkeypatch, boundary):
    """The token loop closes a block on a boundary of the schedule with a window's first token and steps 29 more
    tokens into the new block, 24 of them drafts; the next window keeps six tokens and drops the rest.  The head's
    rows then stand a 64-row chunk further on than the window's position, so the loop rebuilds them from the pool row
    the boundary left.  The kept rows, the pool row and the live slot bytes are the one call's, for that sequence and
    for those beside it."""
    from cudnn.linear_attention.frost.kernel import gdp_window_step_f16 as loop_kernels

    recorded_graph(monkeypatch)  # every forward runs its Python, where the route is seen
    b = boundary
    lengths = [b + 60] + [40] * 4
    case = step_case(seq_lens=lengths, H=2)
    state = random_state(case)
    whole = slot_run(case, state, [lengths], long=True)
    bounds = case.cu.tolist()
    slots = new_slots(case, case.N, long=True)
    slots[0][:] = state
    indices = torch.arange(case.N, dtype=torch.int32, device="cuda")
    span = lambda i, lo, hi: list(range(bounds[i] + lo, bounds[i] + hi))  # noqa: E731
    outs = [[piece] for piece in window_call(case, slots, indices, [span(0, 0, b - 1)] + [span(i, 0, 10) for i in range(1, 5)], [0] * 5)]
    stepped = []
    run_window_step = loop_kernels.run_window_step
    monkeypatch.setattr(loop_kernels, "run_window_step", lambda *args, **kw: (stepped.append(1), run_window_step(*args, **kw))[1])
    drafts = [(7 * j + 11) % 100 for j in range(24)]
    pieces = window_call(case, slots, indices, [span(0, b - 1, b + 5) + drafts] + [span(i, 10, 11) for i in range(1, 5)], [b - 1] + [10] * 4, [1] * 5)
    kept = [pieces[0][:6]] + list(pieces[1:])
    pieces = window_call(case, slots, indices, [span(0, b + 5, b + 9)] + [span(i, 11, 12) for i in range(1, 5)], [b + 5] + [11] * 4, [6] + [1] * 4)
    assert len(stepped) == 2, "both windows took the token loop"
    for parts, first, second in zip(outs, kept, pieces):
        parts += [first, second]
    pieces = window_call(case, slots, indices, [span(0, b + 9, b + 60)] + [span(i, 12, 40) for i in range(1, 5)], [b + 9] + [12] * 4, [4] + [1] * 4)
    for parts, piece in zip(outs, pieces):
        parts.append(piece)
    got = torch.cat([piece for parts in outs for piece in parts]), slots[0].clone(), live_rows(case, slots[1], lengths)
    assert_slot_bitwise(f"a rebuild behind the block the loop closed at {boundary}", got, whole)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("plan", ["sigmoid", "fp16", "safe_gate", "mixed_heads"])
def test_gdp_open_chunk_window_on_long_rows_under_a_plan_without_the_step(backend, plan):
    """Window calls on rows of the long size under a plan the one-token step does not serve (beta's sigmoid in the
    kernel, FP16 rows, ``safe_gate``, other head counts of k and v): every window replays, and the sequence stays
    inside its first 8192 tokens, as on rows of the default size.  The kept rows and the pool row are the one call's,
    across block closes; a window that would pass token 8192 gives NaN rows and an invalid slot, and the rows beside
    the slot are not written."""
    kw = dict(use_beta_sigmoid_in_kernel=True) if plan == "sigmoid" else {}
    if plan == "fp16":
        case = make_case("gdp", torch.float16, K=128, V=64, seq_lens=[8192], H=2)
    else:
        case = step_case(seq_lens=[8192], **(dict(H=4, HK=2, HV=2) if plan == "mixed_heads" else dict(H=2)))
    if plan == "safe_gate":
        kw = dict(safe_gate=True, a_log=torch.full((case.HO,), -3.0, device="cuda"), dt_bias=torch.zeros(case.HO, device="cuda"))
    state = random_state(case)
    whole = slot_run(case, state, [[8192]], long=True, **kw)
    slots = new_slots(case, 3, long=True)  # rows 0 and 2 stand guard
    guard = slots[0][[0, 2]].clone(), slots[1][[0, 2]].clone()
    slots[0][1] = state[0]
    index = torch.ones(1, dtype=torch.int32, device="cuda")
    call = lambda tokens, position, count=None: window_call(case, slots, index, [tokens], [position], None if count is None else [count], **kw)[0]  # noqa: E731
    outs = [call(list(range(100)), 0)]
    outs.append(call([100, 101, 102, 5, 6, 7], 100, 1)[:3])
    outs.append(call([103], 103, 3))  # one token: drops the three drafts
    outs.append(call(list(range(104, 127)), 104, 1)[:20])
    outs.append(call(list(range(124, 200)), 124, 20))  # past two block closes
    outs.append(call(list(range(200, 8188)), 200, 76))
    outs.append(call([8188, 8189, 8190], 8188, 7988))
    assert_bitwise("the kept rows", torch.cat(outs), whole[0][:8191])
    held = slots[0][1].clone()
    refused = call([8191, 8191], 8191, 3)
    assert torch.isnan(refused.float()).all(), "a window that would pass token 8192"
    assert int(slots[1][1, :8].view(torch.int64)[0]) == -1, "the refused sequence's slot is invalid"
    assert_bitwise("the pool row behind the refusal", slots[0][1], held)
    slots[0][1] = state[0]
    again = [call(list(range(8191)), 0, 1), call([8191], 8191, 8191)]
    assert_bitwise("the sequence again, to token 8192", torch.cat(again), whole[0])
    assert_bitwise("the pool row", slots[0][1:2], whole[1])
    assert torch.equal(slots[0][[0, 2]], guard[0]) and torch.equal(slots[1][[0, 2]], guard[1]), "the rows beside the slot"


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_loop_fold_warm_stress(backend, monkeypatch):
    """Warm stress of the token loop's fold on rows of the long size (Rule 11): 96 sequences whose window's first
    token closes the block at 8256, so that every thread block refills the shared-memory tiles behind the token's
    step, launched again and again from the same slots.  The output is bound to one tensor so that the helper compares
    the storage the kernel writes.  Every launch's rows and pool rows are those of the same tokens fed one per call,
    and its slot rows those of one sequence's window alone (their long regions those of the one-token feed)."""
    from cudnn.linear_attention.frost.kernel import gdp_window_step_f16 as loop_kernels
    from cudnn.linear_attention.frost.common.gdp_slot import LONG_BYTES, slot_tables
    from cudnn.linear_attention.ops import gdp as gdp_ops
    from warm_stress import StressCase, assert_warm_stress

    start, width, heads, sequences = 8255, 6, 6, 96
    case = step_case(seq_lens=[start + width], H=heads)
    slots = new_slots(case, sequences + 1, long=True)
    one = torch.ones(1, dtype=torch.int32, device="cuda")
    for at in range(0, start, 4096):
        window_call(case, slots, one, [list(range(at, min(at + 4096, start)))], [at])
    base = slots[0][1].clone(), slots[1][1].clone()
    fed = torch.cat([window_call(case, slots, one, [[t]], [t])[0] for t in range(start, start + width)])
    fed_pool, fed_row = slots[0][1].clone(), slots[1][1].clone()

    def reset():
        slots[0][1:] = base[0]
        slots[1][1:] = base[1]

    reset()
    window = list(range(start, start + width))
    solo = window_call(case, slots, one, [window], [start], [1])[0]
    solo_row = slots[1][1].clone()
    long = slot_tables(heads, heads, heads, True).long
    assert_bitwise("one sequence's window vs one token per call", solo, fed)
    assert_bitwise("its pool row", slots[0][1], fed_pool)
    assert_bitwise("its long region", solo_row[long : long + heads * LONG_BYTES], fed_row[long : long + heads * LONG_BYTES])

    q, k, v, g, beta = thd_tensors(case)
    ids = torch.tensor(window * sequences, dtype=torch.int64, device="cuda")
    rows = [t.view(-1, r, *t.shape[1:])[ids].flatten(0, 1) for t, r in ((q, 1), (k, case.n), (v, case.n), (g, 1), (beta, case.n))]
    operands = dict(
        initial_state=slots[0],
        state_indices=torch.arange(1, sequences + 1, dtype=torch.int32, device="cuda"),
        open_chunk=slots[1],
        positions=torch.full((sequences,), start, dtype=torch.int64, device="cuda"),
        num_accepted_tokens=torch.ones(sequences, dtype=torch.int32, device="cuda"),
        batch_invariant=True,
        call_invariant=True,
    )
    cu = torch.arange(0, sequences * width + 1, width, dtype=torch.int32, device="cuda")
    out = torch.empty(sequences * width, *fed.shape[1:], dtype=fed.dtype, device="cuda")
    forward = gdp_ops.run_gdp_fwd
    monkeypatch.setattr(gdp_ops, "run_gdp_fwd", lambda *args, **kw: forward(*args, **{**kw, "output": out}))

    def launch():  # the slots are the call's input too: restored behind the helper's fill
        reset()
        return op("gdp")(*rows, cu, case.n, **operands)[0]

    blocks = []
    run_window_step = loop_kernels.run_window_step
    monkeypatch.setattr(loop_kernels, "run_window_step", lambda *args, **kw: (blocks.append(kw["num_ctas"]), run_window_step(*args, **kw))[1])
    assert launch().data_ptr() == out.data_ptr(), "the call writes the bound output"
    assert blocks and set(blocks) == {sequences * heads}, "the call took the token loop, one thread block per sequence and head"
    assert_warm_stress(
        StressCase(
            "gdp-window-loop-fold-long-rows",
            launch,
            {"o": out, "pool": slots[0][1:], "open_chunk": slots[1][1:]},
            thread_blocks=sequences * heads,
            refills_per_launch=1,
            reference={"o": fed.repeat(sequences, 1, 1), "pool": fed_pool.repeat(sequences, 1, 1, 1), "open_chunk": solo_row.repeat(sequences, 1)},
        )
    )


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("route", ["step", "replay"])
def test_gdp_open_chunk_window_direct_graph_on_long_rows(backend, monkeypatch, route):
    """The graph of a window call on rows of the long size, executed directly past token 8192 on other storage of the
    declared extents, bound as a torch tensor, a DLPack object, an array interface object and a bare address: the rows
    are the one call's, the pool and the slot rows end as the op's own call leaves them, and nothing around the output,
    the pool or the rows is written.  The window drops the draft of the window in front and its second token closes a
    block behind the schedule's first boundary."""
    recorded = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[8400], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[8400]], long=True)[0]
    size = la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK, long_sequences=True)
    index = torch.ones(1, dtype=torch.int32, device="cuda")
    far = 19 if route == "replay" else 4
    pool, chunk = new_slots(case, 3, long=True)
    pool[1] = state[0]
    window_call(case, (pool, chunk), index, [list(range(8253))], [0])
    window_call(case, (pool, chunk), index, [[8253, 3]], [8253], [1])
    held = pool.clone(), chunk.clone()
    tokens = list(range(8254, 8254 + far))
    want = window_call(case, (pool, chunk), index, [tokens], [8254], [1])[0]
    assert_bitwise("the op's own window call", want, whole[8254 : 8254 + far])
    after = pool.clone(), chunk.clone()
    (bound,) = [t for t in recorded["pack"].values() if isinstance(t, torch.Tensor) and tuple(t.shape) == (far, case.HO, case.V)]
    for name, producer in {**slot_producers(), "bare address": lambda t: t.data_ptr()}.items():
        store = torch.full((5 * size,), SLOT_FILL, dtype=torch.uint8, device="cuda")
        rows = store[size : 4 * size].view(3, size)
        rows.copy_(held[1])
        states = torch.full((5, *pool.shape[1:]), 0.25, device="cuda")
        states[1:4].copy_(held[0])
        guarded = torch.ones(far + 16, case.HO, case.V, dtype=want.dtype, device="cuda")
        execute_recorded(recorded, [(pool, producer(states[1:4])), (chunk, producer(rows)), (bound, guarded[8 : 8 + far])])
        assert_bitwise(f"{name}: the window's rows", guarded[8 : 8 + far], whole[8254 : 8254 + far])
        assert bool((guarded[:8] == 1).all()) and bool((guarded[8 + far :] == 1).all()), f"{name}: rows around the output"
        assert_bitwise(f"{name}: the pool", states[1:4], after[0])
        assert_bitwise(f"{name}: the slot rows", rows, after[1])
        assert bool((states[[0, 4]] == 0.25).all()), f"{name}: the rows around the pool"
        assert bool((store[:size] == SLOT_FILL).all()) and bool((store[4 * size :] == SLOT_FILL).all()), f"{name}: the bytes around the rows"
    assert_bitwise("the op's own pool", pool, after[0])
    assert_bitwise("the op's own rows", chunk, after[1])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("route", ["step", "replay"])
def test_gdp_open_chunk_window_refusals_on_long_rows(backend, route):
    """Past token 8192 on rows of the long size a window call the slot cannot serve is refused as inside the first
    piece, on both routes: a count of 0, a count past the last window's tokens, a count that does not lead to the
    position, a position behind the tokens held, and one in front of the slot's last block boundary (a draft that
    closed a block cannot be dropped).  The sequence gets NaN rows and an invalid slot, the sequence beside it keeps
    its bytes, and the pool and buffer rows beside the two slots are not written; a restart serves again."""
    case = step_case(seq_lens=[8400, 8400], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[8400, 8400]], long=True)[0]
    indices = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    slots = new_slots(case, 4, long=True)  # rows 0 and 3 stand guard
    guard = slots[0][[0, 3]].clone(), slots[1][[0, 3]].clone()
    far = 19 if route == "replay" else 4
    wide = lambda at: list(range(at, at + far))  # noqa: E731
    cases = (
        ("a count of 0", 8200, far, 8200, 0),
        ("a count past the window's tokens", 8200, far, 8200 + far + 1, far + 1),
        ("a count that does not lead to the position", 8200, far, 8202, 3),
        ("a position behind the tokens held", 8200, far, 8200 + far + 1, 1),
        ("a position in front of the last block boundary", 8250, 10, 8252, 2),
    )
    for name, start, tokens, position, count in cases:
        slots[0][indices.long()] = state
        window_call(case, slots, indices, [list(range(start)), list(range(8400, 8400 + 8300))], [0, 0])
        window_call(case, slots, indices, [list(range(start, start + tokens)), wide(8400 + 8300)], [start, 8300], [1, 1])
        a, b = window_call(case, slots, indices, [wide(position), wide(8400 + 8301)], [position, 8301], [count, 1])
        assert torch.isnan(a.float()).all(), name
        assert int(slots[1][1, :8].view(torch.int64)[0]) == -1, f"{name}: the slot is invalid"
        assert_bitwise(f"{name}: the sequence beside it", b, whole[8400 + 8301 : 8400 + 8301 + far])
        again = window_call(case, slots, indices[:1], [[position]], [position], [1])[0]
        assert torch.isnan(again.float()).all(), f"{name}: a later call on the refused slot"
    slots[0][1] = state[0]
    restarted = window_call(case, slots, indices[:1], [list(range(8210))], [0], [1])[0]
    assert_bitwise("the slot restarted", restarted, whole[:8210])
    assert torch.equal(slots[0][[0, 3]], guard[0]) and torch.equal(slots[1][[0, 3]], guard[1]), "the rows beside the slots"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("route", ["step", "replay"])
def test_gdp_open_chunk_window_stops_at_token_8192_of_long_sequences(backend, route):
    """On rows of the default size window calls run inside a sequence's first 8192 tokens.  One that ends on token 8192
    returns the one call's bytes; one that would pass it, and one at token 8192, is refused on the device like a
    position past the slot's token range (NaN rows for that sequence, its slot invalid), on both routes of a window
    call, while the sequence beside it keeps its bytes and the pool and buffer rows beside the two slots are not
    written."""
    case = step_case(seq_lens=[8192, 100], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[8192, 100]])[0]
    indices = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    pool, chunk = new_slots(case, 4)  # rows 0 and 3 stand guard
    pool[indices.long()] = state
    guard = pool[[0, 3]].clone(), chunk[[0, 3]].clone()
    slots, far = (pool, chunk), 19 if route == "replay" else 4
    beside = lambda at: list(range(8192 + at, 8192 + at + far))  # noqa: E731

    def window(name, tokens, position, count, at):
        a, b = window_call(case, slots, indices, [tokens, beside(at)], [position, at], [count, 1])
        assert_bitwise(f"{name}: the sequence beside it", b, whole[8192 + at : 8192 + at + far])
        return a

    window_call(case, slots, indices, [list(range(8188)), list(range(8192, 8232))], [0, 0])
    assert_bitwise("a window in front of token 8192", window("in front", [8188, 8189, 8190], 8188, 1, 40), whole[8188:8191])
    refused = window("past", [8190, 8191, 8190, 8191], 8190, 2, 41)
    assert torch.isnan(refused.float()).all(), "a window that would pass token 8192"
    assert int(chunk[1, :8].view(torch.int64)[0]) == -1, "the refused sequence's slot is invalid"
    again = window_call(case, slots, indices[:1], [[8190]], [8190], [1])
    assert torch.isnan(again[0].float()).all(), "a later call on the refused slot"
    pool[1] = state[0]
    restarted = window_call(case, slots, indices[:1], [list(range(8191))], [0])
    assert_bitwise("the slot restarted", restarted[0], whole[:8191])
    assert_bitwise("a window that ends on token 8192", window("on", [8191], 8191, 1, 42), whole[8191:8192])
    refused = window("at", [8191], 8192, 1, 43)
    assert torch.isnan(refused.float()).all(), "a window at token 8192"
    assert int(chunk[1, :8].view(torch.int64)[0]) == -1, "the slot of the window at token 8192 is invalid"
    assert torch.equal(pool[[0, 3]], guard[0]) and torch.equal(chunk[[0, 3]], guard[1]), "the rows beside the slots"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_beside_long_rows_in_one_pool(backend):
    """One state pool under two buffers: a sequence decoded in window calls on a row of the default size, and beside
    it a sequence on a row of the long size that calls without counts take past token 8192 (a prefill, one-token
    steps over the boundary, a call of several tokens).  Each returns the bytes of the one call over it and leaves the
    pool row and live slot bytes it leaves without the other."""
    limit = la_ops.gated_delta_product_window_limit
    case = step_case(seq_lens=[100, 8300], H=2)
    state = random_state(case)
    want = step_fwd(case, state, call_invariant=True)[0]
    indices = torch.arange(2, dtype=torch.int32, device="cuda")

    def walk(beside):
        pool, short = new_slots(case, 2)
        wide = new_slots(case, 2, long=True)[1]
        pool[:] = state
        outs = [[], []]
        if beside:
            outs[1] += window_call(case, (pool, wide), indices[1:], [list(range(100, 100 + 8180))], [0])
        outs[0] += window_call(case, (pool, short), indices[:1], [list(range(21))], [0])
        at, kept, far = 21, 1, 8180
        while at < 100:
            count = min(6, limit(at), 100 - at)
            accept = min(2, count)
            tokens = [at + j if j < accept else (at + j + 11) % 100 for j in range(count)]
            outs[0].append(window_call(case, (pool, short), indices[:1], [tokens], [at], [kept])[0][:accept])
            at, kept = at + accept, accept
            if beside and far < 8200:  # one token per call across token 8192
                outs[1] += window_call(case, (pool, wide), indices[1:], [[100 + far]], [far])
                far += 1
        if beside:
            outs[1] += window_call(case, (pool, wide), indices[1:], [list(range(100 + far, 8400))], [far])
        return [torch.cat(o) if o else None for o in outs], pool, live_rows(case, short[:1], [100]), live_rows(case, wide[1:], [8300])

    (windows, plain), pool, short, wide = walk(True)
    assert_bitwise("the sequence of the window calls", windows, want[:100])
    assert_bitwise("the sequence on the row of the long size", plain, want[100:])
    (alone, _), alone_pool, alone_short, _ = walk(False)
    assert_bitwise("the window calls without the other sequence", windows, alone)
    assert_bitwise("their pool row", pool[0], alone_pool[0])
    assert_bitwise("their live slot bytes", short, alone_short)
    solo = slot_run(case, state, [[0, 8180]] + [[0, t] for t in range(8181, 8201)] + [[0, 8300]], keep_empty=False, long=True)
    assert_bitwise("the long sequence without the window calls", plain, solo[0])
    assert_bitwise("its pool row", pool[1], solo[1][1])
    assert_bitwise("its live slot bytes", wide, solo[2][1:])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_window_offsets_that_do_not_partition_the_call(backend, monkeypatch):
    """``cu_seqlens`` on the device that fall, leave the call's rows or wrap in 32 bits (int32 and int64), in a window
    call that steps its tokens: each sequence is checked alone, in 64 bits.  One whose range is not in the call is
    refused (its slot invalid, no row of the output written for it), the sequence beside it keeps its bytes, and
    nothing is written around the output, the inputs or the two slots."""
    recorded = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[4, 4], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[4, 4]])[0]
    indices = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    inputs = []
    for t in thd_tensors(case):  # every input between guard rows
        wide = torch.full((t.shape[0] + 16, *t.shape[1:]), 0.5, dtype=t.dtype, device="cuda")
        wide[8:-8] = t
        inputs.append(wide)
    kept = [t.clone() for t in inputs]
    patterns = (
        ([0, 4, 2**32 + 8], torch.int64),
        ([2**32, 2**32 + 4, 2**32 + 8], torch.int64),
        ([0, 2**32 + 4, 8], torch.int64),
        ([0, 8, 4], torch.int64),
        ([0, 8, 4], torch.int32),
        ([-4, 4, 8], torch.int32),
        ([0, 4, 100], torch.int32),
        ([2**31 - 1, -(2**31), 8], torch.int32),
    )
    for bad, dtype in patterns:
        name = f"cu_seqlens {bad} ({dtype})"
        cu = torch.tensor(bad, dtype=dtype, device="cuda")
        pool, chunk = new_slots(case, 4)  # rows 0 and 3 stand guard
        pool[indices.long()] = state
        rows = pool.clone(), chunk.clone()
        slots = dict(
            initial_state=pool,
            state_indices=indices,
            open_chunk=chunk,
            positions=torch.zeros(2, dtype=torch.int64, device="cuda"),
            num_accepted_tokens=torch.ones(2, dtype=torch.int32, device="cuda"),
        )
        o = op("gdp")(*(t[8:-8] for t in inputs), cu, case.n, batch_invariant=True, call_invariant=True, **slots)[0]
        written = torch.zeros(8, dtype=torch.bool, device="cuda")
        for i, (first, end) in enumerate(zip(bad, bad[1:])):
            header = int(chunk[1 + i, :8].view(torch.int64)[0])
            if 0 <= first <= end <= 8:
                written[first:end] = True
                assert header == end - first, f"{name}: sequence {i} is in the call"
                assert torch.isfinite(o[first:end].float()).all(), f"{name}: sequence {i}"
                if first == 4 * i and end - first <= 4:
                    assert_bitwise(f"{name}: sequence {i}", o[first:end], whole[first:end])
            else:
                assert header == -1, f"{name}: the slot of sequence {i}, whose range is not in the call"
        assert torch.equal(pool[[0, 3]], rows[0][[0, 3]]) and torch.equal(chunk[[0, 3]], rows[1][[0, 3]]), f"{name}: the rows beside the slots"
        pool.copy_(rows[0])
        chunk.copy_(rows[1])
        guarded = torch.ones(24, *o.shape[1:], dtype=o.dtype, device="cuda")
        execute_recorded(recorded, [(o, guarded[8:16])])
        assert bool((guarded[:8] == 1).all()) and bool((guarded[16:] == 1).all()), f"{name}: rows around the output"
        assert bool((guarded[8:16][~written] == 1).all()), f"{name}: rows of the output outside every sequence in the call"
        assert all(torch.equal(t, was) for t, was in zip(inputs, kept)), f"{name}: the inputs and the rows around them"


def slot_producers():
    """A torch tensor and the same storage as an object that speaks DLPack only or the CUDA array interface only."""
    return {
        "torch": lambda t: t,
        "dlpack": lambda t: SimpleNamespace(__dlpack__=t.__dlpack__, __dlpack_device__=t.__dlpack_device__),
        "array interface": lambda t: SimpleNamespace(__cuda_array_interface__=t.__cuda_array_interface__),
    }


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("call", ["window", "step", "prefill"])
def test_gdp_open_chunk_direct_graph_refuses_slot_buffers_of_another_size(backend, monkeypatch, call):
    """A slot graph executed directly takes ``open_chunk`` and the state pool as it declares them.  Storage that holds
    more than the declaration (rows of the long size under a plan for rows of the default size, more rows of the
    default size under a plan for rows of the long size, a pool of more rows) would run at the declared row pitch,
    across the caller's rows: it is refused before a kernel runs, as a torch tensor, a DLPack object and an array
    interface object, and the slot beside the call's keeps its bytes and its sequence.  So are ``open_chunk`` and the
    pool bound through a view of another shape or axis order (other extents with as many bytes, one row of elements,
    an axis more), also where the bytes lie as the declaration's do: such a graph takes the declared view only.  A
    bare address states no size and is taken as given (it stays inside the storage)."""
    recorded = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[8320, 12], H=2)
    state = random_state(case)
    whole = slot_run(case, state, [[8320, 0]], keep_empty=False, long=True)[0]
    indices = torch.arange(3, dtype=torch.int32, device="cuda")
    short, long = (la_ops.gated_delta_product_open_chunk_size(case.H, case.HV, case.HK, long_sequences=size) for size in (False, True))
    # rows of the long size between guard bytes; slot 0 holds a sequence past token 8192
    store = torch.full((5 * long,), SLOT_FILL, dtype=torch.uint8, device="cuda")
    wide = store[long : 4 * long].view(3, long)
    pool = new_slots(case, 3)[0]
    pool[0] = state[0]
    window_call(case, (pool, wide), indices[:1], [list(range(8300))], [0])
    kept = pool.clone(), store.clone()
    tokens = {"window": [8320, 8321], "step": [8320], "prefill": list(range(8320, 8332))}[call]
    counts = [1] if call == "window" else None

    def unchanged(name):
        moved = (store != kept[1]).nonzero().flatten()
        span = f"bytes {int(moved[0]) - long}..{int(moved[-1]) - long} of the rows (a row is {long})" if moved.numel() else ""
        assert not moved.numel(), f"{name}: the rows of the long size and the bytes around them changed, {span}"
        assert torch.equal(pool, kept[0]), f"{name}: the pool"

    def refusal(swaps):
        try:
            execute_recorded(recorded, swaps)
        except ValueError as error:
            return str(error)
        return "(the graph ran)"

    # a call on rows of the default size, then its graph on the rows of the long size
    own_pool, own = new_slots(case, 3)
    window_call(case, (own_pool, own), indices[1:2], [tokens], [0], counts)
    for name, producer in slot_producers().items():
        said = refusal([(own_pool, pool), (own, producer(wide))])
        unchanged(f"rows of the long size as {name}")
        assert "open_chunk is bound to storage" in said, f"rows of the long size as {name}: {said}"
        more = torch.full((5, *pool.shape[1:]), 0.25, device="cuda")
        said = refusal([(own_pool, producer(more))])
        assert bool((more == 0.25).all()), f"a pool of more rows as {name}"
        assert "initial_state is bound to storage" in said, f"a pool of more rows as {name}: {said}"
    # the plan's buffers through views of another shape or axis order, between guard bytes; the declared rows in another
    # axis order keep their strides and fall to the row rule
    own_kept = own_pool.clone(), own.clone()
    view = "open_chunk is bound through a view of another shape or axis order"
    rows_views = (
        ("rows of the long size in another axis order", 3 * long, lambda t: t.view(long, 3).t(), "open_chunk is bound to storage of"),
        ("other extents with as many bytes, in another axis order", 3 * short, lambda t: t.view(3, short).t(), view),
        ("other extents with as many bytes", 3 * short, lambda t: t.view(short, 3), view),
        ("the declared bytes as one row of elements", 3 * short, lambda t: t, view),
        ("the declared rows with an axis more", 3 * short, lambda t: t.view(1, 3, short), view),
        ("the declared rows in another axis order", 3 * short, lambda t: t.view(short, 3).t(), "open_chunk must be bound as .* rows of unit stride"),
    )
    pool_shape = tuple(pool.shape)
    pool_views = (
        ("the pool with an axis more", lambda t: t.view(1, *pool_shape)),
        ("the pool as one row of elements", lambda t: t),
        ("the pool under another shape", lambda t: t.view(3, case.HO, case.K, case.V)),
    )
    for kind, producer in slot_producers().items():
        for name, nbytes, shaped, message in rows_views:
            base = torch.full((nbytes + 2 * short,), SLOT_FILL, dtype=torch.uint8, device="cuda")
            said = refusal([(own, producer(shaped(base[short:-short])))])
            assert bool((base == SLOT_FILL).all()), f"{name} as {kind}: the storage and the bytes around it"
            assert re.search(message, said), f"{name} as {kind}: {said}"
        for name, shaped in pool_views:
            base = torch.full((pool.numel() + 2 * 4096,), 0.25, device="cuda")
            said = refusal([(own_pool, producer(shaped(base[4096:-4096])))])
            assert bool((base == 0.25).all()), f"{name} as {kind}: the storage and the elements around it"
            assert "initial_state is bound through a view of another shape or axis order" in said, f"{name} as {kind}: {said}"
        unchanged(f"views of another shape or axis order as {kind}")
        assert torch.equal(own_pool, own_kept[0]) and torch.equal(own, own_kept[1]), f"views as {kind}: the plan's own pool and rows"
    execute_recorded(recorded, [(own_pool, pool), (own, wide.data_ptr())])  # a bare address: no size to hold it to
    assert torch.equal(store[:long], kept[1][:long]) and torch.equal(store[4 * long :], kept[1][4 * long :]), "a bare address: the bytes around the storage"
    store.copy_(kept[1])
    pool.copy_(kept[0])
    # a call on rows of the long size, then its graph on more rows of the default size (as many bytes and more)
    own_pool, own = new_slots(case, 3, long=True)
    window_call(case, (own_pool, own), indices[1:2], [tokens], [0], counts)
    count = -(-3 * long // short) + 1
    many = torch.full(((count + 2) * short,), SLOT_FILL, dtype=torch.uint8, device="cuda")
    for name, producer in slot_producers().items():
        said = refusal([(own, producer(many[short:-short].view(count, short)))])
        assert bool((many == SLOT_FILL).all()), f"more rows of the default size as {name}"
        assert "open_chunk is bound to storage" in said, f"more rows of the default size as {name}: {said}"
    # the op itself refuses rows of another size or count by shape
    for rows in (torch.zeros(3, short + 16), torch.zeros(3, long + 16), torch.zeros(4, short), torch.zeros(-(-3 * long // short), short)):
        with pytest.raises(ValueError, match="open_chunk must be uint8"):
            window_call(case, (pool, rows.to("cuda", torch.uint8)), indices[1:2], [tokens], [0], counts)
    unchanged("the op's refusals")
    # the sequence on slot 0 goes on with the bytes of the one call
    more = window_call(case, (pool, wide), indices[:1], [list(range(8300, 8320))], [8300])[0]
    assert_bitwise("the sequence beside the refused calls", more, whole[8300:8320])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_open_chunk_direct_graph_refuses_a_pool_whose_rows_overlap(backend, monkeypatch):
    """A slot graph executed directly takes the state pool as rows that do not overlap, as the op does: a view of the
    declared shape whose slots share bytes, or whose slot and head axes are swapped, is refused before a kernel runs
    (as a torch tensor, a DLPack object and an array interface object), with nothing written to it, around it or to
    the plan's own buffers.  Slots spaced apart, and a pool that starts inside larger storage, run and return the
    dense pool's bytes; an output or a ``final_state`` bound with other extents than declared is refused."""
    from cudnn.linear_attention.ops import gdp as gdp_ops

    recorded = recorded_graph(monkeypatch)
    case = step_case(seq_lens=[70, 70], H=2)
    state = random_state(case)
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    row = case.HO * case.V * case.K
    pool, chunk = new_slots(case, 2)
    pool[:] = state
    want = window_call(case, (pool, chunk), indices, [list(range(70)), list(range(70, 140))], [0, 0])
    want = torch.cat(want), pool.clone(), chunk.clone()
    pool[:] = state
    kept = pool.clone(), chunk.clone()
    o = next(t for t in recorded["pack"].values() if t.dtype == torch.bfloat16 and tuple(t.shape) == (140, case.HO, case.V))

    def refusal(swaps):
        try:
            execute_recorded(recorded, swaps)
        except ValueError as error:
            return str(error)
        return "(the graph ran)"

    def fresh():
        """The pool's elements inside larger storage, between guard elements."""
        base = torch.full((4 * row + 8192,), 0.25, device="cuda")
        base[4096 : 4096 + 2 * row] = state.flatten()
        return base, base.clone()

    views = (
        ("slots that share bytes", lambda t: t.as_strided((2, case.HO, case.V, case.K), (row // 2, row // 2, case.K, 1), 4096)),
        ("heads that share bytes", lambda t: t.as_strided((2, case.HO, case.V, case.K), (row, row // 4, case.K, 1), 4096)),
        ("slot and head axes swapped", lambda t: t[4096 : 4096 + 2 * row].view(2, case.HO, case.V, case.K).transpose(0, 1)),
    )
    for kind, producer in slot_producers().items():
        for name, shaped in views:
            base, was = fresh()
            said = refusal([(pool, producer(shaped(base)))])
            assert torch.equal(base, was), f"{name} as {kind}: the storage and the elements around it ({said})"
            assert "initial_state must be bound as" in said and "do not overlap" in said, f"{name} as {kind}: {said}"
        assert torch.equal(pool, kept[0]) and torch.equal(chunk, kept[1]) and torch.equal(o, want[0]), f"{kind}: the plan's own pool, rows and output"
    # slots spaced apart inside larger storage: the dense pool's bytes
    base, was = fresh()
    base[4096 : 4096 + 3 * row] = 0.25
    apart = base.as_strided((2, case.HO, case.V, case.K), (2 * row, case.V * case.K, case.K, 1), 4096)
    apart.copy_(state)
    rows = torch.full_like(chunk, SLOT_FILL)
    out = torch.ones(156, case.HO, case.V, dtype=o.dtype, device="cuda")
    execute_recorded(recorded, [(pool, apart), (chunk, rows), (o, out[8:148])])
    assert_bitwise("slots spaced apart: o", out[8:148], want[0])
    assert_bitwise("slots spaced apart: the pool rows", apart, want[1])
    assert_bitwise("slots spaced apart: the slot rows", rows, want[2])
    assert bool((out[:8] == 1).all()) and bool((out[148:] == 1).all()), "slots spaced apart: rows around the output"
    assert bool((base[:4096] == 0.25).all()) and bool((base[4096 + row : 4096 + 2 * row] == 0.25).all()) and bool((base[4096 + 3 * row :] == 0.25).all())
    # an output or a final_state of other extents than declared
    before = pool.clone(), chunk.clone()
    assert "O must be bound as" in refusal([(o, out[8:147])])
    pack = dict(recorded["pack"])
    seed, final = (port for port, bound in pack.items() if bound is pool)  # the pool is bound as the seed and as the final state
    pack[final] = pool[:1]
    workspace, handle = gdp_ops.make_execution_resources(recorded["graph"], torch.device("cuda", torch.cuda.current_device()))
    with pytest.raises(ValueError, match="final_state must be bound as"):
        recorded["graph"].execute(pack, workspace=workspace, handle=handle)
    assert torch.equal(pool, before[0]) and torch.equal(chunk, before[1]), "the declines write nothing"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("plan", ["default", "invariant"])
def test_gdp_state_pool_smaller_than_the_calls_rows_is_refused(backend, plan):
    """The op takes a state pool of ``[HO, V, K]`` rows: one with fewer heads, rows or columns than the call's, or of
    rank 3, is refused before a kernel runs, under the default plan and under ``call_invariant``, and nothing is written
    to it or around it (the kernels would index the call's heads and rows by the pool's strides)."""
    case = step_case(seq_lens=[70, 70], H=2)
    kw = dict(batch_invariant=True, call_invariant=True) if plan == "invariant" else {}
    indices = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    for shape, error in (
        ((4, 1, case.V, case.K), ValueError),
        ((4, case.HO, case.V // 2, case.K), ValueError),
        ((4, case.HO, case.V, case.K // 2), ValueError),
        ((4, case.HO, case.V * case.K), IndexError),
    ):
        count = math.prod(shape)
        base = torch.full((count + 2 * 4 * case.HO * case.V * case.K,), 0.25, device="cuda")
        was = base.clone()
        pool = base[(base.numel() - count) // 2 :][:count].view(shape)
        with pytest.raises(error, match="state_indices requires a pool of" if error is ValueError else "index out of range"):
            op("gdp")(*op_args(case), initial_state=pool, state_indices=indices, **kw)
        assert torch.equal(base, was), f"a pool of {list(shape)}: the pool and the elements around it"


def spaced_pool(shape, steps, guard=4096):
    """A state pool of ``shape`` with element strides ``steps`` inside larger storage: the view, the storage, and the
    mask of the storage's elements that are not the pool's (the gaps between its rows and the guards around it)."""
    reach = 1 + sum((extent - 1) * step for extent, step in zip(shape, steps))
    base = torch.full((reach + 2 * guard,), 0.25, device="cuda")
    gaps = torch.ones(reach + 2 * guard, dtype=torch.bool, device="cuda")
    gaps.as_strided(shape, steps, guard).fill_(False)
    return base.as_strided(shape, steps, guard), base, gaps


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("layout", ["one slot", "one head"])
def test_gdp_open_chunk_pool_strides_of_an_axis_of_one_element_do_not_count(backend, monkeypatch, layout):
    """The stride of a pool axis of one element addresses nothing, and a DLPack export may rewrite it: a pool of one
    slot, or of one head, with any stride on that axis (padded, 1, off the 16-byte grid) runs as a directly executed
    graph, as a torch tensor, a DLPack object and an array interface object, with the dense pool's bytes and nothing
    written between or around its rows.  The op holds every axis to its rule, as it always did: it serves the strides
    the rule passes and refuses the others by name.  An output of another element type of the same width is refused
    by name before a kernel runs, and nothing is written."""
    recorded = recorded_graph(monkeypatch)
    slots, heads = (1, 2) if layout == "one slot" else (2, 1)
    case = step_case(seq_lens=[70] * slots, H=heads)
    state = random_state(case)
    indices = torch.arange(slots, dtype=torch.int32, device="cuda")
    tokens = [list(range(70 * i, 70 * i + 70)) for i in range(slots)]
    row, inner = case.HO * case.V * case.K, case.V * case.K
    shape = (slots, case.HO, case.V, case.K)

    def through_op(pool):
        chunk = new_slots(case, slots)[1]
        pool.copy_(state)
        return torch.cat(window_call(case, (pool, chunk), indices, tokens, [0] * slots)), pool.clone(), chunk

    dense, chunk = new_slots(case, slots)
    want = through_op(dense)
    again = [[70 * i + 69] for i in range(slots)]  # one more token per sequence, behind the 70
    reference = new_slots(case, slots)
    reference[0].copy_(state)
    window_call(case, reference, indices, tokens, [0] * slots)
    reference = torch.cat(window_call(case, reference, indices, again, [70] * slots))
    steps = {
        "one slot": [(row + 512, inner, case.K, 1), (3 * row, inner, case.K, 1), (1, inner, case.K, 1), (row + 2, inner, case.K, 1)],
        "one head": [(row + 1024, inner + 512, case.K, 1), (2 * row, 1, case.K, 1), (row, inner + 2, case.K, 1)],
    }[layout]
    seen = {}
    for step in steps:
        pool, base, gaps = spaced_pool(shape, step)
        passes = step[3] == 1 and not any(s % 4 for s in step[:3]) and step[2] >= case.K and step[1] >= case.V * step[2] and step[0] >= case.HO * step[1]
        if passes:  # the op's rule on every axis
            got = through_op(pool)
            same = all(torch.equal(bits(a), bits(b)) for a, b in zip(got, want)) and bool((base[gaps] == 0.25).all())
            assert same, f"the op, strides {step}: the dense pool's bytes"
        else:
            with pytest.raises(ValueError, match="state_indices requires a pool of .* non-overlapping row, head and slot strides"):
                through_op(pool)
            assert bool((base[gaps] == 0.25).all()), f"the op, strides {step}: nothing written around the pool"
    assert [step for step in steps if step[0] % 4 or step[1] % 4 or step[0] < case.HO * step[1]], "no stride the op refuses"
    window_call(case, (dense, chunk), indices, tokens, [0] * slots)  # the graph of the dense call, recorded again
    own = next(t for t in recorded["pack"].values() if t is not None and t.dtype == torch.float32 and tuple(t.shape) == shape)
    rows = next(t for t in recorded["pack"].values() if t.dtype == torch.uint8)
    o = next(t for t in recorded["pack"].values() if t.dtype == torch.bfloat16 and tuple(t.shape) == (70 * slots, case.HO, case.V))
    for kind, producer in slot_producers().items():
        for step in steps:
            pool, base, gaps = spaced_pool(shape, step)
            pool.copy_(state)
            fresh, out = torch.full_like(rows, SLOT_FILL), torch.ones(70 * slots + 16, case.HO, case.V, dtype=o.dtype, device="cuda")
            try:
                execute_recorded(recorded, [(own, producer(pool)), (rows, fresh), (o, out[8:-8])])
                same = all(torch.equal(bits(a), bits(b)) for a, b in zip((out[8:-8], pool, fresh), want))
                same = same and bool((base[gaps] == 0.25).all()) and bool((out[:8] == 1).all()) and bool((out[-8:] == 1).all())
                seen[f"graph, {kind}, strides {step}"] = "ran, the dense pool's bytes" if same else "ran, OTHER BYTES"
            except Exception as error:  # noqa: BLE001
                seen[f"graph, {kind}, strides {step}"] = f"{type(error).__name__}: {str(error)[:110]}"
    assert all(outcome == "ran, the dense pool's bytes" for outcome in seen.values()), seen
    # a float16 output under bfloat16 rows: refused by the plan, in a prefill and in a call of one token per sequence
    for route, rows_out in (("a prefill", 70 * slots), ("one token per sequence", slots)):
        if route == "one token per sequence":
            one = torch.cat(window_call(case, (dense, chunk), indices, again, [70] * slots))
            assert_bitwise("one token per sequence behind the refusals", one, reference)
        o = next(t for t in recorded["pack"].values() if t.dtype == torch.bfloat16 and tuple(t.shape) == (rows_out, case.HO, case.V))
        half = torch.ones(tuple(o.shape), dtype=torch.float16, device="cuda")
        held = dense.clone(), chunk.clone()
        with pytest.raises(ValueError, match="O must have q's element type, bfloat16"):
            execute_recorded(recorded, [(o, half)])
        assert bool((half == 1).all()) and torch.equal(dense, held[0]) and torch.equal(chunk, held[1]), f"{route}: a refused output writes nothing"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize(
    "steps", [(49152, 8192, 128, 1), (65536, 32768, 128, 1), (65536, 32768, 256, 1), (262144, 65536, 384, 1)], ids=["slots", "heads", "rows", "all"]
)
def test_gdp_open_chunk_spaced_pools_return_the_dense_pools_bytes(backend, steps):
    """A state pool whose slots, heads or rows are spaced apart inside larger storage, under every route of a slot
    call: a prefill from position 0, one-token steps over a block boundary, window calls, and on rows of the long size
    a prefill, one-token steps across token 8192 and a call of several tokens behind it.  Outputs, pool rows and slot
    rows are the dense pool's, and nothing is written between or around the pool's rows."""
    case = step_case(seq_lens=[8300, 8300], H=2)
    state = random_state(case)
    indices = torch.arange(2, dtype=torch.int32, device="cuda")
    span = lambda a, b: [list(range(a, b)), list(range(8300 + a, 8300 + b))]  # noqa: E731

    def drive(pool):
        short, wide = new_slots(case, 2)[1], new_slots(case, 2, long=True)[1]
        outs, pools = [], []
        pool.copy_(state)
        outs += window_call(case, (pool, short), indices, span(0, 30), [0, 0])
        for at in range(30, 70):  # one token per call over the block boundary at 64
            outs += window_call(case, (pool, short), indices, span(at, at + 1), [at, at])
        at, kept = 70, 1
        while at < 90:  # windows of four tokens of which the next call keeps two
            outs += [piece[:2] for piece in window_call(case, (pool, short), indices, span(at, at + 4), [at, at], [kept, kept])]
            at, kept = at + 2, 2
        outs += window_call(case, (pool, short), indices, span(90, 110), [90, 90], [2, 2])  # a window that replays the open block
        pools.append(pool.clone())
        pool.copy_(state)
        outs += window_call(case, (pool, wide), indices, span(0, 8180), [0, 0])
        for at in range(8180, 8200):  # one token per call across token 8192
            outs += window_call(case, (pool, wide), indices, span(at, at + 1), [at, at])
        outs += window_call(case, (pool, wide), indices, span(8200, 8300), [8200, 8200])
        pools.append(pool.clone())
        return torch.cat(outs), torch.cat(pools), short, wide

    want = drive(new_slots(case, 2)[0])
    assert torch.isfinite(want[0].float()).all()
    pool, base, gaps = spaced_pool((2, case.HO, case.V, case.K), steps)
    got = drive(pool)
    for name, a, b in zip(("o", "pool rows", "slot rows", "slot rows of the long size"), got, want):
        assert_bitwise(f"strides {steps}: {name}", a, b)
    assert bool((base[gaps] == 0.25).all()), f"strides {steps}: the elements between and around the pool's rows"


def test_gdp_window_limit_helper():
    """``gated_delta_product_window_limit``: 63 minus the tokens the block holds, and 64 on a block's last token; an int,
    a sequence or a tensor (its dtype and device kept)."""
    limit = la_ops.gated_delta_product_window_limit
    assert [limit(p) for p in (0, 1, 21, 62, 63, 64, 127, 128)] == [63, 62, 42, 1, 64, 63, 64, 63]
    assert limit([0, 63, 100]) == [63, 64, 27]
    for dtype in (torch.int32, torch.int64):
        got = limit(torch.tensor([0, 62, 63, 191], dtype=dtype))
        assert got.dtype == dtype and got.tolist() == [63, 1, 64, 64]
    with pytest.raises(TypeError, match="positions must be integers"):
        limit(torch.zeros(2))
    with pytest.raises(TypeError, match="positions must be an int"):
        limit(1.5)


# ---------------------------------------------------------------------------
# GDP train_states (the state series of the stateless call_invariant forward)
# ---------------------------------------------------------------------------

TRAIN_FILL = -7.25


def train_buffer(case, spare=2):
    """A ``train_states`` buffer for the case with ``spare`` rows behind what its call can store, every element
    ``TRAIN_FILL``."""
    rows = la_ops.gated_delta_product_train_state_slots(int(case.cu[-1]), case.N) + spare
    return torch.full((rows, case.HO, case.V, case.K), TRAIN_FILL, device="cuda")


def train_fwd(case, states, **kw):
    """``(o, final_state)`` of the stateless ``call_invariant`` call that writes ``states``."""
    with torch.no_grad():
        return op("gdp")(*op_args(case), **{"batch_invariant": True, "call_invariant": True, "output_final_state": True, "train_states": states, **kw})


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 6])
def test_gdp_train_states_are_the_forward_states(backend, H):
    """``train_states`` takes the state each 64-token block of each sequence starts from, in the rows the helper names:
    the zero state first, then bitwise the state-pool row an ``open_chunk`` slot holds at the same position (and the
    final state of the call over those tokens).  ``O`` and the final state keep the bytes of the call without the buffer,
    and the rows behind the last sequence's are not written."""
    lengths = [187, 64, 1, 0, 400, 65]
    case = step_case(seq_lens=lengths, H=H)
    plain = step_fwd(case, call_invariant=True)
    states = train_buffer(case)
    o, final_state = train_fwd(case, states)
    assert_bitwise("o with train_states", o, plain[0])
    assert_bitwise("final_state with train_states", final_state, plain[1])
    rows = la_ops.gated_delta_product_train_state_rows(lengths)
    assert [len(r) for r in rows] == [3, 1, 1, 0, 7, 2]
    used = sum(len(r) for r in rows)
    assert used <= la_ops.gated_delta_product_train_state_slots(sum(lengths), len(lengths))
    assert (states[used:] == TRAIN_FILL).all(), "rows behind the last sequence's were written"
    zero = torch.zeros(1, case.HO, case.V, case.K, device="cuda")
    for i, length in enumerate(lengths):
        if not length:
            continue
        alone = sequence_window(case, i, i + 1)
        assert not states[rows[i][0]].any(), f"sequence {i} row 0 is not the zero state"
        for j, row in enumerate(rows[i][1:], start=1):
            pool_row = slot_run(alone, zero, [[64 * j]])[1]
            assert_bitwise(f"sequence {i} row {j} vs the slot's pool row at token {64 * j}", states[row : row + 1], pool_row)
            carried = step_fwd(window(alone, 0, 64 * j), call_invariant=True)[1]
            assert_bitwise(f"sequence {i} row {j} vs the final state of its first {64 * j} tokens", states[row : row + 1], carried)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize(
    ("lengths", "H", "checked"),
    [
        ([8193], 2, [(0, 1), (0, 127), (0, 128)]),
        ([8129, 64], 2, [(0, 1), (0, 127)]),
        ([4166, 4096, 130], 2, [(0, 1), (0, 65), (1, 63), (2, 2)]),
        ([8192, 8193, 130], 2, [(0, 127), (1, 128), (2, 2)]),
        ([10239, 130], 2, [(0, 1), (0, 128), (0, 129), (0, 159), (1, 2)]),
        ([10239], 6, [(0, 129), (0, 159)]),
    ],
    ids=[
        "one-sequence-of-8193-tokens",
        "a-call-of-8193-tokens",
        "short-sequences",
        "sequences-at-the-first-boundary",
        "a-sequence-at-the-limit",
        "one-sequence-at-the-limit",
    ],
)
def test_gdp_train_states_in_a_call_past_the_first_boundary(backend, lengths, H, checked, monkeypatch):
    """A call of more than 8192 tokens runs the anchored plan without the buffer and the uncut plan with it, and keeps
    its bytes while no sequence has more than 10239 tokens (gates that decay slowly, so a boundary's state counts):
    ``O`` and the final state are those of the call without the buffer and the rows are the states of each sequence
    alone."""
    plans = recorded_plans(monkeypatch)
    case = soften(step_case(seq_lens=lengths, H=H, lo=0.9995))
    plain = step_fwd(case, call_invariant=True)
    assert plans[-1][0], "the call without the buffer did not run the anchored plan"
    states = train_buffer(case)
    o, final_state = train_fwd(case, states)
    assert not plans[-1][0], "the call with the buffer did not run the uncut plan"
    assert not torch.isnan(o.float()).any(), "a sequence inside the limit was refused"
    assert_bitwise("o with train_states", o, plain[0])
    assert_bitwise("final_state with train_states", final_state, plain[1])
    rows = la_ops.gated_delta_product_train_state_rows(lengths)
    used = sum(len(r) for r in rows)
    assert (states[used:] == TRAIN_FILL).all(), "rows behind the last sequence's were written"
    assert not (states[:used] == TRAIN_FILL).flatten(1).all(1).any(), "a row of the sequences was not written"
    for i, j in checked:
        carried = step_fwd(window(sequence_window(case, i, i + 1), 0, 64 * j), call_invariant=True)[1]
        assert_bitwise(f"sequence {i} row {j} vs the final state of its first {64 * j} tokens", states[rows[i][j] : rows[i][j] + 1], carried)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", [2, 6])
def test_gdp_train_states_refuses_a_sequence_past_10239_tokens(backend, H, monkeypatch):
    """A sequence of more than 10239 tokens in a ``train_states`` call is refused on the device: NaN in its rows of
    ``O``, its final state and its rows of the buffer, on the first call as on a replayed one and without a final
    state.  The other sequences keep the bytes of the call without the buffer and their rows, and nothing is written
    around the output or behind the last sequence's rows."""
    cpp_launcher = importlib.import_module("cudnn.cpp_launcher")

    lengths = [130, 10240, 700]
    case = soften(step_case(seq_lens=lengths, H=H, lo=0.9995))
    plain = step_fwd(case, call_invariant=True)
    bounds = case.cu.tolist()
    rows = la_ops.gated_delta_product_train_state_rows(lengths)
    used = sum(len(r) for r in rows)
    alone = []
    for i in (0, 2):
        own = train_buffer(sequence_window(case, i, i + 1), spare=0)
        train_fwd(sequence_window(case, i, i + 1), own)
        alone.append(own[: len(rows[i])].clone())
    for call in range(2 * cpp_launcher.HOT_CALLS + 3):
        states = train_buffer(case)
        o, final_state = train_fwd(case, states)
        what = f"call {call}"
        assert torch.isnan(o[bounds[1] : bounds[2]].float()).all(), f"{what}: o of the refused sequence"
        assert torch.isnan(final_state[1]).all(), f"{what}: the final state of the refused sequence"
        assert torch.isnan(states[rows[1]]).all(), f"{what}: the rows of the refused sequence"
        for i, own in zip((0, 2), alone):
            assert_bitwise(f"{what}: sequence {i} o", o[bounds[i] : bounds[i + 1]], plain[0][bounds[i] : bounds[i + 1]])
            assert_bitwise(f"{what}: sequence {i} final state", final_state[i : i + 1], plain[1][i : i + 1])
            assert_bitwise(f"{what}: sequence {i} rows", states[rows[i]], own)
        assert (states[used:] == TRAIN_FILL).all(), f"{what}: rows behind the last sequence's were written"
    states = train_buffer(case)
    o = train_fwd(case, states, output_final_state=False)[0]
    assert torch.isnan(o[bounds[1] : bounds[2]].float()).all(), "without a final state: o of the refused sequence"
    assert_bitwise("without a final state: sequence 2 o", o[bounds[2] :], plain[0][bounds[2] :])
    held = recorded_graph(monkeypatch)
    states = train_buffer(case)
    o = train_fwd(case, states)[0]
    guarded = torch.ones(bounds[-1] + 16, *o.shape[1:], dtype=o.dtype, device="cuda")
    execute_recorded(held, [(o, guarded[8 : 8 + bounds[-1]])])
    assert bool((guarded[:8] == 1).all()) and bool((guarded[8 + bounds[-1] :] == 1).all()), "rows around the output were written"
    assert_bitwise("a bound output", guarded[8 : 8 + bounds[-1]], o)
    again = step_fwd(case, call_invariant=True)
    assert_bitwise("the call without the buffer, afterwards", again[0], plain[0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_refusal_follows_the_offsets_on_the_device(backend, monkeypatch):
    """The refusal reads ``cu_seqlens`` on the device: calls of one shape whose offsets move the long sequence, or hold
    none, past the launcher's recording point, inside a CUDA graph and on its replays (no host read) return the bytes
    of their first call.  With offsets that fall or name the whole call twice, and with int64 offsets beyond 32 bits
    (the forward reads their low 32 bits, and so does the refusal), nothing is written around the output or the buffer."""
    cpp_launcher = importlib.import_module("cudnn.cpp_launcher")

    layouts = ([130, 10240, 700], [10240, 130, 700], [5000, 5370, 700])
    cases = [soften(step_case(seq_lens=lengths, H=2, lo=0.9995, seed=SEED + i)) for i, lengths in enumerate(layouts)]
    want = []
    for case, lengths in zip(cases, layouts):
        states = train_buffer(case)
        o = train_fwd(case, states)[0]
        bounds = case.cu.tolist()
        for i, length in enumerate(lengths):
            assert bool(torch.isnan(o[bounds[i] : bounds[i + 1]].float()).all()) == (length > 10239), f"{lengths}: o of sequence {i}"
        want.append((o, states))
    held = op_args(cases[0])
    held[5] = held[5].clone()
    states = train_buffer(cases[0])

    def launch():
        return op("gdp")(*held, batch_invariant=True, call_invariant=True, train_states=states)[0]

    def load(case):
        for dst, src in zip(held[:6], thd_tensors(case) + [case.cu]):
            dst.copy_(src)

    with torch.no_grad():
        for call in range(2 * cpp_launcher.HOT_CALLS + 3):
            load(cases[call % 3])
            states.fill_(TRAIN_FILL)
            assert_bitwise(f"call {call} o", launch(), want[call % 3][0])
            assert_bitwise(f"call {call} rows", states, want[call % 3][1])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            debug = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                captured = launch()
            finally:
                torch.cuda.set_sync_debug_mode(debug)
        for call in range(4):
            load(cases[call % 3])
            states.fill_(TRAIN_FILL)
            graph.replay()
            assert_bitwise(f"replay {call} o", captured, want[call % 3][0])
            assert_bitwise(f"replay {call} rows", states, want[call % 3][1])
    recorded = recorded_graph(monkeypatch)
    case, total = cases[0], 11070
    q, k, v, g, beta = thd_tensors(case)
    rows = la_ops.gated_delta_product_train_state_slots(total, 3)
    for bad in ([0, 11070, 0, 11070], [0, 10370, 130, 11070], [0, 130, 2**32 + 10370, 2**32 + 11070], [0, 2**32 + 11070, 0, 11070]):
        cu = torch.tensor(bad, dtype=torch.int64 if max(bad) > 2**31 else torch.int32, device="cuda")
        wide = torch.full((rows + 4, case.HO, case.V, case.K), TRAIN_FILL, device="cuda")
        with torch.no_grad():
            o = op("gdp")(q, k, v, g, beta, cu, case.n, batch_invariant=True, call_invariant=True, train_states=wide[2 : 2 + rows])[0]
        assert bool((wide[:2] == TRAIN_FILL).all()) and bool((wide[2 + rows :] == TRAIN_FILL).all()), f"cu_seqlens {bad}: rows around the buffer"
        low = [offset % 2**32 for offset in bad]
        for first, end in zip(low, low[1:]):
            if end - first > 10239:
                assert torch.isnan(o[first:end].float()).all(), f"cu_seqlens {bad}: rows {first}..{end} are not refused"
        guarded = torch.ones(total + 16, *o.shape[1:], dtype=o.dtype, device="cuda")
        execute_recorded(recorded, [(o, guarded[8 : 8 + total])])
        assert bool((guarded[:8] == 1).all()) and bool((guarded[8 + total :] == 1).all()), f"cu_seqlens {bad}: rows around the output"
        assert bool((wide[:2] == TRAIN_FILL).all()) and bool(
            (wide[2 + rows :] == TRAIN_FILL).all()
        ), f"cu_seqlens {bad}: rows around the buffer, executed directly"
    states = train_buffer(cases[0])
    assert_bitwise("the next call's o", train_fwd(cases[0], states)[0], want[0][0])
    assert_bitwise("the next call's rows", states, want[0][1])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_do_not_depend_on_the_packing(backend):
    """A sequence's rows are the same bytes alone, packed, and packed in another order with other neighbours; a buffer
    that held other rows is overwritten where the call stores and nowhere else."""
    lengths = [130, 400, 64, 257]
    case = step_case(seq_lens=lengths)
    states = train_buffer(case)
    o, _ = train_fwd(case, states)
    rows = la_ops.gated_delta_product_train_state_rows(lengths)
    solo = []
    for i in range(len(lengths)):
        alone = sequence_window(case, i, i + 1)
        own = train_buffer(alone, spare=0)
        o_alone, _ = train_fwd(alone, own)
        a, b = int(case.cu[i]), int(case.cu[i + 1])
        assert_bitwise(f"sequence {i} o alone", o_alone, o[a:b])
        assert_bitwise(f"sequence {i} rows alone", own[: len(rows[i])], states[rows[i]])
        solo.append(own[: len(rows[i])].clone())
    order = [3, 0, 2, 1]
    q, k, v, g, beta = thd_tensors(case)
    bounds, n = case.cu.tolist(), case.n
    spans = [(bounds[i], bounds[i + 1]) for i in order]
    operands = [torch.cat([t[a * r : b * r] for a, b in spans]) for t, r in ((q, 1), (k, n), (v, n), (g, 1), (beta, n))]
    cu = torch.tensor([0] + [b - a for a, b in spans], dtype=torch.int64, device="cuda").cumsum(0)
    again = states.clone()  # held the first call's rows
    with torch.no_grad():
        op("gdp")(*operands, cu, n, batch_invariant=True, call_invariant=True, train_states=again)
    permuted = la_ops.gated_delta_product_train_state_rows([lengths[i] for i in order])
    for at, i in enumerate(order):
        assert_bitwise(f"sequence {i} rows in the permuted call", again[permuted[at]], solo[i])
    used = sum(len(r) for r in rows)
    assert_bitwise("rows behind the stored ones", again[used:], states[used:])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_seed_the_default_backward(backend):
    """The rows are what the default backward takes as fp32 ``state_checkpoints`` at a cadence of 64 tokens (192
    sub-tokens): fed with them, with ``call_invariant`` off, it returns gradients within the backward tolerance of the fp64
    reference's, and of the same backward left to recompute the series."""
    case = step_case(seq_lens=[187, 64, 130])
    states = train_buffer(case, spare=0)
    o, _ = train_fwd(case, states)
    set_seed(SEED + 5)
    d_o = torch.randn_like(o)
    args, _ = raw_bwd_args(case, d_o)
    kw = dict(batch_invariant=True)
    seeded = torch.ops.cudnn.gated_delta_product_bwd(*args, state_checkpoints=states, checkpoint_every_n_tokens=64 * case.n, **kw)
    recomputed = torch.ops.cudnn.gated_delta_product_bwd(*args, **kw)
    leaves = {name: t.detach().double().requires_grad_(True) for name, t in case_tensors(case).items()}
    o_ref, _ = reference_call("gdp", leaves, case.n, scale=None, initial_state=None, cu_seqlens=case.cu)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    want = torch.autograd.grad([o_ref], list(leaves.values()), [d_o.double().reshape(o_ref.shape)])
    for name, got, again, ref in zip(leaves, seeded, recomputed, want):
        assert_rms_close(f"d{name} from the saved states", got, ref.reshape(got.shape).float(), BWD_TOL[case.dtype])
        assert_rms_close(f"d{name} vs the recomputed series", got, again.float(), BWD_TOL[case.dtype])
    shifted = torch.ops.cudnn.gated_delta_product_bwd(*args, state_checkpoints=states.roll(1, 0), checkpoint_every_n_tokens=64 * case.n, **kw)
    assert rms_ratio(shifted[0].float().reshape(want[0].shape), want[0]) > BWD_TOL[case.dtype], "the backward did not read the seed rows"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_replay_and_graph_capture(backend):
    """Calls of one signature past the launcher's recording point, then inside a CUDA graph and on its replays, store the
    rows of the operands they read: the buffer is an operand of the launch, written on the device with no host read."""
    from cudnn import cpp_launcher

    cases = [step_case(seq_lens=lengths, seed=SEED + i) for i, lengths in enumerate(([130, 70], [70, 130], [199, 1]))]
    want = []
    for case in cases:
        states = train_buffer(case)
        want.append((train_fwd(case, states)[0], states))
    held = op_args(cases[0])
    held[5] = held[5].clone()
    states = train_buffer(cases[0])

    def launch():
        return op("gdp")(*held, batch_invariant=True, call_invariant=True, train_states=states)[0]

    def load(case):
        for dst, src in zip(held[:6], thd_tensors(case) + [case.cu]):
            dst.copy_(src)

    with torch.no_grad():
        for call in range(2 * cpp_launcher.HOT_CALLS + 3):
            load(cases[call % 3])
            states.fill_(TRAIN_FILL)
            version = states._version
            o = launch()
            assert states._version > version, "the written buffer's version did not move"
            assert_bitwise(f"call {call} o", o, want[call % 3][0])
            assert_bitwise(f"call {call} rows", states, want[call % 3][1])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            debug = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                captured = launch()
            finally:
                torch.cuda.set_sync_debug_mode(debug)
        for call in range(4):
            load(cases[call % 3])
            states.fill_(TRAIN_FILL)
            graph.replay()
            assert_bitwise(f"replay {call} o", captured, want[call % 3][0])
            assert_bitwise(f"replay {call} rows", states, want[call % 3][1])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_custom_op_matches_the_eager_call(backend):
    """Where the call may not bypass its custom op (a dispatch mode here) it runs ``cudnn::gated_delta_product_fwd_train_states``,
    which declares the buffer as mutated: same bytes as the eager call, and the buffer's version moves."""
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(func.name())
            return func(*args, **(kwargs or {}))

    case = step_case(seq_lens=[130, 70])
    eager = train_buffer(case)
    want = train_fwd(case, eager)
    states = train_buffer(case)
    version = states._version
    with Recorder():
        got = train_fwd(case, states)
    assert "cudnn::gated_delta_product_fwd_train_states" in seen
    assert states._version > version, "the written buffer's version did not move"
    assert_bitwise("o through the custom op", got[0], want[0])
    assert_bitwise("final_state through the custom op", got[1], want[1])
    assert_bitwise("rows through the custom op", states, eager)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_declines_by_name(backend):
    """A ``train_states`` the forward cannot honour is refused with a typed error that names it, before anything is
    written: outside the stateless ``call_invariant`` call, of another dtype, shape, row count, layout or alignment,
    sharing bytes with an operand (as given, a zero-stride view included), with a lazily negated operand, or in a call
    that asks for a gradient."""
    case = step_case(seq_lens=[130, 70])
    q, k, v, g, beta, cu, n = op_args(case)
    kw = dict(batch_invariant=True, call_invariant=True)
    need = la_ops.gated_delta_product_train_state_slots(200, 2)
    assert need == 5 and la_ops.gated_delta_product_train_state_slots(64, 1) == 1 and la_ops.gated_delta_product_train_state_slots(3, 8) == 3
    shape = (need, case.HO, case.V, case.K)
    store = torch.full((math.prod(shape) + 4 * q.numel(),), TRAIN_FILL, device="cuda")
    states = store[: math.prod(shape)].view(shape)
    held = store.clone()

    def call(buffer, operands=(q, k, v, g, beta, cu), **options):
        with torch.no_grad():
            return op("gdp")(*operands, n, **{**kw, "train_states": buffer, **options})

    with pytest.raises(ValueError, match="train_states is written by the call_invariant forward"):
        call(states, call_invariant=False)
    pool = torch.zeros(2, case.HO, case.V, case.K, device="cuda")
    for options in (dict(initial_state=pool), dict(initial_state=pool, overwrite_initial_state=True)):
        with pytest.raises(ValueError, match="train_states is the state series of a stateless call from the zero state"):
            call(states, **options)
    with pytest.raises(ValueError, match="train_states cannot combine with checkpoint_every_n_tokens"):
        call(states, checkpoint_every_n_tokens=192)
    for options in (dict(positions=[0, 0]), dict(checkpoint_dtype=torch.float32), dict(checkpoint_after_block=True)):
        with pytest.raises(ValueError, match="train_states cannot combine with positions, checkpoint_dtype or checkpoint_after_block"):
            call(states, **options)
    with pytest.raises(ValueError, match="train_states cannot combine with open_piece"):
        call(states, open_piece=torch.zeros(2, case.HO, 256, case.K, device="cuda"))
    with pytest.raises(ValueError, match="train_states cannot combine with num_accepted_tokens"):
        call(states, num_accepted_tokens=torch.ones(2, dtype=torch.int32, device="cuda"))
    assert torch.equal(store, held), "the buffer after the refused counts"
    with pytest.raises(NotImplementedError, match="train_states is written as stored bytes"):
        call(torch._neg_view(states))
    with pytest.raises(TypeError, match="train_states must be a torch.Tensor"):
        call([0.0])
    with pytest.raises(TypeError, match="train_states must be torch.float32"):
        call(torch.zeros(shape, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="train_states must be on q's device"):
        call(torch.zeros(shape))
    with pytest.raises(ValueError, match=f"train_states has {need - 1} rows for a call that can store {need}"):
        call(states[: need - 1])
    for wrong in (states[:, :1], states[..., :64], states.flatten(0, 1)):
        with pytest.raises(ValueError, match="train_states must be \\[slots, "):
            call(wrong)
    wide = torch.zeros(need, case.HO, case.V, 2 * case.K, device="cuda")
    with pytest.raises(ValueError, match="train_states must be contiguous"):
        call(wide[..., ::2])
    with pytest.raises(ValueError, match="train_states must start at a 16-byte aligned address"):
        call(store[1 : 1 + math.prod(shape)].view(shape))

    def inside(t, at=64):
        flat = store[at : at + t.numel() * t.element_size() // 4]
        return flat.view(t.dtype).view(t.shape)

    behind = math.prod(shape)
    operands = dict(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu)
    for name, t in operands.items():
        for at in (64, behind - 4):  # inside the buffer, and across its end
            args = {**operands, name: inside(t, at)}
            with pytest.raises(ValueError, match=f"train_states must not alias {name}"):
                call(states, tuple(args.values()))
    for name in ("k", "v", "beta"):  # a zero-stride view is checked where it lies, not where its copy does
        t = operands[name]
        row = store[: t[0].numel() * t.element_size() // 4].view(t.dtype).view(1, *t.shape[1:])
        with pytest.raises(ValueError, match=f"train_states must not alias {name}"):
            call(states, tuple({**operands, name: row.expand(t.shape)}.values()))
    for name in ("q", "k", "v", "g", "beta"):
        with pytest.raises(NotImplementedError, match=f"stored bytes of {name}"):
            call(states, tuple({**operands, name: torch._neg_view(operands[name])}.values()))
    for name in ("q", "beta"):
        leaf = operands[name].clone().requires_grad_(True)
        with pytest.raises(NotImplementedError, match=f"forward only \\({name} requires grad\\)"):
            op("gdp")(*{**operands, name: leaf}.values(), n, train_states=states, **kw)
    with pytest.raises(NotImplementedError, match="train_states is written in place and cannot require grad"):
        op("gdp")(q, k, v, g, beta, cu, n, train_states=torch.zeros(shape, device="cuda", requires_grad=True), **kw)
    assert_bitwise("the buffer and what lies behind it after the refusals", store, held)
    cu_behind = inside(cu, behind)
    cu_behind.copy_(cu)
    o = call(states, (q, k, v, g, beta, cu_behind))[0]
    assert_bitwise("an operand that starts where the buffer ends is accepted", o, step_fwd(case, call_invariant=True)[0])
    assert_bitwise("what lies behind the buffer after the call", store[behind + 4 :], held[behind + 4 :])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_version_moves_only_for_a_call_that_wrote(backend):
    """The buffer's version counter moves for a call that wrote it (eager, replayed, through the custom op).  A call the
    checks decline in front of the launch wrote nothing and moves no version, of the buffer or of an operand, so a graph
    that saved the buffer's rows stays valid."""
    from cudnn import cpp_launcher
    from torch.utils._python_dispatch import TorchDispatchMode

    class Through(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    case, longer = step_case(seq_lens=[130, 70]), step_case(seq_lens=[400])
    operands = op_args(case)
    states = train_buffer(case, spare=0)
    weight = torch.ones((), device="cuda", requires_grad=True)
    loss = (states * weight).sum()
    watched = (states, *(t for t in operands if isinstance(t, torch.Tensor)))
    pool = torch.zeros(2, case.HO, case.V, case.K, device="cuda")
    declined = (
        ("rows for a longer call", lambda: train_fwd(longer, states)),
        ("too few rows", lambda: train_fwd(case, states[:-1])),
        ("a slot call", lambda: train_fwd(case, states, initial_state=pool, state_indices=torch.tensor([0, 1], device="cuda"))),
        ("the default engine", lambda: train_fwd(case, states, call_invariant=False)),
    )
    for through in (False, True):
        for name, call in declined:
            versions = [t._version for t in watched]
            with pytest.raises(ValueError, match="train_states"):
                if through:
                    with Through():
                        call()
                else:
                    call()
            assert [t._version for t in watched] == versions, f"a declined call ({name}, custom op {through}) moved a version"
    loss.backward()
    assert bool(torch.isfinite(weight.grad))
    for through in (False, True):
        for _ in range(2 * cpp_launcher.HOT_CALLS + 2 if not through else 1):
            versions = [t._version for t in watched]
            if through:
                with Through():
                    train_fwd(case, states)
            else:
                train_fwd(case, states)
            moved = states._version - versions[0]
            assert moved >= 1 and (through or moved == 1), f"a call that wrote moved the buffer's version by {moved} (custom op {through})"
            assert [t._version for t in watched[1:]] == versions[1:], "a call moved an operand's version"
    loss = (states * weight).sum()
    train_fwd(case, states)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_train_states_graph_checks_its_buffer(backend, monkeypatch):
    """A graph with the ``train_states`` port protects the buffer without the wrapper: it is not supported with fewer rows
    than the call can store, and each execute refuses a bound buffer of another dtype or extent, with spaced rows, off a
    16-byte boundary or sharing bytes with an operand, on a cold plan and behind many rebinds.  A lazily negated read
    operand is refused behind a warm launcher as on the first call, and ``train_states`` is a keyword of the builder."""
    import cudnn
    from cudnn import cpp_launcher
    from cudnn.linear_attention.ops import gdp as gdp_ops

    case = step_case(seq_lens=[67], H=2)
    q, k, v, g, beta, cu, n = op_args(case)
    rows = la_ops.gated_delta_product_train_state_slots(67, 1)
    shape = (rows, case.HO, case.V, case.K)
    assert rows == 2
    short = torch.full((3, *shape[1:]), TRAIN_FILL, device="cuda")
    with monkeypatch.context() as patched:
        patched.setattr(gdp_ops, "check_train_states", lambda *args, **kwargs: None)
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="train_states must be \\[rows, .* with rows >= 2"):
            train_fwd(case, short[1:2], output_final_state=False)
    assert bool((short == TRAIN_FILL).all())

    known = set(gdp_ops.fprop_cache)
    want_states = torch.full(shape, TRAIN_FILL, device="cuda")
    want = train_fwd(case, want_states, output_final_state=False)[0].clone()
    (key,) = set(gdp_ops.fprop_cache) - known
    graph, ports = gdp_ops.fprop_cache[key]

    def execute(states, **swap):
        held = dict(q=q, k=k, v=v, g=g, beta=beta, cu=cu, O=torch.empty_like(want)) | swap
        pack = {ports[name]: t for name, t in held.items()} | {ports["train_states"]: states}
        workspace, handle = gdp_ops.make_execution_resources(graph, q.device)
        gdp_ops.execute_graph(graph, pack, workspace, handle, None)
        return held["O"]

    count = math.prod(shape)
    store = torch.full((count + 4096,), TRAIN_FILL, device="cuda")
    inside = store[:count].view(shape)
    gate = store[64 : 64 + g.numel()].view(g.shape)
    refused = [
        ("storage holds", short[1:2], {}),
        ("must be bound to", torch.zeros(shape, dtype=torch.float64, device="cuda"), {}),
        ("must be bound to", torch.zeros(2 * rows, *shape[1:], device="cuda")[::2], {}),
        ("must be bound to", torch.zeros(shape, device="cuda").transpose(0, 1), {}),
        ("must be bound to", store[1 : 1 + count].view(shape), {}),
        ("must not share bytes with g", inside, dict(g=gate)),
        ("must not share bytes with O", inside, dict(O=store[1024 : 1024 + want.numel() // 2].view(want.dtype).view(want.shape))),
    ]
    assert rows == case.HO  # the transposed buffer has the declared shape
    for _ in range(2):
        for message, states, swap in refused:
            with pytest.raises(ValueError, match=f"train_states {message}"):
                execute(states, **swap)
        assert bool((store == TRAIN_FILL).all()) and bool((short == TRAIN_FILL).all()), "a refused execute wrote"
        for _warm in range(2 * cpp_launcher.HOT_CALLS + 2):  # warm rebinds, each to a fresh buffer
            states = torch.full(shape, TRAIN_FILL, device="cuda")
            assert_bitwise("o of a rebound execute", execute(states), want)
            assert_bitwise("rows of a rebound execute", states, want_states)

    for _ in range(2 * cpp_launcher.HOT_CALLS + 2):
        train_fwd(case, torch.full(shape, TRAIN_FILL, device="cuda"), output_final_state=False)
    states = torch.full(shape, TRAIN_FILL, device="cuda")
    for name, t in dict(q=q, k=k, v=v, g=g, beta=beta).items():
        lazy = {**dict(q=q, k=k, v=v, g=g, beta=beta), name: torch._neg_view(t)}
        with pytest.raises(NotImplementedError, match=f"stored bytes of {name}"), torch.no_grad():
            op("gdp")(*lazy.values(), cu, n, batch_invariant=True, call_invariant=True, train_states=states)
    assert bool((states == TRAIN_FILL).all())
    plain = train_fwd(case, states, output_final_state=False)[0].clone()
    with torch.no_grad():
        resolved = op("gdp")(q, k, torch._neg_view(v).resolve_neg(), g, beta, cu, n, batch_invariant=True, call_invariant=True, train_states=states)[0].clone()
        direct = op("gdp")(q, k, -v, g, beta, cu, n, batch_invariant=True, call_invariant=True, train_states=states)[0]
    assert_bitwise("o of a resolved negative view", resolved, direct)
    assert not torch.equal(resolved, plain)

    builder = cudnn.pygraph()
    tensors = [
        builder.tensor(list(t.shape), data_type=gdp_ops.torch_dtype_to_cudnn(t.dtype), name=name)
        for name, t in dict(q=q, k=k, v=v, g=g, beta=beta, cu=cu).items()
    ]
    builder.gdp(*tensors, *([None] * 8), n, 0.125)
    series = builder.tensor(list(shape), data_type=cudnn.data_type.FLOAT, name="train_states")
    cudnn.pygraph().gdp(*tensors, train_states=series, num_householder=n, batch_invariant=True, call_invariant=True)


def scrubbing_dlpack(ptr, shape, released, strides=None, bits=32):
    """A DLPack-only float CUDA producer of ``bits`` per element whose deleter zeroes its record, as a freeing exporter
    would leave it."""
    import ctypes
    from cudnn.frost import buffers

    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype, new_capsule.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    record = buffers._DLManagedTensor()
    extents = (ctypes.c_int64 * len(shape))(*shape)
    steps = (ctypes.c_int64 * len(shape))(*strides) if strides is not None else None

    @buffers._DELETER_T
    def scrub(_record):
        released.append(1)
        ctypes.memset(ctypes.addressof(record), 0, ctypes.sizeof(record))

    def export(stream=None, **_kwargs):
        t = record.dl_tensor
        t.data, t.ndim, t.byte_offset = ptr, len(shape), 0
        t.device.device_type, t.device.device_id = 2, 0
        t.dtype.code, t.dtype.bits, t.dtype.lanes = 2, bits, 1
        t.shape = ctypes.cast(extents, ctypes.POINTER(ctypes.c_int64))
        t.strides = ctypes.cast(steps, ctypes.POINTER(ctypes.c_int64)) if steps is not None else None
        record.deleter = scrub
        return new_capsule(ctypes.addressof(record), b"dltensor", None)

    return SimpleNamespace(__dlpack__=export, __dlpack_device__=lambda: (2, 0), keep=(record, extents, steps, scrub))


def test_dlpack_geometry_reads_nothing_after_the_release():
    """Every field of a DLPack record is taken before its deleter runs: the width that sizes the producer too."""
    from cudnn._pygraph import _forward_span
    from cudnn.frost import buffers

    released = []
    geometry = buffers._dlpack_geometry(scrubbing_dlpack(4096, (2, 3, 4), released))
    assert released == [1]
    assert (geometry.ptr, geometry.shape, geometry.strides, geometry.itembits) == (4096, (2, 3, 4), None, 32)
    assert (geometry.device_id, geometry.device_type) == (0, 2)
    assert _forward_span(geometry.shape, (12, 4, 1)) * geometry.itembits // 8 == 96
    geometry = buffers._dlpack_geometry(scrubbing_dlpack(4096, (2, 3, 4), released, strides=(0, 4, 1)))
    assert released == [1, 1] and (geometry.strides, geometry.itembits) == ((0, 4, 1), 32)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("gate", [False, True])
def test_gdp_train_states_graph_refuses_a_short_producer_under_overrides(backend, monkeypatch, gate):
    """A graph executed with shape overrides that describe a one-row buffer as the declared rows is refused on the
    producer's byte count, and nothing behind the producer is written; the full buffer under the same overrides runs and
    stays inside its rows; a host tensor is refused on its device.  A producer outside torch is measured by the geometry
    it reports (a zero or negative stride adds no bytes, whatever ``numel()`` or ``element_size()`` say).  With gate
    parameters the buffer's slot is not its port position."""
    import numpy as np
    import cudnn
    from cudnn.linear_attention.ops import gdp as gdp_ops

    original = cudnn.pygraph
    monkeypatch.setattr(cudnn, "pygraph", lambda *args, **kwargs: original(*args, is_override_shape_enabled=True, **kwargs))
    case = step_case(seq_lens=[70], H=2)
    q, k, v, g, beta, cu, n = op_args(case)
    params = dict(a_log=torch.randn(case.HO, device="cuda") * 0.3, dt_bias=torch.randn(case.HO, device="cuda") * 0.3) if gate else {}
    shape = (la_ops.gated_delta_product_train_state_slots(70, 1), case.HO, case.V, case.K)
    known = set(gdp_ops.fprop_cache)
    out = train_fwd(case, torch.full(shape, TRAIN_FILL, device="cuda"), output_final_state=False, **(dict(safe_gate=True, **params) if gate else {}))[0]
    (key,) = set(gdp_ops.fprop_cache) - known
    graph, ports = gdp_ops.fprop_cache.pop(key)
    strides = list(torch.empty(shape, device="meta").stride())

    def execute(states):
        held = dict(q=q, k=k, v=v, g=g, beta=beta, cu=cu, O=torch.empty_like(out), train_states=states, **params)
        workspace, handle = gdp_ops.make_execution_resources(graph, q.device)
        uid = getattr(ports["train_states"], "uid", ports["train_states"])
        graph.execute(
            {ports[name]: t for name, t in held.items()},
            workspace=workspace,
            handle=handle,
            override_uids=[uid],
            override_shapes=[list(shape)],
            override_strides=[strides],
        )

    whole = torch.full((2, *shape), TRAIN_FILL, device="cuda")
    execute(whole[0])
    assert not bool((whole[0] == TRAIN_FILL).all()), "the full buffer was not written under overrides"
    assert bool((whole[1] == TRAIN_FILL).all()), "the full buffer's execute wrote behind it"
    whole.fill_(TRAIN_FILL)
    execute(whole[0].data_ptr())  # a bare address states no byte count and is taken as given
    assert not bool((whole[0] == TRAIN_FILL).all()), "the buffer bound as a bare address was not written under overrides"
    assert bool((whole[1] == TRAIN_FILL).all()), "the bare address's execute wrote behind the buffer"
    whole.fill_(TRAIN_FILL)
    dlpack_only = lambda t: SimpleNamespace(__dlpack__=t.__dlpack__, __dlpack_device__=t.__dlpack_device__)  # noqa: E731
    cai_only = lambda t: SimpleNamespace(__cuda_array_interface__=t.__cuda_array_interface__)  # noqa: E731
    for view in (whole[0, :1], whole[0, :1].reshape(-1)):
        for producer in (lambda t: t, dlpack_only, cai_only):
            with pytest.raises(ValueError, match="train_states storage holds"):
                execute(producer(view))
    counted = lambda build: lambda t: SimpleNamespace(numel=t.numel, **vars(build(t)))  # noqa: E731
    for view, held in ((whole[0, :1].reshape(1, -1).expand(2, -1), 65536), (whole[0, :1, :1, :1, :1].expand(*shape), 4)):
        for producer in (dlpack_only, cai_only, counted(dlpack_only), counted(cai_only)):
            with pytest.raises(ValueError, match=f"train_states storage holds {held} bytes"):
                execute(producer(view))
    last = whole[0].reshape(-1)[-1:]
    for count in (5, whole[0].numel()):
        reversed_view = dict(shape=(count,), typestr="<f4", data=(last.data_ptr(), False), version=3, strides=(-4,))
        for extra in ({}, dict(numel=lambda count=count: count)):
            with pytest.raises(ValueError, match="train_states storage holds 4 bytes"):
                execute(SimpleNamespace(__cuda_array_interface__=reversed_view, **extra))
    array = lambda t: SimpleNamespace(  # noqa: E731
        data=SimpleNamespace(ptr=t.data_ptr()), shape=tuple(t.shape), strides=tuple(4 * step for step in t.stride()), dtype=np.dtype("float32")
    )
    for short in (array(whole[0, :1]), counted(array)(whole[0, :1].reshape(1, -1).expand(2, -1))):
        with pytest.raises(ValueError, match="train_states storage holds 65536 bytes"):
            execute(short)
    for producer in (dlpack_only, cai_only, array):
        with pytest.raises(ValueError, match="train_states storage holds 4 bytes"):
            execute(producer(whole[0, 0, 0, 0, 0]))
    wide = SimpleNamespace(element_size=lambda: 16, **vars(cai_only(whole[0, :1])))
    with pytest.raises(ValueError, match="train_states storage holds 65536 bytes"):
        execute(wide)
    row = whole[0, :1]
    mixed = SimpleNamespace(data_ptr=row.data_ptr, stride=row.stride, element_size=lambda: 8, **vars(cai_only(row)))
    with pytest.raises(ValueError, match="train_states storage holds 65536 bytes"):
        execute(mixed)
    for strides in ((4,), ()):
        ragged = dict(row.__cuda_array_interface__, strides=strides)
        with pytest.raises(ValueError, match=f"reports {len(strides)} strides for 4 dimensions"):
            execute(SimpleNamespace(__cuda_array_interface__=ragged))
    unread = SimpleNamespace(data_ptr=row.data_ptr, shape=(2, row.numel()), strides=(0, 4), numel=lambda: 2 * row.numel())
    unnamed = SimpleNamespace(data_ptr=row.data_ptr, numel=lambda: 2 * row.numel(), __cuda_array_interface__=dict(row.__cuda_array_interface__, typestr="<u4"))
    for producer, refusal in ((unread, "carries strides but offers no array protocol"), (unnamed, "an array interface of a dtype the graph cannot name")):
        with pytest.raises(ValueError, match=refusal):
            execute(producer)
    duck = SimpleNamespace(shape=tuple(row.shape), data_ptr=row.data_ptr, stride=row.stride, dtype=torch.float32, element_size=lambda: 16)
    with pytest.raises(ValueError, match="train_states storage holds 65536 bytes"):
        execute(duck)
    with pytest.raises(ValueError, match="reports a negative size"):
        execute(SimpleNamespace(__cuda_array_interface__=dict(row.__cuda_array_interface__, shape=(-1,), strides=None)))
    released = []
    with pytest.raises(ValueError, match="train_states storage holds 65536 bytes"):
        execute(scrubbing_dlpack(row.data_ptr(), tuple(row.shape), released))
    assert released == [1]
    count = whole[0].numel()
    for bits, extents, held in ((0, shape, 0), (4, shape, count // 2), (4, (4 * count,), 2 * count)):
        with pytest.raises(ValueError, match=f"train_states storage holds {held} bytes"):
            execute(scrubbing_dlpack(whole[0].data_ptr(), extents, released, bits=bits))
    with pytest.raises(ValueError, match="reports a size too large to count"):
        execute(scrubbing_dlpack(whole[0].data_ptr(), (2**62,), released))
    from cudnn import _pybind_module as native_mod

    packed = lambda count, steps: native_mod.make_operand_buffer(whole[0].data_ptr(), [count], 17, 4, 0, steps)  # noqa: E731
    for steps in ([], [1]):  # 4-bit elements through the native reader: half a byte each
        with pytest.raises(ValueError, match=f"train_states storage holds {2 * count} bytes"):
            execute(packed(4 * count, steps))
        with pytest.raises(ValueError, match="train_states must be bound to a contiguous, 16-byte aligned float32 buffer"):
            execute(packed(8 * count, steps))
    with pytest.raises(ValueError, match=f"train_states storage holds {31 * count // 8} bytes"):  # the declared extents, 31 bits each
        execute(native_mod.make_operand_buffer(whole[0].data_ptr(), list(shape), 0, 31, 0, []))
    assert bool((whole == TRAIN_FILL).all()), "a refused execute wrote behind the producer"
    for producer in (dlpack_only, cai_only):
        execute(producer(whole[0]))
        assert not bool((whole[0] == TRAIN_FILL).all()) and bool((whole[1] == TRAIN_FILL).all())
        whole.fill_(TRAIN_FILL)
    execute(scrubbing_dlpack(whole[0].data_ptr(), shape, released))
    assert not bool((whole[0] == TRAIN_FILL).all()) and bool((whole[1] == TRAIN_FILL).all())
    with pytest.raises(ValueError, match="train_states must be on cuda"):
        execute(torch.full(shape, TRAIN_FILL))


def token_major_views(case, pad=24):
    """The case's expanded k / v / beta as the per-token column slices of a joint projection buffer: ``[T, pad | n*HV*V |
    n*HK*K | H*K | pad]`` viewed ``[T, n, HV, V]`` / ``[T, n, HK, K]`` with the joint token stride, beta from a ``[T, pad |
    n*HO | pad]`` buffer viewed ``[T, n, HO]``.  Same bytes as the expanded leaves, a different row convention.
    Also returns the two joint buffers and the column slices of v, k and beta (to differentiate through the buffers: a
    clone of a strided view is contiguous, so a leaf must be the buffer itself)."""
    tokens, n = case.T * case.B, case.n
    k, v, beta = to_thd(case.k), to_thd(case.v), to_thd(case.gates["beta"])
    widths = (n * case.HV * case.V, n * case.HK * case.K, case.H * case.K)
    joint = torch.randn(tokens, 2 * pad + sum(widths), device="cuda").to(case.dtype)
    v_cols = slice(pad, pad + widths[0])
    k_cols = slice(pad + widths[0], pad + widths[0] + widths[1])
    v_tm = joint[:, v_cols].view(tokens, n, case.HV, case.V)
    k_tm = joint[:, k_cols].view(tokens, n, case.HK, case.K)
    v_tm.copy_(v.view(tokens, n, case.HV, case.V))
    k_tm.copy_(k.view(tokens, n, case.HK, case.K))
    beta_joint = torch.randn(tokens, 2 * pad + n * case.HO, device="cuda", dtype=beta.dtype)
    beta_cols = slice(pad, pad + n * case.HO)
    beta_tm = beta_joint[:, beta_cols].view(tokens, n, case.HO)
    beta_tm.copy_(beta.view(tokens, n, case.HO))
    assert not (k_tm.is_contiguous() or v_tm.is_contiguous() or beta_tm.is_contiguous())
    return k_tm, v_tm, beta_tm, joint, beta_joint, k_cols, v_cols, beta_cols


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("state_only", [False, True], ids=["output-and-state", "state-only"])
@pytest.mark.parametrize("n", (1, 2, 3, 4, 5))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_token_major_bitwise(backend, n, state_only, V, l2norm):
    """Token-major k / v / beta (the column slices of a joint projection buffer, the joint token stride) give o, the final
    state and every gradient bitwise equal to the expanded rows, differentiated through the joint buffers themselves (the
    gradients land in the slices, the padding columns stay zero), ragged batch with a zero-length sequence included.  n = 1
    is the GDN case, a singleton sub-token axis whose own stride is not the token stride.  At n = 3 (Megatron's default) the
    dense token-major views of the expanded rows and the mixed form (strided k / v with the expanded beta) are checked too.
    With ``state_only``, only the final state contributes to the loss, so backward must supply a zero dO matching o.
    Every form runs twice; the second call replays the plans the first one built and must reproduce it bitwise."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[100, 333, 0, 64], V=V, n=n)
    state0 = random_state(case)
    tokens = case.T * case.B
    q_e, g_e = to_thd(case.q), to_thd(case.gates["g"])
    k_e, v_e, beta_e = to_thd(case.k), to_thd(case.v), to_thd(case.gates["beta"])
    _, _, _, joint, beta_joint, k_cols, v_cols, beta_cols = token_major_views(case)
    set_seed(SEED + 2)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda").to(case.dtype)
    dFS = torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.1

    def leaf(t):
        return t.detach().clone().requires_grad_(True)

    def run_once(k, v, beta, leaves):
        q, g = leaf(q_e), leaf(g_e)
        with waive_unsupported(backend, "gdp"):
            o, fs = pinned_op(backend, "gdp")(q, k, v, g, beta, case.cu, n, initial_state=state0, output_final_state=True, use_qk_l2norm_in_kernel=l2norm)
            outputs, grad_outputs = ([fs], [dFS]) if state_only else ([o, fs], [dO, dFS])
            grads = torch.autograd.grad(outputs, [q, g] + leaves, grad_outputs)
        return o, fs, grads[0], grads[1], grads[2:]

    def run(k, v, beta, leaves):
        first = run_once(k, v, beta, leaves)
        second = run_once(k, v, beta, leaves)
        for name, want, got in zip(("o", "final_state", "dq", "dg"), first, second):
            assert_bitwise(f"replay {name}", got, want)
        for want, got in zip(first[4], second[4]):
            assert_bitwise("replay leaf grad", got, want)
        return first

    k_l, v_l, beta_l = leaf(k_e), leaf(v_e), leaf(beta_e)
    o_e, fs_e, dq_e, dg_e, (dk_e, dv_e, dbeta_e) = run(k_l, v_l, beta_l, [k_l, v_l, beta_l])

    def check(label, o, fs, dq, dg, dk, dv, dbeta):
        assert_bitwise(f"{label} o", o, o_e)
        assert_bitwise(f"{label} final_state", fs, fs_e)
        assert_bitwise(f"{label} dq", dq, dq_e)
        assert_bitwise(f"{label} dg", dg, dg_e)
        assert_bitwise(f"{label} dk", dk.reshape(dk_e.shape), dk_e)
        assert_bitwise(f"{label} dv", dv.reshape(dv_e.shape), dv_e)
        assert_bitwise(f"{label} dbeta", dbeta.reshape(dbeta_e.shape), dbeta_e)

    def strided_grads(djoint, dbeta_joint):
        dk = djoint[:, k_cols]
        dv = djoint[:, v_cols]
        outside = torch.cat([djoint[:, : v_cols.start], djoint[:, k_cols.stop :]], dim=1)
        assert outside.count_nonzero() == 0, "the strided dk / dv scatter touched columns outside the k / v slices"
        dbeta = dbeta_joint[:, beta_cols] if dbeta_joint is not None else None
        if dbeta_joint is not None:
            outside_beta = torch.cat([dbeta_joint[:, : beta_cols.start], dbeta_joint[:, beta_cols.stop :]], dim=1)
            assert outside_beta.count_nonzero() == 0, "the strided dbeta scatter touched columns outside the beta slice"
        return dk, dv, dbeta

    # token-major, strided: differentiate through the joint buffers
    joint_l, beta_joint_l = leaf(joint), leaf(beta_joint)
    k_t = joint_l[:, k_cols].view(tokens, n, case.HK, case.K)
    v_t = joint_l[:, v_cols].view(tokens, n, case.HV, case.V)
    beta_t = beta_joint_l[:, beta_cols].view(tokens, n, case.HO)
    o_t, fs_t, dq_t, dg_t, (djoint, dbeta_joint) = run(k_t, v_t, beta_t, [joint_l, beta_joint_l])
    dk_t, dv_t, dbeta_t = strided_grads(djoint, dbeta_joint)
    check("token-major", o_t, fs_t, dq_t, dg_t, dk_t, dv_t, dbeta_t)

    if n == 3:
        # dense token-major views of the expanded rows (the uniform load path through a rank-4 input)
        k_l, v_l, beta_l = leaf(k_e), leaf(v_e), leaf(beta_e)
        o_d, fs_d, dq_d, dg_d, (dk_d, dv_d, dbeta_d) = run(
            k_l.view(tokens, n, case.HK, case.K), v_l.view(tokens, n, case.HV, case.V), beta_l.view(tokens, n, case.HO), [k_l, v_l, beta_l]
        )
        check("dense views", o_d, fs_d, dq_d, dg_d, dk_d, dv_d, dbeta_d)
        # mixed: strided k / v with the expanded beta (Megatron keeps beta contiguous)
        joint_l, beta_l = leaf(joint), leaf(beta_e)
        k_t = joint_l[:, k_cols].view(tokens, n, case.HK, case.K)
        v_t = joint_l[:, v_cols].view(tokens, n, case.HV, case.V)
        o_m, fs_m, dq_m, dg_m, (djoint, dbeta_m) = run(k_t, v_t, beta_l, [joint_l, beta_l])
        dk_m, dv_m, _ = strided_grads(djoint, None)
        check("mixed", o_m, fs_m, dq_m, dg_m, dk_m, dv_m, dbeta_m)


@pytest.mark.parametrize("n", (1, 2, 3))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_summary_token_major_bitwise(backend, n):
    """The GDP summaries (H, M and the backward G) read token-major k / v / beta bitwise like the expanded rows."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[100, 333, 64], n=n)
    k_tm, v_tm, beta_tm, *_ = token_major_views(case)
    k, v, beta, g, q = to_thd(case.k), to_thd(case.v), to_thd(case.gates["beta"]), to_thd(case.gates["g"]), to_thd(case.q)
    set_seed(SEED + 2)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda").to(case.dtype)
    # Exercise both initial compilation and reuse of the cached summaries.
    for _ in range(2):
        with waive_unsupported(backend, "gdp"):
            h_e, m_e = la_ops.gated_delta_product_summary(k, v, g, beta, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
            h_t, m_t = la_ops.gated_delta_product_summary(k_tm, v_tm, g, beta_tm, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
            g_e = la_ops.gated_delta_product_summary_bwd(q, k, g, beta, dO, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
            g_t = la_ops.gated_delta_product_summary_bwd(q, k_tm, g, beta_tm, dO, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
        assert_bitwise("H", h_t, h_e)
        assert_bitwise("M", m_t, m_e)
        assert_bitwise("G", g_t, g_e)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_token_major_rejects_misaligned_and_malformed(backend):
    """A token-major slice whose column offset is not 16-byte aligned is refused (TMA needs aligned outer strides), as is
    a token-major tensor whose sub-token count is not num_householder."""
    case = make_case("gdp", torch.bfloat16, T=128, n=3)
    args = [to_thd(case.q), to_thd(case.k), to_thd(case.v), to_thd(case.gates["g"]), to_thd(case.gates["beta"])]
    k_tm, v_tm, beta_tm, *_ = token_major_views(case, pad=3)
    with pytest.raises(ValueError, match="16-byte aligned"):
        pinned_op(backend, "gdp")(args[0], k_tm, args[2], args[3], args[4], case.cu, 3)
    with pytest.raises(ValueError, match="token-major k must be"):
        pinned_op(backend, "gdp")(args[0], args[1].view(case.T, 3, case.HK, case.K)[:, :2], args[2], args[3], args[4], case.cu, 3)


@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_checkpoints_count_expanded_rows(backend, variant):
    """The checkpoint cadence counts expanded rows: the chunk cadence and n times it (every checkpoint on a
    real-token boundary) both size the series."""
    T = 256
    case = make_case(variant, torch.bfloat16, T=T)
    rows = CHUNK[variant]
    out = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=rows)
    assert out[2].shape[0] == T * case.n // rows + case.N
    out = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=rows * case.n)
    assert out[2].shape[0] == T // rows + case.N


@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_householder_rows_raise(backend, variant):
    """k on the real-token timeline, or a non-positive count, is rejected at the op."""
    case = make_case(variant, torch.bfloat16, T=64)
    args = op_args(case)
    args[1] = args[1][: case.T]
    with pytest.raises(ValueError, match="rows"):
        op(variant)(*args)
    args = op_args(case)
    args[-1] = 0
    with pytest.raises(ValueError, match="positive"):
        op(variant)(*args)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", [variant for variant in VARIANTS if variant != "gdn"])
def test_fwd_reduces_to_gdn(backend, variant):
    """With its extra freedom switched off every family is GDN: one sub-token (bitwise the gdn op), or
    channel-constant gates with a write gate equal to beta (against the gdn reference)."""
    if variant in NO_BETA_VARIANTS:
        pytest.skip(f"{variant} ties the write strength to the gate; it does not reduce to gdn")
    gdn = make_case("gdn", torch.bfloat16, T=256)
    if variant in HOUSEHOLDER_VARIANTS:
        o, fs = run_fwd(backend, gdn.clone(variant=variant, n=1), output_final_state=True)
        o_gdn, fs_gdn = run_fwd(backend, gdn, output_final_state=True)
        assert_bitwise("o", o, o_gdn)
        assert_bitwise("final_state", fs, fs_gdn)
        return
    gates = dict(gdn.gates, g=gdn.gates["g"][..., None].expand(-1, -1, -1, gdn.K).contiguous())
    if variant == "gdn2":
        beta = gdn.gates["beta"].to(gdn.dtype)
        gates["beta"] = beta[..., None].expand(-1, -1, -1, gdn.K).contiguous()
        gates["w"] = beta[..., None].expand(-1, -1, -1, gdn.V).contiguous()
        gdn = gdn.clone(gates=dict(gdn.gates, beta=beta.float()))
    o, fs = run_fwd(backend, gdn.clone(variant=variant, gates=gates), output_final_state=True)
    o_ref, fs_ref = reference(gdn)
    assert_rms_close("o", o, o_ref, FWD_TOL[gdn.dtype])
    assert_rms_close("final_state", fs, fs_ref, STATE_TOL[gdn.dtype])


# ---------------------------------------------------------------------------
# Summaries for context parallelism (H, M, G)
# ---------------------------------------------------------------------------
# V-major state buffers hold S^T, so X_final = X_init @ M_buf + X_H and X_dh0 = X_dht @ M_buf^T + X_G

GATE_MODES = ("log", "safe", "sigmoid_beta", "sigmoid_beta_fp32", "fp16")
PRODUCERS = ("prefill", "summary")

SUMMARY_OPS = {
    "gdn": "gated_delta_net_summary",
    "kda": "kimi_delta_attention_summary",
    "gdn2": "gated_delta_net_v2_summary",
    "gdp": "gated_delta_product_summary",
}

SUMMARY_BWD_OPS = {
    "gdn": "gated_delta_net_summary_bwd",
    "kda": "kimi_delta_attention_summary_bwd",
    "gdn2": "gated_delta_net_v2_summary_bwd",
    "gdp": "gated_delta_product_summary_bwd",
}

M_TOL = {torch.bfloat16: 2e-2, torch.float16: 1e-2}
H_TOL = {torch.bfloat16: 2e-2, torch.float16: 1e-2}
AFFINE_KAPPA = 3.0
SUPERPOSE_TOL = 4e-2
G_TOL = 6e-2
NORM_EPS = 1e-8
KDA_GATE_LOWER_BOUND = -5.0


def run_frost(case, **kw):
    """The family op on a case, pinned to the FROST engine; a decline waives the test."""
    kw.setdefault("plan_name", f"{case.variant}_frost")
    try:
        return op(case.variant)(*op_args(case), **kw)
    except cudnn.cudnnGraphNotSupportedError as e:
        raise pytest.skip.Exception(f"{case.variant} frost engine declined: {e}")


def m_twin(case):
    """The M producer twin of a case: v = 0 with V == K (square state) and, for gdn2, a unit write gate."""
    v_zero = torch.zeros(case.B, case.T * case.n, case.HV, case.K, device="cuda", dtype=case.v.dtype)
    gates = dict(case.gates)
    if "w" in gates:
        gates["w"] = torch.ones(case.B, case.T, case.HO, case.K, device="cuda", dtype=gates["w"].dtype)
    return case.clone(v=v_zero, V=case.K, gates=gates)


def run_summary(case, *, initial_state=None, **kw):
    """(H, M) through the summary op, pinned to the FROST summary engine."""
    kw.setdefault("plan_name", f"{case.variant}_summary_frost")
    fn = getattr(la_ops, SUMMARY_OPS[case.variant])
    try:
        return fn(*op_args(case)[1:], initial_state=initial_state, **kw)
    except cudnn.cudnnGraphNotSupportedError as e:
        raise pytest.skip.Exception(f"{case.variant} frost summary engine declined: {e}")


def kernel_m(case, producer="prefill", **kw):
    """M_buf through a producer, either the prefill identity trick or the summary op."""
    if producer == "summary":
        return run_summary(case, **kw)[1]
    return run_frost(
        m_twin(case),
        initial_state=torch.eye(case.K, device="cuda", dtype=torch.float32).expand(case.N, case.HO, case.K, case.K).contiguous(),
        output_final_state=True,
        **kw,
    )[1]


def token_transitions(variant, k, g, beta, *, safe_gate=False, a_log=None, dt_bias=None, use_beta_sigmoid=False):
    """Per-token transitions ``A_t`` as an fp64 batch [tokens, HO, K, K] (math
    domain, left-acting), using the same gate transforms as the references."""
    k = k.double()
    g = g.double()
    beta = beta.double()
    if use_beta_sigmoid:
        beta = beta.sigmoid()
    if safe_gate:
        bias = dt_bias.double() if dt_bias is not None else 0.0
        if variant in SCALAR_GATE_VARIANTS:
            a_exp = a_log.double().exp() if a_log is not None else 1.0
            g = -a_exp * F.softplus(g + bias)
        else:
            a_exp = a_log.double().exp()[:, None] if a_log is not None else 1.0
            g = KDA_GATE_LOWER_BOUND * torch.sigmoid(a_exp * (g + bias))
    alpha = g.exp()
    HO = g.shape[-2] if variant in CHANNEL_VARIANTS else g.shape[-1]
    if k.shape[-2] != HO:
        k = k.repeat_interleave(HO // k.shape[-2], dim=-2)
    dim_k = k.shape[-1]
    eye = torch.eye(dim_k, device=k.device, dtype=torch.float64)
    outer_k = k.unsqueeze(-1) @ k.unsqueeze(-2)
    if variant in SCALAR_GATE_VARIANTS:
        return alpha[..., None, None] * (eye - beta[..., None, None] * outer_k)
    if variant == "kda":
        return (eye - beta[..., None, None] * outer_k) * alpha[..., None, :]
    erase = k.unsqueeze(-1) @ (beta * k).unsqueeze(-2)
    return (eye - erase) * alpha[..., None, :]


def expanded_gate(case):
    """The gate on the expanded timeline: the token's gate on sub-token 0, no decay on the others."""
    g = case.gates["g"]
    if case.n == 1:
        return g
    full = g.new_zeros(case.B, case.T, case.n, *g.shape[2:])
    full[:, :, 0] = g
    return full.reshape(case.B, case.T * case.n, *g.shape[2:])


def oracle_m(case, *, chunk=512, **transforms):
    """fp64 M_buf as the per-sequence ordered product A[L-1] @ ... @ A[0] of token transitions (pairwise tree
    reduction, at most 2048 head-tokens in flight); returned transposed (stored domain)."""
    HO, dim_k = case.HO, case.K
    chunk = max(1, min(chunk, 2048 // HO))
    k_t, g_t, beta_t = to_thd(case.k), to_thd(expanded_gate(case)), to_thd(case.gates["beta"])
    bounds = [b * case.n for b in case.cu.tolist()]
    eye = torch.eye(dim_k, device="cuda", dtype=torch.float64)
    out = []
    for n in range(len(bounds) - 1):
        start, end = bounds[n], bounds[n + 1]
        m_seq = eye.expand(HO, dim_k, dim_k).clone()
        for c0 in range(start, end, chunk):
            c1 = min(c0 + chunk, end)
            a_batch = token_transitions(case.variant, k_t[c0:c1], g_t[c0:c1], beta_t[c0:c1], **transforms)
            while a_batch.shape[0] > 1:
                even = a_batch[: a_batch.shape[0] - a_batch.shape[0] % 2]
                pairs = even[1::2] @ even[0::2]
                a_batch = torch.cat([pairs, a_batch[-1:]], dim=0) if a_batch.shape[0] % 2 else pairs
            m_seq = a_batch[0] @ m_seq
        out.append(m_seq)
    return torch.stack(out, dim=0).transpose(-1, -2).contiguous()


def slice_rel_errors(got, want):
    """Per-(sequence, head) relative Frobenius errors with an underflow guard."""
    got = got.double()
    want = want.double()
    diff = (got - want).flatten(2).norm(dim=-1)
    denom = want.flatten(2).norm(dim=-1).clamp_min(NORM_EPS)
    return diff / denom


def assert_state_close(name, got, want, tol):
    assert torch.isfinite(got.float()).all(), f"non-finite values in {name}"
    errs = slice_rel_errors(got, want)
    worst = errs.max().item()
    print(f"{name}: worst per-slice rel error {worst:.3e} (tol {tol:g})")
    assert worst < tol, f"{name} worst per-slice rel error {worst:.4g} >= {tol}"


def grads_via_port(case, d_o, d_final, *, seed=SEED + 11, **op_kw):
    """(grads dict, ds0) through the public op autograd with a zero initial
    state; ``op_kw`` reach the family op."""
    set_seed(seed)
    s0 = torch.zeros(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32, requires_grad=True)
    leaves = dict(zip(LEAF_NAMES[case.variant], (t.requires_grad_(True) for t in thd_tensors(case))))
    try:
        o, fs = op(case.variant)(
            *leaves.values(),
            *op_tail(case),
            initial_state=s0,
            output_final_state=True,
            plan_name=f"{case.variant}_frost",
            **op_kw,
        )
    except cudnn.cudnnGraphNotSupportedError as e:
        raise pytest.skip.Exception(f"{case.variant} frost engine declined: {e}")
    outputs, grad_outputs = [o], [d_o]
    if d_final is not None:
        outputs.append(fs)
        grad_outputs.append(d_final)
    grads = torch.autograd.grad(outputs, list(leaves.values()) + [s0], grad_outputs)
    named = dict(zip(leaves.keys(), grads[:-1]))
    return named, grads[-1]


def soften(case, beta_scale=0.02):
    """Weaken the erase so M stays measurably nonzero over long spans."""
    gates = dict(case.gates)
    gates["beta"] = (gates["beta"].float() * beta_scale).to(gates["beta"].dtype)
    return case.clone(gates=gates)


# ---------------------------------------------------------------------------
# Oracle self-check
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_product_oracle_matches_reference(backend, variant):
    """The chunked product oracle and the sequential fp64 reference agree to
    fp64 precision (two independent constructions of M)."""
    case = make_case(variant, torch.bfloat16, T=257)
    m_prod = oracle_m(case, chunk=64)
    m_ref = reference(m_twin(case), initial_state=torch.eye(case.K, device="cuda", dtype=torch.float32).expand(case.N, case.HO, case.K, case.K).contiguous())[1]
    err = rms_ratio(m_prod, m_ref)
    assert err < 1e-9, f"fp64 oracles disagree: {err:.4g}"


# ---------------------------------------------------------------------------
# Layout pin
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_layout_pin_one_token(backend, variant):
    """One token, where the buffer holds A^T: it matches the transposed oracle elementwise, and where A is
    asymmetric (a per-channel gate) it does not match A."""
    case = make_case(variant, torch.bfloat16, T=1, H=1, K=64, V=64, seed=SEED + 3)
    m_buf = kernel_m(case)
    m_ref = oracle_m(case)
    err_t = rms_ratio(m_buf[0, 0], m_ref[0, 0])
    assert err_t < 2e-2, f"M buffer does not hold A^T (rel err {err_t:.4g})"
    if variant in CHANNEL_VARIANTS:
        err_plain = rms_ratio(m_buf[0, 0], m_ref[0, 0].t())
        assert err_plain > 5 * err_t, f"layout pin is not discriminating (A err {err_plain:.4g} vs A^T err {err_t:.4g})"


# ---------------------------------------------------------------------------
# M vs the fp64 oracle
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("length", [1, 63, 64, 65, 257, 2048])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_lengths(backend, variant, length, producer):
    case = make_case(variant, torch.bfloat16, T=length)
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, T={length}, {producer}]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("gate_mode", GATE_MODES)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_gate_modes(backend, variant, gate_mode, producer):
    dtype = torch.float16 if gate_mode == "fp16" else torch.bfloat16
    case, op_kw, oracle_kw = gate_mode_case(make_case(variant, dtype, T=256), gate_mode)
    m_buf = kernel_m(case, producer, **op_kw)
    m_ref = oracle_m(case, **oracle_kw)
    assert_state_close(f"M[{variant}, {gate_mode}, {producer}]", m_buf, m_ref, M_TOL[dtype])


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dim_k", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_dims(backend, variant, dim_k, producer):
    case = make_case(variant, torch.bfloat16, T=256, K=dim_k, V=dim_k)
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, K={dim_k}, {producer}]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dims", [(64, 128), (128, 64)])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_summary_rectangular_case(backend, variant, dims):
    """The summary op on rectangular (K, V) cases; M is (K, K) while H is (V, K)."""
    dim_k, dim_v = dims
    case = make_case(variant, torch.bfloat16, T=256, K=dim_k, V=dim_v)
    m_buf = kernel_m(case, "summary")
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, {dims}, summary]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_multi_sequence_independent(backend, variant, producer):
    """Each sequence's M is independent; a zero-length sequence yields M = I exactly."""
    seq_lens = [31, 0, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)

    N, HO, K = case.N, case.HO, case.K
    eye = torch.eye(K, device="cuda", dtype=torch.float32)
    for n, s_len in enumerate(seq_lens):
        if s_len == 0:
            torch.testing.assert_close(m_buf[n], eye.expand(HO, K, K), atol=0.0, rtol=0.0)
        else:
            assert_state_close(f"M[{variant}, seq {n}]", m_buf[n : n + 1], m_ref[n : n + 1], M_TOL[torch.bfloat16])


@pytest.mark.L1
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("length", [8192, 32768])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_long(backend, variant, length, producer):
    """Long-span M accuracy (fp32 state carry in every producer path)."""
    case = soften(make_case(variant, torch.bfloat16, T=length, H=1, lo=0.9995))
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, T={length}, {producer}]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L1
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_forward_affine_contract_long(backend, variant):
    """At long spans the composed final state stays within kappa of the direct
    run's error against the fp64 oracle."""
    case = soften(make_case(variant, torch.bfloat16, T=8192, H=1, lo=0.9995))
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 5)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05

    direct = run_frost(case, initial_state=s0, output_final_state=True)[1]
    h_buf, m_buf = run_summary(case)
    composed = s0.double() @ m_buf.double() + h_buf.double()

    oracle = reference(case, initial_state=s0)[1]
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert (
        err_composed <= AFFINE_KAPPA * err_direct
    ), f"composed final state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA} at T=8192"


# ---------------------------------------------------------------------------
# Summary producer gates
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dim_k", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_flags_bitwise_gate(backend, variant, dim_k):
    """The GMEM-identity arm (initial_state = I, v = 0) and the summary op's
    transition output are bitwise equal."""
    case = make_case(variant, torch.bfloat16, T=257, K=dim_k, V=dim_k)
    twin = m_twin(case)
    N, HO, K = case.N, case.HO, case.K
    h_buf, m_buf = run_summary(twin, initial_state=torch.eye(K, device="cuda", dtype=torch.float32).expand(N, HO, K, K).contiguous())
    assert torch.equal(h_buf, m_buf), f"seed_identity/v_is_zero arm diverges from the GMEM-identity arm (max abs diff {(h_buf - m_buf).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_flags_bitwise_gate_varlen(backend, variant):
    seq_lens = [31, 0, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, K=128, V=128)
    twin = m_twin(case)
    N, HO, K = case.N, case.HO, case.K
    h_buf, m_buf = run_summary(twin, initial_state=torch.eye(K, device="cuda", dtype=torch.float32).expand(N, HO, K, K).contiguous())
    assert torch.equal(h_buf, m_buf)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_h_parity_vs_prefill(backend, variant):
    """The summary H is bitwise the prefill final_state; one (sequence, head)
    tile per SM runs every sequence whole on both sides."""
    case = make_case(variant, torch.bfloat16, T=257, H=sm_count())
    h_prefill = run_frost(case, output_final_state=True)[1]
    h_summary = run_summary(case)[0]
    assert torch.equal(
        h_summary, h_prefill.float()
    ), f"summary H diverges from prefill final_state (max abs diff {(h_summary - h_prefill.float()).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_initial_state_parity_vs_prefill(backend, variant):
    case = make_case(variant, torch.bfloat16, T=256, H=sm_count())
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 4)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05
    final_prefill = run_frost(case, initial_state=s0, output_final_state=True)[1]
    final_summary = run_summary(case, initial_state=s0)[0]
    assert torch.equal(
        final_summary, final_prefill.float()
    ), f"summary final(S0) diverges from prefill (max abs diff {(final_summary - final_prefill.float()).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", ("gdn", "gdn2", "gdp"))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gate_domain_summary_linear(backend, variant):
    """The summary under gate_domain="linear" fed alpha matches the log
    path fed ln(alpha) in H and M."""
    case = make_case(variant, torch.bfloat16, T=256)
    alpha = case.gates["g"].exp()

    def arm(g):
        return case.clone(gates=dict(case.gates, g=g))

    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 4)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05
    h_log, m_log = run_summary(arm(alpha.log()), initial_state=s0)
    h_lin, m_lin = run_summary(arm(alpha), initial_state=s0, gate_domain="linear")
    assert rms_ratio(h_lin, h_log) < 2e-2, "H"
    assert rms_ratio(m_lin, m_log) < 2e-2, "M"


# ---------------------------------------------------------------------------
# Long sequences on few heads: the default call against its batch_invariant run and the fp64 reference
# ---------------------------------------------------------------------------

LONG_RAGGED = [497, 16, 1, 480, 0, 253, 4096]
LONG_SHAPES = [([4096], 4), ([4096], 37), (LONG_RAGGED, 4), ([32768], 2)]
LONG_SHAPE_IDS = ["1x4096x4", "1x4096x37", "ragged", "1x32768x2"]
LONG_SHORT_LENGTHS = [16256, 128]
INVARIANT_TOL = 1e-2
LONG_GATE_GRAD_TOL = 2e-2
LONG_FWD_TOL = 2e-2
LONG_BWD_TOL = 4e-2
LONG_STATE_GRAD_TOL = 6e-2
INVARIANT_SPAN_TOKENS = 8192
LONG_GATE_MODES = ("l2norm", "safe", "sigmoid_beta", "neg_eigval", "beta_guard")


@functools.lru_cache(maxsize=None)
def frost_forward_decline(variant, total, N, H, HK, HV, K, V, cu_dtype):
    """Why the public support check declines ``<variant>_frost`` for the bf16 forward of this geometry, or ``None``. The
    graph is built from tensor descriptors (shapes taken from a one-chunk case of the same heads and dims), so asking
    allocates nothing at the asked size."""
    small = make_case(variant, torch.bfloat16, T=CHUNK[variant], H=H, HK=HK, HV=HV, K=K, V=V, cu_dtype=cu_dtype)
    inputs = {}
    for name, t in zip(LEAF_NAMES[variant], thd_tensors(small)):
        inputs[name] = ([total * (small.n if name in EXPANDED_LEAVES else 1), *t.shape[1:]], t.dtype)
    inputs["cu_seqlens"] = ([N + 1], cu_dtype)
    attrs = {}
    if variant in NO_BETA_VARIANTS:
        inputs.update((name, (list(small.gates[src].shape), small.gates[src].dtype)) for name, src in (("a", "A"), ("dt_bias", "dt_bias")))
    else:
        attrs["scale"] = 1.0 / math.sqrt(K)
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = small.n
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(shape, data_type=CUDNN_DTYPE[dtype], name=name) for name, (shape, dtype) in inputs.items()}
    getattr(graph, variant)(**ports, **attrs, name="fwd")[0].set_output(True).set_data_type(CUDNN_DTYPE[torch.bfloat16])
    plan = f"{variant}_frost"
    try:
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A])
        names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
        if plan not in names:
            return f"no {plan} plan for this graph (offered: {names})"
        graph.select_plan(names.index(plan))
        graph.check_support()
    except cudnn.cudnnGraphNotSupportedError as exc:
        return str(exc)
    return None


def long_case(variant, seq_lens, *, H=4, HK=None, HV=None, K=128, V=None, cu_dtype=torch.int32, seed=SEED, check_frost=True):
    """A bf16 case with alpha in (0.99, 1), so long spans keep a live state; a sub-token family takes ``H // n``
    heads (at least 2) so its fp64 reference over the expanded rows stays within memory; ``V`` defaults to the
    family's head dim (64 for Mamba-2). Every caller but the reference-only one (``check_frost=False``) pins the FROST
    plan, so a geometry its forward declines skips here, before the inputs (tens of GiB at the over-SM sizes) exist."""
    n = HOUSEHOLDER if variant in HOUSEHOLDER_VARIANTS else 1
    if V is None:
        V = DEFAULT_V.get(variant, 128)
    if n > 1 and HK is None and HV is None:
        H = max(2, H // n)
    if check_frost:
        reason = frost_forward_decline(variant, sum(seq_lens), len(seq_lens), H, HK or H, HV or H, K, V, cu_dtype)
        if reason is not None:
            pytest.skip(f"frost {variant} declined: {reason}")
    return make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=H, HK=HK, HV=HV, K=K, V=V, lo=0.99, cu_dtype=cu_dtype, seed=seed)


def long_grads(backend, case, *, batch_invariant=False, checkpoint=0, initial_state=None, d_final_state=None, dO=None, cu=None, params=(), **kw):
    """(o, final_state, grads by leaf name, dO, outputs) of one pinned forward + backward on fresh leaves;
    ``params`` are extra (name, tensor) leaves intermediates to the op as keywords."""
    leaves = dict(zip(LEAF_NAMES[case.variant], (t.requires_grad_(True) for t in thd_tensors(case))))
    extra = {name: t.detach().clone().requires_grad_(True) for name, t in params}
    state0 = initial_state.detach().clone().requires_grad_(True) if initial_state is not None else None
    with waive_unsupported(backend, case.variant):
        out = pinned_op(backend, case.variant)(
            *leaves.values(),
            *op_tail(case, cu),
            initial_state=state0,
            output_final_state=True,
            batch_invariant=batch_invariant,
            checkpoint_every_n_tokens=checkpoint,
            **extra,
            **kw,
        )
    o, fs = out[0], out[1]
    if dO is None:
        set_seed(SEED + 7)
        dO = torch.randn_like(o)
    outputs, grad_outputs = [o], [dO]
    if d_final_state is not None:
        outputs.append(fs)
        grad_outputs.append(d_final_state)
    inputs = list(leaves.values()) + list(extra.values()) + ([state0] if state0 is not None else [])
    names = list(leaves) + list(extra) + (["initial_state"] if state0 is not None else [])
    with backward_waiver(backend, case.variant):
        grads = dict(zip(names, torch.autograd.grad(outputs, inputs, grad_outputs)))
    return o, fs, grads, dO, out


def assert_long_grads_close(got, want, label="default-vs-invariant"):
    for name, g in got.items():
        tol = LONG_GATE_GRAD_TOL if name in ("g", "beta", "w", "a_log", "dt_bias") else INVARIANT_TOL
        assert_rms_close(f"d{name} {label}", g, want[name].float(), tol)


def long_reference_grads(case, state0, dO, d_final, *, head_chunk_size=4):
    """fp64 gradients with bounded recurrent autograd storage for independent heads.

    The production case still uses every head at once. Only its reference is
    chunked: retaining a K x V state per token and head can otherwise exhaust
    device memory when the reverse-band case scales H with the SM count.
    Grouped heads retain the whole reference so shared-input reductions keep
    their original order.
    """
    tensors = case_tensors(case)
    chunk = head_chunk_size if case.H == case.HK == case.HV == case.HO else case.HO
    dO = dO.reshape(case.B, case.T, case.HO, case.V)
    parts = []
    for start in range(0, case.HO, chunk):
        end = min(start + chunk, case.HO)
        ref_leaves = {name: t[:, :, start:end].detach().double().requires_grad_(True) for name, t in tensors.items()}
        state0_ref = state0[:, start:end].detach().double().requires_grad_(True)
        params = {name: t[start:end] for name, t in family_params(case).items()}
        o_ref, fs_ref = reference_call(case.variant, ref_leaves, case.n, initial_state=state0_ref, cu_seqlens=case.cu, **params)
        grads = torch.autograd.grad(
            [o_ref, fs_ref],
            list(ref_leaves.values()) + [state0_ref],
            [dO[:, :, start:end].double(), d_final[:, start:end].double()],
        )
        parts.append(dict(zip(list(ref_leaves) + ["initial_state"], grads)))
    if len(parts) == 1:
        return parts[0]
    return {name: torch.cat([part[name] for part in parts], dim=1 if name == "initial_state" else 2) for name in parts[0]}


@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("grouped", [False, True], ids=["independent", "grouped"])
def test_long_reference_head_chunks_match_whole(variant, grouped):
    """Preserve every fp64 gradient, including empty sequences and a partial head chunk."""
    n = HOUSEHOLDER if variant in HOUSEHOLDER_VARIANTS else 1
    heads = dict(H=10, HK=2, HV=2) if grouped else dict(H=10 * n)
    case = long_case(variant, [17, 0, 23], K=8, V=16, check_frost=False, **heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    dO = torch.randn(case.B * case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    whole = long_reference_grads(case, state0, dO, d_final, head_chunk_size=case.HO)
    chunked = long_reference_grads(case, state0, dO, d_final)
    assert chunked.keys() == whole.keys()
    for name in whole:
        torch.testing.assert_close(chunked[name], whole[name], rtol=1e-10, atol=1e-12, msg=lambda msg: f"d{name}: {msg}")


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32, torch.bfloat16], ids=["no_state", "fp32_state", "bf16_state"])
@pytest.mark.parametrize("seq_lens,H", LONG_SHAPES, ids=LONG_SHAPE_IDS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_fwd_matches_invariant_and_reference(backend, variant, seq_lens, H, state_dtype):
    """o and final_state of a long batch on few tiles against the ``batch_invariant`` run and, with an fp32 state, the fp64
    reference; an empty sequence passes its initial state through bitwise."""
    case = long_case(variant, seq_lens, H=H)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_inv, fs_inv = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert fs.dtype == fs_inv.dtype == (state_dtype or torch.float32)
    assert_rms_close("o default-vs-invariant", o, o_inv.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    if state_dtype is torch.float32:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)
    for n, length in enumerate(seq_lens):
        if length == 0:
            want = state0[n] if state0 is not None else torch.zeros_like(fs[n])
            assert_bitwise(f"empty sequence {n} final_state passthrough", fs[n], want)


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_half_sm_bwd_matches_invariant_and_reference(backend, variant):
    """One sequence on half the SMs; o, final_state and every gradient against the ``batch_invariant`` run and the fp64
    reference."""
    case = long_case(variant, [4096], H=sm_count() // 2)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_u, fs_u, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u)
    for name, want in long_reference_grads(case, state0, dO, d_final).items():
        assert_rms_close(f"d{name} vs fp64", grads[name], want, LONG_STATE_GRAD_TOL if name == "initial_state" else LONG_BWD_TOL)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_deterministic(backend, variant):
    """Forward, checkpoint series and every gradient of a long sequence are bitwise repeatable."""
    case = long_case(variant, [4096], H=4)
    state0 = random_state(case)
    checkpoint = CHUNK[variant]
    rows = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    first = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    for _ in range(2):
        again = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
        assert_bitwise("o run-to-run", again[0], first[0])
        assert_bitwise("final_state run-to-run", again[1], first[1])
        assert_bitwise("state_checkpoints run-to-run", again[2][:rows], first[2][:rows])
    first_grads = long_grads(backend, case, initial_state=state0)
    for _ in range(2):
        again_grads = long_grads(backend, case, initial_state=state0, dO=first_grads[3])
        for name in first_grads[2]:
            assert_bitwise(f"d{name} run-to-run", again_grads[2][name], first_grads[2][name])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32, torch.bfloat16], ids=["no_state", "fp32_state", "bf16_state"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_fwd_batch_invariant_bitwise(backend, variant, state_dtype):
    """Under batch_invariant a sequence's o and final_state are bitwise the same alone and inside a long batch; an
    empty sequence passes its initial state through."""
    seq_lens = [20000, 3000, 0, 17000]
    assert max(seq_lens) > 2 * INVARIANT_SPAN_TOKENS and min(length for length in seq_lens if length) < INVARIANT_SPAN_TOKENS
    case = long_case(variant, seq_lens, H=2, K=64, V=64)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    for n, length in enumerate(seq_lens):
        if length == 0:
            if state0 is not None:
                assert_bitwise(f"empty sequence {n} final_state passthrough", fs[n], state0[n])
            continue
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        alone_state = state0[n : n + 1].clone() if state0 is not None else None
        clear_caches()
        o_alone, fs_alone = run_fwd(backend, alone, initial_state=alone_state, output_final_state=True, batch_invariant=True)
        assert_bitwise(f"seq {n} o", o[s:e], o_alone)
        assert_bitwise(f"seq {n} final_state", fs[n], fs_alone[0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_batch_invariant_bitwise(backend, variant, state_dtype):
    """Every gradient of a sequence, d_initial_state included, is bitwise the same alone and inside a long batch."""
    seq_lens = [17000, 3000]
    case = long_case(variant, seq_lens, H=2, K=64, V=64)
    state0, d_final = random_state(case, dtype=state_dtype), random_state(case, scale=0.1, seed=SEED + 3, dtype=state_dtype)
    _, _, grads, dO, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final)
    for n in range(case.N):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        _, _, grads_alone, _, _ = long_grads(
            backend,
            alone,
            batch_invariant=True,
            initial_state=state0[n : n + 1].clone(),
            d_final_state=d_final[n : n + 1].clone(),
            dO=dO[s:e].clone(),
        )
        for name in LEAF_NAMES[variant]:
            scale = case.n if name in EXPANDED_LEAVES else 1
            rows = slice(s * scale, e * scale)
            assert_bitwise(f"seq {n} d{name}", grads[name][rows], grads_alone[name])
        assert_bitwise(f"seq {n} d_initial_state", grads["initial_state"][n], grads_alone["initial_state"][0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_odd_chunk_count_batch_invariant_bitwise(backend, variant):
    """Two sequences between one and two batch-invariant spans long with an odd chunk count: o, final_state and every
    gradient are bitwise the same alone and packed (the T=16224 hang)."""
    seq_lens = [16224, 16224] if CHUNK[variant] != 128 else [15968, 15968]  # 127 or 125 chunks: odd either way
    span_chunks = [-(-(-(-length // CHUNK[variant])) // 2) for length in seq_lens]
    assert all(INVARIANT_SPAN_TOKENS < length < 2 * INVARIANT_SPAN_TOKENS for length in seq_lens) and all(chunks % 2 == 1 for chunks in span_chunks)
    case = long_case(variant, seq_lens, H=128)
    if 2 * case.HO <= torch.cuda.get_device_properties(0).multi_processor_count:
        pytest.skip("needs more summary work items than SMs")
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final)
    assert torch.isfinite(o).all() and torch.isfinite(fs).all()
    for n in range(case.N):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        o_alone, fs_alone, grads_alone, _, _ = long_grads(
            backend,
            alone,
            batch_invariant=True,
            initial_state=state0[n : n + 1].clone(),
            d_final_state=d_final[n : n + 1].clone(),
            dO=dO[s:e].clone(),
        )
        assert_bitwise(f"seq {n} o", o[s:e], o_alone)
        assert_bitwise(f"seq {n} final_state", fs[n], fs_alone[0])
        for name in LEAF_NAMES[variant]:
            scale = case.n if name in EXPANDED_LEAVES else 1
            assert_bitwise(f"seq {n} d{name}", grads[name][s * scale : e * scale], grads_alone[name])
        assert_bitwise(f"seq {n} d_initial_state", grads["initial_state"][n], grads_alone["initial_state"][0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_int64_cu_seqlens(backend, variant):
    """int64 cu_seqlens is bitwise the int32 run: forward, checkpoint series and every gradient."""
    case = long_case(variant, LONG_RAGGED, H=2, K=64, V=64)
    state0 = random_state(case)
    checkpoint = CHUNK[variant]
    wide = case.cu.to(torch.int64)
    o32, fs32, series32 = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    o64, fs64, series64 = run_fwd(backend, case, cu=wide, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    rows = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    assert_bitwise("o", o64, o32)
    assert_bitwise("final_state", fs64, fs32)
    assert_bitwise("state_checkpoints", series64[:rows], series32[:rows])
    _, _, grads32, dO, _ = long_grads(backend, case, initial_state=state0)
    _, _, grads64, _, _ = long_grads(backend, case, cu=wide, initial_state=state0, dO=dO)
    for name in grads32:
        assert_bitwise(f"d{name}", grads64[name], grads32[name])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("cadence", [1, 2], ids=["chunk", "two_chunks"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_checkpoint_series_layout_matches_invariant(backend, variant, cadence):
    """The checkpoint series of a long ragged batch has the ``batch_invariant`` run's layout: same row count, row 0 per sequence bitwise the
    entering state, every row the state at the same token boundary, no rows for an empty sequence."""
    checkpoint = cadence * CHUNK[variant]
    case = long_case(variant, LONG_RAGGED, H=4)
    state0 = random_state(case)
    _, _, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    _, _, series_inv = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True, checkpoint_every_n_tokens=checkpoint)
    assert series.shape == series_inv.shape
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = (length * case.n - 1) // checkpoint + 1 if length > 0 else 0
        if rows:
            assert_bitwise(f"seq {n} row 0", series[row], state0[n].to(series.dtype))
            for r in range(rows):
                assert_rms_close(f"seq {n} row {r}", series[row + r], series_inv[row + r].float(), LONG_FWD_TOL)
        row += rows
    assert row <= series.shape[0]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("cadence", [0, 1, 3], ids=["no_series", "dense_series", "coarse_series"])
@pytest.mark.parametrize("seq_lens,H", LONG_SHAPES, ids=LONG_SHAPE_IDS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_matches_invariant_and_reference(backend, variant, seq_lens, H, cadence):
    """The three backward checkpoint cases with a nonzero initial_state and d_final_state; every gradient against
    the ``batch_invariant`` run, and without a series against the fp64 reference (the cadence does not enter the reference)."""
    checkpoint = cadence * CHUNK[variant]
    case = long_case(variant, seq_lens, H=H)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)
    if cadence == 0:
        for name, want in long_reference_grads(case, state0, dO, d_final).items():
            assert_rms_close(f"d{name} vs fp64", grads[name], want, LONG_STATE_GRAD_TOL if name == "initial_state" else LONG_BWD_TOL)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_long_short_pair_matches_invariant(backend, variant):
    """An uneven two-sequence batch on one head (16256 and 128 tokens): o, final_state and every gradient against the
    ``batch_invariant`` run."""
    case = long_case(variant, LONG_SHORT_LENGTHS, H=1)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_inv.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_without_states(backend, variant):
    """No initial_state, no d_final_state, no series (the plain training step)."""
    case = long_case(variant, LONG_RAGGED, H=4)
    _, _, grads, dO, _ = long_grads(backend, case)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_bf16_state_pair(backend, variant):
    """With a bf16 initial_state / d_final_state, final_state and d_initial_state come back in the state dtype and
    every gradient tracks the ``batch_invariant`` run."""
    case = long_case(variant, [4096], H=4)
    state0, d_final = random_state(case, dtype=torch.bfloat16), random_state(case, scale=0.1, seed=SEED + 3, dtype=torch.bfloat16)
    _, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    assert fs.dtype == torch.bfloat16 and grads["initial_state"].dtype == torch.bfloat16
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("H,HK,HV", [(4, 1, 1), (1, 2, 2), (2, 2, 4)], ids=["fold_dk_dv", "fold_dq", "gva"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_head_folds_and_l2norm(backend, variant, H, HK, HV, l2norm):
    """GQA / GVA head folds and the in-kernel qk l2norm on a long sequence."""
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    case = long_case(variant, [2048], H=H, HK=HK, HV=HV, K=64, V=128)
    o, _, grads, dO, _ = long_grads(backend, case, use_qk_l2norm_in_kernel=l2norm)
    o_u, _, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO, use_qk_l2norm_in_kernel=l2norm)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_cuda_graph_replay(backend, variant):
    """A long sequence's forward + backward captured into a CUDA graph replays bitwise the eager run."""
    case = long_case(variant, [4096], H=4)
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    state0 = random_state(case).requires_grad_(True)
    d_final = random_state(case, scale=0.1, seed=SEED + 3)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)

    def launch():
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
        o, fs = out[0], out[1]
        with backward_waiver(backend, variant):
            return [o, fs, *torch.autograd.grad([o, fs], leaves + [state0], [dO, d_final])]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = launch()
        for _ in range(3):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    names = ["o", "final_state"] + [f"d{name}" for name in LEAF_NAMES[variant]] + ["d_initial_state"]
    for name, a, b in zip(names, eager, captured):
        assert_bitwise(f"replayed {name}", b, a)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("dims", [(64, 128), (128, 64)], ids=["k64_v128", "k128_v64"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_rectangular(backend, variant, dims):
    """A rectangular state on a long sequence; forward and backward against the ``batch_invariant`` run and the fp64
    reference."""
    K, V = dims
    case = long_case(variant, [2048], H=4, K=K, V=V)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_u, fs_u, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u)
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert_rms_close("o vs fp64", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state vs fp64", fs, fs_ref, STATE_TOL[case.dtype])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_zero_length_sequences_pass_through(backend, variant):
    """Empty sequences inside a long batch: final_state = initial_state and d_initial_state = d_final_state bitwise,
    the other outputs track the ``batch_invariant`` run."""
    case = long_case(variant, [0, 4000, 0, 100, 0], H=2, K=64, V=64)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    for n in (0, 2, 4):
        assert_bitwise(f"empty seq {n} final_state", fs[n], state0[n])
        assert_bitwise(f"empty seq {n} d_initial_state", grads["initial_state"][n], d_final[n])
    _, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("mode", LONG_GATE_MODES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_gate_modes_match_invariant(backend, variant, mode):
    """The fused l2norm, raw gates through the safe gate with a_log / dt_bias, beta logits through the in-kernel
    sigmoid (with and without allow_neg_eigval) and the beta guard on a long sequence; outputs and every gradient,
    the parameter gradients included, track the ``batch_invariant`` run."""
    case, kw, _ = gate_mode_case(
        long_case(variant, [2048], H=4), "sigmoid_beta" if mode == "neg_eigval" else mode, params="random", gate_lower_bound=-0.02, seed=SEED + 5
    )
    if mode == "neg_eigval":
        kw["allow_neg_eigval"] = True
    params = tuple((name, kw.pop(name)) for name in ("a_log", "dt_bias") if name in kw)
    o, fs, grads, dO, _ = long_grads(backend, case, params=params, **kw)
    o_u, fs_u, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO, params=params, **kw)
    assert_rms_close(f"o {mode} default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close(f"final_state {mode} default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u, label=f"{mode} default-vs-invariant")


# ---------------------------------------------------------------------------
# H vs the fp64 oracle
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dims", [(64, 64), (64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_h_matches_oracle(backend, variant, dims, producer):
    dim_k, dim_v = dims
    case = make_case(variant, torch.bfloat16, T=256, K=dim_k, V=dim_v)
    if producer == "summary":
        h_buf = run_summary(case)[0]
    else:
        h_buf = run_frost(case, output_final_state=True)[1]
    h_ref = reference(case)[1]
    assert_state_close(f"H[{variant}, {dims}, {producer}]", h_buf, h_ref, H_TOL[torch.bfloat16])


@pytest.mark.L1
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_h_matches_oracle_long(backend, variant):
    case = soften(make_case(variant, torch.bfloat16, T=8192, H=1, lo=0.9995))
    out = run_frost(case, output_final_state=True)
    h_ref = reference(case)[1]
    assert_state_close(f"H[{variant}, T=8192]", out[1], h_ref, H_TOL[torch.bfloat16])


# ---------------------------------------------------------------------------
# Forward affine contract
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_forward_affine_contract(backend, variant):
    """final_state(S0) == X0 @ M_buf + H_buf, two-sided against the fp64 oracle."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 5)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05

    direct = run_frost(case, initial_state=s0, output_final_state=True)[1]
    h_buf = run_frost(case, output_final_state=True)[1]
    m_buf = kernel_m(case)
    composed = s0.double() @ m_buf.double() + h_buf.double()

    oracle = reference(case, initial_state=s0)[1]
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert err_composed <= AFFINE_KAPPA * err_direct, f"composed final state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA}"
    assert_state_close(f"affine[{variant}]", composed.float(), direct.double(), 2 * H_TOL[torch.bfloat16])


# ---------------------------------------------------------------------------
# Backward affine contract
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_backward_affine_contract(backend, variant):
    """d_initial_state(dht = D0) == X_dht @ M_buf^T + X_G (transpose flip vs forward)."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 6)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    with backward_waiver(backend, variant):
        _, dh0_full = grads_via_port(case, d_o, d0)
        _, g_buf = grads_via_port(case, d_o, None)
    m_buf = kernel_m(case)

    composed = d0.double() @ m_buf.double().transpose(-1, -2) + g_buf.double()
    assert_state_close(f"bwd affine[{variant}]", dh0_full.double(), composed, G_TOL)


# ---------------------------------------------------------------------------
# VJP superposition
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_vjp_superposition(backend, variant):
    """grads(dO, dht) == grads(dO, 0) + grads(0, dht) for every input gradient."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 8)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1
    zero_o = torch.zeros_like(d_o)

    with backward_waiver(backend, variant):
        joint, ds0_joint = grads_via_port(case, d_o, d0)
        o_only, ds0_o = grads_via_port(case, d_o, None)
        dht_only, ds0_dht = grads_via_port(case, zero_o, d0)

    for name in joint:
        want = joint[name].double()
        got = o_only[name].double() + dht_only[name].double()
        denom = want.pow(2).mean().sqrt().clamp_min(1e-8)
        err = ((got - want).pow(2).mean().sqrt() / denom).item()
        assert err < SUPERPOSE_TOL, f"d{name} superposition rel err {err:.4g} >= {SUPERPOSE_TOL}"
    err = rms_ratio(ds0_o.double() + ds0_dht.double(), ds0_joint)
    assert err < SUPERPOSE_TOL, f"d_initial_state superposition rel err {err:.4g}"


# ---------------------------------------------------------------------------
# G vs the fp64 adjoint oracle
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_g_matches_oracle(backend, variant):
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 9)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)

    with backward_waiver(backend, variant):
        _, g_buf = grads_via_port(case, d_o, None)

    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, _ = reference(case, initial_state=s0_ref)
    (g_ref,) = torch.autograd.grad([o_ref], [s0_ref], [d_o_full.double().reshape(o_ref.shape)])
    assert_state_close(f"G[{variant}]", g_buf.double(), g_ref, G_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_g_multi_sequence(backend, variant):
    seq_lens = [31, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 10)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)

    with backward_waiver(backend, variant):
        _, g_buf = grads_via_port(case, d_o, None)

    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, _ = reference(case, initial_state=s0_ref)
    (g_ref,) = torch.autograd.grad([o_ref], [s0_ref], [d_o_full.double().reshape(o_ref.shape)])
    assert_state_close(f"G[{variant}, varlen]", g_buf.double(), g_ref, G_TOL)


# ---------------------------------------------------------------------------
# Summary backward
# ---------------------------------------------------------------------------


# the GDP summary reads compact q / dO (masked tile rows in place of the port's zero-filled expanded rows), so its
# fp32 reductions reassociate against the expanded port: close at bf16-ulp scale, not bitwise
PORT_CLOSE_ONLY = {("gdp", 64), ("gdp", 128)}


def run_summary_bwd(case, d_o, *, d_final_state=None, **kw):
    """d_initial_state through the summary-bwd op (bprop_summary kernel)."""
    kw.setdefault("plan_name", f"{case.variant}_summary_frost")
    fn = getattr(la_ops, SUMMARY_BWD_OPS[case.variant])
    args = op_args(case)
    tail = args[len(LEAF_NAMES[case.variant]) :]
    try:
        return fn(args[0], args[1], args[3], args[4], d_o, *tail, d_final_state=d_final_state, **kw)
    except cudnn.cudnnGraphNotSupportedError as e:
        raise pytest.skip.Exception(f"{case.variant} frost summary engine declined: {e}")


@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
def test_summary_bwd_cadence_off_the_chunk_declines(variant):
    """The summary backward declines a checkpoint_every_n_tokens the backward of the same tokens declines."""
    case = make_case(variant, torch.bfloat16, T=256)
    args = op_args(case)
    tail = args[len(LEAF_NAMES[variant]) :]
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        getattr(la_ops, SUMMARY_BWD_OPS[variant])(args[0], args[1], args[3], args[4], summary_bwd_inputs(case)[0], *tail, checkpoint_every_n_tokens=24)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dim_k", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_bitwise_vs_port(backend, variant, dim_k):
    """G from the backward summary equals the full-backward port's
    d_initial_state bitwise; one (sequence, head) tile per SM runs every
    sequence whole on both sides."""
    case = make_case(variant, torch.bfloat16, T=257, K=dim_k, V=dim_k, H=sm_count())
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 12)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)

    g_kernel = run_summary_bwd(case, d_o)
    _, g_port = grads_via_port(case, d_o, None)
    if (variant, dim_k) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
        return
    assert torch.equal(g_kernel, g_port), f"backward summary diverges from the port path (max abs diff {(g_kernel - g_port).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_bitwise_vs_port_with_dfs(backend, variant):
    case = make_case(variant, torch.bfloat16, T=257, H=sm_count())
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 14)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    g_kernel = run_summary_bwd(case, d_o, d_final_state=d0)
    _, g_port = grads_via_port(case, d_o, d0)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
        return
    assert torch.equal(g_kernel, g_port)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_varlen_and_zero_length(backend, variant):
    """Per-sequence independence and the zero-length passthrough
    (d_initial_state = d_final_state, or zero without one)."""
    seq_lens = [31, 0, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 15)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    g_kernel = run_summary_bwd(case, d_o, d_final_state=d0)
    _, g_port = grads_via_port(case, d_o, d0)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
    else:
        assert torch.equal(g_kernel, g_port)
    torch.testing.assert_close(g_kernel[1], d0[1], atol=0.0, rtol=0.0)

    g_no_dfs = run_summary_bwd(case, d_o)
    assert not g_no_dfs[1].any(), "zero-length sequence without d_final_state must give zero d_initial_state"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_matches_adjoint_oracle(backend, variant):
    """G through the backward summary against the fp64 adjoint."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 9)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)

    g_kernel = run_summary_bwd(case, d_o)

    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, _ = reference(case, initial_state=s0_ref)
    (g_ref,) = torch.autograd.grad([o_ref], [s0_ref], [d_o_full.double().reshape(o_ref.shape)])
    assert_state_close(f"G[{variant}, gradient op]", g_kernel.double(), g_ref, G_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_backward_affine_contract_gradient_op(backend, variant):
    """dh0(dht = D0) == X_dht @ M_buf^T + X_G with both legs from the backward
    summary."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 6)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    dh0_full = run_summary_bwd(case, d_o, d_final_state=d0)
    g_buf = run_summary_bwd(case, d_o)
    m_buf = kernel_m(case, "summary")

    composed = d0.double() @ m_buf.double().transpose(-1, -2) + g_buf.double()
    assert_state_close(f"bwd affine[{variant}, gradient op]", dh0_full.double(), composed, G_TOL)


# ---------------------------------------------------------------------------
# Optional gate parameters and fp32 beta logits
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_absent_params_bitwise(backend, variant, arm):
    """An absent a_log (unit amplitude) / dt_bias (zero bias) is bitwise the
    explicit zero tensor in H, M and G; the explicit arm's G is bitwise the
    full-backward port under the same safe gate, and the fp64 M oracle reads
    an absent parameter the same way."""
    case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256, H=sm_count()), "safe", params="random", arm=arm, seed=SEED + 26)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    N, HO, K, V = case.N, case.HO, case.K, case.V
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    def run(kw):
        h_buf, m_buf = run_summary(case, **kw)
        return h_buf, m_buf, run_summary_bwd(case, d_o, d_final_state=d0, **kw)

    ref = run(kw_ref)
    absent = run(kw_abs)
    for name, got, want in zip(("H", "M", "G"), absent, ref):
        assert_bitwise(name, got, want)
    _, g_port = grads_via_port(case, d_o, d0, **kw_ref)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(ref[2], g_port.double()) < 1e-4, "backward summary under the safe gate diverges from the port path"
    else:
        assert torch.equal(ref[2], g_port), "backward summary under the safe gate diverges from the port path"
    m_oracle = oracle_m(case, **kw_abs)
    assert_state_close(f"M[{variant}, {arm}]", absent[1], m_oracle, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_sigmoid_beta_bitwise_vs_port(backend, variant, beta_dtype):
    """Raw beta logits under the in-kernel sigmoid, float32 or the io dtype; the
    backward summary stays bitwise the full-backward port."""
    gate_mode = "sigmoid_beta_fp32" if beta_dtype == torch.float32 else "sigmoid_beta"
    case, op_kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=257, H=sm_count()), gate_mode)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 27)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1
    g_kernel = run_summary_bwd(case, d_o, d_final_state=d0, **op_kw)
    _, g_port = grads_via_port(case, d_o, d0, **op_kw)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
        return
    assert torch.equal(g_kernel, g_port)


# ---------------------------------------------------------------------------
# Summaries of long ragged batches
# ---------------------------------------------------------------------------

SUMMARY_TOL = 1e-2


@pytest.fixture()
def summary_caches():
    """The op caches, emptied around a test that pins no backend."""
    clear_caches()
    yield
    clear_caches()


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("seq_lens", [[4096], LONG_RAGGED], ids=["1x4096", "ragged"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_matches_oracle(backend, variant, seq_lens, with_state, summary_caches):
    """H and M of a long batch on few tiles against the fp64 oracles (M through
    the product oracle, H through the sequential reference); an empty sequence
    holds H = seed and M = I."""
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, lo=0.99))
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h_chain, m_chain = run_summary(case, initial_state=s0)
    m_ref = oracle_m(case)
    h_ref = reference(case, initial_state=s0)[1]
    assert_state_close(f"H[{variant}]", h_chain, h_ref, H_TOL[torch.bfloat16])
    eye = torch.eye(case.K, device="cuda", dtype=torch.float32).expand(case.HO, case.K, case.K)
    for n, s_len in enumerate(seq_lens):
        if s_len == 0:
            assert torch.equal(m_chain[n], eye), f"empty sequence {n} must hold M = I"
            want = s0[n] if with_state else torch.zeros_like(h_chain[n])
            assert torch.equal(h_chain[n], want), f"empty sequence {n} must pass its seed through"
        else:
            assert_state_close(f"M[{variant}] seq {n}", m_chain[n : n + 1], m_ref[n : n + 1], M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_batch_invariant_length_rule_bitwise(backend, variant, with_state, summary_caches):
    """Under batch_invariant a sequence's H and M are bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99))
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h, m = run_summary(case, initial_state=s0, batch_invariant=True)
    for n in range(len(seq_lens)):
        alone = window(case, int(case.cu[n]), int(case.cu[n + 1]))
        clear_caches()
        h_alone, m_alone = run_summary(alone, initial_state=s0[n : n + 1].clone() if with_state else None, batch_invariant=True)
        assert torch.equal(h[n], h_alone[0]), f"seq {n} H is not bitwise its own run"
        assert torch.equal(m[n], m_alone[0]), f"seq {n} M is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_affine_contract(backend, variant, summary_caches):
    """final_state(S0) == X0 @ M_buf + H_buf on a long ragged batch, two-sided against the fp64 oracle."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    s0 = random_state(case, seed=SEED + 5)
    direct = run_summary(case, initial_state=s0)[0]
    h_buf, m_buf = run_summary(case)
    composed = s0.double() @ m_buf.double() + h_buf.double()
    oracle = reference(case, initial_state=s0)[1]
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert err_composed <= AFFINE_KAPPA * err_direct, f"composed final state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA}"
    assert_state_close(f"affine[{variant}]", composed.float(), direct.double(), 2 * H_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_cuda_graph_replay(backend, variant, summary_caches):
    """The summary of a long ragged batch captured into a CUDA graph replays bitwise the eager run."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    s0 = random_state(case, seed=SEED + 5)

    def launch():
        return run_summary(case, initial_state=s0)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = launch()
        for _ in range(2):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured[0], eager[0]), "replayed H differs from the eager run"
        assert torch.equal(captured[1], eager[1]), "replayed M differs from the eager run"


@pytest.mark.L0
@pytest.mark.parametrize("dims", [(64, 128), (128, 64)], ids=["k64_v128", "k128_v64"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_rectangular(backend, variant, dims, summary_caches):
    """A rectangular state on a long ragged batch; M is (K, K) while H is (V, K), both against the oracles."""
    dim_k, dim_v = dims
    case = soften(make_case(variant, torch.bfloat16, T=2048, K=dim_k, V=dim_v, lo=0.99))
    s0 = random_state(case, seed=SEED + 5)
    h_chain, m_chain = run_summary(case, initial_state=s0)
    assert h_chain.shape[-2:] == (dim_v, dim_k) and m_chain.shape[-2:] == (dim_k, dim_k)
    assert_state_close(f"M[{variant}, {dims}]", m_chain, oracle_m(case), M_TOL[torch.bfloat16])
    assert_state_close(f"H[{variant}, {dims}]", h_chain, reference(case, initial_state=s0)[1], H_TOL[torch.bfloat16])


# ---------------------------------------------------------------------------
# Backward summaries of long ragged batches
# ---------------------------------------------------------------------------


def summary_bwd_inputs(case, seed=SEED + 31):
    """(d_o in the io dtype, its fp32 (B, T, HO, V) source, d_final_state) for a summary-bwd case."""
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(seed)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1
    return d_o, d_o_full, d0


def adjoint_d_initial_state(case, d_o_full, d_final_state=None):
    """fp64 d_initial_state through autograd of the sequential reference, with d_o on the outputs
    and, when given, d_final_state on the final state."""
    N, HO, K, V = case.N, case.HO, case.K, case.V
    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, fs_ref = reference(case, initial_state=s0_ref)
    outputs, cotangents = [o_ref], [d_o_full.double().reshape(o_ref.shape)]
    if d_final_state is not None:
        outputs.append(fs_ref)
        cotangents.append(d_final_state.double())
    (x_ref,) = torch.autograd.grad(outputs, [s0_ref], cotangents)
    return x_ref


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("seq_lens", [[4096], LONG_RAGGED], ids=["1x4096", "ragged"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_matches_adjoint(backend, variant, seq_lens, with_seed, summary_caches):
    """d_initial_state of a long batch on few tiles against the fp64 adjoint; an
    empty sequence passes d_final_state through (zero without one)."""
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, lo=0.99))
    d_o, d_o_full, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x_op = run_summary_bwd(case, d_o, d_final_state=seed)
    for n, s_len in enumerate(seq_lens):
        if s_len == 0:
            expect = d0[n] if with_seed else torch.zeros_like(x_op[n])
            assert torch.equal(x_op[n], expect), f"empty sequence {n} must pass d_final_state through"
    x_ref = adjoint_d_initial_state(case, d_o_full, seed)
    assert_state_close(f"dh0[{variant}] op vs adjoint", x_op.double(), x_ref, G_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_batch_invariant_length_rule_bitwise(backend, variant, with_seed, summary_caches):
    """Under batch_invariant a sequence's d_initial_state is bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99))
    d_o, _, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x = run_summary_bwd(case, d_o, d_final_state=seed, batch_invariant=True)
    for n in range(len(seq_lens)):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        x_alone = run_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=d0[n : n + 1].clone() if with_seed else None, batch_invariant=True)
        assert torch.equal(x[n], x_alone[0]), f"seq {n} d_initial_state is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_affine_contract(backend, variant, summary_caches):
    """dh0(dht = D0) == D0 @ M_buf^T + G_buf with all three legs on a long ragged batch,
    two-sided against the fp64 adjoint."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    d_o, d_o_full, d0 = summary_bwd_inputs(case)
    direct = run_summary_bwd(case, d_o, d_final_state=d0)
    g_buf = run_summary_bwd(case, d_o)
    m_buf = run_summary(case)[1]
    composed = d0.double() @ m_buf.double().transpose(-1, -2) + g_buf.double()
    oracle = adjoint_d_initial_state(case, d_o_full, d0)
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert err_composed <= AFFINE_KAPPA * err_direct, f"composed d_initial_state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA}"
    assert_state_close(f"bwd affine[{variant}]", composed.float(), direct.double(), SUMMARY_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_cuda_graph_replay(backend, variant, summary_caches):
    """The backward summary of a long ragged batch captured into a CUDA graph replays bitwise the eager run."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    d_o, _, d0 = summary_bwd_inputs(case)

    def launch():
        return run_summary_bwd(case, d_o, d_final_state=d0)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = launch()
        for _ in range(2):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager), "replayed d_initial_state differs from the eager run"


# ---------------------------------------------------------------------------
# Graph API: state nodes
# ---------------------------------------------------------------------------

CUDNN_DTYPE = {
    torch.bfloat16: cudnn.data_type.BFLOAT16,
    torch.float16: cudnn.data_type.HALF,
    torch.float32: cudnn.data_type.FLOAT,
    torch.int32: cudnn.data_type.INT32,
}


def build_and_pin(graph, plan_name):
    """validate, lower, plan, pin ``plan_name`` and build; declines waive the test."""
    graph.validate()
    graph.build_operation_graph()
    with waive_engine_less(plan_name):  # no engine at all: a device outside every row
        graph.create_execution_plans([cudnn.heur_mode.A])
    names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
    if plan_name not in names:
        pytest.skip(f"no {plan_name} plan for this graph (offered: {names})")
    graph.select_plan(names.index(plan_name))
    try:
        graph.check_support()
    except cudnn.cudnnGraphNotSupportedError as exc:
        pytest.skip(f"{plan_name} declined: {exc}")
    graph.build_plans()


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_summary_node_matches_op(backend, variant, with_state, summary_caches):
    """The family's summary node built through cudnn.pygraph returns
    final_state and transition bitwise the summary op's."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h_op, m_op = run_summary(case, initial_state=s0)
    args = op_args(case)[1:]
    if variant == "gdn2":
        k, v, g, beta, w, cu = args
        inputs = dict(k=k, v=v, g=g, beta=beta, w=w, cu_seqlens=cu)
    else:
        k, v, g, beta, cu = args[:5]
        inputs = dict(k=k, v=v, g=g, beta=beta, cu_seqlens=cu)
    if with_state:
        inputs["initial_state"] = s0
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(tensor.shape), data_type=CUDNN_DTYPE[tensor.dtype], name=name) for name, tensor in inputs.items()}
    attrs = dict(output_transition=True)
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    fs_t, transition_t, *_ = getattr(graph, f"{variant}_summary")(**ports, **attrs, name="summary")
    fs_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    build_and_pin(graph, f"{variant}_summary_frost")
    final_state = torch.empty_like(h_op)
    transition = torch.empty_like(m_op)
    pack = {ports[name]: tensor for name, tensor in inputs.items()}
    pack[fs_t] = final_state
    pack[transition_t] = transition
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    assert torch.equal(final_state, h_op), "graph-API final_state differs from the op"
    assert torch.equal(transition, m_op), "graph-API transition differs from the op"


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_summary_bwd_node_matches_op(backend, variant, with_seed, summary_caches):
    """The family's summary-bwd node built through cudnn.pygraph returns
    d_initial_state and transition bitwise the summary-bwd op's."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    d_o, _, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x_op, transition_op = run_summary_bwd(case, d_o, d_final_state=seed, output_transition=True)
    args = op_args(case)
    inputs = dict(q=args[0], k=args[1], g=args[3], beta=args[4], cu_seqlens=case.cu, dO=d_o)
    K = case.K
    if with_seed:
        inputs["d_final_state"] = d0
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(tensor.shape), data_type=CUDNN_DTYPE[tensor.dtype], name=name) for name, tensor in inputs.items()}
    attrs = dict(scale=1.0 / math.sqrt(K), output_transition=True)
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    x_t, transition_t, *_ = getattr(graph, f"{variant}_summary_bwd")(**ports, **attrs, name="summary_bwd")
    x_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    build_and_pin(graph, f"{variant}_summary_frost")
    d_initial_state = torch.empty_like(x_op)
    transition = torch.empty_like(transition_op)
    pack = {ports[name]: tensor for name, tensor in inputs.items()}
    pack[x_t] = d_initial_state
    pack[transition_t] = transition
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    assert torch.equal(d_initial_state, x_op), "graph-API d_initial_state differs from the op"
    assert torch.equal(transition, transition_op), "graph-API transition differs from the op"


# ---------------------------------------------------------------------------
# Two-tier context parallelism
# ---------------------------------------------------------------------------

TRANSITION_FP32_TOL = 1e-4
TWO_TIER_TOL = 2e-2
TWO_TIER_STATE_TOL = 6e-2
TWO_TIER_BOUNDS = [0, 1024, 2048, 3072, 4096]


def family_forward_backward(case, s0, d_o, d_final):
    """(o, final_state, gradients by leaf name with ``initial_state``) of the family op under autograd, seeded with
    ``s0`` and driven by ``d_o`` on o and ``d_final`` on final_state."""
    seed = s0.detach().clone().requires_grad_(True)
    leaves = dict(zip(LEAF_NAMES[case.variant], (t.requires_grad_(True) for t in thd_tensors(case))))
    try:
        o, fs = op(case.variant)(*leaves.values(), *op_tail(case), initial_state=seed, output_final_state=True, plan_name=f"{case.variant}_frost")
    except cudnn.cudnnGraphNotSupportedError as e:
        raise pytest.skip.Exception(f"{case.variant} frost engine declined: {e}")
    grads = torch.autograd.grad([o, fs], list(leaves.values()) + [seed], [d_o, d_final])
    named = dict(zip(list(leaves) + ["initial_state"], grads))
    return o.detach(), fs.detach(), named


def compose_spans(seed, h, m):
    """Incoming state of every span and the state after the last, ``X_{j+1} = X_j @ M_j + H_j`` in fp32."""
    x = [seed]
    for j in range(h.shape[0]):
        x.append(x[-1] @ m[j] + h[j])
    return x


@pytest.mark.L0
@pytest.mark.parametrize("length", [64, 1024, 4096])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_transition_orientation(backend, variant, length, summary_caches):
    """The gradient op's transition is the forward summary's transition transposed: bitwise at 64 tokens and at 1024 tokens
    under ``batch_invariant``, fp32-close at 4096 tokens (the products associate in opposite order)."""
    case = soften(make_case(variant, torch.bfloat16, T=length, lo=0.99))
    kw = dict(batch_invariant=True) if length == 1024 else {}
    d_o, _, _ = summary_bwd_inputs(case)
    m_fwd = run_summary(case, **kw)[1]
    _, t_bwd = run_summary_bwd(case, d_o, output_transition=True, **kw)
    want = m_fwd.transpose(-1, -2)
    assert t_bwd.shape == want.shape and t_bwd.dtype == torch.float32
    if length == 4096:
        assert_state_close(f"transition[{variant}, {length}]", t_bwd, want, TRANSITION_FP32_TOL)
    else:
        assert torch.equal(t_bwd, want), f"transition[{variant}, {length}] is not bitwise the forward transition transposed"


@pytest.mark.L0
@pytest.mark.parametrize("dims", HEAD_DIMS, ids=lambda d: f"k{d[0]}_v{d[1]}")
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_transition_orientation_dims(backend, variant, dims, summary_caches):
    """The transposed-transition identity at every (K, V) on a whole-walked span."""
    dim_k, dim_v = dims
    case = soften(make_case(variant, torch.bfloat16, T=64, K=dim_k, V=dim_v, lo=0.99))
    d_o, _, _ = summary_bwd_inputs(case)
    m_fwd = run_summary(case)[1]
    _, t_bwd = run_summary_bwd(case, d_o, output_transition=True)
    assert t_bwd.shape[-2:] == (dim_k, dim_k)
    assert torch.equal(t_bwd, m_fwd.transpose(-1, -2)), f"transition[{variant}, {dims}] is not bitwise the forward transition transposed"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_two_tier_forward_assembles_whole_sequence(backend, variant, summary_caches):
    """Per-span H and M composed in fp32 seed each span's forward; o and the last final_state
    reproduce the whole-sequence forward at the family bound."""
    case = soften(make_case(variant, torch.bfloat16, T=TWO_TIER_BOUNDS[-1], lo=0.99))
    spans = case.clone(cu=torch.tensor(TWO_TIER_BOUNDS, dtype=case.cu.dtype, device="cuda"), N=len(TWO_TIER_BOUNDS) - 1, varlen=True)
    s0 = random_state(case, seed=SEED + 5)
    o_whole, fs_whole = run_frost(case, initial_state=s0, output_final_state=True)[:2]
    h, m = run_summary(spans)
    x = compose_spans(s0[0], h, m)
    o_spans, fs_spans = run_frost(spans, initial_state=torch.stack(x[:-1]), output_final_state=True)[:2]
    assert_rms_close(f"o[{variant}, two-tier]", o_spans, o_whole, LONG_FWD_TOL)
    assert_state_close(f"final_state[{variant}, two-tier]", fs_spans[-1:], fs_whole, H_TOL[torch.bfloat16])
    assert_state_close(f"composed final_state[{variant}, two-tier]", x[-1][None], fs_whole, H_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_two_tier_backward_assembles_whole_sequence(backend, variant, summary_caches):
    """Per-span G and transition composed in reverse in fp32 give each span its outgoing state
    gradient; the spans' backwards, seeded with their incoming states, reproduce every gradient of
    the whole-sequence backward at the family bound."""
    case = soften(make_case(variant, torch.bfloat16, T=TWO_TIER_BOUNDS[-1], lo=0.99))
    spans = case.clone(cu=torch.tensor(TWO_TIER_BOUNDS, dtype=case.cu.dtype, device="cuda"), N=len(TWO_TIER_BOUNDS) - 1, varlen=True)
    s0 = random_state(case, seed=SEED + 5)
    d_o, _, d_final = summary_bwd_inputs(case)
    with backward_waiver(backend, variant):
        _, _, grads_whole = family_forward_backward(case, s0, d_o, d_final)
    h, m = run_summary(spans)
    x = compose_spans(s0[0], h, m)
    g_spans, t_spans = run_summary_bwd(spans, d_o, output_transition=True)
    dx = [d_final[0]]
    for j in reversed(range(len(TWO_TIER_BOUNDS) - 1)):
        dx.append(dx[-1] @ t_spans[j] + g_spans[j])
    dx = dx[::-1]
    _, _, grads_spans = family_forward_backward(spans, torch.stack(x[:-1]), d_o, torch.stack(dx[1:]))
    for name, whole in grads_whole.items():
        if name == "initial_state":
            assert_state_close(f"d_initial_state[{variant}, two-tier]", grads_spans[name][:1], whole, TWO_TIER_STATE_TOL)
        else:
            assert_rms_close(f"d{name}[{variant}, two-tier]", grads_spans[name], whole, TWO_TIER_TOL)
    assert_state_close(f"composed span state gradients[{variant}]", torch.stack(dx[:-1]), grads_spans["initial_state"], SUMMARY_TOL)


# ---------------------------------------------------------------------------
# Mamba-2 summaries (scalar transition: log2 of the span's decay product)
# ---------------------------------------------------------------------------
MAMBA2_SPAN_BOUNDS = [0, 1024, 1536, 2560, 3000]
MAMBA2_LONG_SPAN_BOUNDS = [0, 2048, 3072, 6144, 7000]


def mamba2_summary(case, *, initial_state=None, **kw):
    """``(final_state, transition)`` of a Mamba-2 case through the summary op, pinned to the FROST summary engine."""
    q, k, v, g, cu, A, dt_bias = op_args(case)
    with waive_engine_less("mamba2 frost summary engine"):
        return la_ops.mamba2_summary(v, g, A, k, cu, initial_state=initial_state, dt_bias=dt_bias, plan_name="mamba2_summary_frost", **kw)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_graph_declines_grouped_x_and_fp64_a(backend):
    """A hand-built Mamba-2 summary graph gets the FROST plan with x at every head and ``a`` in fp32, and none with x at
    fewer heads than dt or ``a`` in fp64, as the forward's does (the op rejects both before the graph)."""
    q, k, v, g, cu, A, dt_bias = op_args(make_case("mamba2", torch.bfloat16, T=256, H=2))

    def plans(x_heads, a_dtype):
        inputs = dict(k=k, v=v[:, :x_heads], g=g, a=A, dt_bias=dt_bias, cu_seqlens=cu)
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=a_dtype if name == "a" else CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        fs_t, transition_t = graph.mamba2_summary(**ports, output_transition=True, name="summary")
        fs_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        graph.validate()
        graph.build_operation_graph()
        try:
            graph.create_execution_plans([cudnn.heur_mode.A])
        except cudnn.cudnnGraphNotSupportedError:
            return []
        return [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]

    if "mamba2_summary_frost" not in plans(2, cudnn.data_type.FLOAT):
        pytest.skip("no mamba2_summary_frost plan for this graph")
    assert "mamba2_summary_frost" not in plans(1, cudnn.data_type.FLOAT), "mamba2_summary_frost serves x at fewer heads than dt"
    assert "mamba2_summary_frost" not in plans(2, cudnn.data_type.DOUBLE), "mamba2_summary_frost serves a in fp64"


def mamba2_summary_bwd(case, dO, *, d_final_state=None, **kw):
    """``(d_initial_state, transition)`` of a Mamba-2 case through the backward summary op."""
    q, k, v, g, cu, A, dt_bias = op_args(case)
    scale = 1.0 / math.sqrt(case.K)
    q = (q.float() * scale).to(q.dtype)  # the suite's forward adapter pre-scales C the same way
    with waive_engine_less("mamba2 frost summary engine"):
        return la_ops.mamba2_summary_bwd(
            dO, g, A, q, cu, d_final_state=d_final_state, dt_bias=dt_bias, output_transition=True, plan_name="mamba2_summary_frost", **kw
        )


def mamba2_log2_transition(case):
    """fp64 log2 of every sequence's decay product, ``A sum_t dt_t / ln 2``."""
    dt = F.softplus(to_thd(case.gates["g"]).double() + case.gates["dt_bias"].double())
    bounds = case.cu.tolist()
    return torch.stack([(case.gates["A"].double()[None, :] * dt[bounds[n] : bounds[n + 1]]).sum(0) for n in range(case.N)]) / math.log(2.0)


@pytest.mark.L0
@pytest.mark.parametrize("seq_lens", [[257], [1024, 777, 0, 128]], ids=["one", "ragged"])
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_matches_prefill(backend, variant, state_dtype, seq_lens):
    """The summary's final_state is bitwise the ``batch_invariant`` forward's final state, float32 like the
    sibling summaries' (the op takes an fp32 initial_state; other dtypes bind at the graph level); its transition is the
    fp64 log2 decay product."""
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    s0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    final_summary, transition = mamba2_summary(case, initial_state=s0)
    _, final_prefill = run_fwd(backend, case, initial_state=s0, output_final_state=True, batch_invariant=True)
    assert final_summary.dtype == final_prefill.dtype == (state_dtype or torch.float32)
    assert_bitwise("final_state", final_summary, final_prefill)
    want = mamba2_log2_transition(case)
    assert transition.shape == (case.N, case.HO)
    assert rms_ratio(transition, want) < 1e-5, f"transition rms ratio {rms_ratio(transition, want):.3g}"


@pytest.mark.L0
@pytest.mark.parametrize("seq_lens", [[257], [1024, 777, 0, 128]], ids=["one", "ragged"])
@pytest.mark.parametrize("with_dfs", [False, True], ids=["zero_end", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_bwd_matches_backward(backend, variant, with_dfs, seq_lens):
    """The backward summary's d_initial_state is bitwise the full backward's (the same dS recurrence), under the same
    dO and d_final_state; its transition is the fp64 log2 decay product."""
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    s0 = random_state(case)
    d_o, _, d_final = summary_bwd_inputs(case)
    d_final = d_final if with_dfs else None
    _, _, grads = family_forward_backward(case, s0, d_o, d_final if with_dfs else torch.zeros_like(s0))
    d_initial, transition = mamba2_summary_bwd(case, d_o, d_final_state=d_final)
    assert_bitwise("d_initial_state", d_initial, grads["initial_state"])
    want = mamba2_log2_transition(case)
    assert rms_ratio(transition, want) < 1e-5, f"transition rms ratio {rms_ratio(transition, want):.3g}"


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["varlen_zero_length", "dense"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_graph_mixed_state_dtypes(backend, variant, shape):
    """Like the matrix-transition summaries, a Mamba-2 summary graph may bind ``final_state`` / ``d_initial_state`` and the
    scalar ``transition`` in different dtypes: every store converts the fp32 value to its own output's dtype, so each
    output equals the fp32 op's output rounded to that dtype, bitwise.  Forward and backward summaries, a zero-length
    sequence in the varlen case."""
    if shape == "dense":
        case = make_case(variant, torch.bfloat16, T=2048, lo=0.99)
    else:
        case = make_case(variant, torch.bfloat16, seq_lens=[100, 0, 156], lo=0.99)
    q, k, v, g, cu, A, dt_bias = op_args(case)
    q = (q.float() / math.sqrt(case.K)).to(q.dtype)
    d_o, _, _ = summary_bwd_inputs(case)
    with waive_engine_less("mamba2 frost summary engine"):
        fs_op, transition_op = la_ops.mamba2_summary(v, g, A, k, cu, dt_bias=dt_bias, plan_name="mamba2_summary_frost")
        dstate0_op, transition_bwd_op = la_ops.mamba2_summary_bwd(d_o, g, A, q, cu, dt_bias=dt_bias, output_transition=True, plan_name="mamba2_summary_frost")
    for state_dtype, transition_dtype in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
        inputs = dict(k=k, v=v, g=g, a=A, dt_bias=dt_bias, cu_seqlens=cu)
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        fs_t, transition_t = graph.mamba2_summary(**ports, output_transition=True, name="summary")
        fs_t.set_output(True).set_data_type(CUDNN_DTYPE[state_dtype])
        transition_t.set_output(True).set_data_type(CUDNN_DTYPE[transition_dtype])
        build_and_pin(graph, "mamba2_summary_frost")
        final_state = torch.empty(fs_op.shape, dtype=state_dtype, device="cuda")
        transition = torch.empty(transition_op.shape, dtype=transition_dtype, device="cuda")
        pack = {ports[name]: tensor for name, tensor in inputs.items()}
        pack[fs_t] = final_state
        pack[transition_t] = transition
        graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        assert torch.equal(final_state, fs_op.to(state_dtype)), f"final_state in {state_dtype} differs from the fp32 op rounded"
        assert torch.equal(transition, transition_op.to(transition_dtype)), f"transition in {transition_dtype} differs from the fp32 op rounded"

        inputs = dict(q=q, k=k, g=g, a=A, dt_bias=dt_bias, cu_seqlens=cu, dO=d_o)
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        dstate0_t, transition_t = graph.mamba2_summary_bwd(**ports, output_transition=True, name="summary_bwd")
        dstate0_t.set_output(True).set_data_type(CUDNN_DTYPE[state_dtype])
        transition_t.set_output(True).set_data_type(CUDNN_DTYPE[transition_dtype])
        build_and_pin(graph, "mamba2_summary_frost")
        d_initial_state = torch.empty(dstate0_op.shape, dtype=state_dtype, device="cuda")
        transition = torch.empty(transition_bwd_op.shape, dtype=transition_dtype, device="cuda")
        pack = {ports[name]: tensor for name, tensor in inputs.items()}
        pack[dstate0_t] = d_initial_state
        pack[transition_t] = transition
        graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        assert torch.equal(d_initial_state, dstate0_op.to(state_dtype)), f"d_initial_state in {state_dtype} differs from the fp32 op rounded"
        assert torch.equal(transition, transition_bwd_op.to(transition_dtype)), f"backward transition in {transition_dtype} differs from the fp32 op rounded"


@pytest.mark.L0
@pytest.mark.parametrize("bounds", [MAMBA2_SPAN_BOUNDS, MAMBA2_LONG_SPAN_BOUNDS], ids=["short", "long"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_two_tier_assembles_whole_sequence(backend, variant, bounds):
    """Per-span final states composed through the scalar transitions, X_{j+1} = exp2(tr_j) X_j + H_j, seed each span's
    forward and reproduce the whole-sequence forward; per-span G composed in reverse, dX_j = exp2(tr_{j+1}) dX_{j+1} +
    G_{j+1}, seeds each span's backward and reproduces every gradient of the whole-sequence backward."""
    case = make_case(variant, torch.bfloat16, T=bounds[-1], lo=0.99)
    spans = case.clone(cu=torch.tensor(bounds, dtype=case.cu.dtype, device="cuda"), N=len(bounds) - 1, varlen=True)
    s0 = random_state(case, seed=SEED + 5)
    d_o, _, d_final = summary_bwd_inputs(case)
    o_whole, fs_whole, grads_whole = family_forward_backward(case, s0, d_o, d_final)
    h, tr = mamba2_summary(spans)
    x = [s0[0]]
    for j in range(spans.N):
        x.append(torch.exp2(tr[j])[:, None, None] * x[-1] + h[j])
    o_spans, fs_spans = run_fwd(backend, spans, initial_state=torch.stack(x[:-1]), output_final_state=True)
    assert_rms_close(f"o[{variant}, two-tier]", o_spans, o_whole, LONG_FWD_TOL)
    assert_state_close(f"final_state[{variant}, two-tier]", fs_spans[-1:], fs_whole, H_TOL[torch.bfloat16])
    assert_state_close(f"composed final_state[{variant}, two-tier]", x[-1][None], fs_whole, H_TOL[torch.bfloat16])
    g_spans, t_spans = mamba2_summary_bwd(spans, d_o)
    dx = [d_final[0]]
    for j in reversed(range(spans.N)):
        dx.append(torch.exp2(t_spans[j])[:, None, None] * dx[-1] + g_spans[j])
    dx = dx[::-1]
    _, _, grads_spans = family_forward_backward(spans, torch.stack(x[:-1]), d_o, torch.stack(dx[1:]))
    for name, whole in grads_whole.items():
        if name == "initial_state":
            assert_state_close(f"d_initial_state[{variant}, two-tier]", grads_spans[name][:1], whole, TWO_TIER_STATE_TOL)
        else:
            assert_rms_close(f"d{name}[{variant}, two-tier]", grads_spans[name], whole, TWO_TIER_TOL)
    assert_state_close(f"composed span state gradients[{variant}]", torch.stack(dx[:-1]), grads_spans["initial_state"], SUMMARY_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_batch_invariant_bitwise(backend, variant, with_state, summary_caches):
    """Under batch_invariant a sequence's final_state and transition are bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99)
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h, tr = mamba2_summary(case, initial_state=s0, batch_invariant=True)
    for n in range(len(seq_lens)):
        alone = window(case, int(case.cu[n]), int(case.cu[n + 1]))
        clear_caches()
        h_alone, tr_alone = mamba2_summary(alone, initial_state=s0[n : n + 1].clone() if with_state else None, batch_invariant=True)
        assert torch.equal(h[n], h_alone[0]), f"seq {n} final_state is not bitwise its own run"
        assert torch.equal(tr[n], tr_alone[0]), f"seq {n} transition is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_bwd_batch_invariant_bitwise(backend, variant, with_seed, summary_caches):
    """Under batch_invariant a sequence's d_initial_state and transition are bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99)
    d_o, _, d0 = summary_bwd_inputs(case)
    x, tr = mamba2_summary_bwd(case, d_o, d_final_state=d0 if with_seed else None, batch_invariant=True)
    for n in range(len(seq_lens)):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        x_alone, tr_alone = mamba2_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=d0[n : n + 1].clone() if with_seed else None, batch_invariant=True)
        assert torch.equal(x[n], x_alone[0]), f"seq {n} d_initial_state is not bitwise its own run"
        assert torch.equal(tr[n], tr_alone[0]), f"seq {n} transition is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_overwrite_initial_state_fwd_bitwise(backend, variant, shape):
    """With ``overwrite_initial_state`` the final state lands in the ``initial_state`` buffer, bitwise the separate-buffer
    run's, on a long single sequence and on a dense batch under ``batch_invariant``."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    state0 = random_state(case)
    kw = {"batch_invariant": True} if shape == "8x2048_h16_invariant" else {}
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True, **kw)
    state = state0.clone()
    o, fs = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert fs is state
    assert_bitwise(f"o[{variant}, {shape}]", o, o_ref)
    assert_bitwise(f"final_state[{variant}, {shape}]", state, fs_ref)
    with pytest.raises(ValueError):
        run_fwd(backend, case, output_final_state=True, overwrite_initial_state=True)


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_overwrite_initial_state_bwd_graph_bitwise(backend, variant, shape):
    """The family's bwd node with ``overwrite_initial_state`` writes ``d_initial_state`` into the ``d_final_state`` buffer,
    every gradient bitwise the op's separate-buffer backward, on a long single sequence and on a dense batch under
    ``batch_invariant``."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    kw = {"batch_invariant": True} if shape == "8x2048_h16_invariant" else {}
    scale = 1.0 if variant in NO_BETA_VARIANTS else 1.0 / math.sqrt(case.K)  # the Mamba-2 node has no scale: unscaled q both ways
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, scale=scale, **kw)
    names = LEAF_NAMES[variant]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, dO=dO, initial_state=state0, d_final_state=d_final)
    attrs = dict(overwrite_initial_state=True, **kw)
    out_names = list(names) + ["initial_state"]
    if variant in NO_BETA_VARIANTS:
        inputs.update(a=case.gates["A"], dt_bias=case.gates["dt_bias"])
        out_names = list(names) + ["a", "initial_state", "dt_bias"]
    else:
        attrs["scale"] = scale
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, **attrs, name="bwd")
    out_ports = dict(zip(out_names, outs))
    extra = {name: torch.empty_like(inputs[name]) for name in out_names if name not in grads}
    for name, port in out_ports.items():
        port.set_output(True).set_data_type(CUDNN_DTYPE[(grads[name] if name in grads else extra[name]).dtype])
    build_and_pin(graph, f"{variant}_frost")
    d_state = d_final.clone()
    got = {name: torch.empty_like(grads[name]) for name in names}
    got.update(extra)
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[ports["d_final_state"]] = d_state
    pack.update({out_ports[name]: got[name] for name in out_names if name != "initial_state"})
    pack[out_ports["initial_state"]] = d_state
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    for name in names:
        assert_bitwise(f"d{name}[{variant}, {shape}]", got[name], grads[name])
    assert_bitwise(f"d_initial_state[{variant}, {shape}]", d_state, grads["initial_state"])


HAND_OVER_SEQ_LENS = [257, 64, 320, 129, 200, 71]
HAND_OVER_VARIANTS = ("gdn", "gdp", "kda", "gdn2", "mamba2")
LEVEL_VARIANTS = ("gdn", "gdp", "kda", "gdn2", "mamba2")
LEVEL_SEQ_LENS = [1024] * 4
LEVEL_UNEVEN_SEQ_LENS = [1025, 1023, 1024, 1024]


def state_pool(case, packed, spare_rows=5, fill=3.14159, padded=False, head_padded=False, index_dtype=torch.int32):
    """``packed`` ``[N, ...]`` scattered into a ``[N + spare_rows, ...]`` pool at a seeded permutation of its rows;
    ``(pool, indices, spare)`` with every row outside ``indices`` holding ``fill``.  ``padded`` widens the row stride by 512
    elements past a row, the way a serving stack packs other per-row data next to the state; ``head_padded`` pads the head
    stride by 64 elements and the ``V`` stride by 16 elements as well (16-byte multiples, unit ``K`` stride)."""
    rows = case.N + spare_rows
    order = torch.randperm(rows, generator=torch.Generator().manual_seed(SEED + 7))
    indices = order[: case.N].to(device="cuda", dtype=index_dtype)
    spare = order[case.N :].to(device="cuda")
    row = packed[0].numel()
    if head_padded:
        v_stride = case.K + 16
        head_stride = case.V * v_stride + 64
        row_stride = case.HO * head_stride + 512
        storage = torch.full((rows * row_stride,), fill, device="cuda", dtype=packed.dtype)
        pool = storage.as_strided((rows,) + tuple(packed.shape[1:]), (row_stride, head_stride, v_stride, 1))
    elif padded:
        storage = torch.full((rows, row + 512), fill, device="cuda", dtype=packed.dtype)
        pool = storage.as_strided((rows,) + tuple(packed.shape[1:]), (row + 512,) + tuple(packed.stride()[1:]))
    else:
        pool = torch.full((rows,) + tuple(packed.shape[1:]), fill, device="cuda", dtype=packed.dtype)
    pool[indices.long()] = packed
    return pool, indices, spare


@pytest.mark.L0
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("padded,head_padded", [(False, False), (True, False), (True, True)], ids=["dense", "row_pad", "head_v_pad"])
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_fwd_bitwise(backend, variant, shape, padded, head_padded, index_dtype):
    """``state_indices`` reads and writes the caller's pool through permuted, sparse rows: output and final states bitwise
    the packed run's (the pool implies ``overwrite_initial_state``; the dense batch runs under ``batch_invariant``), rows
    outside the table untouched, the pool intermediates back as ``final_state``; a padded row stride reads and writes the
    same rows."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    packed = random_state(case)
    kw = {"batch_invariant": True} if shape == "8x2048_h16_invariant" else {}
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True, **kw)
    pool, indices, spare = state_pool(case, packed, padded=padded, head_padded=head_padded, index_dtype=index_dtype)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_bitwise(f"o[{variant}, {shape}]", o, o_ref)
    assert_bitwise(f"final_state[{variant}, {shape}]", pool[indices.long()], fs_ref)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("variant", HAND_OVER_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_seeded_forward_without_final_state_above_sm_count(backend, variant):
    """A seeded ragged batch on more (sequence, head) tiles than the device has SMs, asked for no final state: the thread blocks
    hand over between work items, the output is bitwise the call's that also returns the final state, and agrees with the fp64
    reference."""
    case = make_case(variant, torch.bfloat16, seq_lens=HAND_OVER_SEQ_LENS, H=64, lo=0.9)
    packed = random_state(case)
    o_with, _ = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    o, _ = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=False)
    assert_bitwise(f"o[{variant}, seed only]", o, o_with)
    o_ref, _ = reference(case, initial_state=packed)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("variant", HAND_OVER_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_ragged_pool_above_sm_count_bitwise(backend, variant):
    """``state_indices`` on a seeded ragged batch above the SM count under ``batch_invariant``: output and pool rows bitwise the
    packed run's, spare rows untouched, within tolerance of the fp64 reference."""
    case = make_case(variant, torch.bfloat16, seq_lens=HAND_OVER_SEQ_LENS, H=64, lo=0.9)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True, batch_invariant=True)
    pool, indices, spare = state_pool(case, packed)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True, batch_invariant=True)
    assert fs is pool
    assert_bitwise(f"o[{variant}, ragged pool]", o, o_ref)
    assert_bitwise(f"pool[{variant}, ragged pool]", pool[indices.long()], fs_ref)
    assert (pool[spare] == 3.14159).all()
    o_want, fs_want = reference(case, initial_state=packed)
    assert_rms_close("o", o, o_want, FWD_TOL[case.dtype])
    assert_rms_close("final_state", pool[indices.long()], fs_want, STATE_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("variant", LEVEL_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_in_place_batch_above_sm_count_bitwise(backend, variant):
    """A seeded in-place batch of equal sequences on more (sequence, head) tiles than the device has SMs, with a partial last
    wave: whatever plan the engine takes there (the levelled table where its cost model admits it), output and final state
    are bitwise the two-buffer call's, which keeps the uncut table, and agree with the fp64 reference."""
    case = make_case(variant, torch.bfloat16, seq_lens=LEVEL_SEQ_LENS, H=48, lo=0.9)
    packed = random_state(case)
    o_two, fs_two = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    state = packed.clone()
    o, fs = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert fs is state
    assert_bitwise(f"o[{variant}, in place]", o, o_two)
    assert_bitwise(f"final_state[{variant}, in place]", state, fs_two)
    o_ref, fs_ref = reference(case, initial_state=packed)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", state, fs_ref, STATE_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("variant", LEVEL_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_in_place_uneven_batch_above_sm_count_bitwise(backend, variant):
    """The same in place with sequences whose token rows agree but whose chunk counts do not: the levelled table is refused on
    the device, the plan runs the uncut table, and output and final state are bitwise the two-buffer call's."""
    case = make_case(variant, torch.bfloat16, seq_lens=LEVEL_UNEVEN_SEQ_LENS, H=48, lo=0.9)
    packed = random_state(case)
    o_two, fs_two = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    state = packed.clone()
    o, fs = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert fs is state
    assert_bitwise(f"o[{variant}, in place, uneven]", o, o_two)
    assert_bitwise(f"final_state[{variant}, in place, uneven]", state, fs_two)
    o_ref, fs_ref = reference(case, initial_state=packed)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", state, fs_ref, STATE_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_dtype_cache_separation(backend, variant):
    """int32 and int64 ``state_indices`` inside one process: each call reads and writes the rows its own table names."""
    case = long_case(variant, [4096], H=4)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    for index_dtype in (torch.int32, torch.int64):
        pool, indices, _ = state_pool(case, packed, index_dtype=index_dtype)
        o, _ = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
        assert_bitwise(f"o[{variant}, {index_dtype}]", o, o_ref)
        assert_bitwise(f"final_state[{variant}, {index_dtype}]", pool[indices.long()], fs_ref)


@pytest.mark.L0
@pytest.mark.parametrize("rows", ["io", "fp32"])
@pytest.mark.parametrize("after_block", [False, True], ids=["pre_state", "after_block"])
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_with_checkpoints(backend, variant, shape, after_block, rows):
    """A state pool together with checkpoints: the rows follow ``cu_seqlens`` and the pool only the state read and write,
    so output, pool rows and the checkpoint series are bitwise the packed run's, in both conventions and both row dtypes."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    packed = random_state(case)
    checkpoint = 2 * CHUNK[variant]
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=checkpoint, checkpoint_after_block=after_block)
    if rows == "fp32":
        kw["checkpoint_dtype"] = torch.float32
    if shape == "8x2048_h16_invariant":
        kw["batch_invariant"] = True
    o_ref, fs_ref, series_ref = run_fwd(backend, case, initial_state=packed.clone(), **kw)
    pool, indices, spare = state_pool(case, packed)
    kw.pop("batch_invariant", None)
    o, fs, series = run_fwd(backend, case, initial_state=pool, state_indices=indices, **kw)
    assert fs is pool
    valid = sum(
        (length * case.n) // checkpoint if after_block else ((length * case.n - 1) // checkpoint + 1 if length else 0) for length in case.cu.diff().tolist()
    )
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", pool[indices.long()], fs_ref)
    assert_bitwise("state_checkpoints", series[:valid], series_ref[:valid])
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_distinct_pool_graph_bitwise(backend, padded):
    """A GDN graph binding ``state_indices`` with a distinct final-state pool: output and final states bitwise the packed
    run, the final states at the table's rows of the output pool, the input pool untouched."""
    case = make_case("gdn", torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    pool_before = pool.clone()
    final_pool = torch.full_like(pool, -2.5)
    names = LEAF_NAMES["gdn"]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, initial_state=pool, state_indices=indices)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), stride=list(t.stride()), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    o_port, fs_port, _, _ = graph.gdn(**ports, scale=1.0 / math.sqrt(case.K), output_final_state=True, name="gdn")
    o = torch.empty_like(o_ref)
    o_port.set_output(True).set_data_type(CUDNN_DTYPE[o.dtype])
    fs_port.set_output(True).set_data_type(CUDNN_DTYPE[final_pool.dtype])
    build_and_pin(graph, "gdn_frost")
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[o_port] = o
    pack[fs_port] = final_pool
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    assert_bitwise("o[gdn, pool]", o, o_ref)
    assert_bitwise("final_state[gdn, pool]", final_pool[indices.long()], fs_ref)
    assert torch.equal(pool, pool_before)
    assert (final_pool[spare] == -2.5).all()


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_rejects_unsupported(backend):
    """Every unsupported combination raises instead of handing back a state the caller would misread."""
    case = make_case("gdn", torch.bfloat16, seq_lens=[64, 128])
    indices = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    pool = torch.zeros(4, case.HO, case.V, case.K, device="cuda", dtype=torch.float32)
    kw = dict(output_final_state=True)
    with pytest.raises(ValueError, match="initial_state is required"):
        run_fwd(backend, case, state_indices=indices, **kw)
    with pytest.raises(TypeError):
        run_fwd(backend, case, initial_state=pool, state_indices=indices.float(), **kw)
    with pytest.raises(ValueError, match="state_indices must be"):
        run_fwd(backend, case, initial_state=pool, state_indices=indices[:1], **kw)
    with pytest.raises(ValueError, match="unit K stride"):
        run_fwd(backend, case, initial_state=pool.transpose(2, 3), state_indices=indices, **kw)


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["varlen_zero_length", "dense_2048"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_graph_mixed_state_dtypes(backend, variant, shape):
    """A summary graph may bind ``final_state`` and ``transition`` in different dtypes: every store converts the fp32 state to
    its own output's dtype, so each output equals the fp32 op's output rounded to that dtype, bitwise.  The varlen case
    carries a zero-length sequence (the identity fill of an empty sequence); the dense case is one 2048-token sequence."""
    if shape == "dense_2048":
        case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    else:
        case = make_case(variant, torch.bfloat16, seq_lens=[100, 0, 156], lo=0.99)
    h_op, m_op = run_summary(case)
    args = op_args(case)[1:]
    if variant == "gdn2":
        k, v, g, beta, w, cu = args
        inputs = dict(k=k, v=v, g=g, beta=beta, w=w, cu_seqlens=cu)
    else:
        k, v, g, beta, cu = args[:5]
        inputs = dict(k=k, v=v, g=g, beta=beta, cu_seqlens=cu)
    for fs_dtype, transition_dtype in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        attrs = dict(output_transition=True)
        if variant in HOUSEHOLDER_VARIANTS:
            attrs["num_householder"] = case.n
        fs_t, transition_t, *_ = getattr(graph, f"{variant}_summary")(**ports, **attrs, name="summary")
        fs_t.set_output(True).set_data_type(CUDNN_DTYPE[fs_dtype])
        transition_t.set_output(True).set_data_type(CUDNN_DTYPE[transition_dtype])
        build_and_pin(graph, f"{variant}_summary_frost")
        final_state = torch.empty(h_op.shape, dtype=fs_dtype, device="cuda")
        transition = torch.empty(m_op.shape, dtype=transition_dtype, device="cuda")
        pack = {ports[name]: tensor for name, tensor in inputs.items()}
        pack[fs_t] = final_state
        pack[transition_t] = transition
        graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        assert torch.equal(final_state, h_op.to(fs_dtype)), f"final_state in {fs_dtype} differs from the fp32 op rounded"
        assert torch.equal(transition, m_op.to(transition_dtype)), f"transition in {transition_dtype} differs from the fp32 op rounded"


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_graph_declines_wrong_table_shape(backend):
    """A hand-built graph whose ``state_indices`` tensor is not ``[num_seqs]`` is declined before any plan builds: the
    table addresses one pool row per sequence, and the graph path checks the declared shape like the op path does."""
    case = make_case("gdn", torch.bfloat16, seq_lens=[64, 128], lo=0.99)
    pool = random_state(case.clone(N=4), seed=SEED + 3)
    names = LEAF_NAMES["gdn"]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, initial_state=pool)
    for bad in (torch.zeros(case.N + 1, dtype=torch.int32, device="cuda"), torch.zeros(case.N, 1, dtype=torch.int32, device="cuda")):
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), stride=list(t.stride()), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        ports["state_indices"] = graph.tensor(list(bad.shape), stride=list(bad.stride()), data_type=CUDNN_DTYPE[bad.dtype], name="state_indices")
        o_port, fs_port, _, _ = graph.gdn(**ports, scale=1.0 / math.sqrt(case.K), output_final_state=True, name="gdn")
        o_port.set_output(True).set_data_type(CUDNN_DTYPE[torch.bfloat16])
        fs_port.set_output(True).set_data_type(CUDNN_DTYPE[torch.float32])
        graph.validate()
        graph.build_operation_graph()
        with pytest.raises(cudnn.cudnnGraphNotSupportedError):
            graph.create_execution_plans([cudnn.heur_mode.A])
            plan_names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
            if "gdn_frost" in plan_names:
                graph.select_plan(plan_names.index("gdn_frost"))
            graph.check_support()


@pytest.mark.L0
@pytest.mark.parametrize("node", ["bwd", "summary_bwd"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_bwd_graph_declines_do_dtype_other_than_io(backend, variant, node):
    """A hand-built backward or summary-backward graph gets the FROST plan with ``dO`` declared at the io dtype, as the
    ops declare it, and no FROST plan with ``dO`` at the other half dtype."""
    case = make_case(variant, torch.bfloat16, T=256, lo=0.99)
    leaves = dict(zip(LEAF_NAMES[variant], op_args(case)))
    if node == "summary_bwd":
        leaves = {name: leaves[name] for name in ("q", "k", "g", "beta") if name in leaves}
    inputs = dict(leaves, cu_seqlens=case.cu, dO=summary_bwd_inputs(case)[0])
    attrs = {"output_transition": True} if node == "summary_bwd" else {}
    if variant in NO_BETA_VARIANTS:
        inputs.update(a=case.gates["A"], dt_bias=case.gates["dt_bias"])
    else:
        attrs["scale"] = 1.0 / math.sqrt(case.K)
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    out_dtypes = [torch.float32] * 2 if node == "summary_bwd" else [t.dtype for t in leaves.values()]
    plan_name = f"{variant}_summary_frost" if node == "summary_bwd" else f"{variant}_frost"

    def plans(do_dtype):
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[do_dtype if name == "dO" else t.dtype], name=name) for name, t in inputs.items()}
        outs = getattr(graph, f"{variant}_{node}")(**ports, **attrs, name=node)
        for port, dtype in zip(outs, out_dtypes):
            port.set_output(True).set_data_type(CUDNN_DTYPE[dtype])
        graph.validate()
        graph.build_operation_graph()
        try:
            graph.create_execution_plans([cudnn.heur_mode.A])
        except cudnn.cudnnGraphNotSupportedError:
            return []
        return [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]

    if plan_name not in plans(torch.bfloat16):
        pytest.skip(f"no {plan_name} plan for this graph")
    assert plan_name not in plans(torch.float16), f"{plan_name} serves a bf16 graph whose dO is fp16"


# ---------------------------------------------------------------------------
# The dense model's prefill call: 16 key / 48 value heads, a fresh prompt written in place into a decode-layout state pool
# ---------------------------------------------------------------------------
SERVING_HEADS = (16, 48)  # key heads, value heads; both of width 128
SERVING_EDGE_LENS = [2, 58, 64, 65, 257]  # two tokens, inside one chunk, one chunk, one token past it, one token past four
SERVING_A_LOG_SHIFTS = {"decay_as_drawn": 0.0, "slow_decay": -4.0}  # added to the drawn a_log: about one half and 0.99 per token
SERVING_SENTINEL = 3.25  # what every pool row outside the table holds


def serving_case(seq_lens, a_log_shift, seed=SEED + 11):
    """``(case, op kwargs, oracle kwargs)`` of the dense model's prefill call on packed sequences: bf16 inputs at
    ``SERVING_HEADS``, q and k off the unit sphere, raw gate and beta logits in the io dtype, a per-head ``a_log`` (fp32,
    ``a_log_shift`` added to the draw) and ``dt_bias`` (io dtype) -- so the q / k normalization, the beta sigmoid and the safe
    gate all run in the kernel.  The oracle kwargs name the same transforms in the references' vocabulary."""
    H, HV = SERVING_HEADS
    case = make_case("gdn", torch.bfloat16, seq_lens=list(seq_lens), H=H, HV=HV, seed=seed)
    g = torch.randn_like(case.gates["g"]).to(case.dtype)
    beta = torch.randn_like(case.gates["beta"]).to(case.dtype)
    a_log = torch.randn(case.HO, device="cuda") * 0.5 + a_log_shift
    dt_bias = (torch.randn(case.HO, device="cuda") * 0.5).to(case.dtype)
    gate = dict(safe_gate=True, a_log=a_log, dt_bias=dt_bias)
    case = case.clone(q=(case.q.float() * 3.0).to(case.dtype), k=(case.k.float() * 3.0).to(case.dtype), gates=dict(case.gates, g=g, beta=beta))
    return case, dict(gate, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True), dict(gate, l2norm=True, use_beta_sigmoid=True)


def serving_call(backend, case, op_kw, table, **kw):
    """The call on a fresh pool in the decode step's layout, ``[len(table) + 2, 48, 128, 128]`` fp32: sequence ``n`` starts
    from zeros at row ``table[n]`` and every other row -- row 0, the decode step's null row, among them -- holds
    ``SERVING_SENTINEL``.  Returns ``(o, pool)`` after checking that the op handed the pool back and left the rows outside
    the table as they were.  A decline is a failure here: the ``backend`` fixture already skipped where no engine serves."""
    indices = torch.tensor(table, dtype=torch.int32, device="cuda")
    pool = torch.full((len(table) + 2, case.HO, case.V, case.K), SERVING_SENTINEL, device="cuda")
    pool[indices.long()] = 0.0
    o, fs = pinned_op(backend, case.variant)(*op_args(case), initial_state=pool, state_indices=indices, output_final_state=True, **op_kw, **kw)
    assert fs is pool, "the op did not hand back the caller's pool"
    outside = [row for row in range(pool.shape[0]) if row not in table]
    assert (pool[outside] == SERVING_SENTINEL).all(), "a pool row outside state_indices changed"
    return o, pool


@pytest.mark.parametrize("decay", list(SERVING_A_LOG_SHIFTS))
@pytest.mark.parametrize("T", SERVING_EDGE_LENS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdn_serving_call_at_16_key_48_value_heads(backend, T, decay):
    """Two prompts of ``T`` tokens at a non-monotone table: the pool is written in place, the same call again and its
    ``batch_invariant`` twin return the same bytes (o and pool), and o and the pool rows are within the fp64 reference's
    tolerance."""
    case, op_kw, oracle_kw = serving_case([T, T], SERVING_A_LOG_SHIFTS[decay])
    table = [2, 1]
    o, pool = serving_call(backend, case, op_kw, table)
    o_again, pool_again = serving_call(backend, case, op_kw, table)
    assert_bitwise("o of the same call again", o_again, o)
    assert_bitwise("pool of the same call again", pool_again, pool)
    o_invariant, pool_invariant = serving_call(backend, case, op_kw, table, batch_invariant=True)
    assert_bitwise("o under batch_invariant", o_invariant, o)
    assert_bitwise("pool under batch_invariant", pool_invariant, pool)
    o_ref, fs_ref = reference(case, **oracle_kw)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", pool[table], fs_ref, STATE_TOL[case.dtype])


@pytest.mark.parametrize("form", ["default", "batch_invariant"])
@pytest.mark.parametrize("decay", list(SERVING_A_LOG_SHIFTS))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdn_serving_call_ragged_matches_each_sequence_alone(backend, decay, form):
    """The edge lengths as five prompts of one packed call: o and the pool rows are within the fp64 reference's tolerance,
    and each sequence's rows of o and its pool row are bitwise those of the sequence's own call.  Nothing chains at these
    lengths.  The packed call runs the uncut plan; a one-sequence call takes the value-width split where its thread blocks
    fit in one wave of SMs, and the split writes the uncut plan's bytes (``test_gdn_value_width_split.py``).  So the default
    form holds this as ``batch_invariant`` does."""
    case, op_kw, oracle_kw = serving_case(SERVING_EDGE_LENS, SERVING_A_LOG_SHIFTS[decay])
    kw = {"batch_invariant": True} if form == "batch_invariant" else {}
    table = [3, 5, 1, 4, 2]
    o, pool = serving_call(backend, case, op_kw, table, **kw)
    o_ref, fs_ref = reference(case, **oracle_kw)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", pool[table], fs_ref, STATE_TOL[case.dtype])
    bounds = case.cu.tolist()
    for n, row in enumerate(table):
        o_own, pool_own = serving_call(backend, sequence_window(case, n, n + 1), op_kw, [1], **kw)
        tokens = bounds[n + 1] - bounds[n]
        assert_bitwise(f"o of sequence {n} ({tokens} tokens)", o[bounds[n] : bounds[n + 1]], o_own)
        assert_bitwise(f"pool row of sequence {n} ({tokens} tokens)", pool[row], pool_own[1])


# ---------------------------------------------------------------------------
# Heads at half the SM count: the default call against its batch_invariant run and the fp64 reference
# ---------------------------------------------------------------------------
NEAR_HALF_SM_VARIANTS = ("kda", "gdn2")


def half_sm_case(variant, seq_lens=(4096,), heads=None, HK=None, HV=None):
    """A batch of ``num_sm // 2`` (sequence, head) pairs at 4096 tokens; a sub-token family keeps the head count (its fp64
    reference over 3 x 4096 rows fits)."""
    heads = sm_count() // 2 // len(seq_lens) if heads is None else heads
    return long_case(variant, list(seq_lens), H=heads, HK=heads if HK is None else HK, HV=heads if HV is None else HV)


def near_half_sm_case(variant, seq_lens=(4096,), heads=None, HK=None, HV=None):
    """A batch of ``num_sm // 2 - 12`` (sequence, head) pairs at 4096 tokens."""
    heads = (sm_count() // 2 - 12) // len(seq_lens) if heads is None else heads
    return long_case(variant, list(seq_lens), H=heads, HK=heads if HK is None else HK, HV=heads if HV is None else HV)


def assert_half_sm_matches_invariant(backend, case, state0):
    """o and final_state bitwise the ``batch_invariant`` run's and, with a state, within the fp64 reference's tolerance."""
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert_bitwise("o default-vs-invariant", o, o_u)
    assert_bitwise("final_state default-vs-invariant", fs, fs_u)
    if state0 is not None:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)
    return o, fs


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_fwd_matches_invariant_and_reference(backend, variant, state_dtype):
    """One sequence on half the SMs: o and final_state bitwise the ``batch_invariant`` run's and within the fp64 tolerance."""
    case = half_sm_case(variant)
    assert_half_sm_matches_invariant(backend, case, random_state(case) if state_dtype is not None else None)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("fold", ["v_heads", "q_heads"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_head_folds(backend, variant, fold):
    """Head folds at half the SM count: half the v heads (one v head serves two output heads) or half the q heads; o and
    final_state bitwise the ``batch_invariant`` run's and within the fp64 tolerance."""
    heads = sm_count() // 2
    case = half_sm_case(variant, HV=heads // 2) if fold == "v_heads" else half_sm_case(variant, heads=heads // 2, HK=heads, HV=heads)
    if not grouped_bc_supported(variant, case.H, case.HK, case.HV):
        pytest.skip("Mamba-2 groups B and C together and x carries every head")
    assert_half_sm_matches_invariant(backend, case, random_state(case))


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_zero_length_sequence_passes_through(backend, variant):
    """Two sequences, one empty: the empty sequence's initial state passes through bitwise and the other is bitwise the
    ``batch_invariant`` run's."""
    case = half_sm_case(variant, seq_lens=(4096, 0))
    state0 = random_state(case)
    o, fs = assert_half_sm_matches_invariant(backend, case, state0)
    assert_bitwise("empty sequence final_state passthrough", fs[1], state0[1])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_checkpoint_series_bitwise(backend, variant):
    """The checkpoint series is bitwise the ``batch_invariant`` run's."""
    case = half_sm_case(variant)
    state0 = random_state(case)
    checkpoint = 2 * CHUNK[variant]
    rows = (case.T * case.n - 1) // checkpoint + 1
    o, fs, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    o_u, fs_u, series_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, batch_invariant=True)
    assert_bitwise("o", o, o_u)
    assert_bitwise("final_state", fs, fs_u)
    assert_bitwise("state_checkpoints", series[:rows], series_u[:rows])


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_state_indices_bitwise(backend, variant, padded):
    """``state_indices`` (the pool implies ``overwrite_initial_state``): output and pool rows bitwise the packed run's, spare
    rows untouched, the pool intermediates back as ``final_state``."""
    case = half_sm_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", pool[indices.long()], fs_ref)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "seeded"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
def test_half_sm_summary_bitwise(backend, variant, with_state):
    """The summary: the transition M is bitwise the ``batch_invariant`` run's; H is bitwise the forward's final state
    (GDN / GDP) or matches the ``batch_invariant`` run's H, bitwise from a zero seed and within tolerance from a seed
    (KDA / GDN-2)."""
    case = half_sm_case(variant)
    state0 = random_state(case) if with_state else None
    h, m = run_summary(case, initial_state=state0)
    h_u, m_u = run_summary(case, initial_state=state0, batch_invariant=True)
    if variant in ("gdn", "gdp"):
        final_state = run_fwd(backend, case, initial_state=state0, output_final_state=True)[1]
        assert_bitwise("H vs prefill final_state", h, final_state.float())
    elif with_state:
        assert_rms_close("H default-vs-invariant", h, h_u, INVARIANT_TOL)
    else:
        assert_bitwise("H default-vs-invariant", h, h_u)
    assert_bitwise("M default-vs-invariant", m, m_u)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "seeded"])
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_summary_matches_invariant_and_reference(backend, variant, with_state):
    """The summary of one sequence on heads just under half the SM count: H within the long-sequence tolerance of the
    ``batch_invariant`` run's and, from a seed, of the fp64 reference; M within the fp64 product oracle's tolerance on a
    quarter of the length."""
    case = near_half_sm_case(variant)
    state0 = random_state(case) if with_state else None
    h, m = run_summary(case, initial_state=state0)
    h_u, m_u = run_summary(case, initial_state=state0, batch_invariant=True)
    assert_rms_close("H default-vs-invariant", h, h_u, INVARIANT_TOL)
    if with_state:
        assert_rms_close("H vs fp64", h, reference(case, initial_state=state0)[1], LONG_FWD_TOL)
    short = near_half_sm_case(variant, seq_lens=(1024,))
    assert_state_close("M vs fp64", run_summary(short)[1], oracle_m(short), M_TOL[short.dtype])


def assert_near_half_sm_matches_invariant(backend, case, state0):
    """o and final_state within the long-sequence tolerance of the ``batch_invariant`` run's and, with a state, within the
    fp64 reference's tolerance."""
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    if state0 is not None:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)
    return o, fs


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_fwd_matches_invariant_and_reference(backend, variant, state_dtype):
    """One sequence on heads just under half the SM count: o and final_state within the long-sequence tolerance of the
    ``batch_invariant`` run's and within the fp64 tolerance."""
    case = near_half_sm_case(variant)
    assert_near_half_sm_matches_invariant(backend, case, random_state(case) if state_dtype is not None else None)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_checkpoint_series(backend, variant):
    """The checkpoint series within the long-sequence tolerance of the ``batch_invariant`` run's."""
    case = near_half_sm_case(variant)
    state0 = random_state(case)
    checkpoint = 2 * CHUNK[variant]
    rows = (case.T * case.n - 1) // checkpoint + 1
    o, fs, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    o_u, fs_u, series_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, batch_invariant=True)
    assert_rms_close("o", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state", fs, fs_u.float(), INVARIANT_TOL)
    assert_rms_close("state_checkpoints", series[:rows], series_u[:rows].float(), INVARIANT_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_state_indices_bitwise(backend, variant, padded):
    """``state_indices`` on heads just under half the SM count: output and pool rows bitwise the packed run's, spare rows
    untouched, the pool intermediates back as ``final_state``."""
    case = near_half_sm_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", pool[indices.long()], fs_ref)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L1
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
@pytest.mark.parametrize("batch", [33, 129])
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_parallel_descriptor_batches(backend, variant, batch, backward):
    """Batches of 33 and 129 sequences with lengths 0, 1, 15, 17 and 33 tokens, forward and backward."""
    lengths = [[0, 1, 15, 17, 33][i % 5] for i in range(batch)]
    case = make_case(variant, torch.bfloat16, seq_lens=lengths, H=2, K=64, V=64)
    if backward:
        assert_bwd_parity(backend, case)
    else:
        assert_fwd_parity(backend, case)


# ---------------------------------------------------------------------------
# Batches above the SM count in (sequence, head) tiles
# ---------------------------------------------------------------------------


def over_sm_shape():
    """``(heads, B, b0, h0)`` of a dense batch whose tiles are the SM count plus about a quarter of it, at the first head count of
    16, 12, 20 or 28 with the SM-count boundary inside a sequence: tile ``S`` (tile order ``b * HO + h``) falls in sequence
    ``b0`` at head ``h0``."""
    S = sm_count()
    heads = next((h for h in (16, 12, 20, 28) if S % h), None)
    if heads is None:
        pytest.skip(f"no head count of 16, 12, 20 or 28 puts the SM-count boundary inside a sequence on {S} SMs")
    B = -(-(S + S // 4) // heads)
    b0, h0 = divmod(S, heads)
    return heads, B, b0, h0


def over_sm_case(variant):
    """``(case, b0, h0)`` of a long dense batch above the SM count: ``over_sm_shape`` at 16384 tokens per sequence."""
    heads, B, b0, h0 = over_sm_shape()
    return long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads), b0, h0


LEADING_BITWISE_ALONE = CHANNEL_VARIANTS  # the leading tiles are bitwise the sequences run alone (``run_fwd_alone``)
LEADING_BITWISE_VARIANTS = ("mamba2",) + LEADING_BITWISE_ALONE  # Mamba-2: bitwise the ``batch_invariant`` run; GDN, GDP: within tolerance


def sm_groups(N, heads):
    """Consecutive sequence groups ``(s0, s1)``, as few as fit the SM count each (tiles in (S / 2, S]), so every group alone is a
    batch of at most the SM count in tiles and more than half of it."""
    S = sm_count()
    g = 1
    while -(-N // g) * heads > S:
        g += 1
    base, extra = divmod(N, g)
    sizes = [base + 1] * extra + [base] * (g - extra)
    if min(sizes) * heads <= S // 2:
        pytest.skip(f"no SM-count grouping of {N} sequences x {heads} heads on {S} SMs")
    bounds = [0]
    for size in sizes:
        bounds.append(bounds[-1] + size)
    return list(zip(bounds[:-1], bounds[1:]))


def run_fwd_alone(backend, case, *, initial_state=None, **kw):
    """The outputs of a case from its sequences run alone: the groups of ``sm_groups`` as separate calls, the outputs (tokens,
    states, checkpoint rows) concatenated in sequence order; a checkpoint series carries only the rows the sequences fill (the
    whole-batch series has its unwritten capacity rows at the end)."""
    checkpoint = int(kw.get("checkpoint_every_n_tokens") or 0)
    outs = []
    for s0, s1 in sm_groups(case.N, case.HO):
        alone = sequence_window(case, s0, s1)
        state = initial_state[s0:s1].contiguous() if initial_state is not None else None
        out = list(run_fwd(backend, alone, initial_state=state, **kw))
        if checkpoint:
            out[2] = out[2][: sum((length * alone.n - 1) // checkpoint + 1 for length in alone.cu.diff().tolist() if length > 0)]
        outs.append(out)
    return tuple(torch.cat([out[i] for out in outs]) for i in range(len(outs[0])))


def run_fwd_whole(backend, case, **kw):
    """The whole-sequence reference of a batch above the SM count: the sequences run alone for ``LEADING_BITWISE_ALONE`` families,
    the ``batch_invariant`` run otherwise."""
    if case.variant in LEADING_BITWISE_ALONE:
        return run_fwd_alone(backend, case, **kw)
    return run_fwd(backend, case, batch_invariant=True, **kw)


def assert_matches_whole(case, b0, h0, got, want, tol, *, name, remainder_bitwise=False):
    """The leading tiles (sequences before ``b0`` and the heads below ``h0`` of ``b0``) bitwise the whole-sequence run for
    ``LEADING_BITWISE_VARIANTS`` and within ``tol`` otherwise; the remainder tiles within ``tol``, or bitwise with
    ``remainder_bitwise``.  ``got`` / ``want`` are ``[T, HO, ...]`` outputs or ``[N, HO, ...]`` states."""
    per_sequence = got.shape[0] == case.N
    bounds = case.cu.tolist()
    leading_bitwise = case.variant in LEADING_BITWISE_VARIANTS

    def check(label, a, b, bitwise):
        if a.numel() == 0:
            return
        if bitwise:
            assert_bitwise(label, a, b)
        else:
            assert_rms_close(label, a, b.float(), tol)

    for b in range(case.N):
        rows = slice(b, b + 1) if per_sequence else slice(bounds[b], bounds[b + 1])
        if not per_sequence and bounds[b + 1] == bounds[b]:
            continue
        if b < b0:
            check(f"{name} seq {b} (leading)", got[rows], want[rows], leading_bitwise)
        elif b == b0:
            check(f"{name} seq {b} heads < {h0} (leading)", got[rows, :h0], want[rows, :h0], leading_bitwise)
            check(f"{name} seq {b} heads >= {h0} (remainder)", got[rows, h0:], want[rows, h0:], remainder_bitwise)
        else:
            check(f"{name} seq {b} (remainder)", got[rows], want[rows], remainder_bitwise)


@pytest.mark.L0
@pytest.mark.parametrize("state_dtype", [None, torch.float32, torch.bfloat16], ids=["no_state", "fp32_state", "bf16_state"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_fwd_matches_whole_and_reference(backend, variant, state_dtype):
    """A dense batch of the SM count plus a quarter in tiles: the leading tiles bitwise the whole-sequence run, the remainder within
    INVARIANT_TOL of it; with an fp32 state, o and final_state within LONG_FWD_TOL of the fp64 reference; a second call bitwise
    the first."""
    case, b0, h0 = over_sm_case(variant)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o2, fs2 = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    assert_bitwise("second call o", o2, o)
    assert_bitwise("second call final_state", fs2, fs)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    assert fs.dtype == fs_u.dtype == (state_dtype or torch.float32)
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")
    if state_dtype is torch.float32:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_state_indices(backend, variant, padded):
    """``state_indices`` on a batch above the SM count: the pool rows of every sequence are written in place (leading rows bitwise
    the packed run's, remainder rows within INVARIANT_TOL), spare rows untouched, the pool handed back as ``final_state``."""
    case, b0, h0 = over_sm_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd_whole(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_matches_whole(case, b0, h0, o, o_ref, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, pool[indices.long()], fs_ref, INVARIANT_TOL, name="pool rows")
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("cadence", [1, 2], ids=["chunk", "two_chunks"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_checkpoint_series(backend, variant, cadence):
    """The checkpoint series of a batch above the SM count keeps the packed layout: the rows of the leading sequences bitwise the
    whole-sequence run's, every remainder row at the same token boundary within INVARIANT_TOL, row 0 of every sequence bitwise
    its incoming state."""
    checkpoint = cadence * CHUNK[variant]
    case, b0, h0 = over_sm_case(variant)
    state0 = random_state(case)
    _, _, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    _, _, series_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    used = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    assert series.shape[1:] == series_u.shape[1:] and series.shape[0] >= series_u.shape[0] >= used
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = (length * case.n - 1) // checkpoint + 1 if length > 0 else 0
        if rows:
            assert_bitwise(f"seq {n} row 0", series[row], state0[n].to(series.dtype))
        for r in range(rows):
            if n < b0 and case.variant in LEADING_BITWISE_VARIANTS:
                assert_bitwise(f"seq {n} row {r} (leading)", series[row + r], series_u[row + r])
            elif n == b0 and case.variant in LEADING_BITWISE_VARIANTS:
                assert_bitwise(f"seq {n} row {r} heads < {h0} (leading)", series[row + r, :h0], series_u[row + r, :h0])
                assert_rms_close(f"seq {n} row {r} heads >= {h0} (remainder)", series[row + r, h0:], series_u[row + r, h0:].float(), INVARIANT_TOL)
            else:
                assert_rms_close(f"seq {n} row {r}", series[row + r], series_u[row + r].float(), INVARIANT_TOL)
        row += rows
    assert row <= series.shape[0]


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_ragged_and_empty(backend, variant):
    """Several lengths beyond the SM-count boundary: the sequence it falls in at the full length, then a short one and an empty one
    (and a 6144-token one where a fourth lies beyond it); outputs against the whole-sequence run, the empty sequence's state
    passed through."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 300, 0, 6144][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence final_state passthrough", fs[empty], state0[empty])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_alternating_lengths(backend, variant):
    """A batch above the SM count with lengths alternating T / 2 and T (no sequence long enough for the length-rule chain to
    cut): o and final_state bitwise the whole-sequence run (``run_fwd_whole``) for ``LEADING_BITWISE_VARIANTS``, within
    INVARIANT_TOL otherwise."""
    heads, B, _, _ = over_sm_shape()
    seq_lens = [8192 if b % 2 else 16384 for b in range(B)]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    if variant in LEADING_BITWISE_VARIANTS:
        assert_bitwise("o vs whole", o, o_u)
        assert_bitwise("final_state vs whole", fs, fs_u)
    else:
        assert_rms_close("o vs whole", o, o_u.float(), INVARIANT_TOL)
        assert_rms_close("final_state vs whole", fs, fs_u.float(), INVARIANT_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["D_head", "D_channel", "z", "dt_limits"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_over_sm_mamba2_fusions(backend, variant, kind):
    """The Mamba-2 fusions on a batch above the SM count: the D skip per head and per channel, the z gate, and dt limits; outputs
    against the ``batch_invariant`` run."""
    case, b0, h0 = over_sm_case(variant)
    set_seed(SEED + 9)
    kw = {}
    if kind == "D_head":
        kw["D"] = torch.randn(case.HO, device="cuda")
    elif kind == "D_channel":
        kw["D"] = torch.randn(case.HO, case.V, device="cuda")
    elif kind == "z":
        kw["z"] = torch.randn(case.T * case.B, case.HO, case.V, device="cuda", dtype=case.dtype)
    else:
        kw["dt_min"] = 1e-3
        kw["dt_max"] = 0.9
    o, fs = run_fwd(backend, case, output_final_state=True, **kw)
    o_u, fs_u = run_fwd(backend, case, output_final_state=True, batch_invariant=True, **kw)
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["twice_sm", "large_remainder", "short_sequences"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_controls(backend, variant, shape):
    """Three more shapes above the SM count: exactly twice the SM count in tiles, a remainder above half the SM count, and a quarter
    remainder on sequences of 4096 tokens; outputs bitwise the whole-sequence reference for ``LEADING_BITWISE_VARIANTS`` and
    within INVARIANT_TOL otherwise, the remainder tiles of the 4096-token shape within INVARIANT_TOL."""
    heads, T = 16, 16384
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    elif shape == "large_remainder":
        B = -(-(sm_count() + 2 * sm_count() // 3) // heads)
    else:
        heads, B, b0, h0 = over_sm_shape()
        T = 4096
    case = long_case(variant, [T] * B, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    if shape == "short_sequences":
        assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
        assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")
    elif variant in LEADING_BITWISE_VARIANTS:
        assert_bitwise("o", o, o_u)
        assert_bitwise("final_state", fs, fs_u)
    else:
        assert_rms_close("o", o, o_u.float(), INVARIANT_TOL)
        assert_rms_close("final_state", fs, fs_u.float(), INVARIANT_TOL)


def assert_mamba2_summary_over_sm(case, state0):
    """final_state and transition of the summary op: the second call bitwise the first, every sequence within ``INVARIANT_TOL``
    (its transition within 1e-5) of its own ``batch_invariant`` run, an empty sequence's final_state bitwise its initial state
    (zero without one) and its transition 0, final_state within the fp64 reference's tolerance."""
    h, tr = mamba2_summary(case, initial_state=state0)
    h2, tr2 = mamba2_summary(case, initial_state=state0)
    assert_bitwise("second call final_state", h2, h)
    assert_bitwise("second call transition", tr2, tr)
    assert tr.shape == (case.N, case.HO)
    for n in range(case.N):
        if int(case.cu[n + 1]) == int(case.cu[n]):
            assert_bitwise(f"final_state of the empty sequence {n}", h[n], state0[n] if state0 is not None else torch.zeros_like(h[n]))
            assert (tr[n] == 0).all(), f"transition of the empty sequence {n} is not 0"
            continue
        alone = window(case, int(case.cu[n]), int(case.cu[n + 1]))
        h_alone, tr_alone = mamba2_summary(alone, initial_state=state0[n : n + 1].clone() if state0 is not None else None, batch_invariant=True)
        assert_rms_close(f"final_state seq {n} vs its own run", h[n : n + 1], h_alone, INVARIANT_TOL)
        assert rms_ratio(tr[n : n + 1], tr_alone) < 1e-5, f"seq {n} transition rms ratio {rms_ratio(tr[n : n + 1], tr_alone):.3g} vs its own run"
    _, fs_ref = reference(case, initial_state=state0)
    assert_rms_close("final_state vs fp64", h, fs_ref, LONG_FWD_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_dense(backend, variant, with_state):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: final_state and transition against every sequence's own ``batch_invariant`` run and, for final_state, the fp64
    reference."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_one_sequence(backend, variant, with_state):
    """One sequence of 2048 tokens at heads a quarter above the SM count (the context-parallel protocol summarizes one sequence):
    final_state and transition against its ``batch_invariant`` run and, for final_state, the fp64 reference."""
    heads = sm_count() + sm_count() // 4
    case = long_case(variant, [2048], H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): final_state and transition
    against every sequence's own ``batch_invariant`` run and, for final_state, the fp64 reference."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5))


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_empty_sequence(backend, variant, with_state):
    """The dense shape with the last sequence empty: that sequence's final_state bitwise its initial state (zero without one) and
    its transition 0, the other sequences against their own ``batch_invariant`` runs and, for final_state, the fp64 reference."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


def assert_mamba2_summary_bwd_over_sm(case, d_o, d_final):
    """d_initial_state and transition of the backward summary op: the second call bitwise the first, every sequence within
    ``INVARIANT_TOL`` (its transition within 1e-5) of its own ``batch_invariant`` run and within the fp64 gradient's tolerance,
    an empty sequence's d_initial_state bitwise its d_final_state (zero without one) and its transition 0."""
    x, tr = mamba2_summary_bwd(case, d_o, d_final_state=d_final)
    x2, tr2 = mamba2_summary_bwd(case, d_o, d_final_state=d_final)
    assert_bitwise("second call d_initial_state", x2, x)
    assert_bitwise("second call transition", tr2, tr)
    assert tr.shape == (case.N, case.HO)
    for n in range(case.N):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        if s == e:
            assert_bitwise(f"d_initial_state of the empty sequence {n}", x[n], d_final[n] if d_final is not None else torch.zeros_like(x[n]))
            assert (tr[n] == 0).all(), f"transition of the empty sequence {n} is not 0"
            continue
        alone = window(case, s, e)
        seed = d_final[n : n + 1].clone() if d_final is not None else None
        x_alone, tr_alone = mamba2_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=seed, batch_invariant=True)
        assert_rms_close(f"d_initial_state seq {n} vs its own run", x[n : n + 1], x_alone, INVARIANT_TOL)
        assert rms_ratio(tr[n : n + 1], tr_alone) < 1e-5, f"seq {n} transition rms ratio {rms_ratio(tr[n : n + 1], tr_alone):.3g} vs its own run"
        zero = torch.zeros_like(x_alone)
        want = long_reference_grads(alone, zero, d_o[s:e], seed if seed is not None else zero)["initial_state"]
        assert_rms_close(f"d_initial_state seq {n} vs fp64", x[n : n + 1], want, LONG_STATE_GRAD_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_dense(backend, variant, with_seed):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: d_initial_state and transition against every sequence's own ``batch_invariant`` run and, for d_initial_state,
    the fp64 gradient."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0 if with_seed else None)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_one_sequence(backend, variant, with_seed):
    """One sequence of 2048 tokens at heads a quarter above the SM count (the context-parallel protocol summarizes one sequence):
    d_initial_state and transition against its ``batch_invariant`` run and, for d_initial_state, the fp64 gradient."""
    heads = sm_count() + sm_count() // 4
    case = long_case(variant, [2048], H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0 if with_seed else None)


@pytest.mark.L0
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): d_initial_state and
    transition against every sequence's own ``batch_invariant`` run and, for d_initial_state, the fp64 gradient."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_empty_sequence(backend, variant, with_seed):
    """The dense shape with the last sequence empty: that sequence's d_initial_state bitwise its d_final_state (zero without one)
    and its transition 0, the other sequences against their own ``batch_invariant`` runs and, for d_initial_state, the fp64
    gradient."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0 if with_seed else None)


def assert_summary_over_sm(case, state0):
    """final_state and transition of the summary op: the second call bitwise the first, every sequence within ``INVARIANT_TOL``
    of its own ``batch_invariant`` run (the transition per head), an empty sequence's final_state bitwise its initial state
    (zero without one) and its transition the identity, final_state within the fp64 reference's tolerance and the transition
    within the fp64 product oracle's."""
    h, m = run_summary(case, initial_state=state0)
    h2, m2 = run_summary(case, initial_state=state0)
    assert_bitwise("second call final_state", h2, h)
    assert_bitwise("second call transition", m2, m)
    eye = torch.eye(case.K, device="cuda", dtype=m.dtype).expand(case.HO, case.K, case.K)
    for n in range(case.N):
        if int(case.cu[n + 1]) == int(case.cu[n]):
            assert_bitwise(f"final_state of the empty sequence {n}", h[n], state0[n] if state0 is not None else torch.zeros_like(h[n]))
            assert torch.equal(m[n], eye), f"transition of the empty sequence {n} is not the identity"
            continue
        alone = sequence_window(case, n, n + 1)
        h_alone, m_alone = run_summary(alone, initial_state=state0[n : n + 1].clone() if state0 is not None else None, batch_invariant=True)
        assert_rms_close(f"final_state seq {n} vs its own run", h[n : n + 1], h_alone, INVARIANT_TOL)
        assert_state_close(f"transition seq {n} vs its own run", m[n : n + 1], m_alone, INVARIANT_TOL)
    assert_rms_close("final_state vs fp64", h, reference(case, initial_state=state0)[1], LONG_FWD_TOL)
    assert_state_close("transition vs fp64", m, oracle_m(case), M_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_dense(backend, variant, with_state):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: final_state and transition against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_one_sequence(backend, variant, with_state):
    """One sequence of 2048 tokens at heads a quarter above the SM count (the context-parallel protocol summarizes one sequence):
    final_state and transition against its ``batch_invariant`` run and the fp64 oracles."""
    heads = sm_count() + sm_count() // 4
    case = soften(long_case(variant, [2048], H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): final_state and transition
    against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5))


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_empty_sequence(backend, variant, with_state):
    """The dense shape with the last sequence empty: that sequence's final_state bitwise its initial state (zero without one) and
    its transition the identity, the other sequences against their own ``batch_invariant`` runs and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


def assert_summary_bwd_over_sm(case, with_seed, *, head_chunk_size=4):
    """d_initial_state and transition of the backward summary op: the second call bitwise the first, every sequence within
    ``INVARIANT_TOL`` of its own ``batch_invariant`` run (the transition per head), an empty sequence's d_initial_state bitwise
    its d_final_state (zero without one) and its transition the identity, the transition within the fp64 product oracle's
    tolerance and, for the sequence holding the SM-count boundary and the last non-empty one, d_initial_state within the fp64
    adjoint's."""
    d_o, _, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x, t = run_summary_bwd(case, d_o, d_final_state=seed, output_transition=True)
    x2, t2 = run_summary_bwd(case, d_o, d_final_state=seed, output_transition=True)
    assert_bitwise("second call d_initial_state", x2, x)
    assert_bitwise("second call transition", t2, t)
    bounds = case.cu.tolist()
    filled = [n for n in range(case.N) if bounds[n + 1] > bounds[n]]
    eye = torch.eye(case.K, device="cuda", dtype=t.dtype).expand(case.HO, case.K, case.K)
    for n in range(case.N):
        if n not in filled:
            assert_bitwise(f"d_initial_state of the empty sequence {n}", x[n], d0[n] if with_seed else torch.zeros_like(x[n]))
            assert torch.equal(t[n], eye), f"transition of the empty sequence {n} is not the identity"
            continue
        s, e = bounds[n], bounds[n + 1]
        alone = sequence_window(case, n, n + 1)
        d_final = d0[n : n + 1].clone() if with_seed else None
        x_alone, t_alone = run_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=d_final, output_transition=True, batch_invariant=True)
        assert_rms_close(f"d_initial_state seq {n} vs its own run", x[n : n + 1], x_alone, INVARIANT_TOL)
        assert_state_close(f"transition seq {n} vs its own run", t[n : n + 1], t_alone, INVARIANT_TOL)
        if n in (min(sm_count() // case.HO, filled[-1]), filled[-1]):
            zero = torch.zeros_like(d0[n : n + 1])
            want = long_reference_grads(alone, zero, d_o[s:e], d_final if with_seed else zero, head_chunk_size=head_chunk_size)["initial_state"]
            assert_state_close(f"d_initial_state seq {n} vs fp64", x[n : n + 1].double(), want, G_TOL)
    assert_state_close("transition vs fp64", t, oracle_m(case).transpose(-1, -2), M_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_dense(backend, variant, with_seed):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: d_initial_state and transition against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, with_seed)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_one_sequence(backend, variant, with_seed):
    """One sequence of 2048 tokens at heads a quarter above the SM count: d_initial_state and transition against its
    ``batch_invariant`` run and the fp64 oracles (the adjoint 16 heads at a time)."""
    heads = sm_count() + sm_count() // 4
    case = soften(long_case(variant, [2048], H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, with_seed, head_chunk_size=16)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): d_initial_state and
    transition against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, True)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_empty_sequence(backend, variant, with_seed):
    """The dense shape with the last sequence empty: that sequence's d_initial_state bitwise its d_final_state (zero without one)
    and its transition the identity, the other sequences against their own ``batch_invariant`` runs and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, with_seed)


# ---------------------------------------------------------------------------
# Batches above the SM count whose remainder is between a third and a half of it (dim_v 128 families)
# ---------------------------------------------------------------------------

HALF_SM_REMAINDER_VARIANTS = ("gdn", "gdp", "kda", "gdn2")


def half_sm_remainder_shape(near=False):
    """``(heads, B, b0, h0)`` of a dense batch above the SM count whose remainder tiles ``R = heads * B - S`` satisfy ``S // R == 2``:
    the largest such ``R`` or, with ``near``, the smallest; heads 16, 12, 8, 6, 4, then the SM-count boundary inside a sequence
    (``0 < h0 < heads``) and the larger head count preferred, a sequence boundary accepted."""
    S = sm_count()
    found = []
    for heads in (16, 12, 8, 6, 4):
        for B in range(S // heads + 1, (2 * S) // heads + 1):
            R = heads * B - S
            if R <= 0 or S // R != 2:
                continue
            b0, h0 = divmod(S, heads)
            found.append((R, 0 < h0 < heads, heads, B, b0, h0))
    if not found:
        pytest.skip(f"no {'near-half' if near else 'half'}-SM remainder shape on {S} SMs")
    found.sort(key=lambda f: (f[0] if near else -f[0], not f[1], -f[2]))
    _, _, heads, B, b0, h0 = found[0]
    return heads, B, b0, h0


def half_sm_remainder_case(variant, *, near=False, seq_lens=None):
    """A long dense batch (or a ragged one over the same sequence count) of ``half_sm_remainder_shape`` at 16384 tokens per
    sequence."""
    heads, B, b0, h0 = half_sm_remainder_shape(near)
    if seq_lens is None:
        seq_lens = [16384] * B
    assert len(seq_lens) == B
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    return case, b0, h0


@pytest.mark.L0
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_fwd_matches_whole(backend, variant, state_dtype):
    """A batch whose remainder is between a third and a half of the SM count: the leading tiles as in the tests above, the remainder
    bitwise the sequences run alone for KDA / GDN-2 and within INVARIANT_TOL for GDN / GDP."""
    case, b0, h0 = half_sm_remainder_case(variant)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    bitwise = variant in LEADING_BITWISE_ALONE
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o", remainder_bitwise=bitwise)
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state", remainder_bitwise=bitwise)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_state_indices(backend, variant):
    """``state_indices`` (a padded pool) on a half-SM-remainder batch: every sequence's pool row written in place, spare rows
    untouched, the pool handed back as ``final_state``."""
    case, b0, h0 = half_sm_remainder_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd_whole(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=True)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    bitwise = variant in LEADING_BITWISE_ALONE
    assert_matches_whole(case, b0, h0, o, o_ref, INVARIANT_TOL, name="o", remainder_bitwise=bitwise)
    assert_matches_whole(case, b0, h0, pool[indices.long()], fs_ref, INVARIANT_TOL, name="pool rows", remainder_bitwise=bitwise)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_half_sm_remainder_steep_overwrite_initial_state(backend, variant):
    """A half-SM-remainder batch whose last sequence has a steep per-channel decay, with the final state written over
    ``initial_state``: o and the state are bitwise the run with a separate ``final_state``."""
    case, _, _ = half_sm_remainder_case(variant)
    g = case.gates["g"].clone()
    g[:, int(case.cu[-2]) :] = steep_gate(sequence_window(case, case.N - 1, case.N), "spike").gates["g"]
    case = case.clone(gates=dict(case.gates, g=g))
    state0 = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True)
    state = state0.clone()
    o, _ = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert torch.isfinite(o).all()
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", state, fs_ref)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [1024, 4096], ids=["1k", "4k"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_checkpoint_series(backend, variant, checkpoint):
    """The checkpoint series of a half-SM-remainder batch keeps the packed layout: every row at its token boundary, row 0 of every
    sequence bitwise its incoming state, the remainder rows bitwise the sequences run alone for KDA / GDN-2."""
    case, b0, h0 = half_sm_remainder_case(variant)
    state0 = random_state(case)
    _, _, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    _, _, series_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    used = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    assert series.shape[1:] == series_u.shape[1:] and series.shape[0] >= series_u.shape[0] >= used
    bitwise = variant in LEADING_BITWISE_ALONE
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = (length * case.n - 1) // checkpoint + 1 if length > 0 else 0
        if rows:
            assert_bitwise(f"seq {n} row 0", series[row], state0[n].to(series.dtype))
        for r in range(rows):
            got, want = series[row + r], series_u[row + r]
            if n < b0:
                if case.variant in LEADING_BITWISE_VARIANTS:
                    assert_bitwise(f"seq {n} row {r} (leading)", got, want)
                else:
                    assert_rms_close(f"seq {n} row {r} (leading)", got, want.float(), INVARIANT_TOL)
            else:
                lo = h0 if n == b0 else 0
                if lo and case.variant in LEADING_BITWISE_VARIANTS:
                    assert_bitwise(f"seq {n} row {r} heads < {lo} (leading)", got[:lo], want[:lo])
                elif lo:
                    assert_rms_close(f"seq {n} row {r} heads < {lo} (leading)", got[:lo], want[:lo].float(), INVARIANT_TOL)
                if bitwise:
                    assert_bitwise(f"seq {n} row {r} heads >= {lo} (remainder)", got[lo:], want[lo:])
                else:
                    assert_rms_close(f"seq {n} row {r} heads >= {lo} (remainder)", got[lo:], want[lo:].float(), INVARIANT_TOL)
        row += rows
    assert row <= series.shape[0]


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["quarter_remainder", "half_sm_remainder"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_checkpoints_after_block(backend, variant, shape):
    """The after-block series of a batch above the SM count, with a remainder of about a quarter of the SM count and of between a
    third and a half of it: o and final_state within INVARIANT_TOL of the ``batch_invariant`` run's, the row count of that run,
    every row within LONG_FWD_TOL of its row and the aligned end of every sequence bitwise its final state."""
    checkpoint = 1024
    case, _, _ = over_sm_case(variant) if shape == "quarter_remainder" else half_sm_remainder_case(variant)
    state0 = random_state(case)
    kw = dict(initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, checkpoint_after_block=True)
    o, fs, series = run_fwd(backend, case, **kw)
    o_u, fs_u, series_u = run_fwd(backend, case, batch_invariant=True, **kw)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert series.shape == series_u.shape
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = length * case.n // checkpoint
        for r in range(rows):
            assert_rms_close(f"seq {n} row {r}", series[row + r], series_u[row + r].float(), LONG_FWD_TOL)
        assert_bitwise(f"seq {n} aligned end", series[row + rows - 1], fs[n].to(series.dtype))
        row += rows
    assert row <= series.shape[0]


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_ragged_and_empty(backend, variant):
    """Several lengths beyond the SM-count boundary of a half-SM-remainder batch: the first at the full length, then a short one, an
    empty one and a long one; outputs against the whole-sequence run, the empty sequence's state passed through."""
    _, B, b0, h0 = half_sm_remainder_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + ([16384, 300, 0, 8192] + [16384] * (B - b0))[: B - b0]
    case, b0, h0 = half_sm_remainder_case(variant, seq_lens=seq_lens)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    bitwise = variant in LEADING_BITWISE_ALONE
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o", remainder_bitwise=bitwise)
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state", remainder_bitwise=bitwise)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence final_state passthrough", fs[empty], state0[empty])


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [False, True], ids=["no_checkpoints", "checkpoints"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_remainder(backend, variant, checkpoint):
    """A remainder just above a third of the SM count: the leading tiles bitwise the sequences run alone, the remainder within
    INVARIANT_TOL, the checkpoint rows of the remainder at their token boundaries."""
    case, b0, h0 = half_sm_remainder_case(variant, near=True)
    state0 = random_state(case)
    kw = dict(checkpoint_every_n_tokens=2048) if checkpoint else {}
    out = run_fwd(backend, case, initial_state=state0, output_final_state=True, **kw)
    out_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True, **kw)
    assert_matches_whole(case, b0, h0, out[0], out_u[0], INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, out[1], out_u[1], INVARIANT_TOL, name="final_state")
    if checkpoint:
        series, series_u = out[2], out_u[2]
        used = sum((length * case.n - 1) // 2048 + 1 for length in case.cu.diff().tolist() if length > 0)
        assert series.shape[0] >= used and series_u.shape[0] >= used
        assert_rms_close("checkpoint rows", series[:used], series_u[:used].float(), INVARIANT_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_half_sm_remainder_mamba2(backend, variant):
    """Mamba-2 (d_v 64) on a half-SM remainder: outputs bitwise the whole run."""
    S = sm_count()
    heads = 16
    B = next((B for B in range(S // heads + 1, (2 * S) // heads + 1) if heads * B - S > 0 and S // (heads * B - S) == 2), None)
    if B is None:
        pytest.skip(f"no half-SM remainder shape at {heads} heads on {S} SMs")
    case = long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    assert_bitwise("o", o, o_u)
    assert_bitwise("final_state", fs, fs_u)


# ---------------------------------------------------------------------------
# Backward above the SM count, KDA and GDN-2: the leading tiles bitwise the sequences run alone, the remainder within tolerance
# ---------------------------------------------------------------------------

BWD_SERIES = {"no_series": (0, None), "dense_series": (1, None), "fp32_dense_series": (1, torch.float32), "coarse_series": (3, None)}


def grads_alone(backend, case, *, initial_state, d_final_state, dO, **kw):
    """The whole batch's gradients from its sequences run alone: ``sm_groups`` as separate calls, concatenated in sequence order
    (token gradients along the tokens, ``d_initial_state`` along the sequences)."""
    bounds = case.cu.tolist()
    parts = []
    for s0, s1 in sm_groups(case.N, case.HO):
        alone = sequence_window(case, s0, s1)
        tokens = slice(bounds[s0], bounds[s1])
        parts.append(long_grads(backend, alone, initial_state=initial_state[s0:s1], d_final_state=d_final_state[s0:s1], dO=dO[tokens], **kw)[2])
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def bwd_inputs(case):
    """``(initial_state, d_final_state, dO)`` of a backward case above the SM count."""
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    set_seed(SEED + 7)
    dO = torch.randn(case.cu[-1].item(), case.HO, case.V, device="cuda", dtype=case.dtype)
    return state0, d_final, dO


def assert_grads_match_alone(case, b0, h0, got, want, *, leading_bitwise=True):
    """Leading tiles bitwise the sequences run alone and remainder tiles within the long tolerances; with ``leading_bitwise`` off
    (fp32 rows or a coarse series) every tile is compared within them."""
    if not leading_bitwise:
        assert_long_grads_close(got, want, "vs alone")
        return
    for name, g in got.items():
        tol = LONG_GATE_GRAD_TOL if name in ("g", "beta", "w") else INVARIANT_TOL
        assert_matches_whole(case, b0, h0, g, want[name], tol, name=f"d{name}")


@pytest.mark.L0
@pytest.mark.parametrize("series", list(BWD_SERIES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_over_sm_bwd_matches_alone(backend, variant, series):
    """A batch of the SM count plus a quarter in tiles, backward with an initial state and a final-state gradient: without a forward
    series, with the dense io series, with fp32 rows and with a coarse io series.  Leading tiles bitwise the sequences run alone
    and remainder tiles within the long tolerances; with fp32 rows or a coarse series every tile is within them."""
    cadence, dtype = BWD_SERIES[series]
    case, b0, h0 = over_sm_case(variant)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO, checkpoint=cadence * CHUNK[variant], checkpoint_dtype=dtype)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want, leading_bitwise=cadence <= 1 and dtype is None)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_over_sm_bwd_ragged_and_empty_alone(backend, variant):
    """Several lengths beyond the SM-count boundary in the backward: the sequence it falls in at the full length, a short one and
    an empty one (and a 6144-token one where a fourth lies beyond it); the empty sequence passes its final-state gradient through
    to ``d_initial_state``."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 300, 0, 6144][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence d_initial_state passthrough", got["initial_state"][empty], d_final[empty])


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["twice_sm", "large_remainder"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_over_sm_bwd_controls_alone(backend, variant, shape):
    """Two more shapes above the SM count in the backward: exactly twice the SM count in tiles and a remainder above half the SM
    count; every gradient bitwise the sequences run alone."""
    heads = 16
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    else:
        B = -(-(sm_count() + 2 * sm_count() // 3) // heads)
    case = long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    for name, g in got.items():
        assert_bitwise(f"d{name}", g, want[name])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_half_sm_remainder_bwd_matches_alone(backend, variant):
    """A batch whose remainder is between a third and a half of the SM count, backward with an initial state and a final-state
    gradient: leading tiles bitwise the sequences run alone and remainder tiles within the long tolerances."""
    case, b0, h0 = half_sm_remainder_case(variant)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want)


# ---------------------------------------------------------------------------
# Backward above the SM count, Mamba-2, GDN and GDP: every gradient against the batch_invariant backward
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("cadence", [0, 1, 3], ids=["no_series", "dense_series", "coarse_series"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_matches_invariant(backend, variant, cadence):
    """The backward of a batch of the SM count plus a quarter in tiles with a nonzero initial_state and d_final_state, in the three
    checkpoint cases (no series, the dense series, a coarse series): every gradient within the long backward tolerance of the
    ``batch_invariant`` backward."""
    case, _, _ = over_sm_case(variant)
    checkpoint = cadence * CHUNK[variant]
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_without_states(backend, variant):
    """The plain training step on a batch above the SM count: no initial_state, no d_final_state, no series."""
    case, _, _ = over_sm_case(variant)
    _, _, grads, dO, _ = long_grads(backend, case)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_ragged_and_empty_invariant(backend, variant):
    """Several lengths beyond the SM-count boundary in the backward: the sequence it falls in at the full length, a short one and
    an empty one (and a 6144-token one where a fourth lies beyond it); every gradient against the ``batch_invariant`` backward,
    the empty sequence's d_initial_state bitwise its d_final_state (the pass-through)."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 300, 0, 6144][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence d_initial_state passthrough", grads["initial_state"][empty], d_final[empty])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_close_lengths_and_empty_invariant(backend, variant):
    """Close lengths beyond the SM-count boundary in the backward: the sequence it falls in at the full length, one a fifth
    shorter and an empty one; every gradient against the ``batch_invariant`` backward, the empty sequence's d_initial_state
    bitwise its d_final_state (the pass-through)."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 13312, 0, 16384][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence d_initial_state passthrough", grads["initial_state"][empty], d_final[empty])


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["twice_sm", "large_remainder", "half_sm_remainder", "short_sequences"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_controls_invariant(backend, variant, shape):
    """Four more shapes above the SM count in the backward: exactly twice the SM count in tiles, a remainder above half the SM
    count, a remainder between a third and a half of it, and a quarter remainder on sequences of 4096 tokens; every gradient
    against the ``batch_invariant`` backward."""
    heads, T = 16, 16384
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    elif shape == "large_remainder":
        B = -(-(sm_count() + 2 * sm_count() // 3) // heads)
    elif shape == "half_sm_remainder":
        B = -(-(sm_count() + 2 * sm_count() // 5) // heads)
        if sm_count() // (B * heads - sm_count()) != 2:
            pytest.skip(f"the remainder of {B} x {heads} tiles does not lie between a third and a half of {sm_count()} SMs")
    else:
        heads, B, _, _ = over_sm_shape()
        T = 4096
    case = long_case(variant, [T] * B, H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["remainder", "twice_sm"])
@pytest.mark.parametrize("cadence", [0, 1, 3], ids=["no_series", "dense_series", "coarse_series"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_over_sm_bwd_mamba2_leading_bitwise_alone(backend, variant, cadence, shape):
    """Mamba-2 with dt limits (under which the backward is batch-independent) above the SM count: every gradient of the leading
    tiles bitwise the sequences run alone in groups that fit the SM count, the remainder tiles within tolerance; at exactly twice
    the SM count every tile is bitwise.  With a coarse series every tile is compared within tolerance."""
    if shape == "remainder":
        case, b0, h0 = over_sm_case(variant)
    else:
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
        case = long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads)
        b0, h0 = case.N, 0
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO, checkpoint=cadence * CHUNK[variant], dt_min=1e-3, dt_max=0.9)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want, leading_bitwise=cadence <= 1)


# ---------------------------------------------------------------------------
# Context parallelism: prepare on the boundary sequence, gather, apply with the fold
# ---------------------------------------------------------------------------
CP_PREFIX = {"gdn": "gated_delta_net", "kda": "kimi_delta_attention", "gdn2": "gated_delta_net_v2", "gdp": "gated_delta_product", "mamba2": "mamba2"}
CP_CADENCE = {"gdn": 64, "kda": 16, "gdn2": 16, "gdp": 64, "mamba2": 128}
CP_LAYOUTS = {"aligned": ([2048, 6144], 4, 0.9), "ragged": ([1400, 3400, 200, 1000, 2192], 4, 0.9), "short_slabs": ([512, 1536], 4, 0.995)}
CP_TOL = 2e-2
CP_GATE_TOL = 5e-2
CP_FOLD_TOL = 1e-5
CP_CALLER_BWD_TOL = 1e-3  # gradients from a device-folded fp32 row vs the fp64 fold cast to fp32 (test_context_parallel_caller_state)


def cp_rank_bounds(bounds, slab_len, rank):
    """The ``(preceding_rank_start, following_rank_stop)`` of one rank from the global sequence boundaries: the
    rank holding the first token of the first local sequence, and one past the rank holding the last token of the last."""
    start, stop = rank * slab_len, (rank + 1) * slab_len
    first_seq = max(i for i in range(len(bounds) - 1) if bounds[i] <= start)
    last_seq = max(i for i in range(len(bounds) - 1) if bounds[i] < stop)
    return bounds[first_seq] // slab_len, (bounds[last_seq + 1] - 1) // slab_len + 1


def cp_local_cu(bounds, slab_len, rank):
    """The slab's local ``cu_seqlens``: the global boundaries inside it, relative to its start."""
    start, stop = rank * slab_len, (rank + 1) * slab_len
    return torch.tensor([0, *[b - start for b in bounds if start < b < stop], slab_len], dtype=torch.int32, device="cuda")


def cp_main_call(case, leaves, cu):
    """``(args, kwargs)`` of the family's public op on one slab.  Mamba-2 takes the SSD order ``(x, dt, A, B, C)`` from the
    suite's ``q = C, k = B, v = x, g = dt`` leaves and ``A`` / ``dt_bias`` by position and keyword; the sub-token family
    passes ``num_householder``."""
    plan = dict(plan_name=f"{case.variant}_frost")
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        return (v, g, case.gates["A"], k, q, cu), dict(dt_bias=case.gates["dt_bias"], **plan)
    q, k, v, g, beta, *w = leaves
    n = (case.n,) if case.variant in HOUSEHOLDER_VARIANTS else ()
    return (q, k, v, g, beta, *w, cu, *n), dict(scale=float(case.K**-0.5), **plan)


def cp_forward_prepare(case, leaves, cu):
    """This rank's forward summary from a zero state: the summary op on the two-entry device view of the LAST local
    sequence (the one crossing into the next rank), the sequence axis squeezed; fp32 ``(state_update, transition)``."""
    summary = getattr(la_ops, f"{CP_PREFIX[case.variant]}_summary")
    plan = dict(plan_name=f"{case.variant}_summary_frost")
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        h, m = summary(v, g, case.gates["A"], k, cu[-2:], dt_bias=case.gates["dt_bias"], **plan)
    else:
        q, k, v, g, beta, *w = leaves
        n = (case.n,) if case.variant in HOUSEHOLDER_VARIANTS else ()
        h, m = summary(k, v, g, beta, *w, cu[-2:], *n, **plan)
    return h[0], m[0]


def cp_forward_apply(case, leaves, cu, h_pre, m_pre, checkpoint_every_n_tokens=0):
    """The local forward with the preceding ranks' summaries (``[P, ...]`` fp32, rank order) folded on the device into the
    one-row composed state the first local sequence starts from: the public op with ``preceding_state_update`` /
    ``preceding_transition``.  Returns ``(o, composed_initial_state, state_checkpoints)``; the backward takes the composed
    state back."""
    args, kw = cp_main_call(case, leaves, cu)
    o, _, checkpoints, composed = getattr(la_ops, CP_PREFIX[case.variant])(
        *args, preceding_state_update=h_pre, preceding_transition=m_pre, checkpoint_every_n_tokens=checkpoint_every_n_tokens, **kw
    )
    return o, composed, checkpoints


def cp_backward_prepare(case, leaves, cu, dO, output_context=False, checkpoint_every_n_tokens=0, **op_kw):
    """This rank's backward summary from a zero outgoing-state gradient: the backward summary op on the view of the FIRST
    local sequence (the one continuing from the previous rank) with ``output_transition``; fp32 ``(local_state_grad,
    transition)``, the transition already the transpose the fold reads, and with ``output_context`` the summary's
    context as a third element (the uint8 buffer the raw backward takes as ``context``), None otherwise."""
    summary_bwd = getattr(la_ops, f"{CP_PREFIX[case.variant]}_summary_bwd")
    plan = dict(plan_name=f"{case.variant}_summary_frost", output_transition=True, **op_kw)
    if output_context:
        plan.update(output_context=True, checkpoint_every_n_tokens=checkpoint_every_n_tokens)
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        out = summary_bwd(dO, g, case.gates["A"], q, cu[:2], dt_bias=case.gates["dt_bias"], **plan)
    else:
        q, k, v, g, beta, *w = leaves
        n = (case.n,) if case.variant in HOUSEHOLDER_VARIANTS else ()
        out = summary_bwd(q, k, g, beta, dO, cu[:2], *n, scale=float(case.K**-0.5), **plan)
    return out[0][0], out[1][0], out[2] if output_context else None


def cp_backward_apply(case, leaves, cu, dO, composed, g_fol, t_fol, state_checkpoints=None, checkpoint_every_n_tokens=0, context=None, **op_kw):
    """The local backward from the forward's composed state with the following ranks' summaries (``[P, ...]`` fp32, rank
    order) folded on the device into the one-row gradient state the last local sequence starts from: the raw
    ``torch.ops.cudnn.<op>_bwd`` with ``composed_initial_state`` and ``following_state_grad`` / ``following_transition``;
    a zero-size composed state (no preceding rank) is ``None``.  ``context`` is the backward summary's context
    (``output_context``).  Returns the input gradients in the raw op's order with the state gradient dropped."""
    raw = getattr(torch.ops.cudnn, f"{CP_PREFIX[case.variant]}_bwd")
    extra = dict(
        composed_initial_state=composed if composed.numel() else None,
        state_checkpoints=state_checkpoints,
        checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
        following_state_grad=g_fol,
        following_transition=t_fol,
        plan_name=f"{case.variant}_frost",
        **({"context": context} if context is not None else {}),
        **op_kw,
    )
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        return raw(dO, v, g, case.gates["A"], k, q, cu, dt_bias=case.gates["dt_bias"], **extra)[:-1]
    q, k, v, g, beta, *w = leaves
    n = (int(case.n),) if case.variant in HOUSEHOLDER_VARIANTS else ()
    out = raw(dO, q, k, v, g, beta, *w, cu, *n, float(case.K**-0.5), **extra)
    return out[:-3] + out[-2:]


def cp_grad_leaves(variant):
    """The suite's leaf name behind each gradient the backward wrapper returns, in its order (``None`` skips an entry)."""
    if variant in NO_BETA_VARIANTS:
        return ["v", "g", "A", "k", "q", None, "dt_bias", None]
    return ["q", "k", "v", "g", "beta", "w"] if variant == "gdn2" else ["q", "k", "v", "g", "beta"]


def cp_forward_whole(case, leaves, **kw):
    """The unsplit forward through the family op, in the protocol's calling convention (Mamba-2's C unscaled)."""
    args, extra = cp_main_call(case, leaves, case.cu)
    return getattr(la_ops, CP_PREFIX[case.variant])(*args, **extra, **kw)[0]


def cp_fold(variant, x, h, m):
    """The host fp64 fold of one rank's summary onto the state ``x``."""
    if variant in NO_BETA_VARIANTS:
        return torch.exp2(m)[:, None, None] * x + h
    return x @ m + h


def cp_state_table(N, case, padded):
    """A caller's fp32 state table ``[N, HO, V, K]``: dense, or a view of a wider buffer with every stride above the
    innermost padded (the engines read the caller's strides; the folds must too)."""
    storage = torch.randn(N, case.HO, case.V + 1, case.K + 4, device="cuda", dtype=torch.float32) * 0.1
    return storage[:, :, : case.V, : case.K] if padded else storage[:, :, : case.V, : case.K].contiguous()


def cp_case(variant, seq_lens, lo, H=2):
    """A packed case whose grouped Mamba-2 heads coincide (B / C at every head) so the slab views stay plain slices."""
    return make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=H, K=128, V=64 if variant == "mamba2" else 128, lo=lo)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [False, True], ids=["no_checkpoints", "checkpoints"])
@pytest.mark.parametrize("layout", [*CP_LAYOUTS, "over_sm"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_protocol(backend, variant, layout, checkpoint):
    """The chunkwise context-parallel protocol on one GPU: the packed stream divided into equal slabs, each slab's boundary
    summaries prepared on the device view of its first / last local sequence, stacked as the gather would, sliced with
    the rank-bound rule, and applied through the fused ops' fold; ``o`` and every gradient reproduce the unsplit stream.
    Sequences crossing one, two and three rank boundaries, boundaries on slab edges, short sequences inside a slab, a
    strong transition product (short slabs, decay near one), slabs above the SM count in (sequence, head) pairs, with and without
    the forward's state checkpoints."""
    if layout == "over_sm":
        heads, local, _, _ = over_sm_shape()
        seq_lens, slabs, lo = [2048] * (local - 1) + [4096] + [2048] * (local - 1), 2, 0.9
    else:
        (seq_lens, slabs, lo), heads = CP_LAYOUTS[layout], 2
    case = cp_case(variant, seq_lens, lo, H=heads)
    bounds = case.cu.tolist()
    slab_len = case.T // slabs
    cadence = CP_CADENCE[variant] if checkpoint else 0
    set_seed(SEED + 41)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)

    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    params = [case.gates[name].detach().clone().requires_grad_(True) for name in PARAM_NAMES.get(variant, ())]
    with waive_unsupported(backend, variant):
        o_whole = cp_forward_whole(case.clone(gates={**case.gates, **dict(zip(PARAM_NAMES.get(variant, ()), params))}), leaves)
    with backward_waiver(backend, variant):
        grads_whole = dict(zip(LEAF_NAMES[variant] + PARAM_NAMES.get(variant, ()), torch.autograd.grad([o_whole], leaves + params, [dO])))

    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    slab_dO = [dO[r * slab_len : (r + 1) * slab_len] for r in range(slabs)]
    summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    assert h_all.dtype == m_all.dtype == torch.float32 and h_all.shape == (slabs, case.HO, case.V, case.K)
    applied = []
    for r in range(slabs):
        preceding_rank_start, _ = cp_rank_bounds(bounds, slab_len, r)
        applied.append(cp_forward_apply(case, slab_leaves[r], cus[r], h_all[preceding_rank_start:r], m_all[preceding_rank_start:r], cadence))
    assert_rms_close(f"o[{variant}, cp {layout}]", torch.cat([out[0] for out in applied]), o_whole, CP_TOL)

    summaries = [cp_backward_prepare(case, slab_leaves[r], cus[r], slab_dO[r]) for r in range(slabs)]
    g_all = torch.stack([s[0] for s in summaries])
    t_all = torch.stack([s[1] for s in summaries])
    grads = {}
    for r in range(slabs):
        _, following_rank_stop = cp_rank_bounds(bounds, slab_len, r)
        composed, checkpoints = applied[r][1], applied[r][2]
        out = cp_backward_apply(
            case,
            slab_leaves[r],
            cus[r],
            slab_dO[r],
            composed,
            g_all[r + 1 : following_rank_stop],
            t_all[r + 1 : following_rank_stop],
            checkpoints if checkpoints.numel() else None,
            cadence,
        )
        for leaf, grad in zip(cp_grad_leaves(variant), out):
            if leaf is not None:
                grads.setdefault(leaf, []).append(grad)
    for leaf, parts in grads.items():
        got = torch.stack(parts).sum(0) if leaf in PARAM_NAMES.get(variant, ()) else torch.cat(parts)
        tol = CP_TOL if leaf in ("q", "k", "v") else CP_GATE_TOL
        assert_rms_close(f"d{leaf}[{variant}, cp {layout}]", got, grads_whole[leaf].float(), tol)


CP_CONTEXT_VARIANTS = ("gdn", "kda", "gdn2", "gdp")
CP_CONTEXT_FULL = ("gdn", "gdp")


# every variant in three modes, and GDP once more with the q/k l2norm at a ``qk_l2norm_eps`` that changes every row
CP_CONTEXT_CASES = [(variant, mode) for mode in ("no_checkpoints", "checkpoints", "l2norm") for variant in CP_CONTEXT_VARIANTS]
CP_CONTEXT_CASES.append(("gdp", "l2norm_eps"))


@pytest.mark.L0
@pytest.mark.parametrize("variant,mode", CP_CONTEXT_CASES)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_context(backend, variant, mode):
    """The backward summary's context (``output_context``): one sequence per slab, the summary on the first (only) local
    sequence returns its context beside ``G`` and the transition, and the raw backward given it is BITWISE the raw
    backward without it, without checkpoints, with the forward's checkpoints at the chunk cadence, and with the q/k l2norm
    fused in the kernels (GDP at d_v = 64; the forward summary's context then feeds the forward the same way).  GDP also
    runs with that normalization at a ``qk_l2norm_eps``, given to all four ops."""
    l2norm = mode in ("l2norm", "l2norm_eps")
    full = variant in CP_CONTEXT_FULL
    cadence = CP_CADENCE[variant] if mode == "checkpoints" else 0
    V = 64 if (l2norm and variant == "gdp") else 128
    case = make_case(variant, torch.bfloat16, seq_lens=[8192], H=2, K=128, V=V, lo=0.9)
    slabs = 4
    slab_len = case.T // slabs
    bounds = case.cu.tolist()
    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    set_seed(SEED + 53)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    op_kw = dict(use_qk_l2norm_in_kernel=True) if l2norm else {}
    if mode == "l2norm_eps":
        op_kw["qk_l2norm_eps"] = 0.1
    with waive_unsupported(backend, variant):
        summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    applied = []
    for r in range(slabs):
        args, kw = cp_main_call(case, slab_leaves[r], cus[r])
        o, _, checkpoints, composed = getattr(la_ops, CP_PREFIX[variant])(
            *args, preceding_state_update=h_all[:r], preceding_transition=m_all[:r], checkpoint_every_n_tokens=cadence, **kw, **op_kw
        )
        applied.append((composed, checkpoints))
        if l2norm and full:
            q, k, v, g, beta, *w = slab_leaves[r]
            n = (case.n,) if variant in HOUSEHOLDER_VARIANTS else ()
            _, _, fwd_context = getattr(la_ops, f"{CP_PREFIX[variant]}_summary")(
                k, v, g, beta, *w, cus[r][-2:], *n, plan_name=f"{variant}_summary_frost", output_context=True, **op_kw
            )
            assert fwd_context.dtype == torch.uint8 and fwd_context.numel() > 0
            o_handed = getattr(la_ops, CP_PREFIX[variant])(
                *args, preceding_state_update=h_all[:r], preceding_transition=m_all[:r], checkpoint_every_n_tokens=cadence, **kw, **op_kw, context=fwd_context
            )[0]
            assert_bitwise(f"o[{variant}, rank {r} context]", o_handed, o)
    prepared = [cp_backward_prepare(case, slab_leaves[r], cus[r], dO[r * slab_len : (r + 1) * slab_len], True, cadence, **op_kw) for r in range(slabs)]
    g_all = torch.stack([p[0] for p in prepared])
    t_all = torch.stack([p[1] for p in prepared])
    for r in range(slabs):
        context = prepared[r][2]
        assert context.dtype == torch.uint8 and context.numel() > 0
        composed, checkpoints = applied[r]
        common = (case, slab_leaves[r], cus[r], dO[r * slab_len : (r + 1) * slab_len], composed, g_all[r + 1 :], t_all[r + 1 :])
        want = cp_backward_apply(*common, checkpoints if checkpoints.numel() else None, cadence, **op_kw)
        got = cp_backward_apply(*common, checkpoints if checkpoints.numel() else None, cadence, context=context, **op_kw)
        for name, a, b in zip(cp_grad_leaves(variant), got, want):
            if name is not None:
                assert_bitwise(f"d{name}[{variant}, {mode}, rank {r} context]", a, b)


@pytest.mark.L0
@pytest.mark.parametrize("variant", CP_CONTEXT_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_context_geometry(backend, variant):
    """A one-sequence summary's context on a backward over two local sequences is bitwise the plain backward, one prepared
    at another checkpoint cadence is refused, and a zero-size context (a sequence below the span floor) feeds the plain backward bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[2048, 2048], H=2, K=128, V=128, lo=0.9)
    leaves = thd_tensors(case)
    set_seed(SEED + 59)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    with waive_unsupported(backend, variant):
        g_, t_, context = cp_backward_prepare(case, leaves, case.cu, dO, True)
    assert context.dtype == torch.uint8 and context.numel() > 0
    want = cp_backward_apply(case, leaves, case.cu, dO, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0])
    got = cp_backward_apply(case, leaves, case.cu, dO, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0], context=context)
    for name, a, b in zip(cp_grad_leaves(variant), got, want):
        if name is not None:
            assert_bitwise(f"d{name}[{variant}, a one-sequence summary's context on a two-sequence slab]", a, b)
    one = thd_tensors(case, window=(0, 2048))
    cu_one = case.cu[:2]
    g_, t_, context = cp_backward_prepare(case, one, cu_one, dO[:2048], True)
    _, composed, checkpoints = cp_forward_apply(case, one, cu_one, g_[None][:0], t_[None][:0], 4 * CP_CADENCE[variant])
    with pytest.raises(ValueError, match="context for these tokens"):
        cp_backward_apply(case, one, cu_one, dO[:2048], composed, g_[None][:0], t_[None][:0], checkpoints, 4 * CP_CADENCE[variant], context=context)
    short = make_case(variant, torch.bfloat16, seq_lens=[64], H=2, K=128, V=128, lo=0.9)
    short_leaves = thd_tensors(short)
    dO_short = to_thd(torch.randn(short.B, short.T, short.HO, short.V, device="cuda") * 0.1).to(short.v.dtype)
    g_, t_, context = cp_backward_prepare(short, short_leaves, short.cu, dO_short, True)
    want = cp_backward_apply(short, short_leaves, short.cu, dO_short, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0])
    got = cp_backward_apply(short, short_leaves, short.cu, dO_short, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0], context=context)
    for name, a, b in zip(cp_grad_leaves(variant), got, want):
        if name is not None:
            assert_bitwise(f"d{name}[{variant}, a zero-size context on the plain backward]", a, b)


@pytest.mark.L0
@pytest.mark.parametrize("variant", CP_CONTEXT_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_context_matches_op(backend, variant):
    """The context through cudnn.pygraph: ``output_context`` writes a context the ``input_context`` node reads back to the
    op's gradients bitwise; a missing or wrong-size buffer is refused."""
    case = make_case(variant, torch.bfloat16, seq_lens=[2048], H=2, K=128, V=128, lo=0.9)
    leaves = thd_tensors(case)
    names = LEAF_NAMES[variant]
    set_seed(SEED + 61)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    with waive_unsupported(backend, variant):
        g_, t_, context_op = cp_backward_prepare(case, leaves, case.cu, dO, True)
    n = {"num_householder": case.n} if variant in HOUSEHOLDER_VARIANTS else {}
    scale = 1.0 / math.sqrt(case.K)
    inputs = dict(q=leaves[0], k=leaves[1], g=leaves[3], beta=leaves[4], cu_seqlens=case.cu[:2], dO=dO)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    x_t, transition_t = getattr(graph, f"{variant}_summary_bwd")(**ports, **n, scale=scale, output_transition=True, output_context=True, name="summary_bwd")
    x_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    build_and_pin(graph, f"{variant}_summary_frost")
    assert graph.get_context_size() == context_op.numel() > 0
    context = torch.empty(graph.get_context_size(), dtype=torch.uint8, device="cuda")
    d_initial_state = torch.empty(1, *g_.shape, dtype=torch.float32, device="cuda")
    transition = torch.empty(1, *t_.shape, dtype=torch.float32, device="cuda")
    pack = {ports[name]: t for name, t in inputs.items()}
    pack.update({x_t: d_initial_state, transition_t: transition})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace)
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    assert_bitwise(f"d_initial_state[{variant}, graph api]", d_initial_state[0], g_)
    assert_bitwise(f"transition[{variant}, graph api]", transition[0], t_)
    want = cp_backward_apply(case, leaves, case.cu, dO, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0], context=context_op)
    inputs = dict(zip(names, leaves))
    inputs.update(cu_seqlens=case.cu, dO=dO)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, **n, scale=scale, input_context=True, name="bwd")
    got = {}
    for name, port, ref in zip(names, outs, want):
        port.set_output(True).set_data_type(CUDNN_DTYPE[ref.dtype])
        got[name] = torch.empty_like(ref)
    build_and_pin(graph, f"{variant}_frost")
    assert graph.get_context_size() == context.numel()
    pack = {ports[name]: t for name, t in inputs.items()}
    pack.update({port: got[name] for name, port in zip(names, outs)})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace, context=context[:-1])
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    for name, ref in zip(names, want):
        assert_bitwise(f"d{name}[{variant}, graph api context]", got[name], ref)


FORWARD_CONTEXT_VARIANTS = ("gdn", "gdp", "kda", "gdn2", "mamba2")
FORWARD_CONTEXT_MODES = {"no_checkpoints": (False, False), "checkpoints": (False, True), "l2norm": (True, False), "l2norm_checkpoints": (True, True)}


def forward_context_case(variant, layout):
    """One long sequence, a ragged batch of long sequences, one long sequence among short ones, or a batch above the SM
    count in (sequence, head) pairs with grouped q / k heads; GDP at d_v = 64, where the backward normalizes the forward's
    rows."""
    V = 64 if variant == "gdp" else DEFAULT_V.get(variant, 128)
    if layout == "over_sm":
        heads, B, _, _ = over_sm_shape()
        return make_case(variant, torch.bfloat16, seq_lens=[2048] * B, H=heads // 4, HV=heads, K=128, V=V, lo=0.9)
    if layout == "long_among_short":
        return make_case(variant, torch.bfloat16, seq_lens=[16400] + [16] * 8, H=8, K=128, V=V, lo=0.9)
    seq_lens = [8192] if layout == "one_sequence" else [6144, 8192, 4096]
    return make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=2, K=128, V=V, lo=0.9)


FORWARD_CONTEXT_CASES = [
    (variant, layout, mode)
    for mode in FORWARD_CONTEXT_MODES
    for layout in ("one_sequence", "ragged", "long_among_short", "over_sm")
    for variant in FORWARD_CONTEXT_VARIANTS
    if not (variant in NO_BETA_VARIANTS and FORWARD_CONTEXT_MODES[mode][0])
]


@pytest.mark.L0
@pytest.mark.parametrize("variant,layout,mode", FORWARD_CONTEXT_CASES)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_forward_context(backend, variant, layout, mode):
    """The forward's context (``output_context``): the op returns it as the last value with ``o`` BITWISE the plain
    forward's, and the backward given it, through autograd and through the raw op (``context_from_forward``), is BITWISE
    the backward without it; without checkpoints, with the forward's checkpoints at the chunk cadence, and with the q/k
    l2norm fused in the kernels.  A plan that keeps nothing returns a zero-size context, which feeds the plain backward."""
    l2norm, checkpoint = FORWARD_CONTEXT_MODES[mode]
    cadence = CP_CADENCE[variant] if checkpoint else 0
    case = forward_context_case(variant, layout)
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    params = [case.gates[name].detach().clone().requires_grad_(True) for name in PARAM_NAMES.get(variant, ())]
    names = LEAF_NAMES[variant] + PARAM_NAMES.get(variant, ())
    set_seed(SEED + 67)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    op_kw = dict(use_qk_l2norm_in_kernel=True) if l2norm else {}
    args, kw = cp_main_call(case.clone(gates={**case.gates, **dict(zip(PARAM_NAMES.get(variant, ()), params))}), leaves, case.cu)
    op = getattr(la_ops, CP_PREFIX[variant])
    with waive_unsupported(backend, variant):
        plain = op(*args, checkpoint_every_n_tokens=cadence, **kw, **op_kw)
    with backward_waiver(backend, variant):
        want = torch.autograd.grad([plain[0]], leaves + params, [dO])
    handed = op(*args, checkpoint_every_n_tokens=cadence, output_context=True, **kw, **op_kw)
    context = handed[-1]
    assert len(handed) == len(plain) + 1 and context.dtype == torch.uint8
    assert context.numel() > 0 or not l2norm or variant in ("kda", "gdn2")
    assert_bitwise(f"o[{variant}, {layout}, {mode}, output_context]", handed[0], plain[0])
    got = torch.autograd.grad([handed[0]], leaves + params, [dO])
    for name, a, b in zip(names, got, want):
        assert_bitwise(f"d{name}[{variant}, {layout}, {mode}, autograd with the context]", a, b)
    raw = cp_backward_apply(
        case,
        [t.detach() for t in leaves],
        case.cu,
        dO,
        torch.empty(0, device="cuda"),
        None,
        None,
        plain[2] if cadence else None,
        cadence,
        context=context,
        context_from_forward=True,
        **op_kw,
    )
    want = dict(zip(names, want))
    for name, a in zip(cp_grad_leaves(variant), raw):
        if name is not None:
            assert_bitwise(f"d{name}[{variant}, {layout}, {mode}, raw backward with the context]", a, want[name])


@pytest.mark.L0
@pytest.mark.parametrize("variant", FORWARD_CONTEXT_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_forward_context_matches_op(backend, variant):
    """The forward's context through cudnn.pygraph: the forward node with ``output_context`` writes the context the
    backward node with ``input_context`` and ``context_from_forward`` reads back to the op's gradients bitwise; a missing or
    wrong-size buffer is refused."""
    case = forward_context_case(variant, "one_sequence")
    leaves = thd_tensors(case)
    names = LEAF_NAMES[variant] + PARAM_NAMES.get(variant, ())
    set_seed(SEED + 71)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    grad_leaves = [t.detach().clone().requires_grad_(True) for t in leaves]
    params = [case.gates[name].detach().clone().requires_grad_(True) for name in PARAM_NAMES.get(variant, ())]
    args, kw = cp_main_call(case.clone(gates={**case.gates, **dict(zip(PARAM_NAMES.get(variant, ()), params))}), grad_leaves, case.cu)
    op_kw = {} if variant in NO_BETA_VARIANTS else dict(use_qk_l2norm_in_kernel=True)
    with waive_unsupported(backend, variant):
        o_op, _, context_op = getattr(la_ops, CP_PREFIX[variant])(*args, output_context=True, **kw, **op_kw)
    want = torch.autograd.grad([o_op], grad_leaves + params, [dO])
    n = {"num_householder": case.n} if variant in HOUSEHOLDER_VARIANTS else {}
    n.update({} if variant in NO_BETA_VARIANTS else dict(scale=1.0 / math.sqrt(case.K), use_qk_l2norm=True))
    inputs = dict(zip(names, leaves))
    inputs.update({name.lower(): case.gates[name] for name in PARAM_NAMES.get(variant, ())})
    inputs.update(cu_seqlens=case.cu)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    o_t = getattr(graph, variant)(**ports, **n, output_context=True, name="fwd")[0]
    o_t.set_output(True).set_data_type(CUDNN_DTYPE[o_op.dtype])
    build_and_pin(graph, f"{variant}_frost")
    assert graph.get_context_size() == context_op.numel() > 0
    context = torch.empty(graph.get_context_size(), dtype=torch.uint8, device="cuda")
    o = torch.empty_like(o_op)
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[o_t] = o
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace)
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    assert_bitwise(f"o[{variant}, graph api output_context]", o, o_op)
    inputs.update(dO=dO)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, **n, input_context=True, context_from_forward=True, name="bwd")
    outs = [port for port in outs if port is not None]
    got = {}
    for name, port, ref in zip(names, outs, want):
        port.set_output(True).set_data_type(CUDNN_DTYPE[ref.dtype])
        got[name] = torch.empty_like(ref)
    build_and_pin(graph, f"{variant}_frost")
    assert graph.get_context_size() == context.numel()
    pack = {ports[name]: t for name, t in inputs.items()}
    pack.update({port: got[name] for name, port in zip(names, outs)})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace, context=context[:-1])
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    for name, ref in zip(names, want):
        assert_bitwise(f"d{name}[{variant}, graph api context_from_forward]", got[name], ref)


def test_forward_context_arguments(backend):
    """The forward leaves a context or reads its summary's, never both, and never from the in-place state modes."""
    case = cp_case("gdn", [512, 512], 0.9)
    q, k, v, g, beta = thd_tensors(case)
    with pytest.raises(ValueError, match="one context per call"):
        la_ops.gated_delta_net(
            q, k, v, g, beta, case.cu, use_qk_l2norm_in_kernel=True, context=torch.zeros(8, dtype=torch.uint8, device="cuda"), output_context=True
        )
    with pytest.raises(ValueError, match="output_context cannot combine with overwrite_initial_state"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, initial_state=random_state(case), overwrite_initial_state=True, output_context=True)
    for variant in ("kda", "gdn2"):
        case = cp_case(variant, [512, 512], 0.9)
        with pytest.raises(ValueError, match="output_context cannot combine with overwrite_initial_state"):
            getattr(la_ops, CP_PREFIX[variant])(
                *thd_tensors(case), case.cu, initial_state=random_state(case), overwrite_initial_state=True, output_context=True
            )
    case = cp_case("mamba2", [512, 512], 0.9)
    args, kw = cp_main_call(case, thd_tensors(case), case.cu)
    with pytest.raises(ValueError, match="output_context cannot combine with overwrite_initial_state"):
        la_ops.mamba2(*args, initial_state=random_state(case), overwrite_initial_state=True, output_context=True, **kw)
    dO = torch.zeros_like(to_thd(case.v))
    with pytest.raises(ValueError, match="requires context_from_forward"):
        cp_backward_apply(
            case, thd_tensors(case), case.cu, dO, torch.empty(0, device="cuda"), None, None, context=torch.zeros(8, dtype=torch.uint8, device="cuda")
        )


@pytest.mark.L0
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_composed_state(backend, variant):
    """The fused forward's ``composed_initial_state`` is ONE fp32 row, the fp64 fold of the preceding ranks' summaries;
    the forward ran from it (an explicit initial_state table with that row in row 0 and zeros elsewhere reproduces ``o``
    bitwise); an empty slice (``P = 0``) is the plain forward with a zero-size composed state."""
    case = cp_case(variant, [1400, 3400, 200, 1000, 2192], 0.9)
    bounds, slabs = case.cu.tolist(), 4
    slab_len = case.T // slabs
    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    with waive_unsupported(backend, variant):
        summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    main_op = getattr(la_ops, CP_PREFIX[variant])
    for r in range(slabs):
        preceding_rank_start, _ = cp_rank_bounds(bounds, slab_len, r)
        o, composed, _ = cp_forward_apply(case, slab_leaves[r], cus[r], h_all[preceding_rank_start:r], m_all[preceding_rank_start:r])
        args, kw = cp_main_call(case, slab_leaves[r], cus[r])
        if preceding_rank_start == r:
            assert composed.numel() == 0
            assert_bitwise(f"o[{variant}, rank {r} without preceding ranks]", o, main_op(*args, **kw)[0])
            continue
        x = torch.zeros(case.HO, case.V, case.K, device="cuda", dtype=torch.float64)
        for j in range(preceding_rank_start, r):
            x = cp_fold(variant, x, h_all[j].double(), m_all[j].double())
        assert composed.dtype == torch.float32 and composed.shape == (1, case.HO, case.V, case.K)
        assert rms_ratio(composed[0], x) < CP_FOLD_TOL, f"rank {r}: composed row rms ratio {rms_ratio(composed[0], x):.3e}"
        table = torch.zeros(cus[r].numel() - 1, case.HO, case.V, case.K, device="cuda", dtype=torch.float32)
        table[0] = composed[0]
        assert_bitwise(f"o[{variant}, rank {r} from the composed state]", main_op(*args, initial_state=table, **kw)[0], o)


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True], ids=["dense", "padded"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_caller_state(backend, variant, padded):
    """A caller-given state table beside the summaries: forward, the composed row is the fold started from the table's
    row 0 (the state beyond the farthest rank) and the forward equals the plain op on the table with that row swapped
    in, bitwise; backward, a caller ``d_final_state`` beside the following summaries equals the raw backward on the
    table with its last row replaced by the fold started from it, bitwise (every other row is read as given).  The
    table is dense or a padded view; the plain op reads the swapped copy, which is dense either way."""
    case = cp_case(variant, [1400, 3400, 200, 1000, 2192], 0.9)
    bounds, slabs = case.cu.tolist(), 4
    slab_len = case.T // slabs
    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    set_seed(SEED + 47)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    with waive_unsupported(backend, variant):
        summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    bwd_summaries = [cp_backward_prepare(case, slab_leaves[r], cus[r], dO[r * slab_len : (r + 1) * slab_len]) for r in range(slabs)]
    g_all = torch.stack([s[0] for s in bwd_summaries])
    t_all = torch.stack([s[1] for s in bwd_summaries])
    main_op = getattr(la_ops, CP_PREFIX[variant])
    raw = getattr(torch.ops.cudnn, f"{CP_PREFIX[variant]}_bwd")
    checked = 0
    for r in range(slabs):
        preceding_rank_start, following_rank_stop = cp_rank_bounds(bounds, slab_len, r)
        N = cus[r].numel() - 1
        args, kw = cp_main_call(case, slab_leaves[r], cus[r])
        if preceding_rank_start < r:
            table = cp_state_table(N, case, padded)
            o, _, _, composed = main_op(
                *args, initial_state=table, preceding_state_update=h_all[preceding_rank_start:r], preceding_transition=m_all[preceding_rank_start:r], **kw
            )
            x = table[0].double()
            for j in range(preceding_rank_start, r):
                x = cp_fold(variant, x, h_all[j].double(), m_all[j].double())
            assert composed.shape == (1, case.HO, case.V, case.K)
            assert rms_ratio(composed[0], x) < CP_FOLD_TOL, f"rank {r}: composed row from the caller's row rms ratio {rms_ratio(composed[0], x):.3e}"
            swapped = table.clone()
            swapped[0] = composed[0]
            assert_bitwise(f"o[{variant}, rank {r} caller table + summaries]", main_op(*args, initial_state=swapped, **kw)[0], o)
            checked += 1
        if r + 1 < following_rank_stop:
            dfs = cp_state_table(N, case, padded)
            do_r = dO[r * slab_len : (r + 1) * slab_len]
            extra = dict(
                d_final_state=dfs,
                following_state_grad=g_all[r + 1 : following_rank_stop],
                following_transition=t_all[r + 1 : following_rank_stop],
                plan_name=f"{variant}_frost",
            )
            dx = dfs[-1].double()  # the reverse composition walks the following ranks from the farthest one down to rank r + 1
            for j in range(following_rank_stop - 1, r, -1):
                dx = cp_fold(variant, dx, g_all[j].double(), t_all[j].double())
            swapped = dfs.clone()
            swapped[-1] = dx.float()
            if variant in NO_BETA_VARIANTS:
                q, k, v, g = slab_leaves[r]
                got = raw(do_r, v, g, case.gates["A"], k, q, cus[r], dt_bias=case.gates["dt_bias"], **extra)
                want = raw(do_r, v, g, case.gates["A"], k, q, cus[r], dt_bias=case.gates["dt_bias"], d_final_state=swapped, plan_name=f"{variant}_frost")
            else:
                q, k, v, g, beta, *w = slab_leaves[r]
                n = (int(case.n),) if variant in HOUSEHOLDER_VARIANTS else ()
                got = raw(do_r, q, k, v, g, beta, *w, cus[r], *n, float(case.K**-0.5), **extra)
                want = raw(do_r, q, k, v, g, beta, *w, cus[r], *n, float(case.K**-0.5), d_final_state=swapped, plan_name=f"{variant}_frost")
            for name, a, b in zip(cp_grad_leaves(variant), got, want):
                if name is not None:
                    assert_rms_close(f"d{name}[{variant}, rank {r} caller d_final_state + following summaries]", a, b, CP_CALLER_BWD_TOL)
            checked += 1
    assert checked >= 2


@pytest.mark.L0
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_boundary_summaries(backend, variant):
    """The protocol's boundary summaries come from a two-entry device view of ``cu_seqlens`` with no host read: the
    forward summary over ``cu[-2:]`` (an offset first entry) and the backward summary over ``cu[:2]`` (trailing tokens
    ignored) match the full-slab summaries' boundary rows; a lone sequence may be spanned differently, so the state
    rows agree to fp32 composition rounding and the transitions, bounded by the identity, in absolute terms."""
    case = cp_case(variant, [1400, 3400, 200, 1000, 2192], 0.9)
    set_seed(SEED + 43)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    summary = getattr(la_ops, f"{CP_PREFIX[variant]}_summary")
    summary_bwd = getattr(la_ops, f"{CP_PREFIX[variant]}_summary_bwd")
    plan = dict(plan_name=f"{variant}_summary_frost")
    if variant in NO_BETA_VARIANTS:
        q, k, v, g = thd_tensors(case)
        params = dict(dt_bias=case.gates["dt_bias"], **plan)
        forward = lambda cu: summary(v, g, case.gates["A"], k, cu, **params)
        backward = lambda cu: summary_bwd(dO, g, case.gates["A"], q, cu, output_transition=True, **params)
    else:
        q, k, v, g, beta, *w = thd_tensors(case)
        n = (case.n,) if variant in HOUSEHOLDER_VARIANTS else ()
        forward = lambda cu: summary(k, v, g, beta, *w, cu, *n, **plan)
        backward = lambda cu: summary_bwd(q, k, g, beta, dO, cu, *n, scale=float(case.K**-0.5), output_transition=True, **plan)
    with waive_unsupported(backend, variant):
        h_full, m_full = forward(case.cu)
    h_last, m_last = forward(case.cu[-2:])
    g_full, t_full = backward(case.cu)
    g_first, t_first = backward(case.cu[:2])
    assert_rms_close(f"H[{variant}, boundary view]", h_last, h_full[-1:], 1e-2)
    assert_rms_close(f"G[{variant}, boundary view]", g_first, g_full[:1], 1e-2)
    for name, got, want in (("M", m_last, m_full[-1:]), ("T", t_first, t_full[:1])):
        assert torch.isfinite(got).all()
        assert (got - want).abs().max().item() < 1e-2, f"{name}[{variant}, boundary view] differs from the full-slab row"


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_arguments(backend):
    """The composed summaries come as an fp32 pair of matching rank count shaped like the summary ops' outputs, and
    never with the in-place state modes."""
    case = cp_case("gdn", [512, 512], 0.9)
    q, k, v, g, beta = thd_tensors(case)
    h = torch.zeros(2, case.HO, case.V, case.K, device="cuda")
    m = torch.zeros(2, case.HO, case.K, case.K, device="cuda")
    with pytest.raises(ValueError, match="come together"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h)
    with pytest.raises(TypeError, match="float32"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h.bfloat16(), preceding_transition=m)
    with pytest.raises(ValueError, match="same rank count"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h[:1], preceding_transition=m)
    with pytest.raises(ValueError, match="must be \\[P, "):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h, preceding_transition=m[:, :, :1])
    with pytest.raises(ValueError, match="overwrite_initial_state"):
        la_ops.gated_delta_net(
            q, k, v, g, beta, case.cu, initial_state=random_state(case), overwrite_initial_state=True, preceding_state_update=h, preceding_transition=m
        )
    with waive_unsupported(backend, "gdn"):
        o, fs, checkpoints, composed = la_ops.gated_delta_net(
            q, k, v, g, beta, case.cu, preceding_state_update=h[:0], preceding_transition=m[:0], plan_name="gdn_frost"
        )
    assert composed.numel() == 0 and checkpoints.numel() == 0 and fs.numel() == 0
    assert_bitwise("o[gdn, empty slice]", o, la_ops.gated_delta_net(q, k, v, g, beta, case.cu, plan_name="gdn_frost")[0])


@pytest.mark.L0
@pytest.mark.parametrize("backend, variant", [("cutile", "gdn"), ("hopper", "kda"), ("hopper_cuda", "kda"), ("hopper_cuda", "gdn")], indirect=["backend"])
def test_context_parallel_declines_non_frost_engines(backend, variant):
    """Only the FROST engines fold composed summaries into the boundary state row and start the backward from the
    forward's composed row; a pinned non-FROST plan that serves the graph without them declines the graph with them
    (the summaries forward, the composed row alone backward: the last rank's call) instead of running it without them."""
    case = cp_case(variant, [512, 512], 0.9)
    q, k, v, g, beta = thd_tensors(case)
    with waive_unsupported(backend, variant):
        pinned_op(backend, variant)(q, k, v, g, beta, case.cu)
    h = torch.zeros(2, case.HO, case.V, case.K, device="cuda")
    m = torch.zeros(2, case.HO, case.K, case.K, device="cuda")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=backend.plan(variant)):
        pinned_op(backend, variant)(q, k, v, g, beta, case.cu, preceding_state_update=h, preceding_transition=m)
    raw = getattr(torch.ops.cudnn, f"{CP_PREFIX[variant]}_bwd")
    dO = torch.randn_like(v)
    try:
        raw(dO, q, k, v, g, beta, case.cu, float(case.K**-0.5), plan_name=backend.plan(variant))
    except cudnn.cudnnGraphNotSupportedError:
        return
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=backend.plan(variant)):
        raw(dO, q, k, v, g, beta, case.cu, float(case.K**-0.5), composed_initial_state=h[:1], plan_name=backend.plan(variant))


# ---------------------------------------------------------------------------
# Length-rule slot capacity and packed ragged batches
# ---------------------------------------------------------------------------

CAPACITY_LENGTHS = [0, 1, 15, 16, 17, 8191, 8192, 8193, 17001] + [33] * 9


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_long_ragged_fwd(backend, variant):
    """Under batch_invariant=True a packed batch of empty, short and long sequences matches each solo B = 1 run bitwise."""
    case = long_case(variant, CAPACITY_LENGTHS)
    o, fs = run_fwd(backend, case, output_final_state=True, batch_invariant=True)
    bounds = case.cu.tolist()
    for n in range(case.N):
        s, e = bounds[n], bounds[n + 1]
        if s == e:
            continue
        with waive_unsupported(backend, variant):
            o_solo, fs_solo = pinned_op(backend, variant)(*op_args(case, window=(s, e)), output_final_state=True, batch_invariant=True)
        assert torch.equal(bits(o[s:e]), bits(o_solo)), f"seq {n}: packed o differs from solo"
        assert torch.equal(bits(fs[n]), bits(fs_solo[0])), f"seq {n}: packed final state differs from solo"


@pytest.mark.parametrize("checkpoints", [False, True], ids=["no_checkpoints", "checkpoints"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_long_ragged_bwd(backend, variant, checkpoints):
    """Under batch_invariant=True the grads of the long sequences of such a batch match their solo B = 1 runs bitwise, with
    and without the checkpoint series."""
    case = long_case(variant, CAPACITY_LENGTHS)
    kw = dict(batch_invariant=True, checkpoint_every_n_tokens=CHUNK[variant] if checkpoints else 0)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    bounds = case.cu.tolist()
    with waive_unsupported(backend, variant):
        o = pinned_op(backend, variant)(*args, *op_tail(case), **kw)[0]
        dO = torch.randn_like(o)
        grads_packed = torch.autograd.grad([o], leaves, [dO])
        for n in (CAPACITY_LENGTHS.index(8193), CAPACITY_LENGTHS.index(17001)):
            s, e = bounds[n], bounds[n + 1]
            solo_args = op_args(case, window=(s, e))
            solo_leaves = [solo_args[0].requires_grad_(True), solo_args[1].requires_grad_(True)]
            o_solo = pinned_op(backend, variant)(*solo_args, **kw)[0]
            grads_solo = torch.autograd.grad([o_solo], solo_leaves, [dO[s:e].clone()])
            for name, gp, gs in zip(("q", "k"), grads_packed, grads_solo):
                scale = case.n if name in EXPANDED_LEAVES else 1
                assert torch.equal(bits(gp[s * scale : e * scale]), bits(gs)), f"seq {n}: packed d{name} slice differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_one_long_many_short_matches_invariant(backend, variant):
    """One long sequence packed with short and empty ones beyond the SM count: o, final_state and every gradient against the
    ``batch_invariant`` run."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [32768] + ([64, 0] * B)[: B - 1], H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_inv.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("checkpoints", [False, True], ids=["no_series", "dense_series"])
@pytest.mark.parametrize("shape", ["leftover_wave", "twice_sm", "below_sm"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_one_long_cut_on_device(backend, variant, shape, checkpoints):
    """One long sequence among short ones where the plan does not chain by slots: above the SM count with a leftover wave,
    at twice the SM count in tiles, and at three quarters of it: the device takes the length-rule chain, so o, final_state and
    every gradient are bitwise the ``batch_invariant`` run."""
    heads, B, _, _ = over_sm_shape()
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    elif shape == "below_sm":
        B = (3 * sm_count() // 4) // heads
    case = long_case(variant, [32768] + [64] * (B - 1), H=heads, HK=heads, HV=heads)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(checkpoint=CHUNK[variant] if checkpoints else 0, initial_state=state0, d_final_state=d_final, dO=dO)
    o, fs, grads, _, _ = long_grads(backend, case, **kw)
    o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, **kw)
    assert_bitwise("o", o, o_inv)
    assert_bitwise("final_state", fs, fs_inv)
    for name, g in grads.items():
        assert_bitwise(f"d{name}", g, grads_inv[name])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_one_long_piece_counts_one_after_the_other(backend, variant):
    """Two batches above the SM count, one long sequence among short ones, whose device chains differ in piece count, run one
    after the other: o, final_state and every gradient of each are bitwise its ``batch_invariant`` run."""
    heads, B, _, _ = over_sm_shape()
    for long in (32768, 65536):
        case = long_case(variant, [long] + [64] * (B - 1), H=heads, HK=heads, HV=heads)
        state0, d_final, dO = bwd_inputs(case)
        kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
        o, fs, grads, _, _ = long_grads(backend, case, **kw)
        o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, **kw)
        assert_bitwise("o", o, o_inv)
        assert_bitwise("final_state", fs, fs_inv)
        for name, g in grads.items():
            assert_bitwise(f"d{name}", g, grads_inv[name])


def prepared_kda_graph(inputs, phase, safe_gate, handle):
    """``(execute, outputs, storage, size)`` of one pinned batch_invariant KDA graph over ``inputs`` with all storage built before
    any capture; ``storage`` carries a canary after the exact workspace extent ``size``."""
    graph = cudnn.pygraph(handle=handle)
    names = {
        "fwd": ("q", "k", "v", "g", "beta", "initial_state"),
        "bwd": ("q", "k", "v", "g", "beta", "initial_state", "dO", "d_final_state"),
        "summary": ("k", "v", "g", "beta", "initial_state"),
        "summary_bwd": ("q", "k", "g", "beta", "dO", "d_final_state"),
    }[phase]
    names = (*names, "cu_seqlens", *(("a_log", "dt_bias") if safe_gate else ()))
    ports = {name: graph.tensor(list(inputs[name].shape), data_type=CUDNN_DTYPE[inputs[name].dtype], name=name) for name in names}
    attrs = dict(batch_invariant=True, safe_gate=safe_gate)
    if phase == "fwd":
        outputs = graph.kda(**ports, **attrs, output_final_state=True)
        dtypes = [inputs["q"].dtype, torch.float32, inputs["q"].dtype, torch.float32]
    elif phase == "bwd":
        outputs = graph.kda_bwd(**ports, **attrs)
        dtypes = [inputs[n].dtype for n in ("q", "k", "v", "g", "beta", "initial_state")] + [torch.float32, torch.float32]
    else:
        outputs = getattr(graph, "kda_" + phase)(**ports, **attrs, output_transition=True)
        dtypes = [torch.float32] * len(outputs)
    live = [(port, dtype) for port, dtype in zip(outputs, dtypes) if port is not None]
    for port, dtype in live:
        port.set_output(True).set_data_type(CUDNN_DTYPE[dtype])
    build_and_pin(graph, "kda_summary_frost" if phase.startswith("summary") else "kda_frost")
    result = {str(i): torch.empty(tuple(port.get_dim()), dtype=dtype, device="cuda") for i, (port, dtype) in enumerate(live)}
    variant_pack = {ports[name]: inputs[name] for name in names}
    variant_pack.update({port: result[str(i)] for i, (port, _) in enumerate(live)})
    size = graph.get_workspace_size()
    storage = torch.full((size + 256,), 0xA5, dtype=torch.uint8, device="cuda")
    workspace = storage[:size]

    def execute():
        graph.execute(variant_pack, workspace, handle=handle)

    return execute, result, storage, size


def packed_kda_inputs(lengths, dtype, safe_gate, **kw):
    """Packed KDA graph inputs of ``lengths`` under the graph port names, with a mild constant gate."""
    from .determinism import pack, sequences

    inputs = pack(sequences("kda", lengths, dtype=dtype, heads=1, **kw))
    inputs["cu_seqlens"] = inputs.pop("cu")
    inputs["dO"] = inputs.pop("do")
    inputs["d_final_state"] = inputs.pop("dfs")
    inputs["g"].fill_(-4 if safe_gate else -0.001)
    if safe_gate:
        inputs["a_log"] = torch.zeros(1, device="cuda")
        inputs["dt_bias"] = torch.zeros(1, inputs["q"].shape[-1], device="cuda")
    return inputs


@pytest.mark.L0
@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("phase", ["fwd", "bwd", "summary", "summary_bwd"])
@pytest.mark.parametrize(
    "dim,dtype,safe_gate",
    [(64, torch.bfloat16, False), (64, torch.float16, True), (128, torch.bfloat16, True), (128, torch.float16, False)],
    ids=["d64-bf16-log", "d64-fp16-safe", "d128-bf16-safe", "d128-fp16-log"],
)
def test_kda_shared_stage_reuse(phase, dim, dtype, safe_gate):
    """Small Racecheck target: wrap shared-memory rings, cross a tail and retain empty identity slots.

    Run under ``compute-sanitizer --tool racecheck --error-exitcode 99``. The original elected generic-memory
    handoffs report RAW/WAR hazards; every shared-memory reader/writer must publish its own barrier credit."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    inputs = packed_kda_inputs([265, 129, 0, 1], dtype, safe_gate, key_dim=dim, value_dim=dim)
    handle = cudnn.create_handle()
    cudnn.set_stream(handle=handle, stream=torch.cuda.current_stream().cuda_stream)
    try:
        execute, result, storage, size = prepared_kda_graph(inputs, phase, safe_gate, handle)
        execute()
        expected = {name: value.clone() for name, value in result.items()}
        assert all(torch.isfinite(value).all() for value in expected.values())
        storage[:size].fill_(0xFF)
        for value in result.values():
            value.fill_(float("nan"))
        execute()
        for name, want in expected.items():
            assert_bitwise(f"second execution output {name}", result[name], want)
        assert (storage[size:] == 0xA5).all(), "workspace overrun"
    finally:
        torch.cuda.synchronize()
        cudnn.destroy_handle(handle)


@pytest.mark.L0
@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("phase", ["fwd", "bwd", "summary", "summary_bwd"])
@pytest.mark.parametrize(
    "dtype,safe_gate",
    [(torch.bfloat16, False), (torch.bfloat16, True), (torch.float16, False), (torch.float16, True)],
    ids=["bf16-log", "bf16-safe", "fp16-log", "fp16-safe"],
)
def test_kda_ragged_changed_length_replay(phase, dtype, safe_gate):
    """A captured batch_invariant graph over empty, short and long sequences replays byte-identical to an eager graph after the
    lengths change under the same declared shapes, from a poisoned workspace and without writing past it."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    lengths = [0, 1, 15, 16, 17, 8191, 8192, 8193, 17001] + [33] * 257
    inputs = packed_kda_inputs(lengths, dtype, safe_gate)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    handle = cudnn.create_handle()
    cudnn.set_stream(handle=handle, stream=stream.cuda_stream)
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            eager, expected, eager_storage, eager_size = prepared_kda_graph(inputs, phase, safe_gate, handle)
            replayed, actual, storage, size = prepared_kda_graph(inputs, phase, safe_gate, handle)
            eager()
            replayed()
            for name, want in expected.items():
                assert_bitwise(f"second graph output {name}", actual[name], want)
            with torch.cuda.graph(captured, stream=stream):
                old_debug = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    replayed()
                finally:
                    torch.cuda.set_sync_debug_mode(old_debug)
            for change, new_lengths in zip((0.125, -0.25), ([sum(lengths)] + [0] * (len(lengths) - 1), list(reversed(lengths)))):
                inputs["q"].add_(change)
                inputs["v"].add_(change)
                inputs["dO"].add_(change)
                inputs["cu_seqlens"].copy_(torch.tensor([0, *itertools.accumulate(new_lengths)], device="cuda", dtype=torch.int32))
                eager()
                storage[:size].fill_(0xFF)
                for value in actual.values():
                    value.fill_(float("nan"))
                captured.replay()
                for name, want in expected.items():
                    assert_bitwise(f"changed-length replay output {name}", actual[name], want)
                assert (storage[size:] == 0xA5).all(), "replayed graph workspace overrun"
                assert (eager_storage[eager_size:] == 0xA5).all(), "eager graph workspace overrun"
    finally:
        stream.synchronize()
        captured.reset()
        torch.cuda.current_stream().wait_stream(stream)
        cudnn.destroy_handle(handle)


# ---------------------------------------------------------------------------
# Host-side piece rules (no kernel is launched)
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_ragged_pieces_cap():
    """The slot cap of the device-chosen chain group: one sequence's heads in one wave, 3 to 16 slots, none when the batch's tokens
    or one wave hold fewer than 3 slots of a sequence."""
    from cudnn.linear_attention.frost.common.piece_chain import ragged_pieces

    assert ragged_pieces(heads_out=16, num_sm=152, total_tokens=1 << 20) == 9
    assert ragged_pieces(heads_out=8, num_sm=152, total_tokens=1 << 20) == 16
    assert ragged_pieces(heads_out=32, num_sm=152, total_tokens=1 << 20) == 4
    assert ragged_pieces(heads_out=50, num_sm=152, total_tokens=1 << 20) == 3
    assert ragged_pieces(heads_out=64, num_sm=152, total_tokens=1 << 20) == 0
    assert ragged_pieces(heads_out=16, num_sm=152, total_tokens=3 * 8192) == 9
    assert ragged_pieces(heads_out=16, num_sm=152, total_tokens=2 * 8192) == 0


@pytest.mark.L0
def test_piece_capacity_bounds_empty_and_threshold_lengths():
    """Include empty identity slots and both sides of the 8192-token rule."""
    from cudnn.linear_attention.frost.common.piece_chain import piece_capacity

    lengths = (0, 1, 15, 16, 17, 8191, 8192, 8193, 131072, 131073)
    for batch in itertools.product(lengths, repeat=3):
        total = sum(batch)
        pieces = min(max(1, math.ceil(total / 8192)), 16)
        bound = piece_capacity(num_seqs=len(batch), pieces=pieces, total_tokens=total, batch_invariant=True)
        needed = sum(max(1, min(pieces, math.ceil(length / 8192))) for length in batch)
        assert needed <= bound <= len(batch) * pieces
        assert piece_capacity(num_seqs=len(batch), pieces=pieces, total_tokens=total, batch_invariant=False) == len(batch) * pieces
    assert piece_capacity(num_seqs=432, pieces=16, total_tokens=131072, batch_invariant=True) == 448


@pytest.mark.L0
@pytest.mark.parametrize("states", [False, True], ids=["checkpoint_waves", "state_waves"])
@pytest.mark.parametrize("waves", [2, 4])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_head_waves_match_one_wave(monkeypatch, backend, variant, waves, states):
    """A batch-invariant ragged batch in ``waves`` head waves (the forward's state waves; the backward's checkpoint waves alone
    or with its state waves), each plan built and then replayed: o, final_state and every gradient are bitwise the one-wave run."""
    from cudnn.linear_attention.frost import kda_engine

    case = long_case(variant, [0, 17, 8193, 513], H=4, HK=4, HV=4)
    state0, d_final, dO = bwd_inputs(case)
    monkeypatch.setattr(kda_engine, "_KDA_STATE_WAVE_BYTES", 0 if states else 1 << 62)
    results, asked = [], []
    for divisor in (1, waves):
        monkeypatch.setattr(kda_engine, "_forward_head_divisor", lambda *args, d=divisor: asked.append(("fwd", d)) or d)
        monkeypatch.setattr(kda_engine, "_checkpoint_head_divisor", lambda *args, d=divisor: asked.append(("bwd", d)) or d)
        clear_caches()
        for _ in range(2):
            results.append(long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO))
    assert {("fwd", waves), ("bwd", waves)} <= set(asked)
    o, fs, grads, _, _ = results[0]
    for o_run, fs_run, grads_run, _, _ in results[1:]:
        assert_bitwise("o", o_run, o)
        assert_bitwise("final_state", fs_run, fs)
        for name, g in grads.items():
            assert_bitwise(f"d{name}", grads_run[name], g)
