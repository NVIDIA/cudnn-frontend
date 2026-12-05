# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared constants, case generation, references and assertions of the
backend-parametrized tests for the linear-attention ops (``test_la_*.py``:
``gated_delta_net``, ``kimi_delta_attention``, ``gated_delta_net_v2``,
``gated_delta_product`` and their summary ops) against the fp64 recurrent
references.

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
import math

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")
la_ops = pytest.importorskip("cudnn.linear_attention.ops")
graph_analyzer = pytest.importorskip("cudnn.linear_attention.graph_analyzer")

import torch.nn.functional as F  # noqa: E402
from .conftest import gen_qkv  # noqa: E402
from .reference_gdn import gdn_reference, gdp_reference, rms_ratio  # noqa: E402
from .reference_gdn2 import gdn2_reference  # noqa: E402
from .reference_kda import kda_reference  # noqa: E402
from .reference_mamba2 import mamba2_reference  # noqa: E402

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


@contextlib.contextmanager
def waive_unsupported(backend, variant):
    """A backend that offers no plan for the graph, or whose engine declines
    it, waives the test."""
    try:
        yield
    except cudnn.cudnnGraphNotSupportedError as exc:
        pytest.skip(f"{backend.name} {variant} declined: {exc}")


@contextlib.contextmanager
def waive_declined(what):
    """The same waiver for tests that pin no backend; a configuration no engine
    serves is a skip."""
    try:
        yield
    except cudnn.cudnnGraphNotSupportedError as exc:
        pytest.skip(f"{what} declined: {exc}")


def frost_la_unavailable():
    """Why no FROST linear-attention engine can serve this process, or ``None``:
    the device and CuTe DSL half of ``frost_la_gate``, read without a graph."""
    if not torch.cuda.is_available():
        return "the FROST engines need a GPU"
    cc = torch.cuda.get_device_capability()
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


def bits(t):
    return t.contiguous().view(torch.uint8)


def assert_bitwise(name, got, want):
    assert got.dtype == want.dtype and got.shape == want.shape, f"{name}: {got.dtype} {tuple(got.shape)} vs {want.dtype} {tuple(want.shape)}"
    assert torch.equal(bits(got), bits(want)), f"{name} differs bitwise"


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


def run_summary(case, *, initial_state=None, **kw):
    """(H, M) through the summary op, pinned to the FROST summary engine."""
    kw.setdefault("plan_name", f"{case.variant}_summary_frost")
    fn = getattr(la_ops, SUMMARY_OPS[case.variant])
    try:
        return fn(*op_args(case)[1:], initial_state=initial_state, **kw)
    except cudnn.cudnnGraphNotSupportedError as e:
        raise pytest.skip.Exception(f"{case.variant} frost summary engine declined: {e}")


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


LONG_RAGGED = [497, 16, 1, 480, 0, 253, 4096]


INVARIANT_TOL = 1e-2
LONG_GATE_GRAD_TOL = 2e-2
LONG_FWD_TOL = 2e-2
LONG_BWD_TOL = 4e-2
LONG_STATE_GRAD_TOL = 6e-2


def long_case(variant, seq_lens, *, H=4, HK=None, HV=None, K=128, V=None, cu_dtype=torch.int32, seed=SEED):
    """A bf16 case with alpha in (0.99, 1), so long spans keep a live state; a sub-token family takes ``H // n``
    heads (at least 2) so its fp64 reference over the expanded rows stays within memory; ``V`` defaults to the
    family's head dim (64 for Mamba-2)."""
    n = HOUSEHOLDER if variant in HOUSEHOLDER_VARIANTS else 1
    if V is None:
        V = DEFAULT_V.get(variant, 128)
    if n > 1 and HK is None and HV is None:
        H = max(2, H // n)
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


SUMMARY_TOL = 1e-2


def summary_bwd_inputs(case, seed=SEED + 31):
    """(d_o in the io dtype, its fp32 (B, T, HO, V) source, d_final_state) for a summary-bwd case."""
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(seed)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1
    return d_o, d_o_full, d0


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


TWO_TIER_TOL = 2e-2
TWO_TIER_STATE_TOL = 6e-2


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


def mamba2_summary(case, *, initial_state=None, **kw):
    """``(final_state, transition)`` of a Mamba-2 case through the summary op, pinned to the FROST summary engine."""
    q, k, v, g, cu, A, dt_bias = op_args(case)
    with waive_engine_less("mamba2 frost summary engine"):
        return la_ops.mamba2_summary(v, g, A, k, cu, initial_state=initial_state, dt_bias=dt_bias, plan_name="mamba2_summary_frost", **kw)


def mamba2_summary_bwd(case, dO, *, d_final_state=None, **kw):
    """``(d_initial_state, transition)`` of a Mamba-2 case through the backward summary op."""
    q, k, v, g, cu, A, dt_bias = op_args(case)
    scale = 1.0 / math.sqrt(case.K)
    q = (q.float() * scale).to(q.dtype)  # the suite's forward adapter pre-scales C the same way
    with waive_engine_less("mamba2 frost summary engine"):
        return la_ops.mamba2_summary_bwd(
            dO, g, A, q, cu, d_final_state=d_final_state, dt_bias=dt_bias, output_transition=True, plan_name="mamba2_summary_frost", **kw
        )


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


def half_sm_case(variant, seq_lens=(4096,), heads=None, HK=None, HV=None):
    """A batch of ``num_sm // 2`` (sequence, head) pairs at 4096 tokens; a sub-token family keeps the head count (its fp64
    reference over 3 x 4096 rows fits)."""
    heads = sm_count() // 2 // len(seq_lens) if heads is None else heads
    return long_case(variant, list(seq_lens), H=heads, HK=heads if HK is None else HK, HV=heads if HV is None else HV)


def near_half_sm_case(variant, seq_lens=(4096,), heads=None, HK=None, HV=None):
    """A batch of ``num_sm // 2 - 12`` (sequence, head) pairs at 4096 tokens."""
    heads = (sm_count() // 2 - 12) // len(seq_lens) if heads is None else heads
    return long_case(variant, list(seq_lens), H=heads, HK=heads if HK is None else HK, HV=heads if HV is None else HV)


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
