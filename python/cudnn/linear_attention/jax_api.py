# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""First-order JAX linear attention (KDA, GDN, GDN-2, GDP, Mamba-2) using Frost's existing forward, backward and summary kernels."""

from dataclasses import asdict, dataclass
from functools import lru_cache, partial
import math
from numbers import Integral
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import cudnn
from cudnn._jax import call, zeros_init
from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_requirement_error

DSL_FLOOR = (4, 8, 1)
OUTPUT_SOURCES = dict(
    O="q",
    O_pre="q",
    state_checkpoints="q",
    final_state="initial_state",
    dQ="q",
    dK="k",
    dV="v",
    dG="g",
    dBeta="beta",
    dW="w",
    d_initial_state="initial_state",
    d_a_log="a_log",
    d_dt_bias="dt_bias",
    dA="a",
    dD="d",
    dZ="z",
)


@dataclass(frozen=True)
class KdaConfig:
    output_final_state: bool = False
    scale: float | None = None
    use_qk_l2norm: bool = False
    use_beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    safe_gate: bool = False
    gate_lower_bound: float | None = None
    batch_invariant: bool = False
    checkpoint_every_n_tokens: int = 0
    gate_domain: str = "log"
    checkpoint_after_block: bool = False
    enable_gate_decay_split: bool = False


@dataclass(frozen=True)
class GdnConfig:
    output_final_state: bool = False
    scale: float | None = None
    use_qk_l2norm: bool = False
    use_beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    safe_gate: bool = False
    batch_invariant: bool = False
    checkpoint_every_n_tokens: int = 0
    gate_domain: str = "log"


@dataclass(frozen=True)
class Gdn2Config:
    output_final_state: bool = False
    scale: float | None = None
    use_qk_l2norm: bool = False
    use_beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    beta_guard: bool = False
    safe_gate: bool = False
    gate_lower_bound: float | None = None
    batch_invariant: bool = False
    checkpoint_every_n_tokens: int = 0
    gate_domain: str = "log"


@dataclass(frozen=True)
class GatedDeltaProductConfig:
    num_householder: int = 1
    output_final_state: bool = False
    scale: float | None = None
    use_qk_l2norm: bool = False
    qk_l2norm_eps: float | None = None
    use_beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    safe_gate: bool = False
    batch_invariant: bool = False
    checkpoint_every_n_tokens: int = 0
    gate_domain: str = "log"


@dataclass(frozen=True)
class Mamba2Config:
    output_final_state: bool = False
    output_pre_gate: bool = False
    checkpoint_every_n_tokens: int = 0
    dt_softplus: bool = True
    dt_min: float = 0.0
    dt_max: float | None = None
    batch_invariant: bool = False


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("primals", "checkpoints", "pre_gate"),
    meta_fields=("config",),
)
@dataclass(frozen=True)
class Residual:
    primals: tuple
    checkpoints: jax.Array | None
    pre_gate: jax.Array | None
    config: KdaConfig | GdnConfig | Gdn2Config | GatedDeltaProductConfig | Mamba2Config


class DeltaGradients(NamedTuple):
    dq: jax.Array
    dk: jax.Array
    dv: jax.Array
    dg: jax.Array
    dbeta: jax.Array
    d_initial_state: jax.Array | None
    d_a_log: jax.Array | None
    d_dt_bias: jax.Array | None


class Gdn2Gradients(NamedTuple):
    dq: jax.Array
    dk: jax.Array
    dv: jax.Array
    dg: jax.Array
    dbeta: jax.Array
    dw: jax.Array
    d_initial_state: jax.Array | None
    d_a_log: jax.Array | None
    d_dt_bias: jax.Array | None


class Mamba2Gradients(NamedTuple):
    dx: jax.Array
    ddt: jax.Array
    da: jax.Array
    db: jax.Array
    dc: jax.Array
    dd: jax.Array | None
    d_dt_bias: jax.Array | None
    dz: jax.Array | None
    d_initial_state: jax.Array | None


def kda_plans(summary):
    from .frost.kda_engine import KdaFrostEngine, KdaSummaryFrostEngine, build_kda, build_kda_summary
    from .frost.jax_launch import make_launcher

    return (KdaSummaryFrostEngine, build_kda_summary, make_launcher) if summary else (KdaFrostEngine, build_kda, make_launcher)


def gdn_plans(summary):
    from .frost.gdn_engine import GdnFrostEngine, GdnSummaryFrostEngine, build_gdn, build_gdn_summary
    from .frost.jax_launch import make_launcher

    return (GdnSummaryFrostEngine, build_gdn_summary, make_launcher) if summary else (GdnFrostEngine, build_gdn, partial(make_launcher, level_plan=False))


def gdn2_plans(summary):
    from .frost.gdn2_engine import Gdn2FrostEngine, Gdn2SummaryFrostEngine, build_gdn2, build_gdn2_summary
    from .frost.jax_launch import make_launcher

    return (Gdn2SummaryFrostEngine, build_gdn2_summary, make_launcher) if summary else (Gdn2FrostEngine, build_gdn2, make_launcher)


def gdp_plans(summary):
    from .frost.gdn_engine import build_gdn, build_gdn_summary
    from .frost.jax_launch import make_launcher
    from .frost.gdp_engine import GdpFrostEngine, GdpSummaryFrostEngine

    return (GdpSummaryFrostEngine, build_gdn_summary, make_launcher) if summary else (GdpFrostEngine, build_gdn, partial(make_launcher, level_plan=False))


def mamba2_plans(summary):
    from .frost.mamba2_engine import Mamba2FrostEngine, Mamba2SummaryFrostEngine, build_mamba2, build_mamba2_summary
    from .frost.jax_launch import make_launcher

    return (Mamba2SummaryFrostEngine, build_mamba2_summary, make_launcher) if summary else (Mamba2FrostEngine, build_mamba2, make_launcher)


def delta_shapes(total, heads, dk, dv, batch, attributes, channel_gate=False, channel_beta=False):
    expand = attributes.get("num_householder", 1)
    if not isinstance(expand, Integral) or isinstance(expand, bool) or expand <= 0 or total * expand >= 2**31:
        raise ValueError("num_householder must be positive and expanded token counts must fit signed int32")
    return dict(
        q=(total, None, dk),
        k=(total * expand, None, dk),
        v=(total * expand, None, dv),
        g=(total, heads, dk) if channel_gate else (total, heads),
        beta=(total, heads, dk) if channel_beta else (total * expand, heads),
        w=(total, heads, dv),
        initial_state=(batch, heads, dv, dk),
        a_log=(heads,),
        dt_bias=(heads, dk) if channel_gate else (heads,),
        dO=(total, heads, dv),
        d_final_state=(batch, heads, dv, dk),
    )


def mamba2_shapes(total, heads, dk, dv, batch, attributes):
    return dict(
        q=(total, None, dk),
        k=(total, None, dk),
        v=(total, heads, dv),
        g=(total, heads),
        a=(heads,),
        initial_state=(batch, heads, dv, dk),
        dt_bias=(heads,),
        z=(total, heads, dv),
        dO=(total, heads, dv),
        d_final_state=(batch, heads, dv, dk),
    )


class Family(NamedTuple):
    """One operation family. Its graph nodes are ``node``, ``node_bwd``, ``node_summary`` and ``node_summary_bwd``;
    ``primals`` are the forward's ports in argument order and ``gradients`` the backward's outputs in the same order,
    ``cu_seqlens`` left out."""

    node: str
    config: type
    primals: tuple
    gradients: tuple
    result: type
    plans: Callable
    shapes: Callable
    dsl_floor: tuple


KDA = Family(
    "kda",
    KdaConfig,
    ("q", "k", "v", "g", "beta", "cu_seqlens", "initial_state", "a_log", "dt_bias"),
    ("dQ", "dK", "dV", "dG", "dBeta", "d_initial_state", "d_a_log", "d_dt_bias"),
    DeltaGradients,
    kda_plans,
    partial(delta_shapes, channel_gate=True),
    CUTEDSL_MIN_VERSION,
)
GDN = Family(
    "gdn",
    GdnConfig,
    ("q", "k", "v", "g", "beta", "cu_seqlens", "initial_state", "a_log", "dt_bias"),
    ("dQ", "dK", "dV", "dG", "dBeta", "d_initial_state", "d_a_log", "d_dt_bias"),
    DeltaGradients,
    gdn_plans,
    delta_shapes,
    DSL_FLOOR,
)
GDN2 = Family(
    "gdn2",
    Gdn2Config,
    ("q", "k", "v", "g", "beta", "w", "cu_seqlens", "initial_state", "a_log", "dt_bias"),
    ("dQ", "dK", "dV", "dG", "dBeta", "dW", "d_initial_state", "d_a_log", "d_dt_bias"),
    Gdn2Gradients,
    gdn2_plans,
    partial(delta_shapes, channel_gate=True, channel_beta=True),
    DSL_FLOOR,
)
GDP = Family(
    "gdp",
    GatedDeltaProductConfig,
    ("q", "k", "v", "g", "beta", "cu_seqlens", "initial_state", "a_log", "dt_bias"),
    ("dQ", "dK", "dV", "dG", "dBeta", "d_initial_state", "d_a_log", "d_dt_bias"),
    DeltaGradients,
    gdp_plans,
    delta_shapes,
    DSL_FLOOR,
)
MAMBA2 = Family(
    "mamba2",
    Mamba2Config,
    ("v", "g", "a", "k", "q", "cu_seqlens", "d", "dt_bias", "z", "initial_state"),
    ("dV", "dG", "dA", "dK", "dQ", "dD", "d_dt_bias", "dZ", "d_initial_state"),
    Mamba2Gradients,
    mamba2_plans,
    mamba2_shapes,
    DSL_FLOOR,
)
FAMILIES = {family.config: family for family in (KDA, GDN, GDN2, GDP, MAMBA2)}


def validate_inputs(family, values, attributes):
    g, k, cu = values["g"], values["k"], values["cu_seqlens"]
    value = values["v"] if values.get("v") is not None else values["dO"]
    if g.ndim < 2 or k.ndim != 3 or value.ndim != 3 or cu.ndim != 1 or cu.shape[0] < 2:
        raise ValueError("linear attention requires THD q/k/v and rank-one cu_seqlens with at least two entries")
    total, heads = g.shape[:2]
    dk, dv, batch = k.shape[-1], value.shape[-1], cu.shape[0] - 1
    groups = [values[name].shape[1] for name in ("q", "k", "v") if values.get(name) is not None and values[name].ndim == 3]
    if min(total, heads, dk, dv, *groups) <= 0:
        raise ValueError("linear attention requires positive token, head, and sequence counts")
    if total >= 2**31 or batch * heads >= 2**31:
        raise ValueError("linear attention token and scheduler counts must fit signed int32")
    for name, shape in family.shapes(total, heads, dk, dv, batch, attributes).items():
        port = values.get(name)
        if port is not None and (port.ndim != len(shape) or any(want is not None and got != want for got, want in zip(port.shape, shape))):
            raise ValueError(f"{name} must have shape {tuple('*' if want is None else want for want in shape)}; got {port.shape}")
    if values.get("d") is not None and values["d"].shape not in ((heads,), (heads, dv)):
        raise ValueError("D must have shape [heads] or [heads, value_dim]")
    cadence = attributes.get("checkpoint_every_n_tokens") or 0
    if not isinstance(cadence, Integral) or isinstance(cadence, bool) or not 0 <= cadence < 2**31:
        raise ValueError("checkpoint_every_n_tokens must be a nonnegative integer fitting signed int32")
    bound = attributes.get("gate_lower_bound")
    if bound is not None and not -5 <= bound < 0:
        raise ValueError("gate_lower_bound must be in [-5, 0)")
    scale = attributes.get("scale")
    if scale is not None and not math.isfinite(scale):
        raise ValueError("scale must be finite")
    dt_min, dt_max = attributes.get("dt_min", 0.0), attributes.get("dt_max")
    if not math.isfinite(dt_min) or dt_min < 0 or (dt_max is not None and (math.isnan(dt_max) or dt_max < dt_min)):
        raise ValueError("dt bounds must satisfy 0 <= dt_min <= dt_max")


def target_device(arrays=()):
    from jax.extend import core as jax_extend_core

    from cudnn.frost.device import compute_capability

    placed = {d for x in arrays if isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer) for d in x.devices()}
    if len(placed) > 1:
        raise ValueError("all JAX linear-attention arrays must be on one GPU")

    # JIT may place a call elsewhere even when every operand is a captured array.
    trace_state = getattr(jax_extend_core, "get_opaque_trace_state", None)
    if trace_state is None:  # JAX 0.9.x exports this through jax.core.
        trace_state = jax.core.get_opaque_trace_state
    current_trace = trace_state()
    with jax.core.eval_context():
        tracing = current_trace != trace_state()

    default = jax.config.jax_default_device
    target = default if tracing else next(iter(placed), default)
    candidates = ()
    if target is None:
        candidates = jax.local_devices()
        target = candidates[0]
    if target.platform != "gpu":
        raise NotImplementedError(f"JAX linear attention requires a CUDA GPU; got {target.platform}")
    device = target.local_hardware_id
    capability = compute_capability(device)
    supported = {(10, 0), (10, 3), (10, 7)}
    if capability not in supported:
        raise NotImplementedError(f"JAX linear attention requires SM100, SM103 or SM107; got {capability}")
    if tracing and candidates:
        visible = {compute_capability(other.local_hardware_id) for other in candidates if other.platform == "gpu"}
        if len(visible & supported) > 1:
            raise ValueError(
                "JAX linear attention cannot choose between SM100, SM103 and SM107 under tracing; select the execution GPU with jax.default_device"
            )
    return device, f"sm_{capability[0]}{capability[1]}a"


@lru_cache(maxsize=128)
def build_call(family, summary, metadata, attributes, device, gpu_arch):
    from cudnn.frost.device import build_device

    if error := cutedsl_requirement_error("JAX linear attention", floor=family.dsl_floor):
        raise ImportError(error)
    engine, build, make_launcher = family.plans(summary)
    data_types = dict(
        float16=cudnn.data_type.HALF,
        bfloat16=cudnn.data_type.BFLOAT16,
        float32=cudnn.data_type.FLOAT,
        int32=cudnn.data_type.INT32,
        int64=cudnn.data_type.INT64,
    )
    graph = cudnn.pygraph()
    tensors = {}
    for name, shape, dtype in metadata:
        if dtype not in data_types:
            raise ValueError(f"unsupported linear-attention dtype: {dtype}")
        tensors[name] = graph.tensor(shape, data_type=data_types[dtype], name=name)
    getattr(graph, family.node + ("_summary" if summary else "") + ("_bwd" if "dO" in tensors else ""))(**tensors, **dict(attributes))
    node = graph.nodes[0]
    for name, tensor in node.outputs.items():
        source = tensors.get(OUTPUT_SOURCES.get(name))
        tensor.set_output(True).set_data_type(source.get_data_type() if source is not None else cudnn.data_type.FLOAT)
    input_names, output_names = tuple(node.inputs), tuple(node.outputs)
    with build_device(device):
        graph.validate()
        engine().check_support(graph)
        plan = build(graph)
        launcher = make_launcher(plan, input_names + output_names)

    reverse_dtype = {v: k for k, v in data_types.items()}
    shapes = tuple(jax.ShapeDtypeStruct(tuple(t.dim), reverse_dtype[t.get_data_type()]) for t in node.outputs.values())
    workspace = jax.ShapeDtypeStruct((plan.workspace_bytes(),), jnp.uint8)
    initialized = {i: zeros_init for i, name in enumerate(output_names) if name == "state_checkpoints"}

    invoke = call(
        launcher,
        output_shape_dtype=shapes + (workspace,),
        initialized_outputs=initialized,
        use_static_tensors=True,
        compile_options=f"--gpu-arch={gpu_arch}",
    )
    return invoke, input_names, output_names


def execute(family, values, attributes, summary=False):
    validate_inputs(family, values, attributes)
    if summary:
        for name in ("initial_state", "d_final_state"):
            state = values.get(name)
            if state is not None and state.dtype != jnp.float32:
                raise ValueError(f"{name} must have dtype float32 for linear-attention summaries; got {state.dtype}")
    metadata = tuple((name, tuple(value.shape), np.dtype(value.dtype).name) for name, value in values.items() if value is not None)
    invoke, inputs, outputs = build_call(family, summary, metadata, tuple(attributes.items()), *target_device(values.values()))
    return dict(zip(outputs, invoke(*(values[name] for name in inputs))[:-1]))


def forward(primals, config):
    family = FAMILIES[type(config)]
    results = execute(family, dict(zip(family.primals, primals)), asdict(config))
    return results["O"], results.get("final_state"), Residual(primals, results.get("state_checkpoints"), results.get("O_pre"), config)


def backward(family, residual, doutput, d_final_state):
    primals, config = residual.primals, residual.config
    if not isinstance(config, family.config):
        raise ValueError(f"{family.node} backward requires a matching forward residual; got {type(config).__name__}")
    values = dict(zip(family.primals, primals))
    q, v, cu, state = values["q"], values["v"], values["cu_seqlens"], values["initial_state"]
    expected = (q.shape[0], max(q.shape[1], v.shape[1]), v.shape[2])
    if doutput.shape != expected or doutput.dtype != q.dtype:
        raise ValueError(f"doutput must have shape {expected} and dtype {q.dtype}")
    if d_final_state is not None:
        if not config.output_final_state:
            raise ValueError("d_final_state requires output_final_state=True in forward")
        shape = (cu.shape[0] - 1, expected[1], v.shape[2], q.shape[2])
        if d_final_state.shape != shape or d_final_state.dtype != (state.dtype if state is not None else jnp.float32):
            raise ValueError("d_final_state must match the forward final state shape and dtype")
    attributes = asdict(config)
    attributes.pop("output_final_state")
    attributes.pop("output_pre_gate", None)
    attributes.pop("enable_gate_decay_split", None)
    attributes["checkpoint_every_n_tokens"] = config.checkpoint_every_n_tokens or None
    values.update(dO=doutput, d_final_state=d_final_state, state_checkpoints=residual.checkpoints, O_pre=residual.pre_gate)
    results = execute(family, values, attributes)
    return family.result(*(results.get(name) for name in family.gradients))


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def differentiable(primals, config):
    return forward(primals, config)[:2]


def vjp_forward(primals, config):
    o, fs, residual = forward(primals, config)
    return (o, fs), residual


def vjp_backward(config, residual, cotangents):
    family = FAMILIES[type(config)]
    grads = backward(family, residual, cotangents[0], cotangents[1])
    boundaries = family.primals.index("cu_seqlens")
    return ((*grads[:boundaries], None, *grads[boundaries:]),)


differentiable.defvjp(vjp_forward, vjp_backward)


def kimi_delta_attention_fwd(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
    enable_gate_decay_split=False,
):
    """Return ``(output, final_state_or_None, residual)`` with the same options as ``kimi_delta_attention``.

    The optional gate-decay probe affects only private forward summaries. Pass the residual unchanged to backward.
    """
    config = KdaConfig(
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
        enable_gate_decay_split=enable_gate_decay_split,
    )
    return forward((q, k, v, g, beta, cu_seqlens, initial_state, a_log, dt_bias), config)


def kimi_delta_attention_bwd(residual, doutput, *, d_final_state=None):
    """Explicit first-order backward. State and gate parameter gradients are included."""
    return backward(KDA, residual, doutput, d_final_state)


def kimi_delta_attention(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
    enable_gate_decay_split=False,
):
    """KDA on packed THD arrays; return ``(output, final_state_or_None)``.

    Supports jit and first-order reverse-mode AD. cu_seqlens must start at zero,
    end at T, and be nondecreasing; these device values are not read on the host.
    Set enable_gate_decay_split=True (default False) to probe long, single-wave SM100 forward
    chains for skippable summary chunks. This requires safe gating, in-kernel Q/K normalization
    and sigmoid beta without doubling. Batch invariance and checkpoint output disable pruning.
    Options are static under jit. Forward AD, higher derivatives, vmap and
    distributed execution are not supported.
    """
    config = KdaConfig(
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
        enable_gate_decay_split=enable_gate_decay_split,
    )
    return differentiable((q, k, v, g, beta, cu_seqlens, initial_state, a_log, dt_bias), config)


def kimi_delta_attention_summary(
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    batch_invariant=False,
    gate_domain="log",
):
    """Return ``(final_state, transition)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, initial_state=initial_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        output_transition=True,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        gate_lower_bound=gate_lower_bound,
        batch_invariant=batch_invariant,
    )
    results = execute(KDA, values, attributes, summary=True)
    return results["final_state"], results["transition"]


def kimi_delta_attention_summary_bwd(
    q,
    k,
    g,
    beta,
    doutput,
    cu_seqlens,
    *,
    d_final_state=None,
    a_log=None,
    dt_bias=None,
    scale=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    batch_invariant=False,
    gate_domain="log",
):
    """Return ``(d_initial_state, transition_or_None)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(q=q, k=k, g=g, beta=beta, cu_seqlens=cu_seqlens, dO=doutput, d_final_state=d_final_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        output_transition=output_transition,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        gate_lower_bound=gate_lower_bound,
        batch_invariant=batch_invariant,
    )
    results = execute(KDA, values, attributes, summary=True)
    return results["d_initial_state"], results.get("transition")


def gated_delta_net_fwd(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
):
    """Return ``(output, final_state_or_None, residual)``; see the JAX linear-attention guide."""
    config = GdnConfig(
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
    )
    return forward((q, k, v, g, beta, cu_seqlens, initial_state, a_log, dt_bias), config)


def gated_delta_net_bwd(residual, doutput, *, d_final_state=None):
    """Explicit first-order backward. State and gate parameter gradients are included."""
    return backward(GDN, residual, doutput, d_final_state)


def gated_delta_net(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
):
    """GDN on packed THD arrays; return ``(output, final_state_or_None)``.

    Supports jit and first-order reverse-mode AD. cu_seqlens must start at zero,
    end at T, and be nondecreasing; these device values are not read on the host.
    Options are static under jit. Forward AD, higher derivatives, vmap and
    distributed execution are not supported.
    """
    config = GdnConfig(
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
    )
    return differentiable((q, k, v, g, beta, cu_seqlens, initial_state, a_log, dt_bias), config)


def gated_delta_net_summary(
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    gate_domain="log",
):
    """Return ``(final_state, transition)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, initial_state=initial_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        output_transition=True,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        batch_invariant=batch_invariant,
    )
    results = execute(GDN, values, attributes, summary=True)
    return results["final_state"], results["transition"]


def gated_delta_net_summary_bwd(
    q,
    k,
    g,
    beta,
    doutput,
    cu_seqlens,
    *,
    d_final_state=None,
    a_log=None,
    dt_bias=None,
    scale=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    gate_domain="log",
):
    """Return ``(d_initial_state, transition_or_None)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(q=q, k=k, g=g, beta=beta, cu_seqlens=cu_seqlens, dO=doutput, d_final_state=d_final_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        output_transition=output_transition,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        batch_invariant=batch_invariant,
    )
    results = execute(GDN, values, attributes, summary=True)
    return results["d_initial_state"], results.get("transition")


def gated_delta_net_v2_fwd(
    q,
    k,
    v,
    g,
    beta,
    w,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    beta_guard=False,
    safe_gate=False,
    gate_lower_bound=None,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
):
    """Return ``(output, final_state_or_None, residual)``; see the JAX linear-attention guide."""
    config = Gdn2Config(
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        beta_guard=beta_guard,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
    )
    return forward((q, k, v, g, beta, w, cu_seqlens, initial_state, a_log, dt_bias), config)


def gated_delta_net_v2_bwd(residual, doutput, *, d_final_state=None):
    """Explicit first-order backward. State and gate parameter gradients are included."""
    return backward(GDN2, residual, doutput, d_final_state)


def gated_delta_net_v2(
    q,
    k,
    v,
    g,
    beta,
    w,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    beta_guard=False,
    safe_gate=False,
    gate_lower_bound=None,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
):
    """GDN-2 on packed THD arrays; return ``(output, final_state_or_None)``.

    Supports jit and first-order reverse-mode AD. cu_seqlens must start at zero,
    end at T, and be nondecreasing; these device values are not read on the host.
    Options are static under jit. Forward AD, higher derivatives, vmap and
    distributed execution are not supported.
    """
    config = Gdn2Config(
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        beta_guard=beta_guard,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
    )
    return differentiable((q, k, v, g, beta, w, cu_seqlens, initial_state, a_log, dt_bias), config)


def gated_delta_net_v2_summary(
    k,
    v,
    g,
    beta,
    w,
    cu_seqlens,
    *,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    beta_guard=False,
    safe_gate=False,
    batch_invariant=False,
    gate_domain="log",
    gate_lower_bound=None,
):
    """Return ``(final_state, transition)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(k=k, v=v, g=g, beta=beta, w=w, cu_seqlens=cu_seqlens, initial_state=initial_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        output_transition=True,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        beta_guard=beta_guard,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=gate_domain,
        batch_invariant=batch_invariant,
    )
    results = execute(GDN2, values, attributes, summary=True)
    return results["final_state"], results["transition"]


def gated_delta_net_v2_summary_bwd(
    q,
    k,
    g,
    beta,
    doutput,
    cu_seqlens,
    *,
    d_final_state=None,
    a_log=None,
    dt_bias=None,
    scale=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    beta_guard=False,
    safe_gate=False,
    batch_invariant=False,
    gate_domain="log",
    gate_lower_bound=None,
):
    """Return ``(d_initial_state, transition_or_None)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(q=q, k=k, g=g, beta=beta, cu_seqlens=cu_seqlens, dO=doutput, d_final_state=d_final_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        output_transition=output_transition,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        beta_guard=beta_guard,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=gate_domain,
        batch_invariant=batch_invariant,
    )
    results = execute(GDN2, values, attributes, summary=True)
    return results["d_initial_state"], results.get("transition")


def gated_delta_product_fwd(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    num_householder,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    qk_l2norm_eps=None,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
):
    """Return ``(output, final_state_or_None, residual)``; see the JAX linear-attention guide."""
    config = GatedDeltaProductConfig(
        num_householder=num_householder,
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        qk_l2norm_eps=qk_l2norm_eps,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
    )
    return forward((q, k, v, g, beta, cu_seqlens, initial_state, a_log, dt_bias), config)


def gated_delta_product_bwd(residual, doutput, *, d_final_state=None):
    """Explicit first-order backward. State and gate parameter gradients are included."""
    return backward(GDP, residual, doutput, d_final_state)


def gated_delta_product(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    num_householder,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    qk_l2norm_eps=None,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    checkpoint_every_n_tokens=0,
    gate_domain="log",
):
    """GDP on packed THD arrays; return ``(output, final_state_or_None)``.

    Supports jit and first-order reverse-mode AD. cu_seqlens must start at zero,
    end at T, and be nondecreasing; these device values are not read on the host.
    Options are static under jit. Forward AD, higher derivatives, vmap and
    distributed execution are not supported.
    """
    config = GatedDeltaProductConfig(
        num_householder=num_householder,
        output_final_state=output_final_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        qk_l2norm_eps=qk_l2norm_eps,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        batch_invariant=batch_invariant,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
    )
    return differentiable((q, k, v, g, beta, cu_seqlens, initial_state, a_log, dt_bias), config)


def gated_delta_product_summary(
    k,
    v,
    g,
    beta,
    cu_seqlens,
    *,
    num_householder,
    initial_state=None,
    a_log=None,
    dt_bias=None,
    use_qk_l2norm_in_kernel=False,
    qk_l2norm_eps=None,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    gate_domain="log",
):
    """Return ``(final_state, transition)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, initial_state=initial_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        num_householder=num_householder,
        output_transition=True,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        qk_l2norm_eps=qk_l2norm_eps,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        batch_invariant=batch_invariant,
    )
    results = execute(GDP, values, attributes, summary=True)
    return results["final_state"], results["transition"]


def gated_delta_product_summary_bwd(
    q,
    k,
    g,
    beta,
    doutput,
    cu_seqlens,
    *,
    num_householder,
    d_final_state=None,
    a_log=None,
    dt_bias=None,
    scale=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    qk_l2norm_eps=None,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    batch_invariant=False,
    gate_domain="log",
):
    """Return ``(d_initial_state, transition_or_None)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(q=q, k=k, g=g, beta=beta, cu_seqlens=cu_seqlens, dO=doutput, d_final_state=d_final_state, a_log=a_log, dt_bias=dt_bias)
    attributes = dict(
        num_householder=num_householder,
        output_transition=output_transition,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        qk_l2norm_eps=qk_l2norm_eps,
        use_beta_sigmoid=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        batch_invariant=batch_invariant,
    )
    results = execute(GDP, values, attributes, summary=True)
    return results["d_initial_state"], results.get("transition")


def mamba2_fwd(
    x,
    dt,
    A,
    B,
    C,
    cu_seqlens,
    *,
    D=None,
    dt_bias=None,
    z=None,
    initial_state=None,
    output_final_state=False,
    checkpoint_every_n_tokens=0,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
):
    """Return ``(output, final_state_or_None, residual)``; see the JAX linear-attention guide."""
    config = Mamba2Config(
        output_final_state=output_final_state,
        output_pre_gate=z is not None,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=dt_max,
        batch_invariant=batch_invariant,
    )
    return forward((x, dt, A, B, C, cu_seqlens, D, dt_bias, z, initial_state), config)


def mamba2_bwd(residual, doutput, *, d_final_state=None):
    """Explicit first-order backward. State and parameter gradients are included."""
    return backward(MAMBA2, residual, doutput, d_final_state)


def mamba2(
    x,
    dt,
    A,
    B,
    C,
    cu_seqlens,
    *,
    D=None,
    dt_bias=None,
    z=None,
    initial_state=None,
    output_final_state=False,
    checkpoint_every_n_tokens=0,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
):
    """Mamba-2 SSD on packed THD arrays; return ``(output, final_state_or_None)``.

    Supports jit and first-order reverse-mode AD. cu_seqlens must start at zero,
    end at T, and be nondecreasing; these device values are not read on the host.
    Options are static under jit. Forward AD, higher derivatives, vmap and
    distributed execution are not supported.
    """
    config = Mamba2Config(
        output_final_state=output_final_state,
        output_pre_gate=z is not None,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=dt_max,
        batch_invariant=batch_invariant,
    )
    return differentiable((x, dt, A, B, C, cu_seqlens, D, dt_bias, z, initial_state), config)


def mamba2_summary(
    x,
    dt,
    A,
    B,
    cu_seqlens,
    *,
    initial_state=None,
    dt_bias=None,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
):
    """Return ``(final_state, transition)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(k=B, v=x, g=dt, a=A, cu_seqlens=cu_seqlens, initial_state=initial_state, dt_bias=dt_bias)
    attributes = dict(output_transition=True, dt_softplus=dt_softplus, dt_min=dt_min, dt_max=dt_max, batch_invariant=batch_invariant)
    results = execute(MAMBA2, values, attributes, summary=True)
    return results["final_state"], results["transition"]


def mamba2_summary_bwd(
    doutput,
    dt,
    A,
    C,
    cu_seqlens,
    *,
    d_final_state=None,
    dt_bias=None,
    output_transition=False,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
):
    """Return ``(d_initial_state, transition_or_None)`` of every sequence; see the JAX linear-attention guide."""
    values = dict(q=C, k=C, g=dt, a=A, cu_seqlens=cu_seqlens, dO=doutput, d_final_state=d_final_state, dt_bias=dt_bias)
    attributes = dict(output_transition=output_transition, dt_softplus=dt_softplus, dt_min=dt_min, dt_max=dt_max, batch_invariant=batch_invariant)
    results = execute(MAMBA2, values, attributes, summary=True)
    return results["d_initial_state"], results.get("transition")
