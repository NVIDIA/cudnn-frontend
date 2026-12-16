# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared attention-sink gradient for backward rows whose chains do not compute one.

A row declaring ``Capabilities.dsink_pass`` serves sink graphs with its unchanged chain: Stats from a sink forward already
hold the sink's term, so ``P = exp(S - Stats)`` and ``dS = P (dP - rowsum(dO * O))`` give the right dQ / dK / dV. The
lowering builds the row's adapter without the sink ports and runs :func:`build_launch`'s fixed-order pass
(``kernels/dsink_pass.py``) after the row's launch, on the same stream, from the workspace past the row's carve.
"""

import math
from types import SimpleNamespace

from .prepared import BwdLaunchSpec, Operand, PreparedBwdLaunch, _address_runs, _gradients_overlap

ROLES = ("o", "do", "stats", "sink", "dsink", "seq_q", "ragged_o", "ragged_do", "ragged_stats")
# The partials grid is (chunks, H_q): H_q rides grid.y.
MAX_HEADS = 65535
# Tokens per partials CTA; the kernel's token cursors are int32, through the last chunk's end.
CHUNK_TOKENS = 64
ATTRIBUTES = ("o", "do", "stats", "sink_token", "dsink", "seq_len_q", "ragged_o", "ragged_do", "ragged_stats")
_WORKSPACE_ALIGNMENT = 256


def _span(shape, strides):
    return 0 if not math.prod(shape) else 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))


def _dtype_name(torch_dtype) -> str:
    return str(torch_dtype).split(".")[-1]


def _tokens(facts) -> int:
    b, s = int(facts.b), int(facts.s_q)
    total = int(facts.max_total_seq_len_q or 0) if facts.thd else 0
    return min(b * s, total) if total else b * s


def uses_pass(capabilities, facts) -> bool:
    """Whether a row lowers this graph's sink / dSink through the pass (``Capabilities.dsink_pass``)."""
    mode = capabilities.dsink_pass
    return bool(facts.has_sink) and (mode == "always" or (mode == "deterministic" and bool(facts.deterministic)))


def port_mismatch(facts):
    """Why the pass cannot serve this graph's sink / dSink ports (None = served). The analyzer checks sink_token's shape
    and dtype; the pass also writes one FP32 per query head through dSink's head stride."""
    import cudnn

    h = int(facts.h_q)
    if h > MAX_HEADS:
        return f"the dSink pass serves H_q <= {MAX_HEADS}; got {h}"
    tokens = _tokens(facts)
    if -(-tokens // CHUNK_TOKENS) * CHUNK_TOKENS > 2**31 - 1:
        return f"the dSink pass serves fewer than 2**31 query tokens; got {tokens}"
    if facts.has_sink and h > 1 and int(facts.sink_t.get_stride()[1]) < 0:
        return "sink_token needs a non-negative head stride"
    if not facts.has_dsink:
        return None
    t = facts.dsink_t
    if tuple(t.get_dim()) != (1, h, 1, 1):
        return f"dSink_token must be (1, H_q, 1, 1); got {tuple(t.get_dim())}"
    if t.get_data_type() != cudnn.data_type.FLOAT:
        return f"dSink_token must be float32; got {t.get_data_type()}"
    if h > 1 and int(t.get_stride()[1]) <= 0:
        return "dSink_token needs a positive head stride (one FP32 per query head)"
    return None


class SinkGradLaunch:
    """A row's prepared launch followed by the dSink pass. The native ordered lane would skip the pass, so it is off."""

    ordered_lane = False

    def __init__(self, main, sink_pass, offset, gradients):
        self.main = main
        self.sink_pass = sink_pass
        self.offset = offset
        # The main chain writes these outputs before the pass writes dSink and uses its scratch.
        self._gradients = gradients
        self._dsink_slot = sink_pass.spec.roles.index("dsink")
        self._dsink_operand = sink_pass.spec.operands[self._dsink_slot]
        self._gradient_indices = None

    @property
    def spec(self):
        return self.main.spec

    @property
    def reads_runtime_scale(self) -> bool:
        return self.main.reads_runtime_scale

    def execute(self, pack, workspace_ptr, stream, stream_int):
        # Bind the pass first, against the whole caller workspace: a bad sink / dSink binding is refused before the
        # main chain writes any gradient, and no pass operand may sit in the main chain's scratch.
        whole = (workspace_ptr, self.offset + self.sink_pass.spec.workspace_bytes)
        frame = self.sink_pass.bind(pack, workspace_ptr + self.offset, stream_int, workspace_guard=whole)
        self._check_gradients(pack, workspace_ptr + self.offset, frame[self._dsink_slot])
        self.main.execute(pack, workspace_ptr, stream, stream_int)
        self.sink_pass.spec.fn(*frame)

    def _check_gradients(self, pack, scratch_ptr, dsink_ptr):
        """Guard the pass's scratch and dSink against the main chain's outputs before either launch."""
        from cudnn.sdpa.fwd.prepared import facts_of_roles

        scratch_bytes = self.sink_pass.spec.workspace_bytes
        dsink = (dsink_ptr, self._dsink_operand.span * self._dsink_operand.itemsize, self._dsink_operand)
        if self._gradient_indices is None:
            self._gradient_indices = [pack.index_of(uid) for _, uid, _, _ in self._gradients]
        for (name, _, op, ragged), f in zip(self._gradients, facts_of_roles(pack, self._gradient_indices)):
            extent = (min(op.span, f.span) if f.span >= 0 else op.span) * op.itemsize
            if scratch_bytes > 0 and f.ptr < scratch_ptr + scratch_bytes and scratch_ptr < f.ptr + extent:
                raise ValueError(f"sdpa_bwd_dsink_pass: caller workspace overlaps {name}")
            if ragged:
                # Device-resident origins can move runs away from their declared batch stride.
                # Use the observed span, or the main operand's physical capacity if the address has no span.
                extent = f.span * op.itemsize if f.span >= 0 else extent
                overlaps = extent > 0 and f.ptr < dsink[0] + dsink[1] and dsink[0] < f.ptr + extent
            else:
                overlaps = extent > 0 and _gradients_overlap(dsink, (f.ptr, extent, op))
                if overlaps:
                    block, period = _address_runs(op)
                    if period:
                        delta = (dsink_ptr - f.ptr) % period
                        # A finite dSink span may fit inside one gradient gap even when the two periods differ.
                        overlaps = not (block <= delta and delta + dsink[1] <= period)
            if overlaps:
                raise ValueError(f"sdpa_bwd_dsink_pass: dsink overlaps {name}")


def build_launch(facts, ports, stats_geom, ragged, main, main_workspace_bytes, device_index):
    """``(launch, total_workspace_bytes)``: ``main`` (the row's ``PreparedBwdLaunch``) then the dSink pass.

    ``ports``: the analyzer's ``{name: (dim, stride)}``; ``ragged``: ``engines._ragged_ports`` over O / dO / Stats."""
    from cudnn.sdpa import graph_analyzer as ga

    from .kernels.dsink_pass import compile_pass, workspace_layout

    b, h, s = int(facts.b), int(facts.h_q), int(facts.s_q)
    thd = bool(facts.thd)
    io = ga.to_torch_dtype(facts.dtype)
    tokens = _tokens(facts)

    def port(name, dim, stride, dtype, itemsize, ragged_key):
        """``(operand, (span, stride_b, stride_h, stride_s, multiplier))`` of one row-addressed port."""
        if thd:
            dim, stride = (1, dim[1], tokens, dim[3]), (max(tokens, 1) * stride[2], stride[1], stride[2], stride[3])
        span = _span(dim, stride)
        bound = ragged.get(ragged_key)
        min_span = min(span, 1) if bound is not None and (ragged_key != "stats" or int(stride[1]) == 1) else -1
        op = Operand(dtype, tuple(dim), tuple(stride), span, itemsize, itemsize, min_span=min_span)
        return op, (span, int(stride[0]), int(stride[1]), int(stride[2]), bound[2] if bound is not None else 1)

    o_op, o_geo = port("o", *ports["o"], _dtype_name(io), io.itemsize, "o")
    do_op, do_geo = port("dO", *ports["dO"], _dtype_name(io), io.itemsize, "do")
    st_op, st_geo = port("stats", *stats_geom, "float32", 4, "stats")
    sink_dim, sink_stride = tuple(facts.sink_t.get_dim()), tuple(facts.sink_t.get_stride())
    dsink_dim, dsink_stride = tuple(facts.dsink_t.get_dim()), tuple(facts.dsink_t.get_stride())
    sink_op = Operand("float32", sink_dim, sink_stride, _span(sink_dim, sink_stride), 4, 4)
    dsink_op = Operand("float32", dsink_dim, dsink_stride, _span(dsink_dim, dsink_stride), 4, 4)
    seq_q = facts.padded and facts.seq_q_t is not None
    if thd and not seq_q:
        raise NotImplementedError("dSink pass: a THD graph without per-sequence Q lengths")
    seq_op = Operand("int32", (b,), (1,), b, 4, 4) if seq_q else None
    ragged_dtypes = []
    ragged_ops = []
    for key in ("o", "do", "stats"):
        bound = ragged.get(key) if thd else None
        name = None if bound is None else _dtype_name(bound[1])
        width = 8 if name == "int64" else 4
        ragged_dtypes.append(name)
        ragged_ops.append(None if name is None else Operand(name, (b + 1,), (1,), b + 1, width, width))

    geo = (b, h, s, int(facts.d_v), tokens, thd, o_geo, do_geo, st_geo, int(sink_stride[1]), int(dsink_stride[1]))
    spans = (o_op.span, do_op.span, st_op.span, sink_op.span, dsink_op.span)
    compiled = compile_pass(geo, spans, _dtype_name(io), seq_q, tuple(ragged_dtypes))
    from cudnn.frost.compiled_cache import positional_entry

    fn = positional_entry(compiled)
    if fn is None:
        raise NotImplementedError("dSink pass requires a positional tvm-ffi entry")
    workspace = workspace_layout(h, tokens, b, thd)[2]
    spec = BwdLaunchSpec(
        compiled,
        fn,
        (o_op, do_op, st_op, sink_op, dsink_op, seq_op, *ragged_ops),
        workspace,
        device_index,
        1.0,
        "sdpa_bwd_dsink_pass",
        roles=ROLES,
        attributes=ATTRIBUTES,
        scale_log2=False,
        native_binding=False,
    )
    binding = SimpleNamespace(
        o=facts.o_t,
        do=facts.do_t,
        stats=facts.stats_t,
        sink_token=facts.sink_t,
        dsink=facts.dsink_t,
        seq_len_q=facts.seq_q_t if seq_q else None,
        ragged_o=ragged["o"][0] if ragged_ops[0] is not None else None,
        ragged_do=ragged["do"][0] if ragged_ops[1] is not None else None,
        ragged_stats=ragged["stats"][0] if ragged_ops[2] is not None else None,
    )
    offset = -(-int(main_workspace_bytes) // _WORKSPACE_ALIGNMENT) * _WORKSPACE_ALIGNMENT
    gradients = []
    for name, t in (("dq", facts.dq_t), ("dk", facts.dk_t), ("dv", facts.dv_t), ("dbias", facts.dbias_t)):
        if t is not None:
            dtype = ga.to_torch_dtype(t.get_data_type())
            dim, stride = tuple(t.get_dim()), tuple(t.get_stride())
            op = Operand(_dtype_name(dtype), dim, stride, _span(dim, stride), dtype.itemsize, dtype.itemsize)
            ragged_gradient = getattr(t, "ragged_offset", None) is not None
            if ragged_gradient:
                # The main operand includes the physical token capacity, including gaps beyond the graph rectangle.
                op = main.spec.operands[main.spec.roles.index(name)]
            gradients.append((name, t.get_uid(), op, ragged_gradient))
    return SinkGradLaunch(main, PreparedBwdLaunch(spec, binding), offset, tuple(gradients)), offset + workspace
