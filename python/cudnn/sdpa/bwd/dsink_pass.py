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

from .prepared import BwdLaunchSpec, Operand, PreparedBwdLaunch

ROLES = ("o", "do", "stats", "sink", "dsink", "seq_q", "ragged_o", "ragged_do", "ragged_stats")
ATTRIBUTES = ("o", "do", "stats", "sink_token", "dsink", "seq_len_q", "ragged_o", "ragged_do", "ragged_stats")
_WORKSPACE_ALIGNMENT = 256


def _span(shape, strides):
    return 0 if not math.prod(shape) else 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))


def _dtype_name(torch_dtype) -> str:
    return str(torch_dtype).split(".")[-1]


class SinkGradLaunch:
    """A row's prepared launch followed by the dSink pass. The native ordered lane would skip the pass, so it is off."""

    ordered_lane = False

    def __init__(self, main, sink_pass, offset):
        self.main = main
        self.sink_pass = sink_pass
        self.offset = offset

    @property
    def spec(self):
        return self.main.spec

    @property
    def reads_runtime_scale(self) -> bool:
        return self.main.reads_runtime_scale

    def execute(self, pack, workspace_ptr, stream, stream_int):
        self.main.execute(pack, workspace_ptr, stream, stream_int)
        self.sink_pass.execute(pack, workspace_ptr + self.offset, stream, stream_int)


def build_launch(facts, ports, stats_geom, ragged, main, main_workspace_bytes, device_index):
    """``(launch, total_workspace_bytes)``: ``main`` (the row's ``PreparedBwdLaunch``) then the dSink pass.

    ``ports``: the analyzer's ``{name: (dim, stride)}``; ``ragged``: ``engines._ragged_ports`` over O / dO / Stats."""
    from cudnn.sdpa import graph_analyzer as ga

    from .kernels.dsink_pass import compile_pass, workspace_layout

    b, h, s = int(facts.b), int(facts.h_q), int(facts.s_q)
    thd = bool(facts.thd)
    io = ga.to_torch_dtype(facts.dtype)
    tokens = min(b * s, int(facts.max_total_seq_len_q)) if thd and facts.max_total_seq_len_q else b * s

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
    return SinkGradLaunch(main, PreparedBwdLaunch(spec, binding), offset), offset + workspace
