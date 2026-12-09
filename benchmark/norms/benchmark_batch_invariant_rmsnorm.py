# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure the batch-invariant RMSNorm forward against other RMSNorm implementations.

    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --hidden 4096 7168 --rows 1 64 1024 16384
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --impls cudnn_bi flashinfer --csv rmsnorm.csv
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --residual --hidden 4096 --rows 1 1024 16384
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --quant fp8 [--residual] --hidden 4096
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --quant nvfp4 [--residual] --hidden 4096
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --quant nvfp4 --residual --y-out --both-sf-layouts
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --quant nvfp4_b32 [--residual] --hidden 4096
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --pdl --impls cudnn_bi flashinfer --rows 1 64
    python benchmark/norms/benchmark_batch_invariant_rmsnorm.py --quant fp8_block128 --residual --fp32-sum --hidden 4096

Implementations:

- ``cudnn_bi``: the graph with the ``BATCH_INVARIANT`` numerical note (the reference of every ratio).
- ``cudnn_frost``: the same graph without the note (cuDNN Frontend's default engine choice).
- ``flashinfer``: ``flashinfer.norm.rmsnorm`` with ``enable_pdl=False`` (see ``--pdl``).

With ``--residual`` every implementation computes ``residual = x + residual; x = rmsnorm(residual)``
in place, as ``flashinfer.norm.fused_add_rmsnorm`` does: the cuDNN graphs add ``x`` and ``residual``
and bind the sum to the residual's buffer and Y to ``x``'s, and ``flashinfer`` is ``fused_add_rmsnorm``
with ``enable_pdl=False``. The cuDNN graphs normalize the sum rounded to the input dtype; with ``--fp32-sum`` they
normalize the FP32 sum, as ``fused_add_rmsnorm`` does, and store it through a pointwise identity.

With ``--quant fp8`` every implementation writes ``fp8_e4m3(rmsnorm(x) / scale)`` (after the residual add
with ``--residual``), as ``flashinfer.norm.rmsnorm_quant`` and ``fused_add_rmsnorm_quant`` do: the
cuDNN graphs multiply a virtual FP32 Y by the ``reciprocal`` of a one-element scale tensor into an FP8 output
(``--fp8-op div`` divides instead, the correctly rounded quotient), ``flashinfer`` is
the quantizing FlashInfer op with ``enable_pdl=False``, and ``cudnn_bi_unquantized`` is the
batch-invariant graph that stores Y in the input dtype instead, the cost of the same norm without the
quantization. With ``--quant nvfp4``, ``nvfp4_b32`` (NVFP4 over blocks of 32: E4M3 scales under the global scale),
``mxfp4`` or ``mxfp8`` the graphs end in ``block_scale_quantize`` of Y (with its ``global_scale`` input for the two NVFP4
recipes) with 128x4 scale bytes: ``flashinfer`` is ``rmsnorm_fp4quant`` / ``add_rmsnorm_fp4quant`` with swizzled scales
(``block_size=32, scale_format="e4m3"`` for ``nvfp4_b32``; none for MXFP8), ``cudnn_bi_unfused`` the batch-invariant
graph storing an FP32 Y followed by the batch-invariant quantizer of ``cudnn.ops`` (none for ``nvfp4_b32``), and
``cudnn_bi_unquantized`` as above. ``--y-out`` also stores Y in the input dtype, through a pointwise identity of the
virtual Y (FlashInfer's ``y_out``), and ``--both-sf-layouts`` also writes the scale bytes linear, through a second
quantize of Y whose codes are virtual (FlashInfer's ``output_both_sf_layouts``); FlashInfer offers both with the
residual add only. With ``--quant fp8_block128`` the graphs end in ``block_scale_quantize(Y, block_size=128)`` to E4M3
codes with FP32 scales laid out by column at a column stride of the row count rounded up to 4, and Y in the input dtype
is also an output; with ``--residual`` the sum is written over the residual, and ``flashinfer`` is
``fused_add_rmsnorm_fp8_block_quant``, which normalizes the FP32 sum as the cuDNN graphs do with ``--fp32-sum``.

All implementations of one hidden size share the weight and the rows; each row count takes the
leading rows. Every call is captured ``--calls`` times into one CUDA graph, which is replayed
``--replays`` times per round; rounds visit the implementations in rotating order and the report
gives the median time per call, the median of the per-round ratios to ``cudnn_bi``, and the
coefficient of variation of each implementation across rounds. Lock the SM and memory clocks before
quoting results. With ``--pdl`` the batch-invariant graphs set the rmsnorm's ``enable_pdl``, the batch-invariant
quantizers of ``cudnn.ops`` and ``flashinfer`` run with ``enable_pdl=True``, and ``cudnn_frost`` runs without it.
``cudnn_bi`` is checked for batch invariance: a sample of rows, run as a batch of their own, must
reproduce the bytes they got in the full batch.
"""

import argparse
import csv
import statistics
from functools import partial

import torch

import cudnn

_TORCH = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
#: ``--pdl``: every implementation launches with programmatic dependent launch (the batch-invariant graphs through the
#: rmsnorm's ``enable_pdl``; the other cuDNN graphs have no such launch and run without it).
_PDL = False


def _pdl(batch_invariant: bool) -> dict:
    return {"enable_pdl": True} if _PDL and batch_invariant else {}


#: ``--fp32-sum``: the residual graphs normalize the FP32 sum, which a pointwise identity stores rounded.
_FP32_SUM = False


def _residual_sum(graph, xt, rt, x):
    """``(the norm's input, the stored sum)`` of the residual add of ``xt`` and ``rt``."""
    total = graph.add(xt, rt)
    if not _FP32_SUM:
        total.set_output(True).set_data_type(x.dtype)
        return total, total
    stored = graph.identity(total)
    stored.set_output(True).set_data_type(x.dtype)
    return total, stored


def _graph(x, w, out, eps, batch_invariant):
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor_like(x)
    wt = graph.tensor_like(w.view(1, -1))
    et = graph.tensor_like(torch.full((1, 1), eps, dtype=torch.float32), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=et, **_pdl(batch_invariant))
    y.set_output(True).set_data_type(out.dtype)
    if batch_invariant:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    engine = graph.selected_engine.name if graph.selected_engine is not None else "backend"
    if batch_invariant and engine != "batch_invariant_rmsnorm":
        raise RuntimeError(f"BATCH_INVARIANT selected {engine!r}")
    workspace = torch.empty(graph.get_workspace_size(), device=x.device, dtype=torch.uint8)
    bindings = {xt: x, wt: w.view(1, -1), et: torch.full((1, 1), eps, dtype=torch.float32), y: out}
    return engine, partial(graph.execute, bindings, workspace)


def _flashinfer(x, w, out, eps):
    import flashinfer

    return "flashinfer", partial(flashinfer.norm.rmsnorm, x, w, eps, out=out, enable_pdl=_PDL)


def _add_graph(x, residual, w, eps, batch_invariant):
    """``residual = x + residual; x = rmsnorm(residual)`` in place, as one graph."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt, rt = graph.tensor_like(x), graph.tensor_like(residual)
    wt = graph.tensor_like(w.view(1, -1))
    et = graph.tensor_like(torch.full((1, 1), eps, dtype=torch.float32), name="epsilon")
    total, stored = _residual_sum(graph, xt, rt, x)
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=total, scale=wt, bias=None, epsilon=et, **_pdl(batch_invariant))
    y.set_output(True).set_data_type(x.dtype)
    if batch_invariant:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    engine = graph.selected_engine.name if graph.selected_engine is not None else "backend"
    if batch_invariant and engine != "batch_invariant_rmsnorm":
        raise RuntimeError(f"BATCH_INVARIANT selected {engine!r}")
    workspace = torch.empty(graph.get_workspace_size(), device=x.device, dtype=torch.uint8)
    bindings = {xt: x, rt: residual, wt: w.view(1, -1), et: torch.full((1, 1), eps, dtype=torch.float32), stored: residual, y: x}
    return engine, partial(graph.execute, bindings, workspace)


def _flashinfer_add(x, residual, w, eps):
    import flashinfer

    return "flashinfer", partial(flashinfer.norm.fused_add_rmsnorm, x, residual, w, eps, enable_pdl=_PDL)


def _quant_graph(x, residual, w, q, scale, eps, batch_invariant, op="mul_rcp"):
    """``q = fp8(rmsnorm(x) * reciprocal(scale))``, or with ``op="div"`` ``fp8(rmsnorm(x) / scale)``; with ``residual``, of
    ``residual = x + residual`` (in place) instead."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor_like(x)
    wt = graph.tensor_like(w.view(1, -1))
    et = graph.tensor_like(torch.full((1, 1), eps, dtype=torch.float32), name="epsilon")
    st = graph.tensor_like(scale.view(1, 1))
    bindings = {xt: x, wt: w.view(1, -1), et: torch.full((1, 1), eps, dtype=torch.float32), st: scale.view(1, 1)}
    norm_input = xt
    if residual is not None:
        rt = graph.tensor_like(residual)
        norm_input, stored = _residual_sum(graph, xt, rt, x)
        bindings.update({rt: residual, stored: residual})
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=norm_input, scale=wt, bias=None, epsilon=et, **_pdl(batch_invariant))
    qt = graph.div(y, st) if op == "div" else graph.mul(y, graph.reciprocal(st))
    qt.set_output(True).set_data_type(q.dtype)
    bindings[qt] = q
    if batch_invariant:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    engine = graph.selected_engine.name if graph.selected_engine is not None else "backend"
    if batch_invariant and engine != "batch_invariant_rmsnorm":
        raise RuntimeError(f"BATCH_INVARIANT selected {engine!r}")
    workspace = torch.empty(graph.get_workspace_size(), device=x.device, dtype=torch.uint8)
    return engine, partial(graph.execute, bindings, workspace)


def _flashinfer_quant(x, residual, w, q, scale, eps):
    import flashinfer

    if residual is None:
        return "flashinfer", partial(flashinfer.norm.rmsnorm_quant, q, x, w, scale, eps, enable_pdl=_PDL)
    return "flashinfer", partial(flashinfer.norm.fused_add_rmsnorm_quant, q, x, residual, w, scale, eps, enable_pdl=_PDL)


def _unquantized(x, residual, w, q, scale, eps):
    """The batch-invariant graph without the quantization: Y stored in the input dtype."""
    if residual is None:
        return _graph(x, w, torch.empty_like(x), eps, batch_invariant=True)
    return _add_graph(x, residual, w, eps, batch_invariant=True)


#: ``--quant`` block recipes: quantize block size, code and scale dtypes of the graph.
_BLOCK = {
    "nvfp4": (16, cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3),
    "nvfp4_b32": (32, cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3),
    "mxfp4": (32, cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E8M0),
    "mxfp8": (32, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E8M0),
}
#: Block recipes with E4M3 scales under the quantize's global_scale input.
_NVFP4 = ("nvfp4", "nvfp4_b32")


def _block_buffers(x, recipe, y_out=False, both_sf_layouts=False):
    """``(codes, 128x4 scale bytes, linear scale bytes or None, Y in x's dtype or None)``: the buffers of a block-scaled Q
    of ``x``'s rows."""
    from cudnn.quantize.batch_invariant.layout import sf_numel

    block, code_dtype, _ = _BLOCK[recipe]
    width = x.shape[1] // 2 if code_dtype == cudnn.data_type.FP4_E2M1 else x.shape[1]
    q = torch.empty((x.shape[0], width), dtype=torch.uint8, device=x.device)
    sf = torch.empty(sf_numel(x.shape[0], x.shape[1], block, "128x4"), dtype=torch.uint8, device=x.device)
    sf_linear = torch.empty((x.shape[0], x.shape[1] // block), dtype=torch.uint8, device=x.device) if both_sf_layouts else None
    return q, sf, sf_linear, torch.empty_like(x) if y_out else None


def _block_graph(x, residual, w, q, scale, eps, batch_invariant, recipe):
    """``q, sf = block_scale_quantize(rmsnorm(x)[, global_scale=gs])`` with 128x4 scales (``scale`` is the NVFP4 global
    scale); with ``residual``, of ``residual = x + residual`` (in place) instead. ``q`` holds the buffers of
    :func:`_block_buffers`: with linear scale bytes, a second quantize of Y with virtual codes writes them; with a Y, a
    pointwise identity of the virtual Y stores it."""
    block, code_dtype, sf_dtype = _BLOCK[recipe]
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor_like(x)
    wt = graph.tensor_like(w.view(1, -1))
    et = graph.tensor_like(torch.full((1, 1), eps, dtype=torch.float32), name="epsilon")
    bindings = {xt: x, wt: w.view(1, -1), et: torch.full((1, 1), eps, dtype=torch.float32)}
    norm_input = xt
    if residual is not None:
        rt = graph.tensor_like(residual)
        norm_input, stored = _residual_sum(graph, xt, rt, x)
        bindings.update({rt: residual, stored: residual})
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=norm_input, scale=wt, bias=None, epsilon=et, **_pdl(batch_invariant))
    st = None
    if recipe in _NVFP4:
        st = graph.tensor_like(scale.view(1, 1))
        bindings[st] = scale.view(1, 1)
    qt, sft = graph.block_scale_quantize(y, block_size=block, global_scale=st)
    qt.set_output(True).set_data_type(code_dtype)
    sft.set_output(True).set_data_type(sf_dtype).set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    bindings.update({qt: q[0], sft: q[1]})
    if q[2] is not None:
        other, linear = graph.block_scale_quantize(y, block_size=block, global_scale=st)
        other.set_data_type(code_dtype)
        linear.set_output(True).set_data_type(sf_dtype)
        bindings[linear] = q[2]
    if q[3] is not None:
        copy = graph.identity(input=y)
        copy.set_output(True).set_data_type(x.dtype)
        bindings[copy] = q[3]
    if batch_invariant:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    engine = graph.selected_engine.name if graph.selected_engine is not None else "backend"
    if batch_invariant and engine != "batch_invariant_rmsnorm":
        raise RuntimeError(f"BATCH_INVARIANT selected {engine!r}")
    workspace = torch.empty(graph.get_workspace_size(), device=x.device, dtype=torch.uint8)
    return engine, partial(graph.execute, bindings, workspace)


def _fp8_block_buffers(x):
    """Code, column-major FP32 scale and Y buffers of the 1x128 FP8 graph over ``x``'s rows: the scales of row ``r`` of
    block ``b`` at ``b * round_up(rows, 4) + r``."""
    rows, hidden = x.shape
    sf = torch.empty((hidden // 128, -(-rows // 4) * 4), dtype=torch.float32, device=x.device)
    return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device), sf, torch.empty_like(x)


def _fp8_block_graph(x, residual, w, q, scale, eps, batch_invariant):
    """``q, sf = block_scale_quantize(y, block_size=128)`` to E4M3 codes and column-major FP32 scales, with ``y =
    rmsnorm(x)`` in the input dtype also an output; with ``residual``, of ``residual = x + residual`` (in place, the FP32
    sum with ``--fp32-sum``) instead.
    ``q`` holds the code, scale and Y buffers (:func:`_fp8_block_buffers`)."""
    codes, sf, normed = q
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor_like(x)
    wt = graph.tensor_like(w.view(1, -1))
    et = graph.tensor_like(torch.full((1, 1), eps, dtype=torch.float32), name="epsilon")
    bindings = {xt: x, wt: w.view(1, -1), et: torch.full((1, 1), eps, dtype=torch.float32)}
    norm_input = xt
    if residual is not None:
        rt = graph.tensor_like(residual)
        norm_input, stored = _residual_sum(graph, xt, rt, x)
        bindings.update({rt: residual, stored: residual})
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=norm_input, scale=wt, bias=None, epsilon=et, **_pdl(batch_invariant))
    y.set_output(True).set_data_type(x.dtype)
    qt, sft = graph.block_scale_quantize(y, block_size=128)
    qt.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
    sft.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([x.shape[0], x.shape[1] // 128]).set_stride([1, sf.shape[1]])
    bindings.update({y: normed, qt: codes, sft: sf})
    if batch_invariant:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    engine = graph.selected_engine.name if graph.selected_engine is not None else "backend"
    if batch_invariant and engine != "batch_invariant_rmsnorm":
        raise RuntimeError(f"BATCH_INVARIANT selected {engine!r}")
    workspace = torch.empty(graph.get_workspace_size(), device=x.device, dtype=torch.uint8)
    return engine, partial(graph.execute, bindings, workspace)


def _flashinfer_fp8_block(x, residual, w, q, scale, eps):
    import flashinfer

    if residual is None:
        raise RuntimeError("FlashInfer fuses the 1x128 FP8 quantization with the residual add only")
    codes, sf, normed = q
    return "flashinfer", partial(flashinfer.norm.fused_add_rmsnorm_fp8_block_quant, codes, sf, normed, x, residual, w, eps, enable_pdl=_PDL)


def _check_fp8_block_rows(x, residual, w, eps):
    """``_check_rows`` for the 1x128 FP8 graph, on copies: the codes, the scales and Y of the sampled rows and, with a
    residual, the sum."""
    rows = torch.linspace(0, x.shape[0] - 1, min(x.shape[0], 16)).long().unique().to(x.device)
    results = []
    for index in (slice(None), rows):
        xs = x[index].clone()  # a copy even of the whole batch: the residual is updated in place
        rs = residual[index].clone() if residual is not None else None
        q = _fp8_block_buffers(xs)
        _fp8_block_graph(xs, rs, w, q, None, eps, True)[1]()
        results.append((q[0].view(torch.uint8), q[1][:, : xs.shape[0]].t(), q[2], rs))
    torch.cuda.synchronize()
    (q_full, sf_full, y_full, r_full), (q_alone, sf_alone, y_alone, r_alone) = results
    pairs = [(q_alone, q_full[rows]), (sf_alone, sf_full[rows]), (y_alone, y_full[rows])]
    pairs += [(r_alone, r_full[rows])] if residual is not None else []
    for got, ref in pairs:
        # Integers of the element size compare the bits of any view, a single strided scale included.
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[got.element_size()]
        if not torch.equal(got.view(bits), ref.view(bits)):
            raise RuntimeError("cudnn_bi is not batch invariant: rows run as their own batch differ from the full batch")


def _flashinfer_block(x, residual, w, q, scale, eps, recipe):
    import flashinfer

    if recipe == "mxfp8":
        raise RuntimeError("FlashInfer has no fused RMSNorm + MXFP8")
    block = _BLOCK[recipe][0]
    kwargs = dict(global_scale=scale if recipe in _NVFP4 else None, eps=eps, block_size=block, is_sf_swizzled_layout=True, enable_pdl=_PDL)
    if recipe == "nvfp4_b32":
        kwargs["scale_format"] = "e4m3"
    if residual is None:
        if q[2] is not None or q[3] is not None:
            raise RuntimeError("FlashInfer's rmsnorm_fp4quant writes neither y_out nor both scale layouts")
        y_fp4, sf = flashinfer.rmsnorm_fp4quant(x, w, **kwargs)
        return "flashinfer", partial(flashinfer.rmsnorm_fp4quant, x, w, y_fp4, sf, **kwargs)
    if q[2] is not None:
        kwargs.update(output_both_sf_layouts=True, block_scale_unswizzled=q[2].view(torch.float8_e4m3fn if recipe in _NVFP4 else torch.uint8))
    if q[3] is not None:
        kwargs["y_out"] = q[3]
    y_fp4, sf, *_ = flashinfer.add_rmsnorm_fp4quant(x, residual, w, **kwargs)
    return "flashinfer", partial(flashinfer.add_rmsnorm_fp4quant, x, residual, w, y_fp4, sf, **kwargs)


def _unfused_block(x, residual, w, q, scale, eps, recipe):
    """The batch-invariant RMSNorm graph storing an FP32 Y, then the batch-invariant quantizer of ``cudnn.ops``."""
    if recipe == "nvfp4_b32" or q[2] is not None or q[3] is not None:
        raise RuntimeError("no standalone batch-invariant quantizer of NVFP4 over blocks of 32, of both scale layouts or with a stored Y")
    y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    if residual is None:
        engine, norm = _graph(x, w, y, eps, batch_invariant=True)
    else:
        engine, norm = _add_graph_fp32(x, residual, w, y, eps)
    quantize = {
        "nvfp4": lambda: cudnn.ops.nvfp4_quantize_forward(y, scale, sf_layout="128x4", enable_pdl=_PDL),
        "mxfp4": lambda: cudnn.ops.mxfp4_quantize_forward(y, sf_layout="128x4", enable_pdl=_PDL),
        "mxfp8": lambda: cudnn.ops.mxfp8_quantize_forward(y, sf_layout="128x4", enable_pdl=_PDL),
    }[recipe]

    def call():
        norm()
        quantize()

    return f"{engine}+{recipe}_quantize", call


def _add_graph_fp32(x, residual, w, y, eps):
    """``residual = x + residual`` in place, then an FP32 Y of its RMSNorm, under the note."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt, rt = graph.tensor_like(x), graph.tensor_like(residual)
    wt = graph.tensor_like(w.view(1, -1))
    et = graph.tensor_like(torch.full((1, 1), eps, dtype=torch.float32), name="epsilon")
    total, stored = _residual_sum(graph, xt, rt, x)
    yt, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=total, scale=wt, bias=None, epsilon=et, **_pdl(True))
    yt.set_output(True).set_data_type(torch.float32)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    workspace = torch.empty(graph.get_workspace_size(), device=x.device, dtype=torch.uint8)
    bindings = {xt: x, rt: residual, wt: w.view(1, -1), et: torch.full((1, 1), eps, dtype=torch.float32), stored: residual, yt: y}
    return graph.selected_engine.name, partial(graph.execute, bindings, workspace)


def _check_block_rows(x, residual, w, scale, eps, recipe, y_out=False, both_sf_layouts=False):
    """``_check_rows`` for a block-scaled graph, on copies: the codes, the scale bytes of the sampled rows (unswizzled
    from the 128x4 layout, and linear with ``both_sf_layouts``), a stored Y with ``y_out`` and, with a residual, the
    sum."""
    from cudnn.quantize.batch_invariant.layout import unswizzle_sf

    block = _BLOCK[recipe][0]
    rows = torch.linspace(0, x.shape[0] - 1, min(x.shape[0], 16)).long().unique().to(x.device)
    results = []
    for index in (slice(None), rows):
        xs = x[index].clone()  # a copy even of the whole batch: the residual is updated in place
        rs = residual[index].clone() if residual is not None else None
        q = _block_buffers(xs, recipe, y_out, both_sf_layouts)
        _block_graph(xs, rs, w, q, scale, eps, True, recipe)[1]()
        outputs = [q[0], unswizzle_sf(q[1], xs.shape[0], xs.shape[1], block)] + [t for t in (q[2], q[3], rs) if t is not None]
        results.append(outputs)
    torch.cuda.synchronize()
    full, alone = results
    for got, ref in zip(alone, full):
        if not torch.equal(got.view(torch.uint8), ref[rows].contiguous().view(torch.uint8)):
            raise RuntimeError("cudnn_bi is not batch invariant: rows run as their own batch differ from the full batch")


def _check_quant_rows(x, residual, w, scale, eps, op):
    """``_check_rows`` for the quantized graph applying the scale by ``op``, on copies: compares the codes (and the sum
    with a residual)."""
    rows = torch.linspace(0, x.shape[0] - 1, min(x.shape[0], 16)).long().unique().to(x.device)
    results = []
    for index in (slice(None), rows):
        xs = x[index].clone()  # a copy even of the whole batch: the residual is updated in place
        rs = residual[index].clone() if residual is not None else None
        q = torch.empty(xs.shape, dtype=torch.float8_e4m3fn, device=x.device)
        _quant_graph(xs, rs, w, q, scale, eps, batch_invariant=True, op=op)[1]()
        results.append((q, rs))
    torch.cuda.synchronize()
    (q_full, r_full), (q_alone, r_alone) = results
    pairs = [(q_alone, q_full[rows])] + ([(r_alone, r_full[rows])] if residual is not None else [])
    for got, ref in pairs:
        if not torch.equal(got.view(torch.uint8), ref.contiguous().view(torch.uint8)):
            raise RuntimeError("cudnn_bi is not batch invariant: rows run as their own batch differ from the full batch")


def _capture(call, calls):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            call()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def _time(graph, calls, replays):
    """Microseconds per call; the replays run on the current stream, which the events bracket."""
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1e3 / (calls * replays)


def _check_rows(x, w, out, eps):
    """Run a sample of rows as a batch of their own and compare the bytes with the full batch's."""
    rows = torch.linspace(0, x.shape[0] - 1, min(x.shape[0], 16)).long().unique().to(x.device)
    alone, alone_out = x[rows].contiguous(), torch.empty((len(rows), x.shape[1]), dtype=out.dtype, device=out.device)
    _graph(alone, w, alone_out, eps, batch_invariant=True)[1]()
    torch.cuda.synchronize()
    if not torch.equal(alone_out.view(torch.uint8), out[rows].contiguous().view(torch.uint8)):
        raise RuntimeError("cudnn_bi is not batch invariant: rows run as their own batch differ from the full batch")


def _check_add_rows(x, residual, w, eps):
    """``_check_rows`` for the residual add, on copies of ``x`` and ``residual``: compares both outputs."""
    rows = torch.linspace(0, x.shape[0] - 1, min(x.shape[0], 16)).long().unique().to(x.device)
    full = (x.clone(), residual.clone())
    alone = (x[rows].contiguous(), residual[rows].contiguous())
    for pair in (full, alone):
        _add_graph(*pair, w, eps, batch_invariant=True)[1]()
    torch.cuda.synchronize()
    for got, ref in zip(alone, full):
        if not torch.equal(got.view(torch.uint8), ref[rows].contiguous().view(torch.uint8)):
            raise RuntimeError("cudnn_bi is not batch invariant: rows run as their own batch differ from the full batch")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, nargs="+", default=[2048, 4096, 5120, 7168, 8192])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 64, 256, 1024, 4096, 16384])
    parser.add_argument("--dtype", choices=sorted(_TORCH), default="bf16")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--residual", action="store_true", help="add a residual into the input first, in place")
    parser.add_argument("--quant", choices=["fp8", *_BLOCK, "fp8_block128"], help="quantize Y: per tensor to FP8 E4M3, or block-scaled")
    parser.add_argument("--y-out", action="store_true", help="with a block-scaled --quant, also store Y in the input dtype")
    parser.add_argument("--both-sf-layouts", action="store_true", help="with a block-scaled --quant, also write the scale bytes linear")
    parser.add_argument("--fp8-op", choices=["mul_rcp", "div"], default="mul_rcp", help="how the FP8 graphs apply the scale")
    parser.add_argument("--impls", nargs="+", choices=["cudnn_bi", "cudnn_bi_unfused", "cudnn_bi_unquantized", "cudnn_frost", "flashinfer"])
    parser.add_argument("--calls", type=int, default=20, help="calls per captured graph")
    parser.add_argument("--replays", type=int, default=20, help="graph replays per round")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--pdl", action="store_true", help="launch with programmatic dependent launch")
    parser.add_argument("--fp32-sum", action="store_true", help="with --residual, the cuDNN graphs normalize the FP32 sum")
    parser.add_argument("--csv")
    args = parser.parse_args()
    global _PDL, _FP32_SUM
    _PDL, _FP32_SUM = args.pdl, args.fp32_sum
    if (args.y_out or args.both_sf_layouts) and args.quant not in _BLOCK:
        parser.error("--y-out and --both-sf-layouts take a block-scaled --quant")

    if args.quant == "fp8_block128":
        makers = {
            "cudnn_bi": lambda *a: _fp8_block_graph(*a, batch_invariant=True),
            "cudnn_bi_unquantized": _unquantized,
            "cudnn_frost": lambda *a: _fp8_block_graph(*a, batch_invariant=False),
            "flashinfer": _flashinfer_fp8_block,
        }
    elif args.quant in _BLOCK:
        makers = {
            "cudnn_bi": lambda *a: _block_graph(*a, batch_invariant=True, recipe=args.quant),
            "cudnn_bi_unfused": lambda *a: _unfused_block(*a, recipe=args.quant),
            "cudnn_bi_unquantized": _unquantized,
            "cudnn_frost": lambda *a: _block_graph(*a, batch_invariant=False, recipe=args.quant),
            "flashinfer": lambda *a: _flashinfer_block(*a, recipe=args.quant),
        }
    elif args.quant:
        makers = {
            "cudnn_bi": lambda *a: _quant_graph(*a, batch_invariant=True, op=args.fp8_op),
            "cudnn_bi_unquantized": _unquantized,
            "cudnn_frost": lambda *a: _quant_graph(*a, batch_invariant=False, op=args.fp8_op),
            "flashinfer": _flashinfer_quant,
        }
    elif args.residual:
        makers = {
            "cudnn_bi": lambda *a: _add_graph(*a, batch_invariant=True),
            "cudnn_frost": lambda *a: _add_graph(*a, batch_invariant=False),
            "flashinfer": _flashinfer_add,
        }
    else:
        makers = {
            "cudnn_bi": lambda *a: _graph(*a, batch_invariant=True),
            "cudnn_frost": lambda *a: _graph(*a, batch_invariant=False),
            "flashinfer": _flashinfer,
        }
    if args.impls is None:
        args.impls = list(makers)
    elif not set(args.impls) <= set(makers):
        parser.error(f"--impls {sorted(set(args.impls) - set(makers))} are not measured with these options")
    order = list(dict.fromkeys(args.impls))
    if order[0] != "cudnn_bi":
        order = ["cudnn_bi"] + [name for name in order if name != "cudnn_bi"]

    dtype = _TORCH[args.dtype]
    op = ("add_rmsnorm" if args.residual else "rmsnorm") + (f"_{args.quant}" if args.quant else "")
    op += ("_y_out" if args.y_out else "") + ("_both_sf_layouts" if args.both_sf_layouts else "")
    # The FP8 divisor, or the NVFP4 global scale (FlashInfer's convention: the codes decode as q * sf / gs).
    scale = torch.full((1,), 448.0 * 6 / 8 if args.quant in _NVFP4 else 0.37, dtype=torch.float32, device="cuda")
    records = []
    header = f"{'hidden':>6} {'rows':>6} " + " ".join(f"{name:>22}" for name in order)
    print(f"time per call in us (ratio = time / cudnn_bi time; cv = across {args.rounds} rounds)\n{header}")
    for hidden in args.hidden:
        gen = torch.Generator(device="cuda").manual_seed(hidden)
        x_all = torch.randn((max(args.rows), hidden), device="cuda", generator=gen).mul_(3).to(dtype)
        w = torch.rand((hidden,), device="cuda", generator=gen).add_(0.5).to(dtype)
        r_all = torch.randn((max(args.rows), hidden), device="cuda", generator=gen).mul_(3).to(dtype) if args.residual else None
        for rows in sorted(args.rows):
            x = x_all[:rows]
            calls, engines = {}, {}
            for name in order:
                # In place, each implementation updates buffers of its own.
                if args.quant:
                    residual = r_all[:rows].clone() if args.residual else None
                    if args.quant == "fp8_block128":
                        q = _fp8_block_buffers(x)
                    elif args.quant in _BLOCK:
                        q = _block_buffers(x, args.quant, args.y_out, args.both_sf_layouts)
                    else:
                        q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
                    buffers = (x.clone(), residual, q)
                elif args.residual:
                    buffers = (x.clone(), r_all[:rows].clone())
                else:
                    buffers = (x, torch.empty_like(x))
                try:
                    if args.quant:
                        engines[name], call = makers[name](buffers[0], buffers[1], w, buffers[2], scale, args.eps)
                    elif args.residual:
                        engines[name], call = makers[name](*buffers, w, args.eps)
                    else:
                        engines[name], call = makers[name](buffers[0], w, buffers[1], args.eps)
                    call()
                    torch.cuda.synchronize()
                    # The graph replays into the buffers and the plan's workspace: keep them alive with it.
                    calls[name] = (_capture(call, args.calls), call, buffers)
                except Exception as exc:  # noqa: BLE001 - report and keep measuring the others
                    print(f"  {name} unavailable at hidden={hidden} rows={rows}: {type(exc).__name__}: {exc}")
                    continue
                if name == "cudnn_bi":
                    if args.quant == "fp8_block128":
                        _check_fp8_block_rows(x, r_all[:rows] if args.residual else None, w, args.eps)
                    elif args.quant in _BLOCK:
                        _check_block_rows(x, r_all[:rows] if args.residual else None, w, scale, args.eps, args.quant, args.y_out, args.both_sf_layouts)
                    elif args.quant:
                        _check_quant_rows(x, r_all[:rows] if args.residual else None, w, scale, args.eps, args.fp8_op)
                    elif args.residual:
                        _check_add_rows(x, r_all[:rows], w, args.eps)
                    else:
                        _check_rows(x, w, buffers[1], args.eps)
            if not calls:
                print(f"{hidden:>6} {rows:>6} " + " ".join(f"{'n/a':>22}" for _ in order), flush=True)
                continue
            times = {name: [] for name in calls}
            for r in range(args.rounds):
                names = list(calls)
                names = names[r % len(names) :] + names[: r % len(names)]
                for name in names:
                    times[name].append(_time(calls[name][0], args.calls, args.replays))
            ref = times.get("cudnn_bi")
            cells = []
            for name in order:
                if name not in times:
                    cells.append(f"{'n/a':>22}")
                    continue
                t = times[name]
                med = statistics.median(t)
                cv = statistics.pstdev(t) / statistics.mean(t)
                ratio = statistics.median(a / b for a, b in zip(t, ref)) if ref else float("nan")
                cells.append(f"{med:8.2f} ({ratio:5.2f}x cv{cv:4.0%})")
                records.append(dict(op=op, hidden=hidden, rows=rows, dtype=args.dtype, impl=name, engine=engines[name], us=med, ratio_to_cudnn_bi=ratio, cv=cv))
            print(f"{hidden:>6} {rows:>6} " + " ".join(cells), flush=True)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["op", "hidden", "rows", "dtype", "impl", "engine", "us", "ratio_to_cudnn_bi", "cv"])
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
