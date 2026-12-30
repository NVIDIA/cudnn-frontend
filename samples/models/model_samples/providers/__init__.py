# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Providers of model blocks: adapters to cuDNN Frontend entries (``fe``), to graphs of cuDNN Frontend the sample builds
with the public graph API (``fe_graph``), to library kernels (``library``; FlashInfer's
multiplies on the stored formats and its attention over the paged cache: ``flashinfer_calls``) and the plain-PyTorch
reference of every block (``torch_ref``).

``KEYS`` is the closed list of provider keys a provider table may name; it changes only together with a kernel, with the
reference chain of a block that a kernel is to serve, or with a declared library entry.  The operand containers below are
what the blocks of a family pass to each other.  Nothing here imports a provider module, PyTorch or cuDNN Frontend until
:func:`factories` is called, and no provider module imports a third-party package: an adapter to one imports it inside the
functions that run on a device.

Every adapter declares its census entries (``kernels``, :class:`model_samples.census.Kernel`): the kernels one call launches.
An adapter to an entry that states its launch also answers ``launch_facts(rows)`` and says what served its last call
(``serving()``: the entry instance, and the fields of the row's form as that instance states them), which a traced step writes
into its call log.  An adapter names the block the tie-out compares it with (``twin``).  An adapter whose row names several
call sites (``ProviderRow.sites``) holds one entry instance per form and serves each call with the instance of ITS site: the
family's step hands the site over as the block's last operand, and the adapter decides nothing.  An adapter that multiplies
on the stored format of its weight says so (``stored_weights``): the loader then keeps that format, and it keeps the bf16
copy of that weight only where another block of the run's plans reads one.  An adapter whose entry reads that weight in a
layout of its own also says how the layout is made (``stored_layout(merged)``, its entry's own load-time helper): the
loader then keeps the weight in that layout and in no other stored form.  An adapter to an entry of a step that feeds
several tokens per sequence takes the step's slot table where the decode step's adapter takes slot ids
(``state.TokenSlots``), and its row names the tokens per sequence as a field of the form (``TOKENS``).  An adapter whose
entry reads or writes the attention cache as a pool of pages says so (``cache_page``): the session then builds its state
in that layout, and the adapter takes the pool's two halves and the rows of the state's tables from the cache it is handed
(``state.PagedKvCache.at``), never from the position.  An adapter whose kernel READS such a pool through a page table
says so as well (``attended_tables``): the session then builds its state with the page table and the lengths of the
run's maximum length -- the constant every block is handed in its options (``max_model_len``), beside the session's
capacity (``capacity``): the two numbers the layout of that state follows from -- and the adapter takes its rows of
both from the cache (``state.PagedKvCache.attended``).  An adapter whose call a recorded launch sequence
can hold says so (``captures``): a plan every block of which says it can have its step recorded once and replayed.  An
adapter whose entry issues launches inside a recording that a step launched from Python does not have -- the
initialisation of scratch the entry keeps per recording -- states them (``recording_only(rows)``,
:class:`model_samples.census.RecordingOnly`): the recorded step is held to exactly those, by name, count and place.
An adapter whose entry binds a static scale as a tensor -- one fp32 element on the device -- says so
(``scale_elements``): the session then makes the elements of the scales of its calls before its first call
(``make_scale_elements``), and a call looks its own up (``scale_element``) and makes none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from ..census import Kernel

#: provider key -> what is called, as the served-by table prints it
ENTRY_NAMES: Dict[str, str] = {
    "fe.gdn_decode_fused": "cudnn.GdnDecodeFused",
    "fe.gdn_verify_fused": "cudnn.GdnVerifyFused",
    "fe.gated_delta_net+torch_ref.gdn_chains": "cudnn.linear_attention.gated_delta_net between torch_ref.gdn_conv, torch_ref.gdn_gates and torch_ref.gdn_norm_quantize",
    "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates": (
        "cudnn.ops.causal_conv1d, cudnn.linear_attention.gated_delta_net and cudnn.GatedNormQuantPrefill, one call each for the pass, with "
        "torch_ref.gdn_gates in front of the recurrence (one call for the pass as well under fp64 accumulation)"
    ),
    "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16": (
        "cudnn.ops.causal_conv1d, cudnn.linear_attention.gated_delta_net and cudnn.GatedNormQuantPrefill, one call each for the pass, with "
        "the beta / alpha projection on a cudnn.pygraph matmul of bf16 operands, numerical note BATCH_INVARIANT, one call for the pass as well"
    ),
    "fe.attention_prepare_decode": "cudnn.AttentionPrepareDecode",
    "fe.gated_attention_block_extend": "cudnn.GatedAttentionBlockFwd",
    "fe.attention_gate_quant_decode": "cudnn.AttentionGateQuantDecode",
    "fe.attention_gate_row_quant_decode": "cudnn.AttentionGateRowQuantDecode",
    "fe.add_norm_quant_decode": "cudnn.AddNormQuantDecode",
    "fe.norm_pair_quant_decode": "cudnn.NormPairQuantDecode",
    "fe.fp8_projection_decode": "cudnn.Fp8ProjectionDecode",
    "fe.batch_invariant_matmul_fp8": "cudnn.pygraph matmul x two scalar scales, numerical note BATCH_INVARIANT",
    "fe.swiglu_fp4_decode": "cudnn.SwigluFp4Decode",
    "fe.row_quantize_fp4_decode": "cudnn.RowQuantizeFp4Decode",
    "fe.row_quantize_fp8_decode": "cudnn.RowQuantizeFp8Decode",
    "fe.row_argmax_decode": "cudnn.RowArgmaxDecode",
    "flashinfer.mm_fp4": "flashinfer.gemm.mm_fp4",
    "flashinfer.mm_fp4_head": "flashinfer.gemm.mm_fp4",
    "flashinfer.bmm_fp8": "flashinfer.gemm.bmm_fp8",
    "flashinfer.decode_attention": "flashinfer.decode.trtllm_batch_decode_with_kv_cache",
    "cublas.bf16_dequantized": "torch.matmul over a bf16 copy",
    "cublas.bf16_dequantized+torch_ref.silu_mul_quantize": "torch.matmul over a bf16 copy + torch_ref.silu_mul_quantize",
    "torch.index_select": "torch.index_select",
    "torch.argmax": "torch.argmax",
    "torch.argmax+lookup": "torch.argmax + the token id of the chosen row",
    "torch_ref.add_norm_quantize": "torch_ref.add_norm_quantize",
    "torch_ref.pre_fc_norm_quantize": "torch_ref.pre_fc_norm_quantize",
    "torch_ref.attention_prepare": "torch_ref.attention_prepare",
    "torch_ref.attention": "torch_ref.attention",
    "torch_ref.gate_quantize": "torch_ref.gate_quantize",
    "torch_ref.gate_row_quantize": "torch_ref.gate_row_quantize",
    "torch_ref.silu_mul": "torch_ref.silu_mul",
    "torch_ref.quantize": "torch_ref.quantize",
    "torch_ref.linear": "torch_ref.linear",
    "torch_ref.linear+torch_ref.silu_mul_quantize": "torch_ref.linear + torch_ref.silu_mul_quantize",
    "torch_ref.gdn_decode_step": "torch_ref.gdn_decode_step",
    "torch_ref.gdn_prompt": "torch_ref.gdn_prompt",
    "torch_ref.attention_prompt": "torch_ref.attention_prompt",
}
KEYS: Tuple[str, ...] = tuple(ENTRY_NAMES)


#: the format of a :class:`Quant` whose scale is formed per call: 8-bit codes with one scale per row of the call, each
#: formed from its row (``weights.quantize_fp8_per_row``)
FP8_ROW = "fp8_row"


@dataclass(frozen=True)
class Quant:
    """How a block quantises its output for its consumer: ``"fp8"`` (static scale), ``"nvfp4"`` (static global scale) or
    ``"fp8_row"`` (:data:`FP8_ROW`: 8-bit codes with one scale per row, formed from the rows of the call).  A static
    format states its scale; the row format has none to state.  ``ValueError`` for either without what it stands for."""

    fmt: str
    scale: Optional[float] = None

    def __post_init__(self):
        if (self.scale is None) != (self.fmt == FP8_ROW):
            has = "states no scale" if self.scale is None else f"states the scale {self.scale!r}"
            raise ValueError(f'a quantisation format with a static scale states it, and "{FP8_ROW}" forms its scale per call; "{self.fmt}" {has}')


#: the quantisation of an operand whose rows are each quantised at a scale of their own
ROW_QUANT = Quant(FP8_ROW)


@dataclass
class GdnParams:
    """The per-layer operands of a linear-attention (Gated DeltaNet) decode step, in the dtypes its kernel takes."""

    key_heads: int
    value_heads: int
    head_dim: int
    conv_weight: object  # [2 K D + V D, taps + 1] bf16
    a_log: object  # [V] fp32
    dt_bias: object  # [V] bf16
    norm_weight: object  # [D] bf16
    ba_weight: object  # [2 V, hidden] bf16: the beta rows first, then the alpha rows
    out_scale: object  # [1] fp32: the static 8-bit scale of the step's output (the out-projection's input scale)
    out_scale_value: float = 0.0  # the same scale as a Python float, so that no block reads the device for it

    @property
    def qkv_channels(self) -> int:
        return (2 * self.key_heads + self.value_heads) * self.head_dim


@dataclass
class AttentionParams:
    """The per-layer operands of an attention layer's preparation and core."""

    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    q_norm: object  # [D] bf16, stored as an offset: the norm multiplies by 1 + w
    k_norm: object  # [D] bf16


def split_qkvz(slab, qkv_channels: int, value_heads: int, head_dim: int):
    """The two operands a linear-attention step reads from its in-projection's output row ``[rows, qkv_channels + V D]``:
    ``x`` ``[rows, qkv_channels]`` and ``z`` ``[rows, V, D]``, both views that keep the slab's row stride."""
    return slab[:, :qkv_channels], slab[:, qkv_channels:].unflatten(1, (value_heads, head_dim))


def attention_rows(qkv, heads: int, kv_heads: int, head_dim: int):
    """The four operands an attention layer reads from its in-projection's output rows ``[rows, 2 heads x D + 2 key / value
    heads x D]``: ``(q [rows, heads, D], gate [rows, heads, D], k [rows, key / value heads, D], v [...])``, four views
    that keep the rows' stride -- nothing is copied.  Where a column stands is a fact of the weight the rows were
    multiplied on, and the rows carry it.  Rows of a multiply in the checkpoint's row order -- every multiply over a bf16
    copy, and one on stored codes a load kept as the checkpoint has them -- hold ``[q | gate]`` per query head, then the
    keys, then the values.  Rows written on codes a load kept in a provider's band order (``weights.BandOrderRows``) hold
    the queries of every head, then the gates, then the keys, then the values."""
    import torch

    from ..weights import BandOrderRows

    rows, H, HK, D = int(qkv.shape[0]), heads, kv_heads, head_dim
    if isinstance(qkv, BandOrderRows):
        qkv = qkv.as_subclass(torch.Tensor)  # the order is read here: what leaves is plain rows, whose columns are named
        q, gate = qkv[:, : H * D].view(rows, H, D), qkv[:, H * D : 2 * H * D].view(rows, H, D)
    else:
        pairs = qkv[:, : 2 * H * D].view(rows, H, 2 * D)
        q, gate = pairs[..., :D], pairs[..., D:]
    k = qkv[:, 2 * H * D : (2 * H + HK) * D].view(rows, HK, D)
    v = qkv[:, (2 * H + HK) * D :].view(rows, HK, D)
    return q, gate, k, v


#: the census entries of a chain of PyTorch operators, and of one that also multiplies through cuBLAS: fallback families
PYTORCH_CHAIN = (Kernel("pytorch", "PyTorch"),)
PYTORCH_CHAIN_WITH_MULTIPLY = (Kernel("pytorch", "PyTorch"), Kernel("cublas", "cuBLAS"))


class BlockBase:
    """Defaults of a block: stateless, one leading row per sequence on its first operand, nothing to build or reserve, no
    kernel declared and no entry that states its launch."""

    entry = ""
    provider = "PyTorch"
    kernels: Tuple[Kernel, ...] = ()
    per_row: Tuple[int, ...] = (0,)
    state_args: Tuple[int, ...] = ()
    #: whether the block multiplies on the stored format of its weight (8-bit codes with their scale; packed 4-bit codes with
    #: their block scales and global scale).  A session's load then keeps that format for the block
    #: (``weights.Dequantized.stored``) -- and no bf16 copy of the weight where every plan of the run has such a block for
    #: it -- and its memory sentence counts what is kept.  A block that does not say so reads the bf16 copy
    stored_weights = False
    #: for a block that multiplies on the stored format in a layout of its entry's own: ``stored_layout(merged)`` returns the
    #: merged stored tensor in that layout, built once per weight at load; the loader keeps what it returns.  ``None``: the
    #: block multiplies on the merged tensor as the checkpoint stores it
    stored_layout = None
    #: for a block that multiplies on the stored format and writes one output column per weight row, wherever that row
    #: stands: True.  Such a block multiplies on the weight in the row order the load kept -- the checkpoint's, or the one
    #: another block of the run asked for (``stored_operands``) -- and the rows it writes on a provider's order say so
    #: (``weights.BandOrderRows``).  A block that says ``stored_weights`` and not this multiplies on the checkpoint's
    #: row order, or on its own layout (``stored_layout``), and on no other
    any_row_order = False
    #: for a block whose call takes the weights of OTHER blocks' calls as operands -- a block of a whole layer -- and
    #: multiplies on their stored format: those weights as a family's loader is asked for them (``<block> at <call
    #: site>``, ``blocks.scoped``), each with the layout the block's entry multiplies on -- a function of the merged
    #: stored tensor, as ``stored_layout`` is -- or ``None`` for the checkpoint's row order.  A session's load keeps the
    #: stored format of those weights, in that layout and in no other stored form; their bf16 copies stay where the load
    #: would have made them (the blocks of those names in the run's other plans, and this block's reference, read them)
    stored_operands: dict = {}
    #: for a block whose entry states that one sequence alone is NOT byte-equal to the same sequence among several: that
    #: statement, as a run prints it beside the batch-invariance line and wherever it compares such a block across row
    #: counts.  Empty: the entry states no such difference
    batch_note = ""
    #: for a block whose kernel reads or writes the attention cache as a pool of pages: the positions of a page.  A session
    #: collects it over its plans and builds its state in that layout (``state.PagedKvCache``); two blocks of one session
    #: that name two pages are a wrong table.  ``None``: the block reaches the cache through its accessors alone, in
    #: either layout -- every reference chain
    cache_page = None
    #: for a block whose kernel reads a pool of pages through a page table and the positions each sequence holds: True.
    #: A session whose plans have such a block builds its state with those two tables, for the run's maximum length
    #: (``options["max_model_len"]``), and the block takes its rows of them from the cache it is handed
    #: (``state.PagedKvCache.attended``).  Such a block names the page too (``cache_page``): the tables are a pool's
    attended_tables = False
    #: whether a recorded launch sequence can hold a call of the block (a step recorded once and replayed for every token:
    #: ``Plan.recordable``).  It can where a call is launches alone, on operands at addresses that do not move from step
    #: to step: an adapter to an entry or to a library call, the lookup, the token choice.  It cannot where a call forms
    #: a table or a scalar on the host and copies it to the device, or shapes its launches by the position -- every
    #: reference chain and every multiply over a copy: such a call is refused inside a recording, or replays the one
    #: position it was recorded at.  Data of the adapter, never a test at run time
    captures = False
    #: for a block whose first use does more than build an entry's kernel -- a library that builds kernels of its own with
    #: the installed compiler: the sentence a sample prints before the plan makes that first use.  Empty: nothing to announce
    first_use_note = ""
    #: for a kernel that reads a 4-bit operand with its block scales in the layout of the kernel: the block whose output it
    #: is handed, by its name in a plan, and what a call launches beside ``kernels`` where a reference chain serves that
    #: block.  The chain's block scales come row by row, and bringing them into the layout is the reading block's own
    #: launch (``weights.tile_scales``); a kernel on the stored formats hands them in the layout, and nothing is added
    operand_block = None
    layout_kernels: Tuple[Kernel, ...] = ()
    #: for a block whose entry binds a static scale as a tensor operand -- one fp32 element on the device: True.  The
    #: elements of the scales of its calls are then made BEFORE its first call, where the plan and the weights are held
    #: and no block is being called (``blocks.Plan.make_scale_elements``: a session at its load, and for a plan it
    #: resolves behind the load where it resolves it).  A call looks its elements up (``scale_element``): it neither
    #: copies a scale over from the host, which waits for the stream, nor fills one on the device, which is a launch
    #: its row does not declare
    scale_elements = False
    _elements = None  # ``weights.ScaleElements`` of this block, from its first hand-over on

    def __init__(self, row, model, facts, options):
        self.row, self.model, self.facts, self.options = row, model, facts, options
        self.entry = self.entry or ENTRY_NAMES[row.key]

    def make_scale_elements(self, block: str, calls) -> None:
        """Before the first call: the elements of the static scales this block's calls bind (``weights.ScaleElements``), on
        the device of its plan.  ``block``: the name the block has in its plan; ``calls``: for every call of it, the
        static scales of that call -- Python numbers, ``None`` where an operand has a scale per row and no static one.
        This default makes one element per scale; a second hand-over of a scale makes nothing."""
        from ..weights import ScaleElements

        if self._elements is None:
            self._elements = ScaleElements(self.options.get("device", "cuda"), block)
        self._elements.make(scale for scales in calls for scale in scales if scale is not None)

    def scale_element(self, scale: float, device, site: str = ""):
        """In a call at ``site`` on operands of ``device``: the element of the static scale ``scale``, made before the call.
        ``ValueError``, by the block and the call site, for a scale no hand-over stated: the call makes none."""
        from ..weights import ScaleElements

        held = self._elements if self._elements is not None else ScaleElements(device)
        return held.of(scale, device, site, self.entry)

    def kernels_in(self, plan) -> tuple:
        """The census entries of a call of this block in ``plan``: ``kernels``, and behind a reference chain that hands a
        4-bit operand row by row (``operand_block``) also the launches that bring its block scales into the layout."""
        row = getattr(plan, "rows", {}).get(self.operand_block) if self.operand_block else None
        return (*self.kernels, *self.layout_kernels) if row is not None and row.band == "same" else self.kernels

    def check_support(self, sequences: int, tokens: int) -> None:
        return None

    def first_use(self, sequences: int, tokens: int) -> None:
        return None

    def compile(self, sequences: int, tokens: int) -> None:
        return None

    def reserve_bytes(self) -> int:
        return 0

    def first_launch(self) -> dict:
        """Rows -> device bytes the first launch of that form took outside PyTorch's allocator in this process, for a block
        that measures it; empty otherwise."""
        return {}

    def compared(self, out):
        """What the tie-out compares of a call's result against the reference block: the result itself, unless the block
        ends in a chain it shares with the reference (then the tensor that enters that chain)."""
        return out

    def twin(self, reference):
        """The block the tie-out compares this block with, given the reference stack's block of the same name: that block,
        unless the provider's kernel rounds at other points than the reference chain -- then a reference block written at
        the kernel's rounding points.  The reference is matched to the kernel's documented arithmetic; a band is never
        widened to cover a chain that rounds elsewhere.  The reference stack itself never asks.

        The one exception is a library kernel that documents no numerics contract and whose rounding points are not
        established: its twin is the reference chain itself, which also keeps the operand terms of a bound, and its band
        is that bound, derived from a stated model of the kernel's arithmetic (``torch_ref.AttentionBound``)."""
        return reference

    def serving(self) -> Tuple[str, tuple]:
        """``(entry instance, form)`` of what served the last call of this block, for the call log of a traced step.  This
        block has no entry: no instance, and nothing was passed.  (So a row that names a form for it fails the kernel
        check: nothing carries that form.)  An adapter to an entry answers from the object it called."""
        return "", ()

    def launch_facts(self, rows: int, site: str = ""):
        """What the block's entry states about its launch at ``rows`` (at the call site ``site``, for a row whose entry is
        called in several forms); ``None``: this block has no entry that states one."""
        return None

    def recording_only(self, rows: int, site: str = "") -> tuple:
        """The launches a recording of a step at ``rows`` holds for this block that the step launched from Python does not
        (``census.RecordingOnly``): none.  An adapter whose entry initialises scratch of its own inside a recording
        states them, with where the entry says so."""
        return ()


def factories() -> Dict[str, Callable]:
    """Provider key -> ``factory(row, model, facts, options) -> Block``.  Imports the provider modules (and with them PyTorch);
    cuDNN Frontend is imported only when a cuDNN Frontend block is asked whether it serves or is compiled."""
    from . import fe, fe_graph, flashinfer_calls, library, torch_ref

    return {
        "fe.gdn_decode_fused": fe.GdnDecodeFusedBlock,
        "fe.gdn_verify_fused": fe.GdnVerifyFusedBlock,
        "fe.gated_delta_net+torch_ref.gdn_chains": fe.GatedDeltaNetPromptBlock,
        "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates": fe.GdnPromptEntriesBlock,
        "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16": fe_graph.GdnPromptGraphGatesBlock,
        "fe.attention_prepare_decode": fe.AttentionPrepareDecodeBlock,
        "fe.gated_attention_block_extend": fe.GatedAttentionExtendBlock,
        "fe.attention_gate_quant_decode": fe.AttentionGateQuantDecodeBlock,
        "fe.attention_gate_row_quant_decode": fe.AttentionGateRowQuantDecodeBlock,
        "fe.add_norm_quant_decode": fe.AddNormQuantDecodeBlock,
        "fe.norm_pair_quant_decode": fe.NormPairQuantDecodeBlock,
        "fe.fp8_projection_decode": fe.Fp8ProjectionDecodeBlock,
        "fe.batch_invariant_matmul_fp8": fe_graph.MatmulFp8GraphBlock,
        "fe.swiglu_fp4_decode": fe.SwigluFp4DecodeBlock,
        "fe.row_quantize_fp4_decode": fe.RowQuantizeFp4DecodeBlock,
        "fe.row_quantize_fp8_decode": fe.RowQuantizeFp8DecodeBlock,
        "fe.row_argmax_decode": fe.RowArgmaxDecodeBlock,
        "flashinfer.mm_fp4": flashinfer_calls.MmFp4Block,
        "flashinfer.mm_fp4_head": flashinfer_calls.MmFp4HeadBlock,
        "flashinfer.bmm_fp8": flashinfer_calls.BmmFp8Block,
        "flashinfer.decode_attention": flashinfer_calls.DecodeAttentionBlock,
        "cublas.bf16_dequantized": library.CublasLinear,
        "cublas.bf16_dequantized+torch_ref.silu_mul_quantize": library.CublasGateUp,
        "torch.index_select": torch_ref.Embedding,
        "torch.argmax": torch_ref.TokenChoice,
        "torch.argmax+lookup": torch_ref.ListedTokenChoice,
        "torch_ref.add_norm_quantize": torch_ref.AddNormQuantize,
        "torch_ref.pre_fc_norm_quantize": torch_ref.PreFcNormQuantize,
        "torch_ref.attention_prepare": torch_ref.AttentionPrepare,
        "torch_ref.attention": torch_ref.Attention,
        "torch_ref.gate_quantize": torch_ref.GateQuantize,
        "torch_ref.gate_row_quantize": torch_ref.GateRowQuantize,
        "torch_ref.silu_mul": torch_ref.SiluMul,
        "torch_ref.quantize": torch_ref.Quantize,
        "torch_ref.linear": torch_ref.Linear,
        "torch_ref.linear+torch_ref.silu_mul_quantize": torch_ref.GateUp,
        "torch_ref.gdn_decode_step": torch_ref.GdnDecodeStep,
        "torch_ref.gdn_prompt": torch_ref.GdnPrompt,
        "torch_ref.attention_prompt": torch_ref.AttentionPrompt,
    }


def acc_dtype(options: Optional[dict]):
    """The accumulation dtype of the reference blocks: fp64 unless ``reference_precision`` is ``"ieee-fp32"``."""
    import torch

    precision = (options or {}).get("reference_precision", "fp64")
    if precision not in ("fp64", "ieee-fp32"):
        raise ValueError(f'reference precision must be "fp64" or "ieee-fp32"; got {precision!r}')
    return torch.float64 if precision == "fp64" else torch.float32
