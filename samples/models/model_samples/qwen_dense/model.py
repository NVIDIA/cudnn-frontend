# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dense Qwen 3.5-architecture model: geometry, the layer list in order, the load and the step.  The block calls of a
step, in order, are ``wiring.py`` beside this file; ``QwenDense.step`` calls them and keeps what is not a block call.

A layer is a linear-attention (gated delta-rule) layer or an attention layer, three of the first to one of the second, each
followed by an MLP.  One decode step of ``rows`` sequences, block by block (the operands of every block kind):

====================== ================================================= ==============================================
block                  operands                                          result
====================== ================================================= ==============================================
embedding              ids ``[rows]`` int32, table                       ``[rows, hidden]`` bf16
add_norm_quantize      branch, residual, norm weight, ``Quant``, site    (quantised operand, normed bf16, new residual)
projection.fp8.in      8-bit operand, weight copy, site                  ``[rows, 16384 | 14336]`` bf16
linear_attention.step  x, z, normed hidden, slot ids, params, slots      8-bit ``[rows, 6144]``; state updated in place
attention.prepare      QKV row, cache, position, params                  (q, gate); key and value inserted in the cache
attention.core         q, cache, position                                ``[rows, 6144]`` bf16
attention.gate_quantize attention output, gate, ``Quant``                8-bit ``[rows, 6144]``
projection.fp8.out     8-bit operand, weight copy, site                  ``[rows, hidden]`` bf16
mlp.gate_up            4-bit operand, merged gate / up weight, ``Quant``  4-bit ``[rows, 17408]``
mlp.down               4-bit operand, weight copy                        ``[rows, hidden]`` bf16
output_head.quantize   final-norm rows, the head's ``Quant``             4-bit ``[rows, hidden]``
output_head            4-bit operand, weight copy                        logits ``[rows, vocabulary]`` bf16
token_choice           logits                                            ids ``[rows]`` int32
====================== ================================================= ==============================================

The norm block is called at several sites of a step, and a kernel that serves it is called in another form at each: ``site``
names the call by what the normed rows feed (``NORM_SITES``; ``sites()`` lists the site of every call of the wiring).  The
in-projection is called with another weight shape in each kind of layer, and its site says which
(``IN_PROJECTION_SITES``).  The out-projection has one weight shape, and its site names the layer's kind too
(``OUT_PROJECTION_SITES``): the stack ``native`` serves the two kinds with two kernels in a step of several tokens per
sequence, so a provider row may serve one of them and hand the other on.  A reference chain and a multiply over a copy
ignore the site.  The last norm of a step is handed no ``Quant`` and returns no quantised operand: the 4-bit operand of
the output head is formed from its rows by a block of its own, which a kernel serves with a launch of its own.

A step feeds one token per sequence -- the decode step -- or, on a state built for several (``DecodeState(tokens=T)``),
``T`` tokens per sequence at once: the verify step of speculative decoding.  Its rows are sequence by sequence (``rows =
sequences x T``), every block of the table above runs on all of them, the linear-attention block is handed the slot table
of the step in place of the slot ids (``state.TokenSlots``: a recurrent state per (sequence, token)), and an attention
layer inserts and reads ``T`` positions per sequence.  The block calls of a step, their order and their call sites are the
same at every ``T``.

The weights that feed one multiply are merged at load: the query (with its gate half), key and value projections of an
attention layer; ``qkv`` and ``z`` of a linear-attention layer; its ``b`` and ``a`` rows, b first; the MLP's gate and up.
The loader then keeps each multiplied weight in the forms the plans of the run read it in (``STORED_WEIGHTS`` names the
blocks): a bf16 copy where a block reads one -- every fallback row, the reference stack -- and the merged stored tensor
where a block multiplies on it (8-bit codes with their one scale; packed 4-bit codes with their block scales and their
global scale) -- in the layout that block's provider reads, where it has one of its own (the fused gate / up kernel:
``load(layouts=)``).  Where the calls of a block are served by two rows, by call site, the forms are kept per call site:
the weights of the layers of that site's kind (a name ``<block> at <call site>`` beside the block names).  A weight that every plan of the run reads on its stored format gets no copy; the reference blocks of the
checks then make theirs for one call at a time (``weights.OnDemand``), and the memory sentence counts the largest.

A prompt can also be fed in **prompt passes** (``QwenDense.prompt_pass``; the calls are ``wiring.prompt_pass``): a chunk of
``C`` tokens of every sequence at once, at ``sequences x C`` rows, sequence by sequence, from the position the state
stands at.  The row-wise blocks of the table above run on all rows; two blocks stand for what a step does per token:

======================== ================================================= ============================================
block                    operands                                          result
======================== ================================================= ============================================
linear_attention.prompt  x, z, normed hidden, slot ids, params, slots, C   8-bit ``[rows, 6144]``; every sequence's state
                                                                           and history moved on by ``C`` tokens
attention.prompt         8-bit operand, in-projection weight, params,      ``[rows, hidden]`` bf16: the layer's branch;
                         ``Quant``, out-projection weight, cache,          ``C`` positions per sequence inserted in the
                         position, C                                       cache
======================== ================================================= ============================================

The head runs on the last row of every sequence alone.  A pass leaves on the state what ``C`` decode steps over the
same tokens leave -- recurrent states and histories in the slots of the sequences, the cache rows of its positions, the
position, the final-norm row and the next id of every sequence -- and its blocks are rows of a table of their own
(``configs.PROMPT_PROVIDERS``; ``QwenDense.pass_model()`` is the pass as a plan resolves it).

``QwenDense.reduced()`` keeps every layer width of the published model and reduces the depth and the vocabulary; every
reduction is listed in ``reductions`` and printed by a sample.  ``QwenDense.describe(checkpoint)`` takes the geometry from
the ``config.json`` of a described checkpoint and binds this family's tensor list to it: the checkpoint's own tensor names
are found in its shard headers (the language model's tensors share one prefix, the one of its token embedding), and every
tensor is checked for its storage format and shape before anything is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..blocks import GIB, scoped
from ..providers import AttentionParams, GdnParams, Quant
from ..weights import BLOCK, E2M1_MAX, E4M3_MAX, TensorSpec
from . import configs, wiring  # the module of the block calls; the method ``QwenDense.wiring()`` is its order as data
from .wiring import FIRST, IN_PROJECTION_SITES, OUT_PROJECTION_SITES  # the call sites, under the names they have here

PATTERN = ("linear_attention", "linear_attention", "linear_attention", "full_attention")
#: seeded weights only.  The projections that write a branch back into the residual stream are drawn at a quarter of the unit
#: scale, as a trained model's branches are small against its stream: with unit branches the 4-bit quantisers of a
#: random-weight model amplify a one-unit rounding difference between two stacks to tens of percent of the logits within one
#: step.  The output head is a seeded permutation of the embedding table, so the greedy token is decided by a wide margin and
#: the produced ids are a walk through that permutation: the layers move the logits, not the choice.
BRANCH_GAIN = 0.25
#: the call sites of the norm block, by what the normed rows feed: the wiring file's tuple, under the name it has here
NORM_SITES = wiring.NORM_SITES
#: the blocks that multiply a weight.  For each the loader keeps what the plans of a run read (``QwenDense.load``): the
#: bf16 copy, and -- for a provider that multiplies on the stored format (``Block.stored_weights``) -- the merged stored
#: tensor: 8-bit codes with one scale for the two projections, packed 4-bit codes with block scales and a global scale
#: for the MLP's two multiplies and the output head (``QwenDense.weight_shapes`` has the format and the shapes)
STORED_WEIGHTS = ("projection.fp8.in", "projection.fp8.out", "mlp.gate_up", "mlp.down", "output_head")
#: block -> its call sites by the layer's kind, for the blocks that multiply a weight and are called at a site per kind:
#: how a weight of one call site is named where a load keeps the forms of a block per site (``<block> at <call site>``)
WEIGHT_SITES = {"projection.fp8.in": IN_PROJECTION_SITES, "projection.fp8.out": OUT_PROJECTION_SITES}


def weights_of(name: str) -> Tuple[str, Optional[str]]:
    """``(block, layer kind)`` of a name a load is asked to keep a form for: a block of ``STORED_WEIGHTS`` (every layer:
    kind ``None``), or ``<block> at <call site>`` for the calls of such a block at one of its sites (the layers of that
    site's kind).  ``ValueError`` for any other name."""
    if name in STORED_WEIGHTS:
        return name, None
    for block, sites in WEIGHT_SITES.items():
        for kind, site in sites.items():
            if name == scoped(block, site):
                return block, kind
    raise ValueError(f"{name} names no weight this family's loader keeps; those are the weights of {', '.join(STORED_WEIGHTS)}, by block or by call site")


def _names(among: Sequence[str], block: str, kind: Optional[str] = None) -> bool:
    """Whether ``among`` -- blocks, or ``<block> at <call site>`` -- names the weight of ``block`` in a layer of ``kind``."""
    site = WEIGHT_SITES.get(block, {}).get(kind)
    return block in among or (site is not None and scoped(block, site) in among)


#: the sections of the rotary width of an attention layer: how many of its rotary index pairs follow each of the three position
#: rows a position has in this architecture -- of the published model.  A text position is one number, so the three rows are
#: equal and no byte depends on the sections; the form a kernel that takes three position rows is called in does
ROTARY_SECTION = (11, 11, 10)


@dataclass(frozen=True)
class Geometry:
    """Layer widths of the published dense 27B-class model; ``layer_kinds`` in order.  ``rotary_section``: the sections of the
    rotary width (:data:`ROTARY_SECTION`), which a checkpoint's configuration may name."""

    layer_kinds: Tuple[str, ...] = PATTERN * 16
    hidden: int = 5120
    vocab: int = 248320
    mlp: int = 17408
    la_key_heads: int = 16
    la_value_heads: int = 48
    la_head_dim: int = 128
    la_conv_width: int = 4
    attn_heads: int = 24
    attn_kv_heads: int = 4
    attn_head_dim: int = 256
    rotary_dim: int = 64
    rope_theta: float = 1.0e7
    norm_eps: float = 1.0e-6
    rotary_section: Tuple[int, int, int] = ROTARY_SECTION

    @property
    def qkv_channels(self) -> int:
        return (2 * self.la_key_heads + self.la_value_heads) * self.la_head_dim

    @property
    def la_out(self) -> int:
        return self.la_value_heads * self.la_head_dim

    @property
    def attn_out(self) -> int:
        return self.attn_heads * self.attn_head_dim

    def in_projection(self, kind: str) -> Tuple[int, int]:
        """``(out features, in features)`` of the merged in-projection weight of a layer of ``kind``: ``qkv`` and ``z`` of a
        linear-attention layer; the query (with its gate half), the key and the value projection of an attention layer."""
        if kind == "linear_attention":
            return self.qkv_channels + self.la_out, self.hidden
        return 2 * self.attn_out + 2 * self.attn_kv_heads * self.attn_head_dim, self.hidden


@dataclass
class LayerWeights:
    kind: str
    input_norm: object
    in_quant: Quant
    in_proj: object
    out_proj: object
    post_norm: object
    mlp_quant: Quant
    gate_up: object
    down_quant: Quant
    down: object
    gdn: Optional[GdnParams] = None
    attn: Optional[AttentionParams] = None
    out_quant: Optional[Quant] = None  # attention layers: the out-projection's static 8-bit input scale


@dataclass
class Weights:
    """The weights of one load.  ``stored`` and ``uncopied`` say what that load kept of the multiplied weights, by block
    (``STORED_WEIGHTS``): the blocks whose weights it holds on their stored format, and those of them it holds on that
    format alone, without a bf16 copy; ``laid_out`` those of ``stored`` it holds in the layout a provider multiplies on
    (``load(layouts=)``, under the names the layouts came with: a block, or ``<block> at <call site>``) in place of the
    checkpoint's row order.  A session reads them before its first step: a block
    must find the form it reads.  ``alone`` lists the weights of the blocks ``uncopied`` one by one -- ``(block, layer, weight)``, the layer ``None``
    for the output head -- each with the checksum of its stored bytes at this load (``weights.Dequantized.checksum``):
    the checks of a run hold these bytes to it, because their reference of such a weight is made from them."""

    embedding: object
    layers: List[LayerWeights]
    final_norm: object
    head_quant: Quant
    head: object
    copy_bytes: int = 0
    stored: Tuple[str, ...] = ()
    uncopied: Tuple[str, ...] = ()
    alone: Tuple[tuple, ...] = ()
    laid_out: Tuple[str, ...] = ()


def _call_sites(kinds: Sequence[str], calls: Sequence[Tuple[str, int]]) -> Tuple[str, ...]:
    """The call site of every call of a wiring order ``calls`` over layers of ``kinds`` (``QwenDense.sites``)."""
    sites, seen = [], set()
    for block, layer in calls:
        if block == "projection.fp8.in":
            sites.append(IN_PROJECTION_SITES[kinds[layer]])
        elif block == "projection.fp8.out":
            sites.append(OUT_PROJECTION_SITES[kinds[layer]])
        elif block != "add_norm_quantize":
            sites.append("")
        elif layer == len(kinds):
            sites.append("output_head")
        elif layer in seen:  # a layer's second call: the norm in front of its MLP
            sites.append("mlp")
        else:
            seen.add(layer)
            sites.append(kinds[layer] + (FIRST if layer == 0 else ""))
    return tuple(sites)


#: the weight rows a reference multiply holds in its accumulation dtype at a time (``torch_ref.linear``)
REFERENCE_CHUNK = 8192
#: the blocks of a prompt pass that run on the last row of every sequence alone: the head
PASS_HEAD = ("output_head.quantize", "output_head", "token_choice")


class PromptPass:
    """A prompt pass of a model as a plan sees it (``blocks.plan(pass.provider_table, pass.regimes, .., model=pass)``): its
    own provider table, its block calls in order, their call sites and the rows of each.  A view of the model: the
    geometry and the norm epsilon are the model's, and nothing is loaded for a pass -- it runs on the model's weights
    and on the model's state.

    A pass has two row counts where a step has one: ``sequences x C`` for every call of the layers and for the last
    norm, ``sequences`` for the three calls of the head (``rows``).  A plan of a pass is resolved for ``(sequences,
    C)``, ``C`` the tokens per sequence of a chunk; ``chunk(sequences)`` is the largest."""

    provider_table = configs.PROMPT_PROVIDERS
    regimes = configs.REGIMES
    table_source = "model_samples/qwen_dense/configs.py"
    max_rows = configs.PASS_ROWS  # of a pass, sequences x tokens per sequence: the family's, or the smaller number a view was made with
    page = configs.ATTENTION_PAGE  # the positions a chunk border is a multiple of
    #: the blocks whose bf16 copies a chain of ANOTHER block of a pass multiplies on: the chain of an attention layer
    #: (``attention.prompt``) holds both of its projections.  The load of a run with a pass keeps these copies whatever
    #: serves the projections' own calls (``Session.uncopied_weights``)
    chain_copies = ("projection.fp8.in", "projection.fp8.out")

    def __init__(self, model: "QwenDense", pass_rows: Optional[int] = None):
        """``pass_rows``: the rows of a pass at most for the session this view is made for -- a whole number from one page
        of the attention cache to the family's ``configs.PASS_ROWS``, which it is where the word is left out.  A
        smaller number gives smaller chunks by the same rule; any other is a ``ValueError``."""
        self.model, self.geometry, self.name = model, model.geometry, model.name
        if pass_rows is not None:
            if isinstance(pass_rows, bool) or not isinstance(pass_rows, int) or not self.page <= pass_rows <= configs.PASS_ROWS:
                raise ValueError(
                    f"a prompt pass has {configs.PASS_ROWS:,} rows at most and one page of {self.page} positions at least: pass_rows is a whole number "
                    f"from {self.page} to {configs.PASS_ROWS:,}; got {pass_rows!r}"
                )
            self.max_rows = pass_rows

    @property
    def norm_eps(self) -> float:
        return self.geometry.norm_eps

    def chunk(self, sequences: int) -> int:
        """The tokens per sequence of a full chunk at ``sequences`` sequences: whole pages, at ``max_rows`` rows at most; 0
        where a single page of every sequence is more rows than a pass has."""
        return self.page * (self.max_rows // (self.page * sequences))

    def calls(self) -> Dict[str, Tuple[int, ...]]:
        """Calls per pass of every block: one number (the projections are those of the linear-attention layers alone)."""
        kinds = self.geometry.layer_kinds
        la, n = kinds.count("linear_attention"), len(kinds)
        return {
            "embedding": (1,),
            "add_norm_quantize": (2 * n + 1,),
            "projection.fp8.in": (la,),
            "linear_attention.prompt": (la,),
            "projection.fp8.out": (la,),
            "mlp.gate_up": (n,),
            "mlp.down": (n,),
            "attention.prompt": (n - la,),
            "output_head.quantize": (1,),
            "output_head": (1,),
            "token_choice": (1,),
        }

    def layer_weights(self, block: str) -> Dict[str, str]:
        """The multiplied weights a block of a whole layer is handed with its call, as a load names them (``<block> at <call
        site>``): for the block of an attention layer, the layer's two projections.  Empty for every other block: a
        row-wise block multiplies the weight of its own name."""
        if block != "attention.prompt":
            return {}
        return {
            "in_proj": scoped("projection.fp8.in", IN_PROJECTION_SITES["full_attention"]),
            "out_proj": scoped("projection.fp8.out", OUT_PROJECTION_SITES["full_attention"]),
        }

    def calls_per_pass(self) -> int:
        return sum(sum(c) for c in self.calls().values())

    def calls_text(self) -> Dict[str, str]:
        return {block: " / ".join(str(c) for c in count) for block, count in self.calls().items()}

    def wiring(self) -> Tuple[Tuple[str, int], ...]:
        """The block calls of one pass in the order ``wiring.prompt_pass`` makes them, as ``(block, layer)``."""
        return wiring.pass_calls(self.geometry.layer_kinds)

    def sites(self) -> Tuple[str, ...]:
        """The call site of every call of ``wiring()``, by the names a step's calls have (``QwenDense.sites``)."""
        return _call_sites(self.geometry.layer_kinds, self.wiring())

    def tokens_of(self, block: str, tokens: int) -> int:
        """The tokens per sequence ``block`` is called with in a pass of ``tokens`` tokens per sequence: ``tokens``, and one
        for the blocks of the head, which run on the last row of every sequence alone.  A plan of a pass selects the row
        of a block, asks its entry whether it serves, makes its first use and compiles it at that count
        (``blocks.plan``): the head of a pass of 8,192 rows is one row per sequence, never 8,192."""
        return 1 if block in PASS_HEAD else tokens

    def rows(self, sequences: int, tokens: int) -> Tuple[int, ...]:
        """The rows of every call of ``wiring()`` in a pass of ``tokens`` tokens per sequence: ``sequences x tokens``, and
        ``sequences`` for the calls of the head."""
        return tuple(sequences * self.tokens_of(block, tokens) for block, _ in self.wiring())


@dataclass
class QwenDense:
    """The model as a sample sees it: geometry, tables, the synthetic weight recipe, the load and the step."""

    geometry: Geometry = field(default_factory=Geometry)
    reductions: Tuple[str, ...] = ()
    name: str = "qwen_dense"
    provider_table = configs.PROVIDERS
    regimes = configs.REGIMES
    first_launch_reserve = configs.FIRST_LAUNCH_RESERVE
    logits_band_units = configs.LOGITS_BAND_UNITS
    logits_band_layers = configs.LOGITS_BAND_VALIDATED_LAYERS  # the deepest model that band is a gate for (``tie_out.logits_band``)
    table_source = "model_samples/qwen_dense/configs.py"
    checked_stacks = configs.CHECKED_STACKS  # the stacks a run of which always checks its kernels
    attention_page = configs.ATTENTION_PAGE  # positions per page of the paged attention cache: where a timed run is judged

    @classmethod
    def reduced(cls, layers: int = 2, vocab: int = 15520) -> "QwenDense":
        """The published layer widths with ``layers`` layers (the last ones of the published order, so the model ends in an
        attention layer) and a vocabulary of ``vocab`` ids."""
        full = Geometry()
        if not 1 <= layers <= len(full.layer_kinds):
            raise ValueError(f"layers must be between 1 and {len(full.layer_kinds)}; got {layers}")
        if vocab % 16 or vocab < 272:
            raise ValueError(f"the reduced vocabulary must be a multiple of 16 and at least 272; got {vocab}")
        kinds = full.layer_kinds[-layers:]
        la = kinds.count("linear_attention")
        reductions = (
            f"{layers} of {len(full.layer_kinds)} layers ({la} linear-attention + {layers - la} attention)",
            f"vocabulary {vocab:,} of {full.vocab:,}",
            "seeded weights",
            "synthetic tokenizer",
        )
        return cls(Geometry(layer_kinds=kinds, vocab=vocab), reductions)

    @classmethod
    def describe(cls, checkpoint) -> "QwenDense":
        """The model of a checkpoint on local disk (``Checkpoint.describe``): the geometry from its ``config.json``, this
        family's tensor list bound to its tensors.  Nothing is loaded.  ``NotImplementedError`` (a SKIP) when the checkpoint
        is not of this family or not in the storage formats this sample reads; ``ValueError`` (an ERROR) when an entry of
        its ``config.json`` holds something else than the number, list or object it stands for."""
        config = checkpoint.config.get("text_config", checkpoint.config)
        if not isinstance(config, dict):
            raise ValueError(f"{checkpoint.label}: config.json has a text_config that is not a JSON object")
        kind = config.get("model_type")
        if kind not in ("qwen3_5", "qwen3_5_text"):
            raise NotImplementedError(f"{checkpoint.label} is a model of type {kind!r}; this sample reads the dense Qwen 3.5 architecture")
        rope = config.get("rope_parameters") or {}
        if not isinstance(rope, dict):
            raise ValueError(f"{checkpoint.label}: config.json has rope_parameters that are not a JSON object")

        def number(key, kind=int, source=config, **default):
            """One entry of the config as a number; a ``ValueError`` that names the entry where it holds something else."""
            value = source.get(key, default["default"]) if default else source[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (kind is int and isinstance(value, float) and not value.is_integer()):
                raise ValueError(f"{checkpoint.label}: config.json has {key} = {value!r} where {'a whole number' if kind is int else 'a number'} is expected")
            return kind(value)

        section = rope.get("mrope_section", list(ROTARY_SECTION))  # where the configuration names none: the published model's
        if not isinstance(section, list) or len(section) != 3 or not all(isinstance(part, int) and not isinstance(part, bool) for part in section):
            raise ValueError(f"{checkpoint.label}: config.json has mrope_section = {section!r} where three whole numbers are expected")
        try:
            kinds = config["layer_types"]
            if not isinstance(kinds, list) or not all(isinstance(name, str) for name in kinds):
                raise ValueError(f"{checkpoint.label}: config.json has layer_types = {kinds!r} where a list of layer names is expected")
            kinds = tuple(kinds)
            head_dim = number("head_dim")
            geometry = Geometry(
                layer_kinds=kinds,
                hidden=number("hidden_size"),
                vocab=number("vocab_size"),
                mlp=number("intermediate_size"),
                la_key_heads=number("linear_num_key_heads"),
                la_value_heads=number("linear_num_value_heads"),
                la_head_dim=number("linear_value_head_dim"),
                la_conv_width=number("linear_conv_kernel_dim"),
                attn_heads=number("num_attention_heads"),
                attn_kv_heads=number("num_key_value_heads"),
                attn_head_dim=head_dim,
                rotary_dim=int(head_dim * number("partial_rotary_factor", float, rope, default=config.get("partial_rotary_factor", 1.0))),
                rope_theta=number("rope_theta", float, rope, default=config.get("rope_theta", 10000.0)),
                norm_eps=number("rms_norm_eps", float),
                rotary_section=tuple(section),
            )
        except KeyError as error:
            raise NotImplementedError(f"{checkpoint.label}: config.json has no {error.args[0]!r}; not a checkpoint this sample reads") from None
        key_head_dim = number("linear_key_head_dim", default=geometry.la_head_dim)
        unread = [
            ("layer types other than linear_attention and full_attention", set(kinds) - set(PATTERN)),
            ("a key head width that differs from the value head width", key_head_dim != geometry.la_head_dim),
            ("an attention layer without its output gate", not config.get("attn_output_gate", True)),
            (f"activation {config.get('hidden_act')!r}", config.get("hidden_act", "silu") != "silu"),
        ]
        for what, present in unread:
            if present:
                raise NotImplementedError(f"{checkpoint.label} has {what}; this sample's blocks do not model that")
        model = cls(geometry, ())
        model.logits_band_units = configs.CHECKPOINT_LOGITS_BAND_UNITS
        checkpoint.bind(model.tensor_specs(), model.checkpoint_keys(checkpoint))
        return model

    def checkpoint_keys(self, checkpoint) -> Dict[str, str]:
        """This family's tensor names -> the checkpoint's own, read from its shard headers.  The language model's tensors
        share one prefix, found as the prefix of the token embedding that also has a first layer under it; the output head is
        stored under that prefix or under none."""
        anchor, first = "embed_tokens.weight", "layers.0.input_layernorm.weight"
        prefixes = sorted({key[: -len(anchor)] for key in checkpoint.tensors if key.endswith(anchor)})
        prefixes = [p for p in prefixes if (p == "" or p.endswith(".")) and p + first in checkpoint.tensors]
        if len(prefixes) != 1:
            found = ", ".join(repr(p) for p in prefixes) or "none"
            raise NotImplementedError(f"{checkpoint.label}: the language model's tensors are not under one prefix (found: {found})")
        prefix = prefixes[0]
        return {
            s.name: (s.name if prefix + s.name not in checkpoint.tensors and s.name in checkpoint.tensors else prefix + s.name) for s in self.tensor_specs()
        }

    @property
    def norm_eps(self) -> float:
        return self.geometry.norm_eps

    # ------------------------------------------------------------------ tables
    def calls(self) -> Dict[str, Tuple[int, ...]]:
        """Calls per step of every block: one number, or (linear-attention layers, attention layers) for the projections."""
        kinds = self.geometry.layer_kinds
        la, at, n = kinds.count("linear_attention"), kinds.count("full_attention"), len(kinds)
        return {
            "embedding": (1,),
            "add_norm_quantize": (2 * n + 1,),
            "projection.fp8.in": (la, at),
            "linear_attention.step": (la,),
            "projection.fp8.out": (la, at),
            "mlp.gate_up": (n,),
            "mlp.down": (n,),
            "attention.prepare": (at,),
            "attention.core": (at,),
            "attention.gate_quantize": (at,),
            "output_head.quantize": (1,),
            "output_head": (1,),
            "token_choice": (1,),
        }

    def calls_per_step(self) -> int:
        return sum(sum(c) for c in self.calls().values())

    def wiring(self) -> Tuple[Tuple[str, int], ...]:
        """The block calls of one decode step in the order ``step`` makes them, as ``(block, layer)``: the wiring order the
        kernel check holds a step's launches against.  A block outside the layers has layer -1; the final norm is the call
        after the last layer.  It is the order the wiring file states as data (``wiring.step_calls``)."""
        return wiring.step_calls(self.geometry.layer_kinds)

    def sites(self) -> Tuple[str, ...]:
        """The call site of every call of ``wiring()``, in its order: for the norm block what its normed rows feed (the layer's
        kind for a layer's input norm, ``"mlp"``, ``"output_head"``), with ``".first"`` behind the first call of a step, which
        has no residual stream to add to; for the in-projection the layer's kind and what its merged weight holds
        (``IN_PROJECTION_SITES``: the weight has another shape in each kind of layer); for the out-projection the layer's
        kind (``OUT_PROJECTION_SITES``: one weight shape, and two kernels of ``native`` in a step of several tokens per
        sequence); ``""`` for a block that is called in one form everywhere.  A site name belongs to one block.  ``step``
        hands the same names to the three blocks; a provider row names the form of each, or hands a site on to the next
        row (``ProviderRow.sites``)."""
        return _call_sites(self.geometry.layer_kinds, self.wiring())

    def calls_text(self) -> Dict[str, str]:
        return {block: " / ".join(str(c) for c in count) for block, count in self.calls().items()}

    def pass_model(self, pass_rows: Optional[int] = None) -> PromptPass:
        """The prompt pass of this model as a plan resolves it: its table, calls, call sites and rows (:class:`PromptPass`);
        ``pass_rows``: the rows of a pass at most where a session feeds in smaller passes than the family's."""
        return PromptPass(self, pass_rows)

    def prompt_record_bytes(self, sequences: int, rows: int) -> int:
        """What the record of a prompt that is fed in passes holds for ``rows`` parts, in bytes: per part and sequence the
        logits behind the part's last token (bf16) and the id fed there and the id chosen (int32 each)."""
        return rows * sequences * (2 * self.geometry.vocab + 8)

    def pass_rows_bytes(self, sequences: int, tokens: int) -> int:
        """What a prompt pass of ``sequences x tokens`` rows hands back where it hands back every row
        (``prompt_pass(every_row=True)``), in bytes: its final-norm rows, bf16 -- the pass's own tensor, which its
        caller holds behind the pass while a drafter writes its cache of the part from them.  Arithmetic on the one
        tensor, with no headroom: 83,886,080 bytes (80 MiB) for a pass of 8,192 rows at the published width."""
        return 2 * sequences * tokens * self.geometry.hidden

    def pass_bytes(self, sequences: int, tokens: int) -> int:
        """What a prompt pass of ``sequences x tokens`` rows on reference chains needs on the device beyond what is held, in
        bytes: an allowance, with a tenth of headroom, held against a measured pass (the GPU test of a prompt pass).
        The terms are those of the widest reference multiply (``torch_ref.linear``), which holds a chunk of
        ``REFERENCE_CHUNK`` weight rows in the accumulation dtype (8 bytes an element) beside its operand, its sums and
        its result: the MLP's down -- at the published widths its whole weight is one chunk -- or the gate / up,
        whichever is more.  A multiply is counted at the larger of its two moments: in its loop, one weight chunk and
        that chunk's product beside the operand and the sums; at its last line, the sums, their scaled copy and the
        bf16 result beside the operand.  At the published widths the down's weight chunk is the most up to about
        1,700 rows, the last line of the gate / up above.  Beside the multiply a pass holds its row sets: ten of the
        hidden width in bf16 (the branch, the residual stream, the normed rows and their codes of the layer and of
        its MLP) and the MLP's operand as the gate / up left it."""
        g, rows = self.geometry, sequences * tokens
        chunk = min(REFERENCE_CHUNK, 2 * g.mlp)  # the gate / up in its loop: the operand in two forms, the sums, a weight chunk and its product
        gate_up = 8 * chunk * g.hidden + 8 * rows * chunk + 16 * rows * g.mlp + 10 * rows * g.hidden
        gate_up = max(gate_up, 10 * rows * g.hidden + 36 * rows * g.mlp)  # ... and at its last line: the sums, their scaled copy, the bf16 result
        chunk = min(REFERENCE_CHUNK, g.hidden)  # the down: the same two moments on the other side of the MLP
        down = 8 * chunk * g.mlp + 8 * rows * chunk + 8 * rows * g.hidden + 10 * rows * g.mlp
        down = max(down, 10 * rows * g.mlp + 18 * rows * g.hidden)
        held = 20 * rows * g.hidden + 5 * rows * g.mlp
        return int(1.1 * (max(gate_up, down) + held))

    # ------------------------------------------------------------------ synthetic weights
    def tensor_specs(self) -> List[TensorSpec]:
        """The tensors of a checkpoint of this geometry, with the recipe ``Checkpoint.synthetic`` draws them by.  Static
        activation scales are constants chosen for normed activations; a 4-bit weight's global scale is fixed so that the gate
        and the up projection share it; an 8-bit weight's scale follows its own largest value, so merged parts differ."""
        g = self.geometry
        H, I, D = g.hidden, g.mlp, g.la_head_dim
        act8, act4 = 8.0 / E4M3_MAX, 8.0 / (E4M3_MAX * E2M1_MAX)

        def w4(name, shape, gain=1.0):
            std = gain * shape[1] ** -0.5
            return [TensorSpec(name + ".weight", shape, "nvfp4", std=std, scale=6.5 * std / (E4M3_MAX * E2M1_MAX))]

        def w8(name, shape, in_scale, gain=1.0):
            return [TensorSpec(name + ".weight", shape, "fp8", std=gain * shape[1] ** -0.5), TensorSpec(name + ".input_scale", (), "scalar", mean=in_scale)]

        specs = [TensorSpec("embed_tokens.weight", (g.vocab, H), "bf16")]
        for i, kind in enumerate(g.layer_kinds):
            p = f"layers.{i}."
            specs.append(TensorSpec(p + "input_layernorm.weight", (H,), "bf16", std=0.02))
            if kind == "linear_attention":
                a = p + "linear_attn."
                specs += w8(a + "in_proj_qkv", (g.qkv_channels, H), act8) + w8(a + "in_proj_z", (g.la_out, H), act8)
                specs += [
                    TensorSpec(a + "in_proj_b.weight", (g.la_value_heads, H), "bf16", std=H**-0.5),
                    TensorSpec(a + "in_proj_a.weight", (g.la_value_heads, H), "bf16", std=H**-0.5),
                    TensorSpec(a + "conv1d.weight", (g.qkv_channels, 1, g.la_conv_width), "bf16", std=0.3),
                    TensorSpec(a + "A_log", (g.la_value_heads,), "bf16", std=0.5),
                    TensorSpec(a + "dt_bias", (g.la_value_heads,), "bf16", std=0.5),
                    TensorSpec(a + "norm.weight", (D,), "bf16", mean=1.0, std=0.2),
                ]
                specs += w8(a + "out_proj", (H, g.la_out), 16.0 / E4M3_MAX, BRANCH_GAIN)
            else:
                a = p + "self_attn."
                kv = g.attn_kv_heads * g.attn_head_dim
                specs += w8(a + "q_proj", (2 * g.attn_out, H), act8) + w8(a + "k_proj", (kv, H), act8) + w8(a + "v_proj", (kv, H), act8)
                specs += [
                    TensorSpec(a + "q_norm.weight", (g.attn_head_dim,), "bf16", std=0.02),
                    TensorSpec(a + "k_norm.weight", (g.attn_head_dim,), "bf16", std=0.02),
                ]
                specs += w8(a + "o_proj", (H, g.attn_out), act8, BRANCH_GAIN)
            specs.append(TensorSpec(p + "post_attention_layernorm.weight", (H,), "bf16", std=0.02))
            m = p + "mlp."
            specs += w4(m + "gate_proj", (I, H)) + w4(m + "up_proj", (I, H)) + w4(m + "down_proj", (H, I), BRANCH_GAIN)
            specs += [TensorSpec(m + "gate_proj.input_scale", (), "scalar", mean=act4), TensorSpec(m + "up_proj.input_scale", (), "scalar", mean=act4)]
            specs.append(TensorSpec(m + "down_proj.input_scale", (), "scalar", mean=4 * act4))
        specs.append(TensorSpec("norm.weight", (H,), "bf16", std=0.02))
        specs += [
            TensorSpec("lm_head.weight", (g.vocab, H), "nvfp4", std=H**-0.5, scale=6.5 * H**-0.5 / (E4M3_MAX * E2M1_MAX), tied="embed_tokens.weight"),
            TensorSpec("lm_head.input_scale", (), "scalar", mean=act4),
        ]
        return specs

    def weight_shapes(self, block: str) -> Tuple[str, Tuple[Tuple[int, int], ...]]:
        """``(stored format, shapes)`` of the weight a block of ``STORED_WEIGHTS`` multiplies: ``"fp8"`` or ``"nvfp4"``, and
        ``(out features, in features)`` of the merged weight of every call of a step, in layer order.  ``<block> at <call
        site>`` (``weights_of``) gives the calls at that site alone: the layers of its kind."""
        g = self.geometry
        if block not in STORED_WEIGHTS and " at " in block:  # the calls at one call site: the layers of that site's kind
            block, only = weights_of(block)
            fmt, shapes = self.weight_shapes(block)
            return fmt, tuple(shape for shape, kind in zip(shapes, g.layer_kinds) if kind == only)
        if block == "projection.fp8.in":
            return "fp8", tuple(g.in_projection(kind) for kind in g.layer_kinds)
        if block == "projection.fp8.out":
            return "fp8", tuple((g.hidden, g.la_out if kind == "linear_attention" else g.attn_out) for kind in g.layer_kinds)
        if block == "mlp.gate_up":  # the gate and the up projection, merged
            return "nvfp4", ((2 * g.mlp, g.hidden),) * len(g.layer_kinds)
        if block == "mlp.down":
            return "nvfp4", ((g.hidden, g.mlp),) * len(g.layer_kinds)
        if block == "output_head":
            return "nvfp4", ((g.vocab, g.hidden),)
        raise ValueError(f"block {block} multiplies no weight this family's loader keeps; those are {', '.join(STORED_WEIGHTS)}")

    def scale_per_row(self, site: str, merge_rule: str) -> bool:
        """Whether the weight a multiply reads at the call site ``site`` has one scale per row under ``merge_rule``: a weight
        merged from several stored tensors under a rule that keeps each part's scale (the in-projections under
        ``"own_scale"``).  The out-projection's weight is one stored tensor: one scale under every rule.  A site this
        family does not know is answered as a merged weight."""
        return merge_rule != "largest_scale" and site not in OUT_PROJECTION_SITES.values()

    def static_scales(self, weights: "Weights", block: str, site: str = "") -> Tuple[tuple, ...]:
        """The static scales of every call of ``block`` at the call site ``site`` -- without one: at every call site of
        the block -- on the weights of a load, a tuple per call: ``(the scale of the 8-bit operand, the scale of the
        weight it multiplies)``, as the Python numbers the load fixed -- what a block whose entry binds a scale as an
        element on the device is handed before its first call (``blocks.Plan.make_scale_elements``).  A step and a
        pass call a block at one site with the same scales: the operand's is the static scale its producer quantises
        at, whichever block produces it, and the weight's is the one of the stored tensor.  ``None`` in place of a
        weight's scale where the weight has one per row; nothing for a site the layers of these weights have no call
        at.  The gate / up block of the MLP, one call a layer at no call site of its own, reads a 4-bit operand and
        writes quantised codes: its tuple has a third number, the static scale of the codes it writes.
        ``ValueError`` for a block this family states no scales of."""
        if block == "projection.fp8.in":
            kinds = {name: kind for kind, name in IN_PROJECTION_SITES.items()}
            calls = [(w.in_quant.scale, w.in_proj) for w in weights.layers if not site or w.kind == kinds.get(site)]
        elif block == "projection.fp8.out":
            kinds = {name: kind for kind, name in OUT_PROJECTION_SITES.items()}
            of_kind = [w for w in weights.layers if not site or w.kind == kinds.get(site)]
            calls = [(w.gdn.out_scale_value if w.kind == "linear_attention" else w.out_quant.scale, w.out_proj) for w in of_kind]
        elif block == "mlp.gate_up":
            calls = [(w.mlp_quant.scale, w.gate_up, w.down_quant.scale) for w in weights.layers if not site]
        else:
            named = ", ".join((*WEIGHT_SITES, "mlp.gate_up"))
            raise ValueError(f"{self.name}: no static scales are stated for the calls of {scoped(block, site)}; they are for {named}")
        stated = []
        for operand, weight, *written in calls:
            scale = weight.scale if getattr(weight, "stored", None) is None else weight.stored.scale
            scale = float(scale) if isinstance(scale, (int, float)) else None  # a scale per row is a tensor
            stated.append((float(operand), scale, *(float(each) for each in written)))
        return tuple(stated)

    def _elements(self, blocks: Sequence[str]) -> int:
        """The weight elements the blocks ``blocks`` multiply in a step."""
        return sum(out * inner for block in blocks for out, inner in self.weight_shapes(block)[1])

    def copy_bytes(self, uncopied: Sequence[str] = ()) -> int:
        """Bytes of the bf16 tensors a load holds: 2 per weight element -- without the copies of the blocks ``uncopied``,
        whose weights the load keeps on their stored format alone."""
        return sum(2 * s.numel for s in self.tensor_specs() if s.fmt != "scalar") - 2 * self._elements(uncopied)

    def state_bytes(
        self, sequences: int, capacity: int, tokens: int = 1, page: Optional[int] = None, pages: Optional[int] = None, max_model_len: Optional[int] = None
    ) -> int:
        """Bytes of the decode state of ``sequences`` sequences: the slot pools of the linear-attention layers (one null slot
        each) and the key/value caches of the attention layers.  At ``tokens`` tokens per sequence a pool holds a
        recurrent state per (sequence, token) and ``tokens + 2`` history columns per sequence.

        ``page``: the attention caches are pools of pages of that many positions (``state.PagedKvCache``): per layer the
        ``pages`` pages of every sequence (left out: as many as hold the capacity) -- the capacity rounded up to whole
        pages -- and, once for the state, its tables (``state.PageTable``): two bytes per position and rotary element of
        the cos / sin table, and 32 bytes per row for every position a step of ``tokens`` tokens can start at (three
        position rows and one slot row of 64-bit integers), and again at one token per sequence for a state of several.

        ``max_model_len``: the state also holds the two tables of a kernel that reads the pool through a page table,
        built for that maximum length of the run (``state.PageTable.blocks`` / ``lengths``), four bytes an entry: one
        row of the page table per sequence and one more, each as wide as the pages of the maximum length -- or the
        sequence's own pages where those are more -- rounded up to four; and per position a step can start at the
        sequences rounded up to four, again at one token per sequence for a state of several."""
        g = self.geometry
        attention = sum(kind != "linear_attention" for kind in g.layer_kinds)
        state = 0
        for kind in g.layer_kinds:
            if kind == "linear_attention":
                state += (sequences * tokens + 1) * g.la_value_heads * g.la_head_dim**2 * 4
                state += (sequences + 1) * (g.la_conv_width - 2 + tokens) * g.qkv_channels * 2
            elif page is None:
                state += 2 * sequences * g.attn_kv_heads * capacity * g.attn_head_dim * 2
            else:
                state += sequences * (-(-capacity // page) if pages is None else pages) * g.attn_kv_heads * page * 2 * g.attn_head_dim * 2
        if page is not None and attention:
            state += capacity * g.rotary_dim * 2
            state += sum(max(capacity - each + 1, 0) * sequences * each * 32 for each in sorted({tokens, 1}))
            if max_model_len is not None:
                own = -(-capacity // page) if pages is None else pages
                state += (sequences + 1) * (-(-max(own, -(-max_model_len // page)) // 4) * 4) * 4
                state += sum(max(capacity - each + 1, 0) * (-(-sequences // 4) * 4) * 4 for each in sorted({tokens, 1}))
        return state

    def stored_bytes(self, stored: Sequence[str] = ()) -> int:
        """Bytes of the weights the loader keeps on their stored format for the blocks ``stored`` (``STORED_WEIGHTS``): one
        per element of a merged 8-bit weight; half a byte per element of a packed 4-bit weight and one block-scale byte per
        16 elements.  The scales themselves (one float per weight) are not device memory."""
        total = 0
        for block in stored:
            fmt, shapes = self.weight_shapes(block)
            total += sum(out * inner if fmt == "fp8" else out * (inner // 2) + out * (inner // BLOCK) for out, inner in shapes)
        return total

    def check_bytes(self, uncopied: Sequence[str] = ()) -> int:
        """Bytes the checks of a run add to what its load holds: the reference blocks read bf16 copies, and for a weight of
        the blocks ``uncopied`` -- kept on its stored format alone -- the copy is made for one call and dropped after it
        (``weights.OnDemand``).  One such copy exists at a time: the largest of them, 2 bytes per element; 0 where every
        weight has its copy."""
        return max((2 * out * inner for block in uncopied for out, inner in self.weight_shapes(block)[1]), default=0)

    def check_row_terms(self, sequences: int, capacity: int, tokens: int = 1, record_steps: Optional[int] = None) -> Dict[str, int]:
        """What the checks of a run hold that grows with the rows of a step, term by term, in bytes (``check_row_bytes`` says
        which of them are alive together).  With ``rows`` = ``sequences x tokens`` and ``slots`` = ``rows + 1``:

        * ``"record"``: one record of a session (``loop.Record``): per recorded step and row the id fed, the id chosen and
          the logits, ``steps x rows x (8 + 2 x vocabulary)`` with ``steps`` = ``record_steps`` (left out: every position);
        * ``"reference"``: the state of the reference session, every layer again, on plain caches (``state_bytes``);
        * ``"pool"``: the pool of one linear-attention layer, its recurrent states and its history;
        * ``"judge"``: what the judge of the fused step forms over that pool at a time (``tie_out.BlockTap._judge``, the band
          ``gdn_step``): the distance of the live slots in fp32, one byte per element of it, and for the printed rms ratio
          (``tie_out.rms_ratio``) two fp64 copies of the pool, their difference and its square;
        * ``"chain"``: the three fp64 pool rows the reference chain of the linear-attention step holds per row of a step;
        * ``"attention"``: the keys and the values of every position in fp64, which the reference chain of the attention
          core forms for the rows of a step.

        A term of a kind of layer the model does not have is 0."""
        g = self.geometry
        rows = sequences * tokens
        steps = capacity if record_steps is None else max(1, min(int(record_steps), capacity))
        linear = "linear_attention" in g.layer_kinds
        slot = g.la_value_heads * g.la_head_dim**2 * 4 if linear else 0  # one recurrent state, fp32
        history = (sequences + 1) * (g.la_conv_width - 2 + tokens) * g.qkv_channels * 2 if linear else 0
        attention = any(kind != "linear_attention" for kind in g.layer_kinds)
        return {
            "record": steps * rows * (8 + 2 * g.vocab),
            "reference": self.state_bytes(sequences, capacity, tokens),
            "pool": (rows + 1) * slot + history,
            "judge": rows * slot + rows * slot // 4 + 8 * (rows + 1) * slot,
            "chain": 6 * rows * slot,
            "attention": rows * 2 * g.attn_kv_heads * capacity * g.attn_head_dim * 8 if attention else 0,
        }

    def check_row_bytes(self, sequences: int, capacity: int, tokens: int = 1, record_steps: Optional[int] = None, references: int = 1) -> int:
        """What the checks of a run (``tie_out.run_checks``) hold at their largest moment beyond the weights and the state of
        the checked session, in bytes: arithmetic on the widths and on the integers of the session (``check_row_terms``),
        with no term taken from a run.  The memory sentence adds what this is MORE than at one sequence
        (``Session.plan_table``): the working memory of ``memory_bytes`` was taken from runs of one sequence and holds
        their checks, so no sentence of one sequence moves.

        The moment is the judge of the fused linear-attention step inside the checked replay.  Alive there: four records
        -- the session's own, the first run's, which ``run_checks`` keeps while the session records again, the clones of
        its checked steps and the reference session's, each counted as a whole record --, the state of the reference
        session, three saves of the judged layer's pool (``BlockTap``: before the call, after it, and what the twin
        left) and what the judge forms over it.  Where the fp64 keys and values of the attention chain are more than
        those saves and the judge together -- a context of a few thousand positions --, they are counted in their place.
        ``references=2`` is a run that checks a second reference stack (a checkpoint): while that one replays, five
        records, two reference states and the chain's fp64 rows are alive, and the larger of the two moments is counted.

        Held to the objects by a host test at the judge (the records, the reference's state, the three saves).  The
        judge's own tensors are alive inside one call and are seen on a GPU alone: the GPU test holds PyTorch's peak
        of allocated bytes to the weights held, the state and this count, within 5 %, and the family README has the
        runs.  By the code and measured by no run: the second reference's moment and the attention chain's term.

        NOT counted: the token check, which holds four fp32 tensors of the checked logits at a time and is the larger
        moment from about 150 checked steps of the two-layer model (from 10 at the published widths); the third
        reference state alive for a moment when a second reference is reset; the records of the prompt of a session
        built with ``draft_tokens=``; the comparison of a verify session with its decode session; and what PyTorch's
        pool keeps beyond the tensors, for which the session adds a share of this count (``loop.CHECK_POOL``)."""
        term = self.check_row_terms(sequences, capacity, tokens, record_steps)
        held = 4 * term["record"] + term["reference"] + max(3 * term["pool"] + term["judge"], term["attention"])
        if references > 1:
            held = max(held, 5 * term["record"] + 2 * term["reference"] + term["chain"])
        return held

    def recorded_step_bytes(self, sequences: int) -> int:
        """What a decode step that is recorded as a launch sequence keeps for itself, in bytes: the tensors of the recorded
        pass stay in a pool of the sequence's own for as long as it lives, and that pool is whole blocks of PyTorch's
        allocator -- one block of 2 MiB for the tensors under 1 MiB, and for the logits of a step, the largest of them
        (2 bytes per id and sequence), a block of 20 MiB from 1 MiB on, or their own size in whole blocks of 2 MiB where
        that is more.  What a pass frees inside the recording is used again inside it.

        An allowance from runs, not a bound: on compute capability 10.0 PyTorch's reservation grew by 2 MiB at 1 sequence
        and by 22 MiB at 4 and at 8 sequences of the published model, and by 2 MiB at 1, 4 and 8 sequences of the
        two-layer model with its reduced vocabulary -- this arithmetic at each of the six.  Its reach ends there: at
        more sequences the activations of a step pass 1 MiB as well and are not counted, and a run prints what its
        recordings took beside what its plan counted.

        A session with a drafter records two steps and counts each by this arithmetic: its verify step at the rows of
        that step, ``sequences`` x tokens, and its prompt's decode step at its sequences.  At one sequence and six
        tokens that is 22 MiB + 2 MiB for the published model and 2 MiB + 2 MiB for the two-layer model, and what the
        two recordings of such a run took on compute capability 10.0; a run prints what each took beside the count.
        Where it records its drafter's passes too, their two sequences are counted by the drafter's arithmetic
        (``QwenDenseDrafter.recorded_passes_bytes``)."""
        mib = 1 << 20
        logits = 2 * self.geometry.vocab * sequences
        large = 0 if logits < mib else max(20 * mib, -(-logits // (2 * mib)) * 2 * mib)
        return 2 * mib + large

    def memory_bytes(
        self,
        sequences: int,
        capacity: int,
        stored: Sequence[str] = (),
        uncopied: Sequence[str] = (),
        tokens: int = 1,
        page: Optional[int] = None,
        pages: Optional[int] = None,
        max_model_len: Optional[int] = None,
    ) -> int:
        """What a run needs on the GPU besides a kernel's own reservation: the weights held -- the bf16 copies (not those
        of the blocks ``uncopied``) and the stored tensors of the blocks ``stored`` (``stored_bytes``) -- the state (at
        ``tokens`` tokens per sequence, with attention caches in pages of ``page`` positions where a block of the
        run asks for them, and with the page table and the lengths of ``max_model_len`` where a block reads those:
        ``state_bytes``), working memory, and the one copy the checks make on demand at a time (``check_bytes``).

        Working memory is load-time temporaries, activations, the reference's fp64 temporaries during the checks and the
        allocator's slack: 2 GiB, or an eighth of the weights held where that is more, and a quarter of the stored
        tensors kept.  An allowance from runs, not a bound.  Of the published checkpoint (one sequence, the default
        prompt), what PyTorch reserved and what the device grew by, against the weights held:

        * every weight as a copy, 50.1 GiB held: 55.2 GiB reserved, 55.4 GiB grown -- 5.3 GiB beyond the weights;
        * the 4.8 GiB of stored in-projections beside every copy, 54.9 GiB held: 61.7 and 61.9 GiB -- 6.9 GiB beyond;
        * the stored in-projections without their copies, 45.3 GiB held: 51.7 and 51.9 GiB -- 6.6 GiB beyond.

        So the room beyond the weights does not shrink with the copies a run leaves out, and it is larger where merged
        stored tensors stay in the pool among the temporaries of the load: an eighth of what is held covered the first
        two and was 0.5 GiB short of the third.

        On the reduced models the 2 GiB apply, and they are an estimate that runs miss by a few tenths of a GiB in
        either direction, with and without their copies: over runs of one to four layers PyTorch reserved between
        1.7 and 2.3 GiB beyond the weights, the state and the checks' copy (the family README has the runs).  The
        room there does not follow the copies left out -- 1.7 GiB with every multiplied weight of the two-layer model
        on its stored format alone, 2.3 GiB with the in-projections of the four-layer model on theirs, 2.0 GiB with
        those copies kept -- so nothing is added for them."""
        kept = self.stored_bytes(stored)
        held = self.copy_bytes(uncopied) + kept
        working = max(2 * GIB, held // 8) + kept // 4
        return held + self.state_bytes(sequences, capacity, tokens, page, pages, max_model_len) + working + self.check_bytes(uncopied)

    def bytes_per_step(self, sequences: int, positions: int, stored: Sequence[str] = (), tokens: int = 1) -> Dict[str, int]:
        """What one step of ``sequences`` sequences reads and writes, in bytes: arithmetic on the tensor list, not a
        measurement.  ``tokens``: the tokens per sequence the step feeds -- 1, the decode step; more, the verify step,
        which reads every weight once and that many embedding rows, reads one recurrent state per sequence and writes
        one per token, reads the three history columns and writes ``tokens + 2``, and reads the caches up to its last
        position, ``positions + tokens - 1``.

        * ``weights``: every weight the step reads in full, in its stored format (8-bit: 1 byte per element; 4-bit: 0.5 byte
          per element plus one block-scale byte per 16; bf16: 2), and one row of the embedding table per row of the step;
        * ``copies``: the same weights as a stack of this family reads them: a bf16 copy at 2 bytes per element -- but the
          weights of the blocks ``stored`` (the blocks of the stack's plan whose provider multiplies on the stored format:
          ``STORED_WEIGHTS``) on that format, as the loader kept them;
        * ``stored``: the part of ``copies`` that is read on a stored format (``stored_bytes``); 0 for a stack whose every
          multiply reads a copy;
        * ``state``: the recurrent state and the conv history of every linear-attention layer, read and written, and the
          cached keys and values of every attention layer over ``positions + tokens - 1`` positions, read."""
        g = self.geometry
        on_disk = copies = 0
        for spec in self.tensor_specs():
            if spec.fmt == "scalar" or spec.name == "embed_tokens.weight":
                continue
            on_disk += spec.stored_bytes
            copies += 2 * spec.numel
        embedding = 2 * sequences * tokens * g.hidden
        taps, state = g.la_conv_width - 1, 0
        for kind in g.layer_kinds:
            if kind == "linear_attention":  # one state read and one per token written; the taps read, and tokens + taps - 1 columns written
                state += sequences * ((1 + tokens) * g.la_value_heads * g.la_head_dim**2 * 4 + (2 * taps + tokens - 1) * g.qkv_channels * 2)
            else:
                state += 2 * sequences * g.attn_kv_heads * (positions + tokens - 1) * g.attn_head_dim * 2
        # a block that multiplies on the stored format reads its weight there (1 byte per element of an 8-bit weight, 0.5625 of
        # a 4-bit one), and the 2 bytes per element of a copy of it are not read by a step
        kept = self.stored_bytes(stored)
        return {"weights": on_disk + embedding, "copies": copies - 2 * self._elements(stored) + kept + embedding, "stored": kept, "state": state}

    def state_shapes(self) -> Dict[str, tuple]:
        """What a decode state is built from (``state.DecodeState``): the shapes of a recurrent state, of a conv history and
        of a cached key or value row, and the rotary facts of an attention layer -- the rotary width and theta, from
        which a paged cache builds its cos / sin table."""
        g = self.geometry
        return {
            "state": (g.la_value_heads, g.la_head_dim, g.la_head_dim),
            "conv": (g.la_conv_width - 1, g.qkv_channels),
            "kv": (g.attn_kv_heads, g.attn_head_dim),
            "rotary": (g.rotary_dim, g.rope_theta),
        }

    # ------------------------------------------------------------------ load
    def _kept_by_name(self, name: str) -> List[Tuple[str, Optional[str]]]:
        """``(block, layer kind)`` of every kind of weight a name of ``load`` stands for: a block of ``STORED_WEIGHTS`` (for a
        block called at a site per kind: each kind of this model), or ``<block> at <call site>`` (that site's kind).
        Empty for a name this family's loader keeps no weight for."""
        try:
            block, kind = weights_of(name)
        except ValueError:
            return []
        if kind is not None or block not in WEIGHT_SITES:
            return [(block, kind)]
        return [(block, each) for each in dict.fromkeys(self.geometry.layer_kinds)]

    def load(
        self, checkpoint, device, stages, merge_rule: str = "largest_scale", stored: Sequence[str] = (), uncopied: Sequence[str] = (), layouts=None
    ) -> Weights:
        """Read (or draw) and merge every weight, and keep each multiplied weight in the forms the plans of the run read
        (``weights.Dequantized``); each stage's seconds accumulate in ``stages``.

        ``stored`` names the blocks (``STORED_WEIGHTS``) a provider of the plans multiplies on the stored format: their
        merged stored tensor is kept (``Dequantized.stored``) -- the 8-bit codes with their one scale, or the packed 4-bit
        codes with their block scales and their global scale, exactly what a copy is made from.  A name ``<block> at <call
        site>`` (``weights_of``) asks for the weights of that block's calls at one site alone -- the layers of that
        site's kind -- where the plans serve the block's two call sites with two rows; ``uncopied`` takes the same names.  ``uncopied`` names those
        of them that NO block of the plans reads as a bf16 copy: for them no copy is made, and a checksum of the stored
        bytes is taken in its place (stage ``checksum``; ``Weights.alone``) -- the reference of the checks will be made
        from these bytes, so the checks hold them to what they are now.  Every other multiplied weight is dequantised to
        its bf16 copy, as every stack of this family did.  The returned weights say what was kept.

        ``layouts`` maps a block of ``stored`` -- or ``<block> at <call site>``, for the weights of its calls at one site
        alone, which ``stored`` names by the block or by that site -- to the layout its provider multiplies on: a function
        of the merged stored tensor that returns it in that layout (``Block.stored_layout``, or ``Block.stored_operands``
        for a block of a whole layer; stage ``lay out``).  The weight is then kept in
        that layout and in no other stored form -- the same bytes in the kernel's order -- its checksum is taken of
        what the block multiplies on, and a bf16 copy of it, kept or made later, is in the checkpoint's row order
        either way (``weights.dequantize``)."""
        import torch

        from ..weights import Dequantized, dequantize, merge_block_scaled, merge_scaled, stored_checksum

        unknown = sorted(name for name in {*stored, *uncopied} if not self._kept_by_name(name))
        if unknown:
            raise ValueError(
                f"this family's loader keeps the stored weights of {', '.join(STORED_WEIGHTS)}; a provider of this run multiplies on those of {', '.join(unknown)}"
            )
        # a weight is held in one form at least: without its copy it needs its stored form (asked per layer kind for a block
        # whose forms are kept per call site)
        bare = sorted(name for name in set(uncopied) if not all(_names(stored, block, kind) for block, kind in self._kept_by_name(name)))
        if bare:
            raise ValueError(f"a load that keeps no bf16 copy of the weights of {', '.join(bare)} must keep their stored format, and was not asked to")
        kept, copyless, layouts = tuple(stored), tuple(uncopied), dict(layouts or {})
        # a layout is a form of a stored weight: without the stored weight -- of every layer kind the name stands for -- there
        # is nothing to lay out
        unasked = sorted(name for name in layouts if not (found := self._kept_by_name(name)) or not all(_names(kept, block, kind) for block, kind in found))
        if unasked:
            raise ValueError(f"a load was handed a layout of the stored weights of {', '.join(unasked)}, and was not asked to keep them")
        twice = sorted(name for name in layouts if weights_of(name)[1] is not None and weights_of(name)[0] in layouts)
        if twice:  # one stored form per weight: a layout of a block's every call and another of its calls at one site are two
            raise ValueError(
                f"a load was handed two layouts of the stored weights of {', '.join(twice)}: one of the block's every call, one of this call site's"
            )

        def layout_of(block, kind):
            """The layout the weight of ``block`` in a layer of ``kind`` is kept in: the block's, or the one of its call site
            in such a layer; ``None``: the checkpoint's row order."""
            site = WEIGHT_SITES.get(block, {}).get(kind)
            return layouts.get(block) or (layouts.get(scoped(block, site)) if site is not None else None)

        alone = []  # (block, layer, weight) of every weight kept on its stored format alone
        g = self.geometry
        read = "draw" if getattr(checkpoint, "synthetic_weights", False) else "read"

        def stored(name):
            with stages.stage(read):
                return checkpoint.load(name, device)

        def copy(parts, block, merge=None, layer=None, kind=None):
            """The weight of ``block`` (in layer ``layer``, a layer of ``kind``) in the forms the plans read: its bf16 copy
            unless no block reads one, its merged stored tensor where a block multiplies on it.  ``kind`` is given for a
            block that is called at a site per layer kind: the plans may read its two kinds of weight in two forms."""
            if merge is not None:
                with stages.stage("merge"):
                    parts = [merge(parts)]
            whole = parts[0]
            copied = None
            if not _names(copyless, block, kind):  # a block of the plans reads the copy: made from the merged tensor, as every stack made it
                with stages.stage("dequantise"):
                    copied = dequantize(whole)
            layout = layout_of(block, kind)
            if layout is not None:  # the provider multiplies on a layout of its own: the one stored form this load keeps
                with stages.stage("lay out"):
                    merged, whole = whole, layout(whole)
                    # a layout that states its way back to the checkpoint's order (``row_major``) is held to the bytes it was
                    # made from, here: the reference's copy of such a weight is made through that way back, so no later
                    # check of the run could tell a wrong layout from a right one
                    if hasattr(whole, "row_major") and stored_checksum(whole.row_major()) != stored_checksum(merged):
                        raise ValueError(
                            f"the layout of the stored weight of {block}{'' if layer is None else f' (layer {layer})'} does not hold the bytes of the "
                            f"checkpoint's tensor: {type(whole).__name__}, read back in the checkpoint's order, is another weight than the one it was made from"
                        )
            if copied is None:  # every plan of the run multiplies this weight on its stored format: no copy is made
                with stages.stage("checksum"):  # of the bytes the block multiplies on and the checks' reference is made from
                    bare = Dequantized(None, whole.scale, whole, stored_checksum(whole))
                alone.append((block, layer, bare))
                return bare
            if _names(kept, block, kind):  # a block of the plans multiplies on the stored format, another reads the copy: both stay
                copied.stored = whole
            return copied

        def scale(*names):  # the static input scale of merged parts collapses to the largest
            return max(checkpoint.load(n + ".input_scale", device) for n in names)

        layers = []
        for i, kind in enumerate(g.layer_kinds):
            p = f"layers.{i}."
            m = p + "mlp."
            common = dict(
                input_norm=stored(p + "input_layernorm.weight"),
                post_norm=stored(p + "post_attention_layernorm.weight"),
                mlp_quant=Quant("nvfp4", scale(m + "gate_proj", m + "up_proj")),
                gate_up=copy([stored(m + "gate_proj.weight"), stored(m + "up_proj.weight")], "mlp.gate_up", merge_block_scaled, layer=i),
                down_quant=Quant("nvfp4", scale(m + "down_proj")),
                down=copy([stored(m + "down_proj.weight")], "mlp.down", layer=i),
            )
            if kind == "linear_attention":
                a = p + "linear_attn."
                out_scale = scale(a + "out_proj")
                gdn = GdnParams(
                    g.la_key_heads,
                    g.la_value_heads,
                    g.la_head_dim,
                    stored(a + "conv1d.weight").reshape(g.qkv_channels, g.la_conv_width).contiguous(),
                    stored(a + "A_log").float(),
                    stored(a + "dt_bias"),
                    stored(a + "norm.weight"),
                    torch.cat([stored(a + "in_proj_b.weight"), stored(a + "in_proj_a.weight")]),
                    torch.tensor([out_scale], dtype=torch.float32, device=device),
                    out_scale,
                )
                parts = [stored(a + "in_proj_qkv.weight"), stored(a + "in_proj_z.weight")]
                layer = LayerWeights(
                    kind,
                    in_quant=Quant("fp8", scale(a + "in_proj_qkv", a + "in_proj_z")),
                    in_proj=copy(parts, "projection.fp8.in", lambda ps: merge_scaled(ps, merge_rule), layer=i, kind=kind),
                    out_proj=copy([stored(a + "out_proj.weight")], "projection.fp8.out", layer=i, kind=kind),
                    gdn=gdn,
                    **common,
                )
            else:
                a = p + "self_attn."
                attn = AttentionParams(
                    g.attn_heads, g.attn_kv_heads, g.attn_head_dim, g.rotary_dim, g.rope_theta, stored(a + "q_norm.weight"), stored(a + "k_norm.weight")
                )
                parts = [stored(a + "q_proj.weight"), stored(a + "k_proj.weight"), stored(a + "v_proj.weight")]
                layer = LayerWeights(
                    kind,
                    in_quant=Quant("fp8", scale(a + "q_proj", a + "k_proj", a + "v_proj")),
                    in_proj=copy(parts, "projection.fp8.in", lambda ps: merge_scaled(ps, merge_rule), layer=i, kind=kind),
                    out_proj=copy([stored(a + "o_proj.weight")], "projection.fp8.out", layer=i, kind=kind),
                    attn=attn,
                    out_quant=Quant("fp8", scale(a + "o_proj")),
                    **common,
                )
            del parts
            layers.append(layer)
        return Weights(
            embedding=stored("embed_tokens.weight"),
            layers=layers,
            final_norm=stored("norm.weight"),
            head_quant=Quant("nvfp4", scale("lm_head")),
            head=copy([stored("lm_head.weight")], "output_head"),
            copy_bytes=self.copy_bytes(copyless),
            stored=kept,
            uncopied=copyless,
            alone=tuple(alone),  # read after the head's weight was made, two lines up
            laid_out=tuple(layouts),
        )

    # ------------------------------------------------------------------ one decode step
    def step(self, call, weights: Weights, state, ids, tokens: Optional[int] = None):
        """One step: ``ids`` ``[rows]`` int32 on the device -> ``(next ids [rows] int32, logits [rows, vocabulary])``.
        ``call(block, layer, *operands)`` runs one block; a session passes the plan's blocks, a check wraps them.

        On a state of one token per sequence this is the decode step: ``rows`` = sequences, and the position moves on by
        one.  On a state of ``T`` tokens per sequence it is the verify step: ``rows`` = sequences x ``T``, sequence by
        sequence; the linear-attention block is handed the step's slot table, an attention layer works on ``T``
        positions per sequence from ``state.position`` on, and the position stays where it is until the caller says how
        many of the tokens it keeps (``state.accept``).

        ``tokens`` is the tokens per sequence of THIS step; left out, it is the state's.  ``tokens=1`` on a state of
        several is the decode step of a prompt in front of the verify steps: ``rows`` = sequences, the blocks are handed
        the plain slot ids and the token-0 views of the state (``state.prompt_layers()``: a ``ValueError`` once the state
        stands behind a verify step), and the position moves on by one.  Any other count than the state's is a
        ``ValueError``: a state serves its own step and the decode step of its prompt.

        The step leaves on the state what a drafter reads of it: ``state.hidden``, the final-norm rows ``[rows, hidden]``
        bf16 -- the tensor the last norm's call returned, by reference -- and ``state.greedy``, the ids it chose.

        The block calls themselves are ``wiring.step``: this method says which views of the state the step is handed,
        refuses a count the state does not serve, and keeps the state's books behind the calls."""
        tokens = state.tokens if tokens is None else tokens
        if tokens == state.tokens:
            layers = state.layers
        elif tokens == 1:
            layers = state.prompt_layers()  # token 0 of every pool and cache, in the layout of one token per sequence
        else:
            raise ValueError(f"a state of {state.tokens} tokens per sequence runs steps of {state.tokens} tokens or of one (its prompt); got tokens={tokens!r}")
        position = state.position
        slots = state.slot_ids if tokens == 1 else state.slots  # the slot of every row, or the table of a step of several tokens
        next_ids, logits, normed = wiring.step(call, weights, layers, slots, position, ids)
        # what a drafter reads of this step, by reference: the final-norm rows and, for each of them, the token that follows it
        state.hidden, state.greedy = normed, next_ids
        if tokens == 1:
            state.position = position + 1
        else:
            state.verify_steps += 1  # the kept count moves the position (``state.accept``); a decode step no longer fits this state
        return next_ids, logits

    # ------------------------------------------------------------------ one prompt pass
    def prompt_pass(self, call, weights: Weights, state, ids, tokens: int, every_row: bool = False):
        """One prompt pass: a chunk of ``tokens`` tokens of every sequence at once.  ``ids`` ``[sequences x tokens]`` int32 on
        the device, sequence by sequence -> ``(next ids [sequences] int32, logits [sequences, vocabulary])`` behind the
        last token of every sequence.  ``call(block, layer, *operands)`` runs one block of the pass's plan
        (``prompt()``).  With ``every_row`` the final-norm rows of every row of the pass are handed back as a third
        result, ``[sequences x tokens, hidden]`` bf16, sequence by sequence: what a drafter writes its cache of the
        part from.  They are the pass's own tensor and no buffer of the state: the next pass does not write them.

        The chunk stands at the state's position, and the pass leaves the state where ``tokens`` decode steps over the
        same ids leave it: every linear-attention layer's recurrent state and history in the slot of its sequence, the
        rows ``position .. position + tokens - 1`` of every attention cache, the position moved on by ``tokens``,
        ``state.greedy`` = the ids the head chose and ``state.hidden`` = the final-norm row of the last token of every
        sequence, ``[sequences, hidden]`` bf16 -- one copy into a buffer the state keeps for it
        (``state.pass_hidden``), so that what a drafter reads behind a pass has one row per sequence, as behind a
        decode step.  Nothing else of the state is written: a cursor a recorded decode step reads stays where it
        stood, and its holder sets it at the next replay.

        Refused, each a ``ValueError`` in front of the first call: fewer than two tokens per sequence (a chunk of one
        token is the decode step); more rows than a pass has (``configs.PASS_ROWS``); ids that are not ``sequences x
        tokens`` rows; a chunk that ends past the state's capacity; a state that stands behind a verify step
        (``state.prompt_layers()``).

        The block calls themselves are ``wiring.prompt_pass``."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 2:
            raise ValueError(
                f"a prompt pass feeds two tokens per sequence or more (a chunk of one token is a decode step: QwenDense.step); got tokens={tokens!r}"
            )
        rows = state.sequences * tokens
        if rows > configs.PASS_ROWS:
            raise ValueError(
                f"a prompt pass has {configs.PASS_ROWS:,} rows at most; {state.sequences} sequence{'s' if state.sequences > 1 else ''} x {tokens} tokens "
                f"per sequence are {rows:,} (feed the prompt in chunks)"
            )
        if ids.dim() != 1 or int(ids.shape[0]) != rows:
            raise ValueError(
                f"a prompt pass of {state.sequences} sequences x {tokens} tokens per sequence feeds {rows} ids, sequence by sequence; got {tuple(ids.shape)}"
            )
        position = state.position
        if position + tokens > state.capacity:
            raise ValueError(f"a prompt pass of {tokens} tokens from position {position} ends past the {state.capacity} positions of this state")
        layers = state.layers if state.tokens == 1 else state.prompt_layers()  # token 0 of a state of several: in front of its first verify step
        # the slots of the sequences go down twice: the tensor, and -- with the pool of every linear-attention layer -- the same
        # slots as host integers the state made beside it (``state.SequenceSlots``), so that no block reads the tensor to slice a pool
        next_ids, logits, normed = wiring.prompt_pass(call, weights, layers, state.slot_ids, position, ids, tokens)
        # what the next step and a drafter read of this pass: the last row of every sequence, in the state's own buffer
        if state.pass_hidden is None:
            state.pass_hidden = normed.new_empty((state.sequences, normed.shape[1]))
        state.pass_hidden.copy_(normed.unflatten(0, (state.sequences, tokens))[:, -1])
        state.hidden, state.greedy = state.pass_hidden, next_ids
        state.position = position + tokens
        return (next_ids, logits, normed) if every_row else (next_ids, logits)
