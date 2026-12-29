# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The drafter of a dense Qwen 3.5-architecture checkpoint: which tensors it is, what a load makes of them, the rows of the
model's output head it proposes tokens from, and its draft pass.

A checkpoint of this family can carry a drafter beside the model: a small network that reads the model's last hidden row
and the embedding of the last token and proposes the next tokens, which the model then verifies in one step (speculative
decoding).  This module is its loader and its draft pass; a session that is handed a drafter runs the passes of its
steps (``Session(drafter=)``, ``Session.speculate``).  The loader answers three questions, each from the checkpoint
itself:

* **Which tensors.**  The drafter's own tensors sit under one prefix of the checkpoint, found in its shard headers: two
  norms in front of a ``[hidden, 2 x hidden]`` multiply, one attention layer with its MLP at the model's widths, a final
  norm -- all stored in bf16.  It has no embedding table and no output head of its own: it reads the model's.  The whole
  list with what a load makes of each tensor is the manifest (``QwenDenseDrafter.manifest``); a checkpoint whose drafter
  is another network is declined by the first tensor that does not fit, before anything is read.
* **8-bit weights at load.**  The weights of the drafter's five multiplies are quantised when they are loaded, each row
  with its own scale (``weights.quantize_fp8_per_channel``); the parts that feed one multiply are concatenated first:
  query (with its gate half), key and value; gate and up.
* **The draft vocabulary.**  A drafter proposes from a subset of the vocabulary: a JSON list of token ids (``DraftVocab``).
  The ids are taken once each, in ascending order, and only those that are ids of the model; the drafter's head is then
  the rows of the model's 4-bit output head at those ids, byte for byte as the checkpoint stores them, with the head's own
  global scale.  The family README has a recipe that makes such a list from the files ``--dump-tokens`` writes.

``QwenDenseDrafter.seeded(model)`` is the drafter of the reduced seeded model: the same tensor list drawn from a seed, and a
draft vocabulary drawn from that seed instead of a file.

**The draft pass.**  One pass is 18 block calls (``wiring()``; the provider table ``configs.DRAFTER_PROVIDERS``): the body,
15 calls that end in the final norm (``body``), and the head, 3 calls (``propose``).  The calls themselves, in order, are
``wiring.py`` beside this file; the methods here refuse what a pass cannot take and call them.  The first six calls of
the body, to the one that writes the cache, are all a prompt position needs of a pass -- it has no proposal --, and
``write`` makes them over the rows of a part of a prompt that was fed in one prompt pass; that call has a provider
table of its own (``configs.DRAFT_WRITE_PROVIDERS``) and is a model of a plan by a view of the drafter
(:class:`DraftWrite`, ``write_model()``).  ``rows`` rows of a step, sequence by sequence:

========================= ================================================== ===========================================
block (call site)         operands                                           result
========================= ================================================== ===========================================
draft.embedding           ids ``[rows]`` int32, the model's table            ``[rows, hidden]`` bf16
draft.pre_fc_norm         embedding rows, hidden rows, two norm weights,     8-bit ``[rows, 2 hidden]``, the embedding
                          ``Quant``                                          half first, one scale per row over both
draft.projection (fc)     8-bit operand, weight copy, site                   ``[rows, hidden]`` bf16: the residual stream
draft.norm_quantize       branch, residual, norm weight, ``Quant``, site     (8-bit operand, normed bf16, new residual)
 (input, mlp)
draft.projection (qkv)    8-bit operand, weight copy, site                   ``[rows, 2 x 6144 + 2 x 1024]`` bf16
draft.attention.prepare   QKV row, cache, position, params                   (q, gate); key and value inserted
draft.attention.core      q, cache, position                                 ``[rows, 6144]`` bf16
draft.gate_quantize       attention output, gate, ``Quant``                  8-bit ``[rows, 6144]``
draft.projection (o)      8-bit operand, weight copy, site                   ``[rows, hidden]`` bf16
draft.projection (gate_up) 8-bit operand, weight copy, site                  ``[rows, 2 x 17408]`` bf16: gate, then up
draft.silu_mul            gate / up rows                                     ``[rows, 17408]`` bf16
draft.activation_quantize those rows, ``Quant``                              8-bit ``[rows, 17408]``
draft.projection (down)   8-bit operand, weight copy, site                   ``[rows, hidden]`` bf16
draft.final_norm          branch, residual, norm weight, no ``Quant``        the output rows ``[rows, hidden]`` bf16
draft.head.quantize       one row per sequence, the head's ``Quant``         4-bit ``[sequences, hidden]``
draft.head                4-bit operand, copy of the listed head rows        logits ``[sequences, listed ids]`` bf16
draft.token_choice        logits, the token id of every listed row           ids ``[sequences]`` int32
========================= ================================================== ===========================================

Every 8-bit operand of a pass is quantised per row of the step, at a scale formed from the row
(``weights.quantize_fp8_per_row``, ``providers.ROW_QUANT``), and every multiply applies the scale of the operand's row
and the scale of the weight's row.  The first multiply reads the embedding of a token and a hidden row side by side;
its result is the residual stream of the pass, which the layer's input norm reads without an add.  The attention layer
has a cache of the drafter's own (``state``): a pass writes its keys and values at the positions of its rows and is told
where they stand; the cache has no position.  It is a plain cache, or -- where a block that serves the pass writes or
reads a pool of pages -- a pool of the drafter's own with its own tables, in the layout of the model's attention
caches.  The model's caches and state are never written by a pass.

``draft`` is the passes of one step of speculative decoding: the first pass over the rows it is handed -- the final-norm
rows of the model's last step and the token that follows each -- then the row of the last kept token, the head, and
every later pass on the pass's own output row and its own last proposal, one position further each.  ``call(block,
pass, *operands)`` runs one block, as a family's step takes it; the pass, counted from 0, stands where a step hands
over the layer.

What serves a block of a pass is a row of the drafter's table (``configs.DRAFTER_PROVIDERS``): a kernel of the package,
or on ``native`` a call of the library that stack calls, where the table has its row for the stack, the device and the
widths, else the block's last row -- its reference chain, or PyTorch's own launches.  A block on a
kernel is judged against the drafter's plan on the reference stack by the checks of a run (``tie_out``: the line of
the drafter's passes).  A block on its chain is judged by nothing against another implementation of itself: each
function is held to its definition by a host test, each block to its function, and a pass over several rows to passes
of one row.  The reference blocks multiply on bf16 copies of the five weights and of the listed head rows, which a
load keeps beside the codes (``load(copies=True)``); a kernel multiply reads the codes and the scales the same load
holds (``Dequantized.stored``).
"""

from __future__ import annotations

import json
import os
import zlib
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from ..providers import AttentionParams, Quant
from ..state import KvCache, PagedKvCache, PageTable
from ..weights import BLOCK, TILE_COLUMNS, TILE_ROWS, BlockScaledTensor, Dequantized, ScaledTensor, TensorSpec, dequantize, quantize_fp8_per_channel
from . import configs, wiring  # the module of the block calls; the method ``QwenDenseDrafter.wiring()`` is its order as data
from .model import BRANCH_GAIN, Geometry
from .wiring import DRAFT_BODY as BODY, DRAFT_HEAD as HEAD  # the block calls of one pass, under the names they have here

#: this family's names of the drafter's own tensors start with this; the checkpoint's prefix for them is found in its headers
OWN = "drafter."
#: how that prefix is found: the tensor every drafter of this kind has, and a second one that must sit beside it
ANCHOR, BESIDE = "pre_fc_norm_hidden.weight", "fc.weight"
#: the model's tensors a drafter reads: the embedding table, the 4-bit output head and the static scale of the head's operand
SHARED = ("embed_tokens.weight", "lm_head.weight", "lm_head.input_scale")
#: the weights of the drafter's five multiplies, as a loaded drafter names them, each with the checkpoint's parts in the
#: order they are concatenated along the output dimension
MULTIPLIES = (
    ("fc", ("fc",)),
    ("qkv", ("layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj")),
    ("o", ("layers.0.self_attn.o_proj",)),
    ("gate_up", ("layers.0.mlp.gate_proj", "layers.0.mlp.up_proj")),
    ("down", ("layers.0.mlp.down_proj",)),
)
#: its norm weights, as a loaded drafter names them
NORMS = (
    ("pre_fc_norm_embedding", "pre_fc_norm_embedding"),
    ("pre_fc_norm_hidden", "pre_fc_norm_hidden"),
    ("input_norm", "layers.0.input_layernorm"),
    ("q_norm", "layers.0.self_attn.q_norm"),
    ("k_norm", "layers.0.self_attn.k_norm"),
    ("post_norm", "layers.0.post_attention_layernorm"),
    ("final_norm", "norm"),
)
#: the blocks of a pass that multiply on a weight of the drafter's load, each with what it reads there (a key of ``load_bytes``
#: and of ``copy_bytes``): the five weights, and the listed head rows
WEIGHT_READS = {"draft.projection": "weights", "draft.head": "head"}
#: the weight rows a reference multiply converts to fp64 at a time (``torch_ref.linear``): what a pass's working memory follows
REFERENCE_CHUNK = 8192
READS = "it reads a drafter stored in bf16, whose multiplies it quantises to 8 bits when it loads"
RECIPE = 'samples/models/qwen_dense/README.md, "The checkpoint\'s drafter"'
_JSON_KINDS = {dict: "an object", str: "a string", bool: "true or false", int: "a number", float: "a number", type(None): "null"}


@dataclass(frozen=True)
class DraftVocab:
    """The token ids a drafter proposes from: each once, in ascending order, every one an id of the model.  ``listed`` is
    the number of entries of the list as it was given; ``repeated`` and ``outside`` count the entries that were dropped
    because their id was listed before, or is not an id of the model."""

    ids: Tuple[int, ...]
    vocab: int
    source: str  # the file's own name, never a path; or what drew the list
    listed: int
    repeated: int = 0
    outside: int = 0

    @classmethod
    def read(cls, path: str, vocab: int) -> "DraftVocab":
        """The list of a JSON file, for a model of ``vocab`` ids.  A file that cannot be read, is not JSON, is not a list,
        holds an entry that is not a whole number (nothing is converted), or lists no id of the model is a ``ValueError``
        that names the file by its own name."""
        shown = os.path.basename(os.path.normpath(str(path))) or "."
        try:
            with open(path, encoding="utf-8") as f:
                listed = json.load(f)
        except OSError as error:
            raise ValueError(f"draft vocabulary {shown}: cannot be read ({error.strerror or type(error).__name__})") from None
        except ValueError as error:  # not JSON, or not UTF-8
            raise ValueError(f"draft vocabulary {shown}: not a JSON file ({error})") from None
        if not isinstance(listed, list):
            raise ValueError(f"draft vocabulary {shown}: holds {_JSON_KINDS[type(listed)]} where a JSON list of token ids is expected")
        for position, entry in enumerate(listed):
            if type(entry) is not int:  # a fraction, a string, true: a list that someone has to look at
                raise ValueError(f"draft vocabulary {shown}: entry {position} is {repr(entry)[:40]} where a token id (a whole number) is expected")
        inside = [entry for entry in listed if 0 <= entry < vocab]
        ids = tuple(sorted(set(inside)))
        if not ids:
            raise ValueError(f"draft vocabulary {shown}: none of its {len(listed):,} entries is a token id of this model (0 to {vocab - 1:,})")
        return cls(ids, int(vocab), shown, len(listed), repeated=len(inside) - len(ids), outside=len(listed) - len(inside))

    @classmethod
    def seeded(cls, vocab: int, rows: Optional[int] = None, seed: int = 0) -> "DraftVocab":
        """A list drawn on the CPU generator from ``seed``: ``rows`` distinct ids of the model (default: a quarter of its
        vocabulary), for the seeded model, which has no file to read one from."""
        rows = vocab // 4 if rows is None else rows
        if isinstance(rows, bool) or not isinstance(rows, int) or not 1 <= rows <= vocab:
            raise ValueError(f"a seeded draft vocabulary holds between 1 and {vocab:,} ids; got {rows!r}")
        generator = torch.Generator(device="cpu").manual_seed((int(seed) * 1000003 + zlib.crc32(b"draft vocabulary")) % (2**63))
        ids = sorted(torch.randperm(vocab, generator=generator)[:rows].tolist())
        return cls(tuple(ids), int(vocab), f"seeded list (seed {int(seed)})", rows)

    def text(self) -> str:
        dropped = [f"{count:,} {why}" for count, why in ((self.repeated, "listed before"), (self.outside, "outside the vocabulary")) if count]
        entries = f"{self.listed:,} entries listed; dropped: {', '.join(dropped)}" if dropped else f"{self.listed:,} entries listed, none dropped"
        return f"draft vocabulary {self.source}: {len(self.ids):,} ids of the model's {self.vocab:,}, in ascending order ({entries})"


@dataclass(frozen=True)
class ManifestRow:
    """One tensor of the drafter: this family's name, the checkpoint's own (the family's name for seeded weights), how it is
    stored, and what a load makes of it."""

    name: str
    key: str
    stored: str
    loaded: str


@dataclass
class DrafterWeights:
    """A loaded drafter.  The five weights are 8-bit codes with one fp32 scale per row; the norm weights are the
    checkpoint's bf16 tensors; ``head`` is the rows of the model's 4-bit output head at the draft vocabulary's ids and
    ``head_ids`` the token id of each of those rows; ``embedding`` is the model's table.  ``copies`` is what the
    reference blocks of a pass multiply on: per weight (``fc``, ``qkv``, ``o``, ``gate_up``, ``down``) and for the
    listed head rows (``head``) the bf16 copy of the code values with the scale a multiply applies and the stored
    tensor it was made from (``weights.Dequantized``); ``None`` for a load that kept none."""

    embedding: object  # [vocabulary, hidden] bf16
    pre_fc_norm_embedding: object  # [hidden] bf16
    pre_fc_norm_hidden: object  # [hidden] bf16
    fc: ScaledTensor  # [hidden, 2 hidden]
    input_norm: object  # [hidden] bf16
    qkv: ScaledTensor  # [2 attention width + 2 key/value width, hidden]: query (with its gate half), key, value
    q_norm: object  # [head dim] bf16
    k_norm: object  # [head dim] bf16
    o: ScaledTensor  # [hidden, attention width]
    post_norm: object  # [hidden] bf16
    gate_up: ScaledTensor  # [2 MLP width, hidden]: the gate rows, then the up rows
    down: ScaledTensor  # [hidden, MLP width]
    final_norm: object  # [hidden] bf16
    head: BlockScaledTensor  # [listed ids, hidden]
    head_quant: Quant  # how the head's operand is quantised: 4-bit, the head's static input scale
    head_ids: object  # [listed ids] int32
    copies: Optional[Dict[str, Dequantized]] = None  # fc, qkv, o, gate_up, down, head: what a reference block multiplies on


class DraftWrite:
    """The drafter's call behind a prompt pass as a plan sees it (``blocks.plan(call.provider_table, call.regimes, ..,
    model=call)``): its own provider table, its block calls in order and their call sites -- the calls of a draft pass
    up to its cache write (``wiring.draft_write``).  A view of the drafter: the geometry and the norm epsilon are the
    drafter's, and nothing is loaded for the call -- it runs on the drafter's weights and writes the drafter's cache.

    A plan of the call is resolved for ``(sequences, R)``, ``R`` the rows per sequence of the call: the tokens of a
    part of a prompt but the last.  Its rows do not tell the call from a pass: behind a part of two tokens it has one
    row per sequence, behind a part of the tokens of a verify step and one the rows of that step -- the two row
    counts the passes of a step run at, on the rows of the drafter's own table.  Whoever makes the call says so.
    The rows of a call at most are those of the table's rows (``configs.DRAFT_WRITE_ROWS``): a call of more is declined
    where its plan is resolved, and the view holds no bound beside them."""

    provider_table = configs.DRAFT_WRITE_PROVIDERS
    regimes = configs.REGIMES
    table_source = "model_samples/qwen_dense/configs.py"

    def __init__(self, drafter: "QwenDenseDrafter"):
        self.drafter, self.geometry, self.name = drafter, drafter.geometry, drafter.name

    @property
    def norm_eps(self) -> float:
        return self.geometry.norm_eps

    def calls(self) -> Dict[str, int]:
        """Block calls of one call of the drafter: two for the multiply, one for every other block."""
        counts: Dict[str, int] = {}
        for block, _ in wiring.DRAFT_WRITE:
            counts[block] = counts.get(block, 0) + 1
        return counts

    def calls_text(self) -> Dict[str, str]:
        return {block: str(count) for block, count in self.calls().items()}

    def wiring(self) -> Tuple[Tuple[str, int], ...]:
        """The block calls of one call in the order ``wiring.draft_write`` makes them, as ``(block, pass)``: all under pass 0."""
        return tuple((block, 0) for block, _ in wiring.DRAFT_WRITE)

    def sites(self) -> Tuple[str, ...]:
        """The call site of every call of ``wiring()``, in its order, by the names the calls of a pass have
        (``QwenDenseDrafter.sites``): ``fc`` and ``qkv`` for the multiply, ``input`` for the norm + quantise."""
        return tuple(site for _, site in wiring.DRAFT_WRITE)


@dataclass
class QwenDenseDrafter:
    """The drafter of one model: its tensor list, its draft vocabulary and its load; its draft pass, on the blocks a plan
    of its table hands it (``state``, ``body``, ``propose``, ``draft``), and what a plan asks of a model (``provider_table``, ``regimes``,
    ``wiring()``, ``sites()``).  ``describe`` makes it from a described checkpoint, ``seeded`` for the reduced seeded
    model."""

    geometry: Geometry  # the model's widths; its one layer is an attention layer
    vocabulary: DraftVocab
    shared: Tuple[TensorSpec, ...]  # the model's own specs of the tensors the drafter reads from it
    label: str = "seeded weights"  # what it was described from
    prefix: str = ""  # the checkpoint's prefix of the drafter's own tensors
    keys: Dict[str, str] = field(default_factory=dict)  # this family's tensor names -> the checkpoint's own
    name: str = "qwen_dense drafter"
    # what a plan asks of a model (``blocks.plan(drafter.provider_table, drafter.regimes, .., model=drafter)``).  The drafter
    # names no checked stacks: whether a run checks its kernels is the model's statement
    provider_table = configs.DRAFTER_PROVIDERS
    regimes = configs.REGIMES
    table_source = "model_samples/qwen_dense/configs.py"

    @classmethod
    def seeded(cls, model, rows: Optional[int] = None, seed: int = 0) -> "QwenDenseDrafter":
        """The drafter of a seeded model: its tensors are drawn by name like the model's (``Checkpoint.synthetic(drafter,
        seed)``; with the model's seed the head it cuts its rows from is the model's), its draft vocabulary from ``seed``."""
        return cls(_one_layer(model.geometry), DraftVocab.seeded(model.geometry.vocab, rows, seed), _shared(model))

    @classmethod
    def describe(cls, checkpoint, model, draft_vocab: Optional[str] = None) -> "QwenDenseDrafter":
        """The drafter of a checkpoint on local disk, for the ``model`` that was described from the same checkpoint
        (``QwenDense.describe``).  Its tensor list is bound beside the model's from the shard headers; nothing is read.

        ``NotImplementedError`` (a SKIP) when the checkpoint holds no drafter or one this sample does not read: more than
        one layer, an embedding table of its own, a tensor that is missing, in another format or of another shape, or one
        under the drafter's prefix that is not on the list.  ``ValueError`` (an ERROR) when an entry of ``config.json``
        holds another kind than it stands for, when no draft vocabulary is given (the sentence names the recipe), and for
        everything ``DraftVocab.read`` refuses.  The checkpoint is judged first, the list after it."""
        config = checkpoint.config.get("text_config", checkpoint.config)
        layers = config.get("mtp_num_hidden_layers", 1)
        if isinstance(layers, bool) or not isinstance(layers, int):
            raise ValueError(f"{checkpoint.label}: config.json has mtp_num_hidden_layers = {layers!r} where a whole number is expected")
        own_table = config.get("mtp_use_dedicated_embeddings", False)
        if not isinstance(own_table, bool):
            raise ValueError(f"{checkpoint.label}: config.json has mtp_use_dedicated_embeddings = {own_table!r} where true or false is expected")
        prefix = _prefix(checkpoint)
        if layers != 1:
            raise NotImplementedError(f"{checkpoint.label} has a drafter of {layers} layers; this sample reads a drafter of one layer")
        if own_table:
            raise NotImplementedError(f"{checkpoint.label} has a drafter with an embedding table of its own; this sample reads one that shares the model's")
        shared = _shared(model)
        specs = _own_specs(model.geometry) + list(shared)
        of_model = model.checkpoint_keys(checkpoint)
        keys = {spec.name: (prefix + spec.name[len(OWN) :] if spec.name.startswith(OWN) else of_model[spec.name]) for spec in specs}
        read = set(keys.values())
        unread = sorted(key for key in checkpoint.tensors if key.startswith(prefix) and key not in read)
        if unread:
            more = f" (and {len(unread) - 1} more)" if len(unread) > 1 else ""
            raise NotImplementedError(f"{checkpoint.label} holds a drafter tensor this sample does not read, {unread[0]!r}{more}: {READS}")
        checkpoint.bind(specs, keys, reads=READS)
        if draft_vocab is None:
            raise ValueError(
                "a checkpoint's drafter needs a draft vocabulary: a JSON list of the token ids its head is cut to. "
                f"A recipe that makes one from the files --dump-tokens writes: {RECIPE}"
            )
        return cls(_one_layer(model.geometry), DraftVocab.read(draft_vocab, model.geometry.vocab), shared, checkpoint.label, prefix, keys)

    # ------------------------------------------------------------------ what a plan asks of a model
    @property
    def norm_eps(self) -> float:
        return self.geometry.norm_eps

    #: the weights of a load a provider may multiply on in a layout of its entry's own, each with the block of the pass that
    #: multiplies by it: a session asks the layout of that block's adapter and hands it to the load (``load(layouts=)``)
    laid_out = {"head": "draft.head"}

    @property
    def listed_ids(self) -> int:
        """The ids of the draft vocabulary: the rows of the head a pass multiplies by and the columns of its token choice.
        The drafter's own width and no layer's: a provider row that serves one list size names it (``widths``)."""
        return len(self.vocabulary.ids)

    @property
    def listed_ids_modulo_8(self) -> int:
        """``listed_ids`` past the last multiple of 8 (``configs.DRAFT_HEAD_IDS_MULTIPLE``): 0 for a list whose rows the
        library's 4-bit multiply takes as a weight -- the width the library's row of ``draft.head`` names.  It counts the
        ids the list keeps, not the entries it was given: a list that names one id twice holds one row fewer."""
        return self.listed_ids % configs.DRAFT_HEAD_IDS_MULTIPLE

    def calls(self) -> Dict[str, int]:
        """Calls per pass of every block: five for the multiply, two for the norm + quantise, one for every other block."""
        counts: Dict[str, int] = {}
        for block, _ in (*BODY, *HEAD):
            counts[block] = counts.get(block, 0) + 1
        return counts

    def calls_per_pass(self) -> int:
        return len(BODY) + len(HEAD)

    def write_calls(self) -> int:
        """How many calls of a pass, from its first, write the drafter's cache: the calls of ``write``, which run at the rows
        of a prompt part but the last of every sequence."""
        return len(wiring.DRAFT_WRITE)

    def write_model(self) -> DraftWrite:
        """The call behind a prompt pass (``write``) as a plan resolves it: its table, its calls and their call sites
        (:class:`DraftWrite`)."""
        return DraftWrite(self)

    def body_calls(self) -> int:
        """How many calls of a pass, from its first, are its body: they run at the rows the pass is handed -- every row of a
        verify step for the first pass behind one -- and the calls behind them, the head, at one row per sequence."""
        return len(BODY)

    def calls_text(self) -> Dict[str, str]:
        return {block: str(count) for block, count in self.calls().items()}

    def wiring(self) -> Tuple[Tuple[str, int], ...]:
        """The block calls of ONE pass in the order ``body`` and ``propose`` make them, as ``(block, pass)``: the pass stands
        where a model's wiring has the layer, and this is pass 0.  The passes of a step are this list once per pass, with
        the pass's number (``draft`` hands it to ``call``)."""
        return tuple((block, 0) for block, _ in (*BODY, *HEAD))

    def sites(self) -> Tuple[str, ...]:
        """The call site of every call of ``wiring()``, in its order: the weight's name for the multiply (``fc``, ``qkv``,
        ``o``, ``gate_up``, ``down``: ``configs.DRAFT_PROJECTION_SITES``), what the codes feed for the norm + quantise
        (``input``, ``mlp``: ``configs.DRAFT_NORM_SITES``), ``""`` for a block that is called once."""
        return tuple(site for _, site in (*BODY, *HEAD))

    # ------------------------------------------------------------------ the draft pass
    def state(
        self, sequences: int, capacity: int, device, tokens: int = 1, page: Optional[int] = None, max_model_len: Optional[int] = None
    ) -> Union[KvCache, PagedKvCache]:
        """The drafter's own attention cache for ``sequences`` sequences of up to ``capacity`` positions, zero.  It has no
        position of its own: every pass is told where its rows stand.

        Without ``page`` a plain cache: keys and values ``[sequences, kv_heads, capacity, head_dim]`` bf16
        (``state.KvCache``).  With ``page``, the positions of a page, one pool of pages (``state.PagedKvCache``) with tables
        of its own -- the cos / sin table of the drafter's rotary width and the position and slot rows of the two row
        counts a pass can have: ``tokens`` per sequence, the rows of the first pass behind a verify step of that many
        tokens, and one; with ``max_model_len``, the page table and the lengths of that maximum length too.  ``ValueError``
        for a count below one, and what ``state.PageTable.build`` refuses of its integers."""
        if sequences < 1 or capacity < 1:
            raise ValueError(f"a drafter's cache needs at least one sequence and one position; got sequences={sequences}, capacity={capacity}")
        if tokens < 1:
            raise ValueError(f"a pass of the drafter has at least one row per sequence; got tokens={tokens}")
        g, bf16 = self.geometry, dict(dtype=torch.bfloat16, device=device)
        if page is None:
            shape = (sequences, g.attn_kv_heads, capacity, g.attn_head_dim)
            return KvCache(torch.zeros(shape, **bf16), torch.zeros(shape, **bf16))
        pages = -(-capacity // page)
        cos_sin = PageTable.rotary(capacity, g.rotary_dim, g.rope_theta, device)
        table = PageTable.build(sequences, tokens, capacity, page, pages, cos_sin, device, max_model_len)
        return PagedKvCache(torch.zeros((sequences * pages, g.attn_kv_heads, page, 2 * g.attn_head_dim), **bf16), pages, table, tokens)

    def _copies(self, weights: DrafterWeights) -> Dict[str, Dequantized]:
        if weights.copies is None:
            raise ValueError(
                "the reference blocks of a draft pass multiply on bf16 copies of the drafter's weights, and this load kept none: "
                "load the drafter with copies=True"
            )
        return weights.copies

    def _attention(self, weights: DrafterWeights) -> AttentionParams:
        """The operands of the drafter's attention layer: its widths and its two norm weights."""
        g = self.geometry
        return AttentionParams(g.attn_heads, g.attn_kv_heads, g.attn_head_dim, g.rotary_dim, g.rope_theta, weights.q_norm, weights.k_norm)

    def _check_pass(self, cache: Union[KvCache, PagedKvCache], hidden, ids, position: int) -> None:
        """What a pass refuses of its rows: rows that are not a whole number per sequence of the cache or ids that are not
        one per row, then a pass that would write past the cache."""
        sequences, rows = cache.sequences, hidden.shape[0]
        if rows < sequences or rows % sequences or ids.shape[0] != rows:
            raise ValueError(
                f"a draft pass takes a whole number of rows per sequence of its cache ({sequences}) and one id per row; "
                f"got {rows} hidden rows and {ids.shape[0]} ids"
            )
        tokens = rows // sequences
        if position < 0 or position + tokens > cache.capacity:
            raise ValueError(
                f"the drafter's cache was built for {cache.capacity} positions per sequence; this pass writes {position} to {position + tokens - 1}"
            )

    def _check_step(self, cache: Union[KvCache, PagedKvCache], hidden, position: int, kept: int, passes: int) -> None:
        """What a step refuses in front of its first pass: a ``kept`` that is not a row of a sequence, no pass, and later
        passes that would write past the cache."""
        sequences, capacity = cache.sequences, cache.capacity
        tokens = hidden.shape[0] // sequences  # fewer rows than sequences: none to keep, and the first pass says what it takes
        if isinstance(kept, bool) or not isinstance(kept, int) or not 0 <= kept < max(tokens, 1):
            raise ValueError(f"a draft step continues from one of the {tokens} rows per sequence it is handed, 0 to {tokens - 1}; got kept={kept!r}")
        if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
            raise ValueError(f"a draft step has at least one pass; got passes={passes!r}")
        if passes > 1 and position + kept + passes > capacity:
            raise ValueError(
                f"the drafter's cache was built for {capacity} positions per sequence; the passes of this step write up to position "
                f"{position + kept + passes - 1}"
            )

    def body(self, call, weights: DrafterWeights, cache: Union[KvCache, PagedKvCache], hidden, ids, position: int, index: int = 0):
        """The body of one pass, 15 block calls: ``hidden`` ``[rows, hidden]`` bf16 and ``ids`` ``[rows]`` int32 on the device
        -> the final-norm rows ``[rows, hidden]`` bf16.  The rows stand sequence by sequence, ``rows / sequences`` per
        sequence (the sequences are the cache's); row ``t`` of a sequence reads hidden row ``t`` and the embedding of id
        ``t`` and stands at ``position + t``, where its key and value are written into ``cache``.  ``call(block, pass,
        *operands)`` runs one block; ``index`` is the pass this is, counted from 0, which ``call`` is handed in the
        place a step hands over the layer.  Nothing is read from the device.

        The attention of a row reads every position of its sequence from 0 to its own.  A position in front that no
        pass wrote holds the zeros the cache starts with and is read as that: nothing refuses it.

        The attention blocks are handed the cache as it is taken by a pass of this pass's rows per sequence
        (``cache.for_pass(rows / sequences)``): how many positions a pass inserts is the pass's, not a property of the
        cache; a pool of pages has the tables of the two row counts it was built for.  ``ValueError`` for rows that are not a
        whole number per sequence, for ids that are not one per row, and for a pass that would write past the cache;
        and, raised by the cache in front of the first call (``PagedKvCache.for_pass``), for a pool of pages that is
        handed a pass of a row count it has no tables for (the call behind a prompt pass, ``write``, takes a pool at
        any).  The block calls themselves are ``wiring.draft_pass``."""
        self._check_pass(cache, hidden, ids, position)
        self._copies(weights)  # behind the two sentences of the pass: rows that do not fit are named first
        return wiring.draft_pass(call, weights, cache, self._attention(weights), hidden, ids, position, index)

    def write(self, call, weights: DrafterWeights, cache: Union[KvCache, PagedKvCache], hidden, ids, position: int) -> None:
        """The cache write of a prompt part, 6 block calls -- those of ``body`` from its first to the one that writes the
        cache: ``hidden`` ``[rows, hidden]`` bf16, the model's final-norm rows at consecutive prompt positions of every
        sequence, and ``ids`` ``[rows]`` int32, the prompt token that follows each, on the device.  Row ``t`` of a
        sequence stands at ``position + t``, where its key and value are written into ``cache``; nothing is handed
        back and nothing is read from the device.  The call leaves in the cache what ``rows / sequences`` calls of
        ``body`` at one row per sequence leave there: the key and the value of a row read no other row, and what
        ``body`` computes behind the write -- the row a proposal is made from -- is not used of a prompt position.  A
        session that feeds its prompt in passes makes this call once behind every pass, over the positions of the
        part but the last of every sequence: the pass over that one needs the token that follows it.

        The cache is taken as a call takes it that writes through its accessors (``cache.for_write(rows / sequences)``):
        a plain cache at any row count, and a pool of pages too -- at the two counts its tables have rows for as a
        pass takes it, at any other without rows of its tables, where a block that would read one is refused by
        name.  Both layouts hold the same bytes behind the call, read through their accessors.

        Refused in front of the first call, as ``body`` refuses them: rows that are not a whole number per sequence,
        ids that are not one per row, a call that would write past the cache, a load without its copies.  The block
        calls themselves are ``wiring.draft_write``."""
        self._check_pass(cache, hidden, ids, position)
        self._copies(weights)
        wiring.draft_write(call, weights, cache, self._attention(weights), hidden, ids, position)

    def propose(self, call, weights: DrafterWeights, rows, index: int = 0):
        """The head of one pass, 3 block calls: the final-norm rows of one row per sequence ``[sequences, hidden]`` bf16 ->
        the proposed token of every sequence ``[sequences]`` int32, on the device: the head's static 4-bit quantisation,
        the multiply over the listed rows of the model's output head, the column of the largest logit (the first of
        equal ones) and its token id.  ``index``: as for ``body``.  A load without its copies is refused in front of
        the first call.  The block calls themselves are ``wiring.draft_head``."""
        self._copies(weights)
        return wiring.draft_head(call, weights, rows, index)

    def draft(self, call, weights: DrafterWeights, cache: Union[KvCache, PagedKvCache], hidden, ids, position: int, kept: int, passes: int):
        """The ``passes`` passes of one step of speculative decoding -> the proposed tokens ``[sequences, passes]`` int32, on
        the device.

        Pass 0 is the calls of ``body`` on what the step is handed: per sequence the final-norm rows of the model's last
        step and, for each of them, the token that follows it; ``position`` is where the first row of a sequence stands.
        Of its output the row ``kept`` of every sequence is taken -- the row of the last token the run kept; a view by a
        host integer, nothing is launched for it -- and the calls of ``propose`` give the first proposal.  Pass ``j`` =
        1, 2, .. is the calls of ``body`` on the output row of pass ``j - 1`` and the proposal of pass ``j - 1``, one row
        per sequence at position ``position + kept + j``, then those of ``propose``.  The rows of pass 0 behind ``kept``
        write cache positions that the later passes and the first pass of the next step write again before a row reads
        them.

        ``ValueError`` for a ``kept`` that is not a row of a sequence, for no pass, and for a step whose later passes
        would write past the cache: that one before the first pass runs, so a refused step wrote nothing.  What
        ``body`` refuses of the first pass is refused here as it is there.  Everything is refused in front of the first
        call: the later passes are handed the pass before them and are checked with the step, not again one by one.
        The block calls themselves are ``wiring.draft`` -- ``wiring.draft_pass`` and ``wiring.draft_head`` once per pass,
        with one set of attention operands for the passes of the step.  The methods ``body`` and ``propose`` are not
        called, so a subclass that overrides one of them does not change the passes of ``draft``."""
        self._check_step(cache, hidden, position, kept, passes)
        self._check_pass(cache, hidden, ids, position)
        self._copies(weights)
        return wiring.draft(call, weights, cache, self._attention(weights), hidden, ids, position, kept, passes)

    # ------------------------------------------------------------------ the tensor list
    def tensor_specs(self) -> List[TensorSpec]:
        """The drafter's own tensors, all bf16, with the recipe ``Checkpoint.synthetic`` draws them by (the model's:
        weights at the unit scale of their input width, the two that write back into the residual stream at a quarter
        of it), then the model's tensors it reads, as the model specifies them."""
        return _own_specs(self.geometry) + list(self.shared)

    def manifest(self) -> Tuple[ManifestRow, ...]:
        """Every tensor of the drafter with what a load makes of it: its norm weights as stored, the weights of its five
        multiplies as 8-bit codes with one scale per row (a part of a merged weight with its rows there), the model's
        three as the drafter uses them."""
        specs = {spec.name: spec for spec in self.tensor_specs()}

        def row(name, loaded):
            spec = specs[name]
            fmt = {"bf16": "bf16", "nvfp4": "4-bit", "scalar": "fp32"}[spec.fmt]
            return ManifestRow(name, self.keys.get(name, name), f"{fmt} {list(spec.shape)}" if spec.shape else f"{fmt} scalar", loaded)

        rows = [row(OWN + part + ".weight", f"{loaded}: as stored") for loaded, part in NORMS]
        for loaded, parts in MULTIPLIES:
            start = 0
            for part in parts:
                name = OWN + part + ".weight"
                stop = start + specs[name].shape[0]
                where = f"rows {start:,} to {stop - 1:,} of {loaded}" if len(parts) > 1 else loaded
                rows.append(row(name, f"{where}: 8-bit codes, one scale per row"))
                start = stop
        ids = f"{len(self.vocabulary.ids):,}"
        rows.append(row(SHARED[0], "embedding: the model's table"))
        rows.append(row(SHARED[1], f"head: its rows at the {ids} ids of the draft vocabulary, as stored"))
        rows.append(row(SHARED[2], "head_quant: the static scale of the head's 4-bit operand"))
        return tuple(rows)

    def load_bytes(self) -> Dict[str, int]:
        """What a loaded drafter holds on the device besides the model's embedding table, in bytes: arithmetic on the tensor
        list.  ``weights``: one byte per element of the five weights and one fp32 scale per row; ``norms``: 2 bytes per
        element; ``head``: half a byte per element of the listed rows, one block-scale byte per 16, and an int32 id per row."""
        specs = {spec.name: spec for spec in self.tensor_specs()}
        weights = norms = 0
        for _, parts in MULTIPLIES:
            for part in parts:
                spec = specs[OWN + part + ".weight"]
                weights += spec.numel + 4 * spec.shape[0]
        for _, part in NORMS:
            norms += 2 * specs[OWN + part + ".weight"].numel
        rows, hidden = len(self.vocabulary.ids), self.geometry.hidden
        return {"weights": weights, "norms": norms, "head": rows * (hidden // 2 + hidden // BLOCK + 4)}

    def copy_bytes(self) -> Dict[str, int]:
        """What the bf16 copies of a load with ``copies=True`` hold, in bytes: 2 per element of the five weights
        (``weights``) and of the listed head rows (``head``).  The reference blocks of a pass multiply on them."""
        specs = {spec.name: spec for spec in self.tensor_specs()}
        weights = sum(2 * specs[OWN + part + ".weight"].numel for _, parts in MULTIPLIES for part in parts)
        return {"weights": weights, "head": 2 * len(self.vocabulary.ids) * self.geometry.hidden}

    def memory_bytes(
        self,
        sequences: int,
        capacity: int,
        copies: bool = True,
        tokens: int = 1,
        page: Optional[int] = None,
        max_model_len: Optional[int] = None,
        layouts: Tuple[str, ...] = (),
    ) -> int:
        """What a loaded drafter and its cache hold on the device besides the model's embedding table, in bytes: what the
        load holds (``load_bytes``), the bf16 copies of a load with ``copies`` (``copy_bytes``), the cache of
        ``sequences`` sequences of ``capacity`` positions (``cache_bytes``, with its three keywords), and for
        every weight of ``layouts`` what a load keeps beside it for a provider that multiplies on it in a layout of its
        own (``layout_bytes``).  No working memory: a run that states what it needs adds its own allowance."""
        cache = self.cache_bytes(sequences, capacity, tokens, page, max_model_len)
        laid_out = sum(self.layout_bytes(name) for name in layouts)
        return sum(self.load_bytes().values()) + (sum(self.copy_bytes().values()) if copies else 0) + cache + laid_out

    def layout_bytes(self, name: str) -> int:
        """What a load holds beside the weight ``name`` where a provider multiplies on it in a layout of its entry's own
        (``load(layouts=)``), in bytes.  The one such weight is the head (``laid_out``): its block scales a second time in
        the 128 x 4 layout, whole bands of 128 rows and whole tiles of 4 scale columns (``weights.tile_scales``); the
        packed codes are held once, the layout shares them."""
        if name not in self.laid_out:
            raise ValueError(f"no provider multiplies on the drafter's weight {name!r} in a layout of its own (those it can: {', '.join(self.laid_out)})")
        rows, blocks = len(self.vocabulary.ids), self.geometry.hidden // BLOCK
        return (-(-rows // TILE_ROWS) * TILE_ROWS) * (-(-blocks // TILE_COLUMNS) * TILE_COLUMNS)

    def cache_bytes(self, sequences: int, capacity: int, tokens: int = 1, page: Optional[int] = None, max_model_len: Optional[int] = None) -> int:
        """Bytes of the cache ``state`` builds from the same arguments: arithmetic, not a measurement.  A plain cache holds
        keys and values, 2 bytes per element.  A pool of pages holds the capacity rounded up to whole pages and its
        tables -- the arithmetic the model states for the tables of its own paged caches (``state_bytes``): 2 bytes per
        position and rotary element, 32 bytes per row for every position a pass of ``tokens`` rows per sequence can
        start at and again for a pass of one, and with ``max_model_len`` the page table and the lengths, 4 bytes an
        entry."""
        g = self.geometry
        if page is None:
            return 2 * sequences * g.attn_kv_heads * capacity * g.attn_head_dim * 2
        pages, counts = -(-capacity // page), sorted({tokens, 1})
        held = sequences * pages * g.attn_kv_heads * page * 2 * g.attn_head_dim * 2 + capacity * g.rotary_dim * 2
        held += sum(max(capacity - each + 1, 0) * sequences * each * 32 for each in counts)
        if max_model_len is not None:
            held += (sequences + 1) * (-(-max(pages, -(-max_model_len // page)) // 4) * 4) * 4
            held += sum(max(capacity - each + 1, 0) * (-(-sequences // 4) * 4) * 4 for each in counts)
        return held

    def recorded_passes_bytes(self, rows: int) -> int:
        """What the passes of ONE step keep for themselves where they are recorded as a launch sequence, in bytes: the
        tensors of the recorded passes stay in a pool of the sequence's own for as long as it lives, in whole blocks of
        PyTorch's allocator, as those of a recorded step do (``QwenDense.recorded_step_bytes``).  ``rows``: the rows of
        the sequence's first pass -- those of a verify step for the passes of a step behind one, one per sequence for
        the passes of a first step.  One block of 2 MiB up to four rows, two from five rows on.

        An allowance from runs, not a bound: on compute capability 10.0, at one sequence, PyTorch's reservation grew by
        2 MiB for the passes of a first step, and for the passes of a step behind a verify step by 2 MiB at 1, 2 and 3
        draft tokens (two to four rows) and by 4 MiB at 4 and 5 (five and six rows); on compute capability 10.3 and
        10.7 it grew by the same at 1, 3 and 5 draft tokens, the counts run there.  Its reach ends there, and a run
        prints what each recording took beside what its plan counted."""
        return (2 if rows < 5 else 4) << 20

    def working_bytes(self) -> int:
        """What a pass on reference blocks needs on the device beyond what is held, in bytes: an allowance, not a bound.  A
        reference multiply converts a chunk of ``REFERENCE_CHUNK`` weight rows to fp64, 8 bytes per element, and
        multiplies on it; the allowance is the largest such chunk among the five weights and the listed head rows,
        twice.  The factor two is the allowance: it stands for what the allocator keeps beside the chunk, and it is
        held against a measured run, not derived."""
        specs = {spec.name: spec for spec in self.tensor_specs()}
        chunks = [min(REFERENCE_CHUNK, len(self.vocabulary.ids)) * self.geometry.hidden]
        for _, parts in MULTIPLIES:
            shapes = [specs[OWN + part + ".weight"].shape for part in parts]
            chunks.append(min(REFERENCE_CHUNK, sum(shape[0] for shape in shapes)) * shapes[0][1])
        return 2 * 8 * max(chunks)

    def bytes_per_pass(self, positions: int = 0, stored: Sequence[str] = ()) -> Dict[str, int]:
        """What one pass at one row reads, in bytes: arithmetic on the tensor list, not a measurement.  ``weights``: the five
        weights, the norm weights and the listed head rows in the formats a load holds them (``load_bytes``), one row of
        the model's embedding table, and the cache up to ``positions`` positions (keys and values); ``copies``: the same
        as the blocks of a pass read it -- the five weights and the head rows as the bf16 copies the reference blocks
        multiply on (``copy_bytes``), but the weight of a block of ``stored`` in the format the load holds: the blocks of
        the drafter's plan whose provider multiplies on the stored format (``Block.stored_weights``), named by block
        (``WEIGHT_READS``: ``draft.projection`` reads the five weights, ``draft.head`` the listed head rows).  With no
        such block it is what a pass moves while its blocks are reference chains.  A ``ValueError`` names a block of
        ``stored`` that multiplies on no weight of the load."""
        unknown = [name for name in stored if name not in WEIGHT_READS]
        if unknown:
            raise ValueError(f"{', '.join(unknown)} multiplies on no weight of the drafter's load; the blocks that do: {', '.join(WEIGHT_READS)}")
        g, held, copied = self.geometry, self.load_bytes(), self.copy_bytes()
        on_stored = {WEIGHT_READS[name] for name in stored}
        row = 2 * g.hidden + 2 * g.attn_kv_heads * positions * g.attn_head_dim * 2
        read = sum(held[part] if part in on_stored else count for part, count in copied.items())
        return {"weights": sum(held.values()) + row, "copies": read + held["norms"] + row}

    def manifest_text(self) -> str:
        """The manifest as a run prints it: no path, a file by its own name."""
        rows = self.manifest()
        own = sum(1 for row in rows if row.name.startswith(OWN))
        under = f" under {self.prefix!r}" if self.prefix else ""
        width = max(len(row.key) for row in rows)
        stored = max(len(row.stored) for row in rows)
        lines = [f"drafter of {self.label}: {own} tensors of its own{under}, {len(rows) - own} of the model's"]
        lines.append(f"  {'tensor':<{width}}  {'stored':<{stored}}  at load")
        lines += [f"  {row.key:<{width}}  {row.stored:<{stored}}  {row.loaded}" for row in rows]
        held = self.load_bytes()
        gib = 2.0**30
        lines.append(f"  {self.vocabulary.text()}")
        lines.append(
            f"  loaded, besides the model's embedding table: {sum(held.values()) / gib:.2f} GiB "
            f"(8-bit weights {held['weights'] / gib:.2f}, norm weights {held['norms'] / gib:.2f}, head rows {held['head'] / gib:.2f})"
        )
        copied = self.copy_bytes()
        lines.append(
            f"  and the bf16 copies its reference blocks multiply on (a load keeps them unless told copies=False): {sum(copied.values()) / gib:.2f} GiB "
            f"(of the five weights {copied['weights'] / gib:.2f}, of the head rows {copied['head'] / gib:.2f})"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------ load
    def load(self, checkpoint, device, stages=None, embedding=None, copies: bool = True, layouts: Optional[dict] = None) -> DrafterWeights:
        """Read (or draw) the drafter's tensors, concatenate the parts of its merged weights, quantise the five weights to
        8 bits per row, and cut the head.  The head is read whole on the CPU and only its listed rows go to ``device``.
        ``embedding``: the table the model loaded, so that the drafter holds no second copy; without it the table is read.
        ``copies``: beside the codes, the bf16 copies the reference blocks of a pass multiply on -- of the five weights
        and of the listed head rows, each made from the codes the load keeps (``DrafterWeights.copies``; exact:
        ``weights.dequantize``).  A pass on a load without them is a ``ValueError``.
        ``layouts``: for a weight a provider of the run's plans multiplies on in a layout of its entry's own, the function
        that makes the layout from the stored tensor (``{"head": Block.stored_layout}``): the stored tensor beside that
        weight's copy is then in that layout -- the same codes, nothing requantised -- and its copy stays, for the
        reference blocks of the checks.  It is asked of a load with ``copies``.
        ``stages`` (``timing.Stages``) accumulates the seconds of read (or draw), merge, quantise and dequantise."""
        from ..timing import Stages

        stages = Stages() if stages is None else stages
        read = "draw" if getattr(checkpoint, "synthetic_weights", False) else "read"

        def stored(name):
            with stages.stage(read):
                return checkpoint.load(name, device)

        loaded = {name: stored(OWN + part + ".weight") for name, part in NORMS}
        for name, parts in MULTIPLIES:
            weight = [stored(OWN + part + ".weight") for part in parts]
            if len(weight) > 1:
                with stages.stage("merge"):
                    weight = [torch.cat(weight)]
            with stages.stage("quantise"):
                loaded[name] = quantize_fp8_per_channel(weight[0])
            del weight
        with stages.stage(read):
            whole = checkpoint.load(SHARED[1], "cpu")
            index = torch.tensor(self.vocabulary.ids, dtype=torch.int64)
            head = BlockScaledTensor(whole.codes[index].to(device), whole.block_scales[index].to(device), whole.scale)
            del whole
        copied = None
        if copies:  # what a reference block multiplies on: the code values in bf16, with the scale and the stored tensor beside them
            copied = {}
            with stages.stage("dequantise"):
                for name, held in (*((name, loaded[name]) for name, _ in MULTIPLIES), ("head", head)):
                    copied[name] = dequantize(held)
                    copied[name].stored = held if not (layouts and name in layouts) else layouts[name](held)
        elif layouts:
            raise ValueError("a load that keeps a weight in a provider's layout keeps it beside that weight's copy; this load is asked for no copies")
        return DrafterWeights(
            embedding=stored(SHARED[0]) if embedding is None else embedding,
            head=head,
            head_quant=Quant("nvfp4", checkpoint.load(SHARED[2], device)),
            head_ids=index.to(torch.int32).to(device),
            copies=copied,
            **loaded,
        )


def _prefix(checkpoint) -> str:
    """The checkpoint's prefix of the drafter's own tensors, from its shard headers: the one prefix that has both ``ANCHOR``
    and ``BESIDE`` under it."""
    found = sorted({key[: -len(ANCHOR)] for key in checkpoint.tensors if key.endswith("." + ANCHOR)})
    found = [prefix for prefix in found if prefix + BESIDE in checkpoint.tensors]
    if not found:
        raise NotImplementedError(f"{checkpoint.label} holds no drafter (no tensor ends in {'.' + ANCHOR!r} with {BESIDE!r} beside it)")
    if len(found) > 1:
        raise NotImplementedError(f"{checkpoint.label}: the drafter's tensors are not under one prefix (found: {', '.join(repr(p) for p in found)})")
    return found[0]


def _one_layer(geometry: Geometry) -> Geometry:
    """The geometry of a model's drafter: the model's widths, and one layer, an attention layer."""
    return replace(geometry, layer_kinds=("full_attention",))


def _own_specs(g: Geometry) -> List[TensorSpec]:
    """The drafter's own tensors for a model of geometry ``g``: seven norm weights, then the parts of its five weights."""
    kv = g.attn_kv_heads * g.attn_head_dim
    shapes = {
        "fc": (g.hidden, 2 * g.hidden),
        "layers.0.self_attn.q_proj": (2 * g.attn_out, g.hidden),
        "layers.0.self_attn.k_proj": (kv, g.hidden),
        "layers.0.self_attn.v_proj": (kv, g.hidden),
        "layers.0.self_attn.o_proj": (g.hidden, g.attn_out),
        "layers.0.mlp.gate_proj": (g.mlp, g.hidden),
        "layers.0.mlp.up_proj": (g.mlp, g.hidden),
        "layers.0.mlp.down_proj": (g.hidden, g.mlp),
    }
    branch = ("layers.0.self_attn.o_proj", "layers.0.mlp.down_proj")  # these write back into the residual stream
    specs = []
    for _, part in NORMS:
        width = g.attn_head_dim if part.endswith(("q_norm", "k_norm")) else g.hidden
        specs.append(TensorSpec(OWN + part + ".weight", (width,), "bf16", std=0.02))
    for _, parts in MULTIPLIES:
        for part in parts:
            gain = BRANCH_GAIN if part in branch else 1.0
            specs.append(TensorSpec(OWN + part + ".weight", shapes[part], "bf16", std=gain * shapes[part][1] ** -0.5))
    return specs


def _shared(model) -> Tuple[TensorSpec, ...]:
    """The model's own specs of the tensors a drafter reads from it, in the order of ``SHARED``."""
    specs = {spec.name: spec for spec in model.tensor_specs()}
    return tuple(specs[name] for name in SHARED)
